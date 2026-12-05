"""chisco_data — loading and leakage-safe splitting for the Chisco imagined-speech corpus.

Targets the local copy of OpenNeuro ds005170 v1.1.2:

    RAW_ROOT  raw EDF  (sub-XX/sub-XX_ses-YY_task-imagine_run-NNN_eeg.edf)
    PKL_ROOT  preprocessed epochs (sub-XX/sub-XX_task-imagine_run-NNN_eeg.pkl)

Everything in CORPUS and KNOWN_ISSUES below was verified against the local tree
on 2026-10-12 (see edf_event_audit.csv / local_inventory.csv), not taken from the
data descriptor — several descriptor statements do not hold:

  * Block structure is 200 + 43x150 + 31 = 6,681 trials, NOT "150 x 44 + 81".
    Run 1 is a 200-trial block for every subject; run 45 holds 31 (10 for sub-02).
  * Days hold 7-11 runs, not a uniform 9, and sub-04/sub-05 ran six days, not five.
  * sub-04 and sub-05 exist in the release but are undocumented in the paper.

Trial-to-sentence alignment: presentation order is fixed and sequential, driven by
textdataset/split_data_<run>.xlsx (stimuli.psyexp: loopType=sequential, nReps=1),
and is identical across subjects — so a held-out run is the same sentence subset in
every subject, and a leave-one-subject-out split is closed-set over sentences.

The corpus is 6,681 PRESENTATIONS of 6,567 UNIQUE sentences: 83 sentences recur
(up to 6 times, 114 duplicate presentations; 79 of them span more than one run,
4 repeat inside a single run). The descriptor's "6,681 sentences" is the trial
count. Consequence: a run-, day- or block-held-out split is NOT automatically
sentence-disjoint — roughly 1.7% of trials can leak a repeated sentence across
the boundary. The split helpers below purge those from the training side by
default; Split.check() enforces it either way.

CHANNEL WARNING — read before any topographic or channel-selected analysis.
The .pkl arrays carry no channel names. Correlating preprocessed epochs against
the time-aligned raw window (run with equal trial counts, sub-01 run-024) gives
mean |r| = 0.385 under the identity mapping, 0.463 under the best single global
shift (+2), and 0.64 under an optimal assignment whose modal offset is +2 — i.e.
pkl row i lies near EDF channel i+2 but per-channel identity is NOT established.
Use the .fif derivatives (which carry channel names) or re-derive from raw EDF if
you need to know which electrode a row is. `load_pkl_run(..., channels=slice(0,122))`
reproduces the authors' own convention; it is a convention, not a verified montage.
"""
from __future__ import annotations

import os
import pickle
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from repo_paths import CHISCO_RAW_ROOT as RAW_ROOT, CHISCO_PKL_ROOT as PKL_ROOT  # set in paths.local.cfg

SUBJECTS = ["sub-01", "sub-02", "sub-03", "sub-04", "sub-05"]
PUBLISHED_SUBJECTS = ["sub-01", "sub-02", "sub-03"]

CORPUS = dict(
    n_presentations=6681,      # trials per subject, by design
    n_unique_sentences=6567,   # 83 sentences recur; 114 duplicate presentations
    n_categories=39,
    trigger_code=65380,        # trial onset; stray codes 65280/65343/65376 occur 5x total
    raw_sfreq=1000.0,
    pkl_sfreq=500.0,
    raw_n_channels=133,        # 128 recording + VEO, HEO, EKG, EMG, Trigger
    pkl_n_channels=125,
    pkl_n_samples=1651,        # 3.302 s imagined window (5.0-8.302 s after trial onset)
    trial_cycle_s=10.1,        # 5 s read + 3.3 s imagine + 1.8 s rest
    runs_per_subject=45,
    block_sizes={1: 200, 45: 31},   # all other runs: 150
)

# --- verified defects in the release; see edf_event_audit.csv -----------------
TRUNCATED_EDF = {("sub-02", r) for r in (26, 27, 28, 29, 30, 31, 32, 45)}
"""Raw EDF stops after ~142 s holding 7-12 trials; the .pkl derivative for the
same run is complete. Exclude these runs when working from raw, not from pkl."""

DUPLICATE_TRIGGER_RUNS = {("sub-05", 11)}
"""290 trigger events that dedupe to 150; the .fif derivatives for this run are
the two files missing from the release."""

SHORT_RUNS = {("sub-02", 23): 149, ("sub-05", 4): 149}
MISSING_FIF = {("sub-05", 11)}
MIN_DURATION_RUNS = {("sub-04", 43), ("sub-05", 25)}
"""A 1-sample stray trigger makes mne.find_events raise unless min_duration=0."""

KNOWN_ISSUES = dict(
    truncated_edf=TRUNCATED_EDF,
    duplicate_triggers=DUPLICATE_TRIGGER_RUNS,
    short_runs=SHORT_RUNS,
    missing_fif=MISSING_FIF,
    needs_min_duration=MIN_DURATION_RUNS,
)


# ----------------------------------------------------------------- run / day map
def run_session_map(raw_root: str = RAW_ROOT) -> pd.DataFrame:
    """subject, run, day (recording day, from the ses-NN folder in the EDF name).

    Days are unequal: 7-11 runs each, five days for sub-01..03 and six for
    sub-04/05. Day-held-out folds are therefore unbalanced by design.
    """
    rows = []
    for sub in sorted(os.listdir(raw_root)):
        d = os.path.join(raw_root, sub)
        if not (sub.startswith("sub-") and os.path.isdir(d)):
            continue
        for f in os.listdir(d):
            m = re.search(r"(sub-\d+)_ses-(\d+)_task-imagine_run-0*(\d+)_eeg\.edf$", f)
            if m:
                rows.append(dict(subject=m.group(1), day=int(m.group(2)), run=int(m.group(3))))
    return pd.DataFrame(rows).sort_values(["subject", "run"]).reset_index(drop=True)


def block_size(run: int) -> int:
    return CORPUS["block_sizes"].get(run, 150)


def sentence_index_range(run: int) -> tuple[int, int]:
    """[start, stop) position of this run's sentences in the 6,681-sentence corpus.

    Valid because presentation order is sequential and shared across subjects.
    """
    start = sum(block_size(r) for r in range(1, run))
    return start, start + block_size(run)


# ------------------------------------------------------------------- stimulus text
def load_stimulus_table(root: str = PKL_ROOT) -> pd.DataFrame:
    """One row per presented sentence: run, position_in_run, corpus_index, text.

    Reads textdataset/split_data_<run>.xlsx (45 files). Falls back to a
    split_data_*.xlsx directory directly under `root` if there is no
    textdataset/ subfolder.
    """
    base = os.path.join(root, "textdataset")
    if not os.path.isdir(base):
        base = root
    rows = []
    for run in range(1, CORPUS["runs_per_subject"] + 1):
        path = os.path.join(base, f"split_data_{run}.xlsx")
        df = pd.read_excel(path)
        texts = df.iloc[:, 0].astype(str).str.strip().tolist()
        start, _ = sentence_index_range(run)
        rows += [dict(run=run, position=i, corpus_index=start + i, text=t)
                 for i, t in enumerate(texts)]
    return pd.DataFrame(rows)


def load_category_map(root: str = PKL_ROOT) -> dict:
    """sentence text -> semantic-category id (39 categories), from textmaps.json."""
    import json
    for name in ("textmaps.json", os.path.join("json", "textmaps.json")):
        p = os.path.join(root, name)
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))
    raise FileNotFoundError("textmaps.json not found under %s" % root)


# ------------------------------------------------------------------------ loaders
def pkl_path(subject: str, run: int, task: str = "imagine", root: str = PKL_ROOT) -> str:
    """Resolve a run's pkl, tolerating the release's inconsistent zero-padding.

    task-imagine files are named run-001..run-045 (%03d); task-read files are named
    run-01..run-09 then run-010..run-045 ("0" + str(n)) — the same convention the
    .fif derivatives use. Both are tried, plus the two-digit form.
    """
    d = os.path.join(root, subject)
    for stem in (f"run-{run:03d}", f"run-0{run}", f"run-{run:02d}"):
        p = os.path.join(d, f"{subject}_task-{task}_{stem}_eeg.pkl")
        if os.path.exists(p):
            return p
    return os.path.join(d, f"{subject}_task-{task}_run-{run:03d}_eeg.pkl")


def load_pkl_run(subject: str, run: int, task: str = "imagine",
                 channels: slice = slice(0, 122), to_microvolts: bool = True,
                 dtype=np.float32, root: str = PKL_ROOT):
    """Return (X, texts) for one run.

    X is (n_trials, n_channels, 1651). `channels=slice(0, 122)` reproduces the
    authors' convention (see CHANNEL WARNING in the module docstring); pass
    slice(None) to keep all 125 rows. Volts are scaled to microvolts by default.
    """
    with open(pkl_path(subject, run, task, root), "rb") as fh:
        trials = pickle.load(fh)
    X = np.stack([t["input_features"][0][channels] for t in trials]).astype(dtype)
    if to_microvolts:
        X *= 1e6
    return X, [t["text"].strip() for t in trials]


def load_edf_run(subject: str, run: int, root: str = RAW_ROOT, preload: bool = False):
    """Return (raw, onsets_in_samples) with the trigger stream cleaned.

    Keeps only code 65380 and drops any onset closer than 5 s to its predecessor
    (a real trial cycle is 10.1 s); this collapses sub-05 run-011's 290 events
    back to 150. Raises on the two runs that need min_duration=0 only if mne
    would — those are handled here.
    """
    import mne
    pat = re.compile(rf"{subject}_ses-\d+_task-imagine_run-0*{run}_eeg\.edf$")
    d = os.path.join(root, subject)
    hits = [f for f in os.listdir(d) if pat.search(f)]
    if not hits:
        raise FileNotFoundError(f"no EDF for {subject} run {run}")
    raw = mne.io.read_raw_edf(os.path.join(d, hits[0]), stim_channel="Trigger",
                              preload=preload, verbose=False)
    ev = mne.find_events(raw, stim_channel="Trigger", min_duration=0,
                         shortest_event=1, verbose=False)
    on = ev[ev[:, 2] == CORPUS["trigger_code"]][:, 0]
    keep = np.concatenate([[True], np.diff(on) / raw.info["sfreq"] > 5.0]) if len(on) else []
    return raw, on[keep]


def align_run_positions(pkl_texts, stim_texts):
    """Map each surviving epoch to its position in the run's stimulus list.

    Autoreject dropped epochs, so a run's epoch count is usually below its block
    size and the .pkl stores no trial index. The text labels are preserved in
    presentation order, so an in-order subsequence walk recovers the position.
    Verified: all 135 runs of sub-01..03 align exactly (label_alignment.csv).
    Returns the position list, or None if the texts are not an in-order
    subsequence — which would mean the labels are permuted and the run must not
    be used.
    """
    pos, j = [], 0
    for t in pkl_texts:
        k = j
        while k < len(stim_texts) and stim_texts[k] != t:
            k += 1
        if k == len(stim_texts):
            return None
        pos.append(k)
        j = k + 1
    return pos


def load_subject(subject: str, runs=None, task: str = "imagine",
                 channels: slice = slice(0, 122), decim: int = 1,
                 skip_truncated: bool = False, root: str = PKL_ROOT,
                 stimulus_table: pd.DataFrame | None = None):
    """Load many runs as (X, meta).

    meta columns: subject, run, trial_in_run, text, day, corpus_index (position
    in the 6,681-sentence corpus, filled only where the run's trial count matches
    its block size — autoreject dropped epochs elsewhere, so positions shift).
    `decim` subsamples time (decim=4 -> 125 Hz).
    """
    runs = list(range(1, CORPUS["runs_per_subject"] + 1)) if runs is None else list(runs)
    if skip_truncated:
        runs = [r for r in runs if (subject, r) not in TRUNCATED_EDF]
    day_of = run_session_map().query("subject == @subject").set_index("run").day.to_dict()
    stim = load_stimulus_table(root) if stimulus_table is None else stimulus_table
    stim_by_run = {r: g.sort_values("position").text.tolist() for r, g in stim.groupby("run")}
    Xs, rows = [], []
    for r in runs:
        X, texts = load_pkl_run(subject, r, task, channels, root=root)
        if decim > 1:
            X = X[:, :, ::decim]
        pos = align_run_positions(texts, stim_by_run[r])
        if pos is None:
            raise ValueError(f"{subject} run {r}: labels are not an in-order "
                             "subsequence of the stimulus list — do not use this run")
        start, _ = sentence_index_range(r)
        Xs.append(X)
        rows += [dict(subject=subject, run=r, trial_in_run=i, position_in_run=p,
                      corpus_index=start + p, text=t, day=day_of.get(r, -1))
                 for i, (p, t) in enumerate(zip(pos, texts))]
    return np.concatenate(Xs), pd.DataFrame(rows)


# ------------------------------------------------------------------------- splits
@dataclass
class Split:
    name: str
    train: np.ndarray
    test: np.ndarray
    held_out: object = field(default=None)

    def check(self, meta: pd.DataFrame) -> "Split":
        assert not set(self.train) & set(self.test), "train/test share a trial"
        tr, te = meta.iloc[self.train], meta.iloc[self.test]
        assert not set(tr.text) & set(te.text), "train/test share a sentence"
        return self


def _purge_shared(meta: pd.DataFrame, train: np.ndarray, test: np.ndarray):
    """Drop training trials whose sentence also occurs in test (83 sentences in the
    corpus recur). Test is left intact so fold sizes stay interpretable."""
    shared = set(meta.iloc[train].text) & set(meta.iloc[test].text)
    if not shared:
        return train, 0
    keep = ~meta.iloc[train].text.isin(shared).values
    return train[keep], int((~keep).sum())


def day_held_out(meta: pd.DataFrame, purge: bool = True):
    """One fold per recording day. Folds are unequal (7-11 runs) and day is
    confounded with practice, so report every fold rather than a single number."""
    for day in sorted(meta.day.unique()):
        te = np.where(meta.day.values == day)[0]
        tr = np.where(meta.day.values != day)[0]
        n_purged = 0
        if purge:
            tr, n_purged = _purge_shared(meta, tr, te)
        s = Split(f"day-{day}", tr, te, held_out=dict(day=int(day), purged=n_purged))
        yield s.check(meta)


def block_held_out(meta: pd.DataFrame, n_folds: int = 5, seed: int = 0, purge: bool = True):
    """Runs assigned to folds at random — finer-grained than day, still free of
    within-block temporal adjacency between train and test."""
    runs = np.array(sorted(meta.run.unique()))
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(runs), n_folds)
    for k, f in enumerate(folds):
        te = np.where(meta.run.isin(f).values)[0]
        tr = np.where(~meta.run.isin(f).values)[0]
        n_purged = 0
        if purge:
            tr, n_purged = _purge_shared(meta, tr, te)
        s = Split(f"blockfold-{k}", tr, te,
                  held_out=dict(runs=sorted(f.tolist()), purged=n_purged))
        yield s.check(meta)


def sentence_held_out(meta: pd.DataFrame, n_folds: int = 5, seed: int = 0):
    """Hold out sentences. Within one subject this is implied by any split (each
    sentence occurs once); it matters when `meta` pools subjects, where it is the
    only way to keep a cross-subject evaluation open-vocabulary."""
    sents = np.array(sorted(meta.text.unique()))
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(sents), n_folds)
    for k, f in enumerate(folds):
        m = meta.text.isin(set(f)).values
        yield Split(f"sentfold-{k}", np.where(~m)[0], np.where(m)[0]).check(meta)


def interleaved_index_split(meta: pd.DataFrame, modulus: int = 5, residue: int = 1):
    """The released baseline's split (EEGclassify.py: index % 5 == 1).

    Provided for comparison only: test trials sit seconds from their training
    neighbours, so it leaks recording state. It does not leak sentence identity.
    """
    idx = np.arange(len(meta))
    te = idx[idx % modulus == residue]
    tr, n_purged = _purge_shared(meta, np.setdiff1d(idx, te), te)
    return Split("interleaved-index", tr, te,
                 held_out=dict(residue=residue, purged=n_purged)).check(meta)


# --------------------------------------------------------------------- self-test
def self_test(subject: str = "sub-01", runs=(24, 27, 29), verbose: bool = True) -> dict:
    X, meta = load_subject(subject, runs=runs, decim=4)
    out = dict(shape=X.shape, n_trials=len(meta), dtype=str(X.dtype),
               microvolt_median_sd=round(float(np.median(X.std(axis=2))), 2),
               n_days=meta.day.nunique(), n_unique_text=meta.text.nunique(),
               repeated_sentences=int(len(meta) - meta.text.nunique()),
               folds_day=len(list(day_held_out(meta))),
               folds_block=len(list(block_held_out(meta, n_folds=3))),
               folds_sentence=len(list(sentence_held_out(meta, n_folds=3))),
               interleaved_test_n=len(interleaved_index_split(meta).test))
    assert X.shape[1] == 122 and X.shape[2] == CORPUS["pkl_n_samples"] // 4 + 1
    assert np.isfinite(X).all(), "non-finite samples"
    if verbose:
        for k, v in out.items():
            print(f"{k:>22}: {v}")
    return out


if __name__ == "__main__":
    self_test()
