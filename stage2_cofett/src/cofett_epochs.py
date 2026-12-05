"""cofett_epochs.py - build the Stage 2 epoch cache from the raw EDF (ds006317).

The release ships raw EDF only, so this is the whole pipeline; nothing is inherited from the authors
or from the earlier analysis of this corpus. Decisions E2, E5 and E6 of config/approved_decisions.md:

  channels   selected by TYPE from channels.tsv (124 EEG). VEO and HEO sit at indices 63-64 and the
             trigger at 126, so index slicing would silently mix them in.
  windows    recall   2.80 s from inner-speech onset   (E2; drops the two 4-character sentences)
             reading  1.50 s from reading onset        (shortest reading window is 1.586 s)
             rest     1.70 s from rest onset           (the gap is 1.83 s)
             Every window is a FIXED duration, so window length can no longer encode the sentence.
  per epoch  0.5 s padding each side -> 50 Hz notch -> 1-100 Hz -> resample to 250 Hz -> trim padding
             -> EOG regression on VEO/HEO (fitted within the run) -> common average reference.

Trials are read by random access, so the 50-76 min recordings are never loaded whole.
Output: <CACHE>/<subject>_<window>.npy  float32 (n_trials, 124, n_samples), plus a row index CSV.
"""
import argparse, os, sys, time
import numpy as np, pandas as pd
from scipy.signal import iirnotch, butter, filtfilt, sosfiltfilt, resample_poly
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[2]))
import repo_paths as rp  # local data folders: see paths.example.cfg

BIDS = rp.COFETT_ROOT
CACHE = rp.COFETT_CACHE
LABELS = os.path.join(BIDS, "ds006317_trial_labels.csv")
FS_RAW, FS = 1000.0, 250.0
PAD = 0.5
WINDOWS = dict(recall=("recall_onset", 2.80), reading=("read_onset", 1.50), rest=("rest_onset", 1.70))

_bn, _an = iirnotch(50.0, 30.0, FS_RAW)
_lo = butter(4, 100.0, btype="low", fs=FS_RAW, output="sos")
_hi = butter(4, 1.0, btype="high", fs=FS_RAW, output="sos")


def channel_picks(ch_tsv):
    ct = pd.read_csv(ch_tsv, sep="\t")
    eeg = np.where(ct.type.values == "EEG")[0]
    eog = np.where(ct.type.values == "EOG")[0]
    assert len(eeg) == 124 and len(eog) == 2, (len(eeg), len(eog))
    return eeg, eog, ct.name.values[eeg]


def clean(seg_eeg, seg_eog, n_pad, n_keep):
    """(ch, t) volts at 1 kHz with padding -> (ch, n_keep) microvolts at 250 Hz."""
    x = np.vstack([seg_eeg, seg_eog]).astype(np.float64) * 1e6
    x = filtfilt(_bn, _an, x, axis=-1)
    x = sosfiltfilt(_hi, sosfiltfilt(_lo, x, axis=-1), axis=-1)
    x = resample_poly(x, 1, 4, axis=-1)
    k = int(round(n_pad / 4))
    x = x[:, k:k + n_keep]
    return x[:-2], x[-2:]


def run_subject(subject, windows=("recall", "reading"), verbose=True):
    import mne
    os.makedirs(CACHE, exist_ok=True)
    T = pd.read_csv(LABELS); T = T[T.subject == subject].copy()
    out = {w: [] for w in windows}; idx = []
    t0 = time.time()
    for (ses, task, run), g in T.groupby(["session", "task", "run"]):
        base = f"{subject}_{ses}_task-{task}_run-{run:02d}"
        edf = os.path.join(BIDS, subject, ses, "eeg", base + "_eeg.edf")
        if not os.path.exists(edf):
            edf = os.path.join(BIDS, subject, ses, "eeg", f"{subject}_{ses}_task-{task}_run-{run:01d}_eeg.edf")
        eeg_i, eog_i, names = channel_picks(edf.replace("_eeg.edf", "_channels.tsv"))
        raw = mne.io.read_raw_edf(edf, preload=False, verbose=False)
        sf = raw.info["sfreq"]; n_t = raw.n_times; pad = int(PAD * sf)
        assert sf == FS_RAW
        E = {w: [] for w in windows}; rows = []
        for r in g.sort_values("trial").itertuples():
            segs = {}
            for w in windows:
                col, dur = WINDOWS[w]; t_on = getattr(r, col)
                a = int(t_on * sf) - pad; b = int((t_on + dur) * sf) + pad
                if a < 0 or b > n_t:
                    segs = {}; break
                blk = raw.get_data(start=a, stop=b)
                ee, eo = clean(blk[eeg_i], blk[eog_i], pad, int(round(dur * FS)))
                beta = np.linalg.lstsq(np.vstack([eo, np.ones(eo.shape[1])]).T, ee.T, rcond=None)[0]
                segs[w] = (ee - beta.T @ np.vstack([eo, np.ones(eo.shape[1])])).astype(np.float32)
            if not segs:
                continue
            for w in windows:
                s = segs[w]; E[w].append(s - s.mean(0, keepdims=True))      # common average reference
            rows.append(dict(subject=subject, session=ses, task=task, run=run, trial=r.trial,
                             sentence=r.sentence, n_chars=r.n_chars_no_punct, day=r.day, rep=r.rep,
                             recall_dur=r.recall_dur, read_dur=r.read_dur))
        for w in windows:
            out[w].append(np.stack(E[w]))
        idx += rows
        if verbose:
            print(base, len(rows), "trials", round(time.time() - t0, 1), "s", flush=True)
    I = pd.DataFrame(idx)
    I.to_csv(os.path.join(CACHE, f"{subject}_index.csv"), index=False, encoding="utf-8")
    for w in windows:
        X = np.concatenate(out[w]); np.save(os.path.join(CACHE, f"{subject}_{w}.npy"), X)
        print(subject, w, X.shape, round(X.nbytes / 1e9, 2), "GB", flush=True)
    print(subject, "DONE", len(I), "trials", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("subject"); p.add_argument("--windows", default="recall,reading")
    a = p.parse_args(); run_subject(a.subject, tuple(a.windows.split(",")))
