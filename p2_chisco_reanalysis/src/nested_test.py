"""Nested test: does the imagined window add length information beyond the same
trial's reading window?

Trials are matched by SENTENCE POSITION, recovered per run with the stimulus-list
subsequence alignment — never by trial index, since autoreject dropped different
trials in each phase. Only positions surviving in both phases are used.

Four feature arms, identical folds / classifier / label handling:
  read only                    reading window alone
  imagined only                imagined window alone
  read + imagined              both, trial-correctly paired
  read + imagined (mismatched) both, with the imagined block permuted across trials

The last arm is the control for dimensionality: it doubles the feature count exactly
as the matched arm does but destroys the trial correspondence. The real increment is
(read + imagined) minus (read + mismatched), not minus read-only.

Features per phase: <40 Hz band power (5 bands) + 10 time-bin log-RMS, 122 channels.
Reading epochs use their final 1,651 samples so both phases span 3.302 s.
"""
import os, sys, time
import numpy as np
import pandas as pd
from scipy.signal import welch

sys.path.insert(0, os.getcwd())
import chisco_data as cd
from baseline_run import softmax_fit, predict_proba, zscore

LOWB = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 40)]
N_SAMP = 1651
SUBJECTS = ["sub-01", "sub-02", "sub-03"]


def feats(X):
    f, P = welch(X, fs=500.0, nperseg=512, axis=2)
    bp = np.log10(np.concatenate([P[:, :, (f >= lo) & (f < hi)].sum(2) for lo, hi in LOWB],
                                 axis=1) + 1e-12)
    bins = np.array_split(np.arange(X.shape[2]), 10)
    tb = np.log10(np.concatenate([np.sqrt((X[:, :, b] ** 2).mean(2)) for b in bins], axis=1) + 1e-12)
    return np.concatenate([bp, tb], axis=1)


def load_matched(subject, stim_by_run):
    FR, FI, metas, dropped = [], [], [], 0
    for r in range(1, 46):
        Xi, ti = cd.load_pkl_run(subject, r, task="imagine", channels=slice(0, 122))
        Xr, trd = cd.load_pkl_run(subject, r, task="read", channels=slice(0, 122))
        pi = cd.align_run_positions(ti, stim_by_run[r])
        pr = cd.align_run_positions(trd, stim_by_run[r])
        if pi is None or pr is None:
            raise ValueError(f"{subject} run {r}: labels not alignable")
        common = sorted(set(pi) & set(pr))
        dropped += (len(pi) - len(common)) + (len(pr) - len(common))
        ii = [pi.index(p) for p in common]; ir = [pr.index(p) for p in common]
        FI.append(feats(Xi[ii]))
        FR.append(feats(Xr[ir][:, :, -N_SAMP:]))
        metas.append(pd.DataFrame(dict(subject=subject, run=r, position=common,
                                       text=[ti[k] for k in ii])))
        del Xi, Xr
    meta = pd.concat(metas, ignore_index=True)
    meta["day"] = meta.run.map(
        cd.run_session_map().query("subject == @subject").set_index("run").day.to_dict())
    meta["n_chars"] = meta.text.str.len()
    return np.concatenate(FR), np.concatenate(FI), meta, dropped


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    stim = cd.load_stimulus_table()
    stim_by_run = {r: g.sort_values("position").text.tolist() for r, g in stim.groupby("run")}
    rows = []
    for sub in SUBJECTS:
        t0 = time.time()
        FR, FI, meta, dropped = load_matched(sub, stim_by_run)
        y = np.where(meta.n_chars >= 11, 1, 0)
        keep = ((meta.n_chars <= 7) | (meta.n_chars >= 11)).values
        print(f"{sub}: {len(meta)} matched trials ({dropped} unmatched epochs dropped), "
              f"{keep.sum()} usable, load {time.time()-t0:.0f}s", flush=True)
        for sp in cd.day_held_out(meta):
            tr = sp.train[keep[sp.train]]; te = sp.test[keep[sp.test]]
            perm_tr = rng.permutation(len(tr)); perm_te = rng.permutation(len(te))
            arms = {
                "read only": (FR[tr], FR[te]),
                "imagined only": (FI[tr], FI[te]),
                "read + imagined": (np.concatenate([FR[tr], FI[tr]], 1),
                                    np.concatenate([FR[te], FI[te]], 1)),
                "read + mismatched imagined": (np.concatenate([FR[tr], FI[tr][perm_tr]], 1),
                                               np.concatenate([FR[te], FI[te][perm_te]], 1)),
            }
            for arm, (A, B) in arms.items():
                Xtr, Xte = zscore(A, B)
                for shuffled in (False, True):
                    t = rng.permutation(y[tr]) if shuffled else y[tr]
                    W, b = softmax_fit(Xtr, t, 2, l2=20.0, steps=300)
                    pred = predict_proba(Xte, W, b).argmax(1)
                    rows.append(dict(subject=sub, fold=sp.name, arm=arm, n_features=A.shape[1],
                                     labels="shuffled" if shuffled else "real",
                                     n_train=len(tr), n_test=len(te),
                                     accuracy=float((pred == y[te]).mean()),
                                     balanced_accuracy=float(np.mean(
                                         [(pred[y[te] == c] == c).mean() for c in (0, 1)]))))
            print(f"  {sub} {sp.name} " + "  ".join(
                f"{a}={[r for r in rows if r['fold']==sp.name and r['subject']==sub and r['arm']==a and r['labels']=='real'][0]['balanced_accuracy']:.4f}"
                for a in arms), flush=True)
        pd.DataFrame(rows).to_csv("nested_test_results.csv", index=False)
        del FR, FI
    print("DONE", len(rows))
