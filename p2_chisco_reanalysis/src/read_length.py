"""Specificity test: is the sentence-length effect specific to the imagined window?

Runs the identical length classification (short <=7 chars vs long >=11) on the READING
epochs, with the feature set that carried the imagined effect (<40 Hz band power +
10 time-bin log-RMS, 122 channels), the same day-held-out folds, the same numpy-Adam
classifier and a shuffled-label control in every cell.

Matched for data volume: the reading epoch is 5.002 s (2501 samples) against the
imagined window's 3.302 s (1651), so only the FINAL 1651 samples of the reading epoch
are used — the same duration, the stretch immediately before the sentence leaves the
screen, by which point the whole sentence has been read.

Comparison target (band_control_results.csv, 'low <40 Hz' arm, identical features):
imagined gives +4.95 points of balanced accuracy over control, 14/15 folds.

During reading the sentence is on screen: no recall load, no imagined articulation,
but visual complexity and word count still scale with length. So:
  read effect ~= imagined effect  -> generic stimulus complexity, not imagined speech
  read effect <<  imagined effect -> the effect is specific to the recall phase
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


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    rows = []
    for sub in SUBJECTS:
        t0 = time.time()
        F, metas = [], []
        for r in range(1, 46):
            X, texts = cd.load_pkl_run(sub, r, task="read", channels=slice(0, 122))
            F.append(feats(X[:, :, -N_SAMP:]))
            metas.append(pd.DataFrame(dict(subject=sub, run=r, text=texts)))
            del X
        F = np.concatenate(F); meta = pd.concat(metas, ignore_index=True)
        meta["day"] = meta.run.map(
            cd.run_session_map().query("subject == @sub").set_index("run").day.to_dict())
        meta["n_chars"] = meta.text.str.len()
        y = np.where(meta.n_chars >= 11, 1, 0)
        keep = ((meta.n_chars <= 7) | (meta.n_chars >= 11)).values
        print(f"{sub} read: {len(meta)} epochs, {keep.sum()} usable, load {time.time()-t0:.0f}s",
              flush=True)
        for sp in cd.day_held_out(meta):
            tr = sp.train[keep[sp.train]]; te = sp.test[keep[sp.test]]
            Xtr, Xte = zscore(F[tr], F[te])
            for shuffled in (False, True):
                t = rng.permutation(y[tr]) if shuffled else y[tr]
                W, b = softmax_fit(Xtr, t, 2, l2=20.0, steps=300)
                pred = predict_proba(Xte, W, b).argmax(1)
                rows.append(dict(subject=sub, fold=sp.name, phase="read",
                                 labels="shuffled" if shuffled else "real",
                                 n_train=len(tr), n_test=len(te),
                                 accuracy=float((pred == y[te]).mean()),
                                 balanced_accuracy=float(np.mean(
                                     [(pred[y[te] == c] == c).mean() for c in (0, 1)]))))
            print(f"  {sub} {sp.name} real={rows[-2]['balanced_accuracy']:.4f} "
                  f"shuf={rows[-1]['balanced_accuracy']:.4f}", flush=True)
        pd.DataFrame(rows).to_csv("read_length_results.csv", index=False)
        del F
    print("DONE", len(rows))
