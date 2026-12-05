"""Rung 1 of the decodability ladder + the reading-phase positive control.

A. Sentence LENGTH (short <=7 chars vs long >=11) from the imagined window.
   The most physical property of the imagined act: length sets duration at the
   trained ~220 ms/character pace. If this is not decodable, semantics will not be.
B. 39-way CATEGORY from the READING window, same pipeline, same day-held-out folds.
   A positive control: if the reading phase is also at chance, the pipeline or the
   labels are at fault rather than the imagined signal.

Features: 5-band log power + 10 time-bin log-RMS per channel (122 ch).
Classifier: multinomial logistic, full-batch Adam in numpy (sklearn and
scipy.optimize both crash this host).
"""
import os, sys, time
import numpy as np
import pandas as pd
from scipy.signal import welch

sys.path.insert(0, os.getcwd())
import chisco_data as cd
from baseline_run import softmax_fit, predict_proba, zscore

BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 62)]
SUBJECTS = ["sub-01", "sub-02", "sub-03"]


def features(X, fs):
    f, P = welch(X, fs=fs, nperseg=128, axis=2)
    bp = np.log10(np.concatenate([P[:, :, (f >= lo) & (f < hi)].sum(2) for lo, hi in BANDS],
                                 axis=1) + 1e-12)
    bins = np.array_split(np.arange(X.shape[2]), 10)
    tb = np.log10(np.concatenate([np.sqrt((X[:, :, b] ** 2).mean(2)) for b in bins], axis=1) + 1e-12)
    return np.concatenate([bp, tb], axis=1)


def load_task(subject, task, decim, fs_out):
    Fs, metas = [], []
    for r in range(1, 46):
        X, texts = cd.load_pkl_run(subject, r, task=task, channels=slice(0, 122))
        X = X[:, :, ::decim]
        Fs.append(features(X, fs_out))
        metas.append(pd.DataFrame(dict(subject=subject, run=r, text=texts)))
        del X
    meta = pd.concat(metas, ignore_index=True)
    day = cd.run_session_map().query("subject == @subject").set_index("run").day.to_dict()
    meta["day"] = meta.run.map(day)
    meta["n_chars"] = meta.text.str.len()
    return np.concatenate(Fs), meta


def evaluate(F, meta, y, keep, n_classes, tag, rng, rows):
    for sp in cd.day_held_out(meta):
        tr = sp.train[keep[sp.train]]; te = sp.test[keep[sp.test]]
        if len(np.unique(y[tr])) < n_classes or len(te) < 20:
            continue
        Xtr, Xte = zscore(F[tr], F[te])
        for shuffled in (False, True):
            t0 = time.time()
            t = rng.permutation(y[tr]) if shuffled else y[tr]
            W, b = softmax_fit(Xtr, t, n_classes, l2=20.0)
            prob = predict_proba(Xte, W, b); pred = prob.argmax(1)
            acc = float((pred == y[te]).mean())
            bal = float(np.mean([(pred[y[te] == c] == c).mean()
                                 for c in range(n_classes) if (y[te] == c).any()]))
            rows.append(dict(task=tag, fold=sp.name, arm="shuffled-label" if shuffled else "real",
                             n_train=len(tr), n_test=len(te), n_classes=n_classes,
                             accuracy=acc, balanced_accuracy=bal))
            print(f"  {tag} {sp.name} {'shuf' if shuffled else 'real'} acc={acc:.4f} "
                  f"bal={bal:.4f} n_te={len(te)} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    rows = []
    catmap = cd.load_category_map()
    cats = {c: i for i, c in enumerate(sorted(set(catmap.values())))}

    # A. length from the imagined window
    for sub in SUBJECTS:
        F, meta = load_task(sub, "imagine", decim=4, fs_out=125.0)
        y = np.where(meta.n_chars >= 11, 1, 0)
        keep = (meta.n_chars <= 7).values | (meta.n_chars >= 11).values
        print(f"{sub} imagine: F={F.shape} usable={keep.sum()} "
              f"(short {int(((meta.n_chars<=7)).sum())}, long {int((meta.n_chars>=11).sum())})", flush=True)
        evaluate(F, meta, y, keep, 2, f"length-imagine-{sub}", rng, rows)
        pd.DataFrame(rows).to_csv("detectability_results.csv", index=False)
        del F

    # B. reading-phase category control
    for sub in SUBJECTS[:1]:
        F, meta = load_task(sub, "read", decim=4, fs_out=125.0)
        y = meta.text.map(catmap).map(cats).values.astype(np.int64)
        print(f"{sub} read: F={F.shape}", flush=True)
        evaluate(F, meta, y, np.ones(len(meta), bool), 39, f"category-read-{sub}", rng, rows)
        pd.DataFrame(rows).to_csv("detectability_results.csv", index=False)
        del F
    print("DONE", len(rows))
