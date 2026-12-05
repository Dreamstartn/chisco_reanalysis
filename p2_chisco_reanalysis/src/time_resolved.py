"""Time-resolved length decoding with a frequency-band control.

Six non-overlapping 500 ms windows across the 3.302 s imagined epoch (500 Hz, no
decimation). Two feature arms, identical windows / model / folds:

  low  (<40 Hz)  : log power in 1-4, 4-8, 8-13, 13-30, 30-40 Hz per channel
  full (<200 Hz) : the same plus 40-70, 70-120, 120-200 Hz

Target: sentence length, short (<=7 chars) vs long (>=11). Day-held-out folds with a
shuffled-label control in every cell. If the effect is carried by the high bands, the
low arm collapses to chance — that is the articulatory-artifact signature. If the low
arm holds and grows across the window, the signal is temporally structured and not
broadband muscle.
"""
import os, sys, time
import numpy as np
import pandas as pd
from scipy.signal import welch

sys.path.insert(0, os.getcwd())
import chisco_data as cd
from baseline_run import softmax_fit, predict_proba, zscore

FS = 500.0
WIN = 250                      # 500 ms
STARTS = [0, 250, 500, 750, 1000, 1250]
LOW = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 40)]
HIGH = [(40, 70), (70, 120), (120, 200)]
SUBJECTS = ["sub-01", "sub-02", "sub-03"]


def window_features(X, s):
    seg = X[:, :, s:s + WIN]
    f, P = welch(seg, fs=FS, nperseg=WIN, axis=2)
    def bp(bands):
        return np.log10(np.concatenate([P[:, :, (f >= lo) & (f < hi)].sum(2) for lo, hi in bands],
                                       axis=1) + 1e-12)
    return bp(LOW), bp(HIGH)


def load(subject):
    lows = {s: [] for s in STARTS}; highs = {s: [] for s in STARTS}; metas = []
    for r in range(1, 46):
        X, texts = cd.load_pkl_run(subject, r, channels=slice(0, 122))
        for s in STARTS:
            lo, hi = window_features(X, s)
            lows[s].append(lo); highs[s].append(hi)
        metas.append(pd.DataFrame(dict(subject=subject, run=r, text=texts)))
        del X
    meta = pd.concat(metas, ignore_index=True)
    day = cd.run_session_map().query("subject == @subject").set_index("run").day.to_dict()
    meta["day"] = meta.run.map(day); meta["n_chars"] = meta.text.str.len()
    return ({s: np.concatenate(v) for s, v in lows.items()},
            {s: np.concatenate(v) for s, v in highs.items()}, meta)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    rows = []
    for sub in SUBJECTS:
        t0 = time.time()
        lows, highs, meta = load(sub)
        y = np.where(meta.n_chars >= 11, 1, 0)
        keep = ((meta.n_chars <= 7) | (meta.n_chars >= 11)).values
        print(f"{sub}: {len(meta)} trials, {keep.sum()} usable, load {time.time()-t0:.0f}s", flush=True)
        for sp in cd.day_held_out(meta):
            tr = sp.train[keep[sp.train]]; te = sp.test[keep[sp.test]]
            for s in STARTS:
                for arm, F in (("low <40 Hz", lows[s]),
                               ("full <200 Hz", np.concatenate([lows[s], highs[s]], axis=1))):
                    Xtr, Xte = zscore(F[tr], F[te])
                    for shuffled in (False, True):
                        t = rng.permutation(y[tr]) if shuffled else y[tr]
                        W, b = softmax_fit(Xtr, t, 2, l2=20.0, steps=300)
                        pred = predict_proba(Xte, W, b).argmax(1)
                        bal = float(np.mean([(pred[y[te] == c] == c).mean() for c in (0, 1)]))
                        rows.append(dict(subject=sub, fold=sp.name, arm=arm,
                                         window_start_s=s / FS, window_end_s=(s + WIN) / FS,
                                         labels="shuffled" if shuffled else "real",
                                         n_train=len(tr), n_test=len(te),
                                         accuracy=float((pred == y[te]).mean()),
                                         balanced_accuracy=bal))
            print(f"  {sub} {sp.name} done {time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv("time_resolved_results.csv", index=False)
        del lows, highs
    print("DONE", len(rows))
