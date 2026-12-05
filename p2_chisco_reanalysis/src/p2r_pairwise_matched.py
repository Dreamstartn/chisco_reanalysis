"""Reviewer control for the pairwise semantic-category effect (P2 section 3.7).

Two questions:
  1. Can the same above-control margin be obtained with NO EEG at all, from the trial's position
     in the recording (global run index and within-run position)? If so the +0.57 pp is the
     corpus's run structure, not semantics.
  2. When the imagined-window model's predictions are scored against the ADJACENT trial's
     category instead of the trial's own, does the margin survive? If it does, the effect is
     block-level rather than trial-specific -- the same logic already used for length and
     retrieval in this paper.

Identical folds, classifier, regularisation and permuted-label control as rung2_sweep.
"""
import csv, itertools, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
import rung2_sweep as r2
r2.ADAM_STEPS = 250
r2.init_globals("chisco_matched_features.npz", "chisco_matched_meta.csv")
meta = pd.read_csv("chisco_matched_meta.csv")
RUN, POS = meta.run.values.astype(float), meta.position.values.astype(float)
per_sub_min = meta.groupby(["subject","category"]).size().unstack(fill_value=0).min(0)
SHARED = sorted(int(c) for c in per_sub_min[per_sub_min >= 150].index)

def fit_predict(Xtr, ytr, Xte):
    mu = Xtr.mean(0, keepdims=True); sd = Xtr.std(0, keepdims=True) + 1e-8
    W, b = r2.softmax_fit((Xtr - mu) / sd, ytr)
    return (((Xte - mu) / sd) @ W + b).argmax(1)

def bacc(pred, y):
    v = [(pred[y == c] == c).mean() for c in (0, 1) if (y == c).any()]
    return float(np.mean(v)) if len(v) == 2 else np.nan

rows = []
for subject in np.unique(r2.SUBJ):
    for ca, cb in itertools.combinations(SHARED, 2):
        rng = np.random.default_rng(abs(hash((subject, ca, cb))) % (2**31))
        sel = (r2.SUBJ == subject) & np.isin(r2.CAT, (ca, cb))
        idx = np.where(sel)[0]
        y = (r2.CAT[idx] == cb).astype(np.int64)
        days = r2.DAY[idx]
        # adjacent trial = previous trial in the same run, among the full trial list
        prev = {}
        order = np.lexsort((POS[idx], RUN[idx]))
        oi = idx[order]
        for a, bb in zip(oi[:-1], oi[1:]):
            if RUN[a] == RUN[bb]:
                prev[bb] = a
        lab_of = {j: int(r2.CAT[j] == cb) for j in idx}
        for day in np.unique(days):
            te, tr = idx[days == day], idx[days != day]
            yte, ytr = y[days == day], y[days != day]
            if min(np.bincount(ytr, minlength=2)) < 10 or min(np.bincount(yte, minlength=2)) < 5:
                continue
            POSF = np.c_[RUN, POS]
            for shuffled in (False, True):
                t = rng.permutation(ytr) if shuffled else ytr
                lab = "shuffled" if shuffled else "real"
                p_eeg = fit_predict(r2.FI[tr], t, r2.FI[te])
                p_pos = fit_predict(POSF[tr], t, POSF[te])
                rows.append(dict(subject=subject, cat_a=ca, cat_b=cb, fold=int(day),
                                 arm="imagined only", labels=lab, n_test=len(te),
                                 balanced_accuracy=bacc(p_eeg, yte)))
                rows.append(dict(subject=subject, cat_a=ca, cat_b=cb, fold=int(day),
                                 arm="position only (no EEG)", labels=lab, n_test=len(te),
                                 balanced_accuracy=bacc(p_pos, yte)))
                k = np.array([i for i, j in enumerate(te) if j in prev])
                if len(k) >= 10:
                    y_adj = np.array([lab_of[prev[te[i]]] for i in k])
                    rows.append(dict(subject=subject, cat_a=ca, cat_b=cb, fold=int(day),
                                     arm="imagined, adjacent-trial target", labels=lab,
                                     n_test=len(k), balanced_accuracy=bacc(p_eeg[k], y_adj)))
    print(subject, "done", flush=True)

D = pd.DataFrame(rows)
D.to_csv("p2r_pairwise_matched_raw.csv", index=False)
W = D.pivot_table(index=["subject","fold","cat_a","cat_b","arm"], columns="labels",
                  values="balanced_accuracy").reset_index()
W["d"] = 100*(W.real - W.shuffled)
from scipy import stats
out = []
for arm, g in W.groupby("arm"):
    v = g.groupby(["subject","fold"]).d.mean().values
    n = len(v); se = v.std(ddof=1)/np.sqrt(n)
    lo, hi = stats.t.interval(0.90, n-1, loc=v.mean(), scale=se)
    k = int((v > 0).sum())
    out.append(dict(arm=arm, n_folds=n, mean=round(v.mean(),3), lo90=round(lo,3), hi90=round(hi,3),
                    folds_pos=f"{k}/{n}",
                    p_one_sided=round(stats.binomtest(k, n, 0.5, alternative="greater").pvalue, 4)))
    for s, gg in g.groupby("subject"):
        vv = gg.groupby("fold").d.mean().values
        out.append(dict(arm=arm+f" [{s}]", n_folds=len(vv), mean=round(vv.mean(),3),
                        lo90=np.nan, hi90=np.nan, folds_pos=f"{int((vv>0).sum())}/{len(vv)}",
                        p_one_sided=np.nan))
S = pd.DataFrame(out); S.to_csv("p2r_pairwise_matched.csv", index=False)
print(S.to_string(index=False))
