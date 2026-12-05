"""Does the imagined-window sentence-length effect track muscle activity? (reviewer point 6)

Three arms under the same day-held-out folds, classifier, regularisation and permuted-label
control as the length rung:
  eeg            imagined-window spectral features, as published
  emg only       the four per-trial EMG summaries from the raw channel, and nothing else
  eeg | emg      imagined-window features after the EMG covariates are regressed out of every
                 feature (fit on training trials only, applied to train and test)
Short = at most 7 characters, long = at least 11, matching the published definition.
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
import rung2_sweep as r2
r2.ADAM_STEPS = 250
from scipy import stats

EMGCOLS = ["emg_logrms_read","emg_logrms_imagined","emg_logrms_rest","emg_muscle_ratio"]
EM = pd.read_csv("p2r_emg_trials.csv")
out = []
for coh, fz, fm in [("discovery","chisco_matched_features.npz","chisco_matched_meta.csv"),
                    ("confirmation","confirm_features.npz","confirm_meta.csv")]:
    Z = np.load(fz); FI = Z["imagined"].astype(np.float64)
    M = pd.read_csv(fm).reset_index().rename(columns={"index":"row"})
    M = M.merge(EM, on=["subject","run","position"], how="left")
    M["emg_muscle_ratio"] = np.log(M.emg_muscle_ratio + 1e-6)
    keep = M[EMGCOLS].notna().all(1) & ((M.n_chars <= 7) | (M.n_chars >= 11))
    M = M[keep]
    y_all = (M.n_chars >= 11).astype(int).values
    E_all = M[EMGCOLS].values
    for sub, g in M.groupby("subject"):
        rng = np.random.default_rng(abs(hash(sub)) % (2**31))
        gi = g.index.values
        rows_f = g.row.values; y = (g.n_chars >= 11).astype(int).values
        day = g.day.values; E = g[EMGCOLS].values
        X = FI[rows_f]
        for d in sorted(set(day)):
            te, tr = day == d, day != d
            if min(np.bincount(y[tr], minlength=2)) < 10 or min(np.bincount(y[te], minlength=2)) < 5:
                continue
            # regress the EMG covariates out of every EEG feature, fit on training trials
            A = np.c_[np.ones(tr.sum()), (E[tr] - E[tr].mean(0)) / (E[tr].std(0) + 1e-9)]
            B = np.c_[np.ones(te.sum()), (E[te] - E[tr].mean(0)) / (E[tr].std(0) + 1e-9)]
            beta, *_ = np.linalg.lstsq(A, X[tr], rcond=None)
            Xr_tr, Xr_te = X[tr] - A @ beta, X[te] - B @ beta
            arms = {"eeg": (X[tr], X[te]), "emg only": (E[tr], E[te]), "eeg | emg": (Xr_tr, Xr_te)}
            for arm, (Atr, Ate) in arms.items():
                for shuf in (False, True):
                    t = rng.permutation(y[tr]) if shuf else y[tr]
                    out.append(dict(cohort=coh, subject=sub, fold=int(d) if str(d).isdigit() else d,
                                    arm=arm, labels="shuffled" if shuf else "real",
                                    n_train=int(tr.sum()), n_test=int(te.sum()),
                                    balanced_accuracy=r2.balanced_accuracy(Atr, t, Ate, y[te])))
        print(coh, sub, "done", flush=True)
D = pd.DataFrame(out); D.to_csv("p2r_emg_length_raw.csv", index=False)
W = D.pivot_table(index=["cohort","subject","fold","arm"], columns="labels",
                  values="balanced_accuracy").reset_index()
W["d"] = 100*(W.real - W.shuffled)
rows = []
for (coh, arm), g in W.groupby(["cohort","arm"]):
    v = g.d.values; n = len(v); se = v.std(ddof=1)/np.sqrt(n)
    lo, hi = stats.t.interval(0.95, n-1, loc=v.mean(), scale=se); k = int((v > 0).sum())
    rows.append(dict(cohort=coh, arm=arm, n_folds=n, mean=round(v.mean(),2), ci95_lo=round(lo,2),
                     ci95_hi=round(hi,2), folds_pos=f"{k}/{n}",
                     p_one_sided=round(stats.binomtest(k,n,0.5,alternative="greater").pvalue,4)))
S = pd.DataFrame(rows); S.to_csv("p2r_emg_length.csv", index=False)
print(S.to_string(index=False))
