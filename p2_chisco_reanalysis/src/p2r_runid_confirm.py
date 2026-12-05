"""Confirmation cohort (sub-04, sub-05): the same run-identity analysis as the discovery cohort.
Reviewer question: the confirmation reading window sits BELOW control on semantic category
(-2.00 pp, 2/12 folds); is that consistent with run-specific associations that misfire on unseen days?

Original header follows.
P2 revision, reviewer comment 2: direct test of the drift -> run-level category-prior leakage mechanism.
For each subject, on imagined-window features (<40 Hz band power + 10-bin log-RMS, 1,830 dims):
  A  category decoder (39-way, linear softmax, l2=20)           real labels
  B  same, training labels permuted (control)
  C  run-identity decoder (45-way) -> category via training-set P(category | run): argmax_c sum_r p(r|x) P(c|r)
  D  oracle: true run's training-set category prior (ceiling of the run-prior route; interleaved only)
  E  global training prior (majority class)
Splits: interleaved (validate on matched-trial index % 5 == 1, as the published code) and day-held-out (purged).
Output: p2r_runid_confirm.csv (one row per subject x split x fold x model) and p2r_runid_confirm_agree.csv."""
import os, sys, json, time, numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0, os.getcwd())
from baseline_run import softmax_fit, predict_proba, zscore
Z = np.load("confirm_features.npz"); FI = Z["imagined"]; meta = pd.read_csv("confirm_meta.csv")
rows, agree = [], []
def fit_pred(Xtr, ytr, Xte, k):
    W, b = softmax_fit(Xtr, ytr, k); return predict_proba(Xte, W, b)
with threadpool_limits(3):
  for sub in ["sub-04", "sub-05"]:
    m = meta[meta.subject == sub].sort_values(["run", "position"]); idx = m.index.values
    F = FI[idx]; y = m.category.values.astype(int); run = m.run.values; day = m.day.values; text = m.text.values
    order = np.arange(len(m))
    splits = [("interleaved", "f0", np.where(order % 5 != 1)[0], np.where(order % 5 == 1)[0])]
    for d in sorted(set(day)):
        te = np.where(day == d)[0]; tr = np.where(day != d)[0]; seen = set(text[te]); tr = tr[[t not in seen for t in text[tr]]]
        splits.append(("day", f"day{d}", tr, te))
    rng = np.random.default_rng(int(sub[-1]))
    for split, fold, tr, te in splits:
        t0 = time.time(); Xtr, Xte = zscore(F[tr], F[te]); ytr, yte = y[tr], y[te]
        pA = fit_pred(Xtr, ytr, Xte, 39)
        pB = fit_pred(Xtr, rng.permutation(ytr), Xte, 39)
        runs = np.unique(run[tr]); rmap = {r: i for i, r in enumerate(runs)}
        prior = np.zeros((len(runs), 39))
        for r in runs: prior[rmap[r]] = np.bincount(y[tr][run[tr] == r], minlength=39) / (run[tr] == r).sum()
        pR = fit_pred(Xtr, np.array([rmap[r] for r in run[tr]]), Xte, len(runs))
        pC = pR @ prior
        run_acc = float((runs[pR.argmax(1)] == run[te]).mean())
        res = dict(A_category=pA, B_control=pB, C_runprior=pC)
        if split == "interleaved":
            res["D_oracle_run"] = np.stack([prior[rmap[r]] for r in run[te]])
        gp = np.bincount(ytr, minlength=39); res["E_global_prior"] = np.tile(gp / gp.sum(), (len(te), 1))
        for k, p in res.items():
            rows.append(dict(subject=sub, split=split, fold=fold, model=k, n_test=len(te), acc=float((p.argmax(1) == yte).mean()),
                             run_decoding_acc=run_acc if k == "C_runprior" else np.nan, n_runs_train=len(runs)))
        a, c = pA.argmax(1), pC.argmax(1)
        agree.append(dict(subject=sub, split=split, fold=fold, n=len(te), agree_A_C=float((a == c).mean()),
                          agree_expected=float(sum((a == k).mean() * (c == k).mean() for k in range(39))),
                          A_correct_given_C_correct=float((a == yte)[c == yte].mean()) if (c == yte).any() else np.nan,
                          A_correct_given_C_wrong=float((a == yte)[c != yte].mean())))
        print(sub, split, fold, {k: round(float((p.argmax(1) == yte).mean()) * 100, 2) for k, p in res.items()}, "runacc", round(run_acc, 3), f"{time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv("p2r_runid_confirm.csv", index=False); pd.DataFrame(agree).to_csv("p2r_runid_confirm_agree.csv", index=False)
print("DONE", flush=True)
