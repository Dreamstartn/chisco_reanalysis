"""Collect every authors'-network run (the published cell from repro_authors_results.csv plus the queued cells)
into one table, and write the sentences the manuscript and the response letter need.

    python p2r_authors_collect.py
Outputs: p2r_authors_all.csv, p2r_authors_text.json
"""
import glob, json, numpy as np, pandas as pd

frames = []
for f in sorted(glob.glob("p2r_authors_*.csv")) + sorted(glob.glob("repro_authors_results.csv")):
    if f.endswith(("_all.csv",)): continue
    d = pd.read_csv(f)
    if {"subject", "cell", "fold", "labels", "accuracy"} <= set(d.columns): frames.append(d)
A = pd.concat(frames, ignore_index=True).drop_duplicates(["layer", "subject", "cell", "fold", "labels"])
A["acc_pct"] = A.accuracy * 100
A.to_csv("p2r_authors_all.csv", index=False)

P = A[(A.cell == "published") & (A.layer == 0)].pivot_table(index="subject", columns="labels", values="acc_pct")
H = A[A.cell == "honest"].pivot_table(index=["subject", "fold"], columns="labels", values="acc_pct")
if {"real", "rand_guess"} <= set(H.columns):
    H = H.dropna(subset=["real", "rand_guess"])          # a fold counts only when both label sets are done
out = {"n_runs": int(len(A)), "published": P.round(2).to_dict(), "honest_folds": H.round(2).reset_index().to_dict("records")}
if {"real", "rand_guess"} <= set(H.columns):
    H = H.assign(margin=H.real - H.rand_guess)
    per = H.groupby("subject").agg(real=("real", "mean"), ctrl=("rand_guess", "mean"), margin=("margin", "mean"),
                                   k=("margin", lambda v: int((v > 0).sum())), n=("margin", "size"))
    out["honest_by_subject"] = per.round(2).to_dict("index")
    v = H.margin.values
    from scipy import stats
    n = len(v); se = v.std(ddof=1) / np.sqrt(n)
    out["honest_pooled"] = dict(margin=round(v.mean(), 2), lo95=round(v.mean() - stats.t.ppf(.975, n - 1) * se, 2),
                                hi95=round(v.mean() + stats.t.ppf(.975, n - 1) * se, 2), k=int((v > 0).sum()), n=n,
                                ties=int((v == 0).sum()),
                                p_sign=float(stats.binomtest(int((v > 0).sum()), n, 0.5, alternative="greater").pvalue))
json.dump(out, open("p2r_authors_text.json", "w"), indent=1)
print(json.dumps(out, indent=1))
