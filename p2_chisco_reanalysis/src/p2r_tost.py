import numpy as np, pandas as pd, json
from scipy import stats
from statsmodels.stats.multitest import multipletests
def tost_vals(v, s):
    v = np.asarray(v, float); n = len(v); m = v.mean(); se = v.std(ddof=1) / np.sqrt(n); t90 = stats.t.ppf(0.95, n - 1)
    p = max(stats.t.cdf((m - s) / se, n - 1), 1 - stats.t.cdf((m + s) / se, n - 1)); return m, m - t90 * se, m + t90 * se, p
def tost_ci(m, lo, hi, n, s):
    df = n - 1; se = (hi - lo) / (2 * stats.t.ppf(0.975, df)); t90 = stats.t.ppf(0.95, df)
    p = max(stats.t.cdf((m - s) / se, df), 1 - stats.t.cdf((m + s) / se, df)); return m, m - t90 * se, m + t90 * se, p
def signs(v):
    v = np.asarray(v); k = int((v > 0).sum())
    return k, stats.binomtest(k, len(v), 0.5, alternative="greater").pvalue, stats.wilcoxon(v, alternative="greater").pvalue
rows = []
# (1) published ladder rows without fold-level data: CI-derived
le = pd.read_csv("p2_ladder_effects.csv")
SES = {"Semantic category, 39-way": 1.0, "Semantic category, 9-way": 2.0}
for _, x in le.iterrows():
    if x.unit == "pair-fold": continue
    s = SES.get(x.group, 2.0 if "paired − mispaired" in x.label else None)
    if s is None: continue
    m, lo, hi, p = tost_ci(x["mean"], x.lo, x.hi, int(x.n), s)
    rows.append(dict(family=x.group, arm=x.label, model=x.model, unit="pp", effect=m, ci90_lo=lo, ci90_hi=hi, sesoi=s, n_folds=int(x.n), p_tost=p, k_pos=int(x.k), p_sign=x.p, source="published fold summary (CI-derived)"))
# (2) pairwise, fold means of the rerun
rg = pd.read_csv("p2r_rung2_folds.csv")
pv = rg.pivot_table(index=["subject", "cat_a", "cat_b", "fold", "arm"], columns="labels", values="balanced_accuracy").reset_index()
pv["d"] = (pv.real - pv.shuffled) * 100
W2 = pv.groupby(["arm", "subject", "fold"]).d.mean().reset_index().pivot_table(index=["subject", "fold"], columns="arm", values="d")
W2["paired − mispaired"] = W2["read + imagined"] - W2["read + mismatched imagined"]
for arm in W2.columns:
    v = W2[arm].values; m, lo, hi, p = tost_vals(v, 2.0); k, ps, pw = signs(v)
    rows.append(dict(family="Semantic category, pairwise (36 pairs)", arm=arm, model="linear", unit="pp", effect=m, ci90_lo=lo, ci90_hi=hi, sesoi=2.0, n_folds=len(v), p_tost=p, k_pos=k, p_sign=ps, p_wilcoxon=pw, source="fold means, rerun"))
# (3) retrieval, length-residualised LaBSE, length-matched candidates; real − permuted-target control
rt = pd.read_csv("p2r_retrieval.csv"); rt["d"] = rt.nra_lenmatched - rt.nra_lenmatched_ctrl
for (coh, arm), g in rt.groupby(["cohort", "arm"]):
    v = g.d.values; m, lo, hi, p = tost_vals(v, 0.02); k, ps, pw = signs(v)
    rows.append(dict(family=f"Retrieval NRA ({coh})", arm=arm, model="ridge", unit="NRA", effect=m, ci90_lo=lo, ci90_hi=hi, sesoi=0.02, n_folds=len(v), p_tost=p, k_pos=k, p_sign=ps, p_wilcoxon=pw, source="fold-level"))
rp = rt.pivot_table(index=["cohort", "subject", "fold"], columns="arm", values="nra_lenmatched").reset_index()
for coh, g in rp.groupby("cohort"):
    v = (g["read+imag"] - g["read+imag_mispair_adjacent"]).values; m, lo, hi, p = tost_vals(v, 0.02); k, ps, pw = signs(v)
    rows.append(dict(family=f"Retrieval NRA ({coh})", arm="paired − adjacent-mispaired", model="ridge", unit="NRA", effect=m, ci90_lo=lo, ci90_hi=hi, sesoi=0.02, n_folds=len(v), p_tost=p, k_pos=k, p_sign=ps, p_wilcoxon=pw, source="fold-level"))
# (4) own − neighbour target (structure-preserving control)
try:
    nb = pd.read_csv("p2r_retrieval_nb.csv")
    for (coh, arm), g in nb.groupby(["cohort", "arm"]):
        for nm in ("neighbour", "samerun_random"):
            v = (g.nra_len_own - g["nra_len_" + nm]).values; m, lo, hi, p = tost_vals(v, 0.02); k, ps, pw = signs(v)
            rows.append(dict(family=f"Retrieval NRA ({coh})", arm=f"{arm}: own − {nm} target", model="ridge", unit="NRA", effect=m, ci90_lo=lo, ci90_hi=hi, sesoi=0.02, n_folds=len(v), p_tost=p, k_pos=k, p_sign=ps, p_wilcoxon=pw, source="fold-level"))
except FileNotFoundError: pass
T = pd.DataFrame(rows); T["equivalent"] = T.p_tost < 0.05
for fam, g in T.groupby("family"):
    if g.p_sign.notna().all(): T.loc[g.index, "p_sign_holm"] = multipletests(g.p_sign, method="holm")[1]
T.to_csv("p2r_tost.csv", index=False)

# (5) robustness: nested-lambda length contrasts (matched trials, discovery)
try:
    rb = pd.read_csv("p2r_robust_length.csv"); rb["d"] = (rb.real - rb.shuffled) * 100
    pv = rb.pivot_table(index=["subject", "fold"], columns=["lam_mode", "arm"], values="d")
    for lm in ("fixed20", "nested"):
        for mis in ("random", "adjacent"):
            v = (pv[(lm, "L_read+imag")] - pv[(lm, f"L_read+imag_mispair_{mis}")]).values; m, lo, hi, p = tost_vals(v, 2.0); k, ps, pw = signs(v)
            rows.append(dict(family="Sentence length, robustness", arm=f"paired − mispaired ({mis}), lambda {lm}", model="linear", unit="pp", effect=m, ci90_lo=lo, ci90_hi=hi, sesoi=2.0, n_folds=len(v), p_tost=p, k_pos=k, p_sign=ps, p_wilcoxon=pw, source="fold-level, robustness rerun"))
    T2 = pd.DataFrame(rows); T2["equivalent"] = T2.p_tost < 0.05
    for fam, g in T2.groupby("family"):
        if g.p_sign.notna().all(): T2.loc[g.index, "p_sign_holm"] = multipletests(g.p_sign, method="holm")[1]
    T2.to_csv("p2r_tost.csv", index=False); T = T2
except FileNotFoundError: pass
