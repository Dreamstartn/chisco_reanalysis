"""Score the pre-registered confirmation predictions H1-H5 (one-sided sign test over 12 folds)."""
import json, os
import numpy as np, pandas as pd
from scipy.stats import binomtest

L = pd.read_csv("confirm_length.csv")
P = pd.read_csv("confirm_pairs.csv") if os.path.exists("confirm_pairs.csv") else None


def wide(d, keys):
    w = d.pivot_table(index=keys, columns=["arm", "labels"], values="balanced_accuracy")
    return w


def sign(x, alternative="greater"):
    x = np.asarray(x); n_pos = int((x > 0).sum()); n = int((x != 0).sum())
    return n_pos, n, binomtest(n_pos, n, 0.5, alternative=alternative).pvalue


out = {}
w = wide(L, ["subject", "fold"])
eff = {arm: (w[(arm, "real")] - w[(arm, "shuffled")]) * 100 for arm in w.columns.levels[0]}
h = {
    "H1": eff["imagined only"],
    "H2": eff["read only"] - eff["imagined only"],
    "H3": (w[("read + imagined", "real")] - w[("read + mismatched imagined", "real")]) * 100,
}
alt3 = (eff["read + imagined"] - eff["read + mismatched imagined"])
for k, v in h.items():
    n_pos, n, p = sign(v)
    out[k] = dict(mean_pp=round(float(v.mean()), 2), folds_pos=n_pos, n_folds=n, p=round(float(p), 3),
                  per_subject={s: round(float(v.xs(s).mean()), 2) for s in v.index.get_level_values(0).unique()})
out["H3_effect_over_control_variant"] = round(float(alt3.mean()), 2)
out["reading_length"] = dict(zip(["mean_pp", "folds_pos", "n_folds", "p"],
                                 [round(float(eff["read only"].mean()), 2), *sign(eff["read only"])[:2],
                                  round(float(sign(eff["read only"])[2]), 3)]))
out["arm_means_real"] = {a: round(float(w[(a, "real")].mean()), 4) for a in w.columns.levels[0]}
out["arm_means_shuffled"] = {a: round(float(w[(a, "shuffled")].mean()), 4) for a in w.columns.levels[0]}

if P is not None:
    wp = wide(P, ["subject", "cat_a", "cat_b", "fold"])
    pe = {arm: (wp[(arm, "real")] - wp[(arm, "shuffled")]) * 100 for arm in wp.columns.levels[0]}
    h4 = pe["imagined only"]
    h5 = (wp[("read + imagined", "real")] - wp[("read + mismatched imagined", "real")]) * 100
    h4r = pe["read only"]
    out["n_pairs"] = int(P.groupby(["subject", "cat_a", "cat_b"]).ngroups)
    out["n_pair_folds"] = int(len(h4))
    for k, v in {"H4": h4, "H5": h5, "pairs_reading": h4r}.items():
        f = v.groupby(level=["subject", "fold"]).mean()        # fold-level means over pairs (12 values)
        n_pos, n, p = sign(f)
        out[k] = dict(mean_pp=round(float(v.mean()), 2), folds_pos=n_pos, n_folds=n, p=round(float(p), 3),
                      pair_folds_pos=int((v > 0).sum()), pair_folds=int(len(v)),
                      per_subject={s: round(float(f.xs(s).mean()), 2) for s in f.index.get_level_values(0).unique()})
json.dump(out, open("confirm_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))
