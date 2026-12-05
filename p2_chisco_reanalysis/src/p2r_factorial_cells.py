"""P2 revision: offline protocol-factorial cells from stored per-epoch predictions (res/s{seed}_k{k}_{labels}.npz).
k = 0 is the authors' interleaved split (index % 5 == 1); k = 1..5 are the day-held-out folds.
Selection rules: 'max' = maximum accuracy over the 10 epochs (published rule);
'half' = epoch chosen on a random half of the evaluation set, accuracy reported on the other half (200 half-splits, averaged).
The control (permuted labels) receives the same selection rule. Output: p2r_factorial_cells.csv, p2r_factorial_summary.csv"""
import glob, re, numpy as np, pandas as pd
from scipy import stats
R = {}
for f in glob.glob("res/s*_k*_*.npz"):
    if ".tmp" in f: continue
    s, k, l = re.findall(r"s(\d+)_k(\d+)_(real|shuffled)", f)[0]; z = np.load(f); R[(int(s), int(k), l)] = (z["pred"], z["y"])
rows = []
for (s, k, l), (P, y) in R.items():
    C = (P == y[None, :]).astype(float); n = C.shape[1]
    acc_ep = C.mean(1); rng = np.random.default_rng(1000 + k)   # same half-splits for real and control of a fold
    hs = []
    for _ in range(200):
        m = np.zeros(n, bool); m[rng.permutation(n)[: n // 2]] = True
        e = int(np.argmax(C[:, m].mean(1))); hs.append(C[e, ~m].mean())
    rows.append(dict(seed=s, k=k, split="interleaved" if k == 0 else "day", labels=l, n_eval=n, max=acc_ep.max() * 100,
                     half=np.mean(hs) * 100, last=acc_ep[-1] * 100, best_epoch=int(acc_ep.argmax()) + 1))
D = pd.DataFrame(rows).sort_values(["split", "k", "seed", "labels"]); D.to_csv("p2r_factorial_cells.csv", index=False)
W = D.pivot_table(index=["split", "k", "seed"], columns="labels", values=["max", "half"]).dropna()
out = []
CELLS = [("Published", "interleaved", "max"), ("Selection fixed", "interleaved", "half"), ("Split fixed", "day", "max"), ("Honest", "day", "half")]
for cell, sp, sel in CELLS:
    w = W.loc[sp]; real, ctrl = w[(sel, "real")], w[(sel, "shuffled")]; marg = real - ctrl
    if sp == "day":   # unit = fold (seeds averaged within fold)
        u = marg.groupby(level="k").mean(); ur = real.groupby(level="k").mean(); uc = ctrl.groupby(level="k").mean()
    else:             # unit = seed
        u, ur, uc = marg, real, ctrl
    nU = len(u); se = u.std(ddof=1) / np.sqrt(nU) if nU > 1 else np.nan; t = stats.t.ppf(0.975, nU - 1) if nU > 1 else np.nan
    out.append(dict(cell=cell, split=sp, selection=sel, n_units=nU, n_seeds=w.index.get_level_values("seed").nunique(),
                    real=ur.mean(), control=uc.mean(), margin=u.mean(), lo=u.mean() - t * se, hi=u.mean() + t * se,
                    seed_sd=marg.groupby(level="seed").mean().std(ddof=1) if w.index.get_level_values("seed").nunique() > 1 else np.nan))
S = pd.DataFrame(out); S.to_csv("p2r_factorial_summary.csv", index=False); print(S.round(3).to_string())

# ---- hierarchical bootstrap: units (seeds | folds, then seeds within fold) and evaluation trials
B = 2000; rngb = np.random.default_rng(7)
def cell_boot(sp, sel):
    ks = sorted({k for (s, k, l) in R if (k == 0) == (sp == "interleaved")}); seeds = sorted({s for (s, k, l) in R})
    pairs = {(s, k): (R[(s, k, "real")], R[(s, k, "shuffled")]) for s in seeds for k in ks if (s, k, "real") in R and (s, k, "shuffled") in R}
    out = np.zeros(B)
    for b in range(B):
        if sp == "interleaved":
            draw = [(s, 0) for s in rngb.choice([s for s in seeds if (s, 0) in pairs], len([s for s in seeds if (s, 0) in pairs]))]
        else:
            fk = rngb.choice(ks, len(ks)); draw = []
            for k in fk:
                ss = [s for s in seeds if (s, k) in pairs]; draw += [(s, k) for s in rngb.choice(ss, len(ss))]
        ms = []
        for key in draw:
            (Pr, y), (Pc, _) = pairs[key]; n = len(y); w = rngb.multinomial(n, np.ones(n) / n).astype(float)
            Cr, Cc = (Pr == y).astype(float), (Pc == y).astype(float)
            if sel == "max":
                ms.append(((Cr @ w).max() - (Cc @ w).max()) / n * 100)
            else:
                v = []
                for _ in range(5):
                    m = rngb.random(n) < 0.5; wa, wb = w * m, w * ~m
                    er, ec = int(np.argmax(Cr @ wa)), int(np.argmax(Cc @ wa))
                    v.append((Cr[er] @ wb - Cc[ec] @ wb) / max(wb.sum(), 1) * 100)
                ms.append(np.mean(v))
        out[b] = np.mean(ms) if sp == "interleaved" else np.mean([np.mean([m for m, d in zip(ms, draw) if d[1] == k]) for k in set(d[1] for d in draw)])
    return np.percentile(out, [2.5, 97.5])
S["boot_lo"], S["boot_hi"] = zip(*[cell_boot(sp, sel) for c, sp, sel in CELLS])
S.to_csv("p2r_factorial_summary.csv", index=False); print(S.round(3).to_string())
