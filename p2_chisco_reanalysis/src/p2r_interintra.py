"""P2: inter-class vs intra-class similarity of trial feature vectors, model-free.

If the imagined window carried category information, two trials of the SAME category should have
more similar feature vectors than two trials of different categories. The corpus makes the naive
version of that test misleading: categories are concentrated within runs (section 3.2), so
same-category trials are also recorded closer together in time, and drift alone raises their
similarity. We therefore report both:

  * unmatched  - every same-category pair against every different-category pair;
  * matched    - each same-category pair against a different-category pair drawn with the SAME
                 run separation and a matched absolute length difference.

Three feature variants isolate the drift: raw (z-scored), run-centred (per-run mean removed), and
run-centred then Ledoit-Wolf whitened. Both phases (reading, imagined) are reported.

Output: p2r_interintra.csv (per subject x phase x variant x matching), p2r_interintra_pairs.csv
"""
import os, sys, numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.covariance import LedoitWolf

SEED, N_PER_CAT, MIN_PER_CAT = 20261104, 150, 30
rng = np.random.default_rng(SEED)

COHORTS = [("discovery", "chisco_matched_features.npz", "chisco_matched_meta.csv"),
           ("confirmation", "confirm_features.npz", "confirm_meta.csv")]

def rownorm(X):
    X = X - X.mean(1, keepdims=True)
    return (X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)).astype(np.float32)

def variants(F, run):
    out = {}
    Zs = (F - F.mean(0)) / (F.std(0) + 1e-8)
    out["raw"] = rownorm(Zs)
    C = F.copy()
    for r in np.unique(run):
        m = run == r
        C[m] -= C[m].mean(0)
    Cs = C / (C.std(0) + 1e-8)
    out["run_centred"] = rownorm(Cs)
    lw = LedoitWolf().fit(Cs)
    w, V = np.linalg.eigh(lw.covariance_)
    W = V @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-6))) @ V.T
    out["run_centred_whitened"] = rownorm(Cs @ W)
    del C, Cs, W, V, Zs
    return out

rows, bycat = [], []
with threadpool_limits(2):
  for cohort, fz, fm in COHORTS:
    Z = np.load(fz); META = pd.read_csv(fm)
    for sub, m in META.groupby("subject"):
        gi = m.index.values
        run, cat, L = m.run.values, m.category.values, m.n_chars.values.astype(float)
        n = len(m)
        # same-category pairs, capped per category
        ii, jj = [], []
        for c in np.unique(cat):
            idx = np.where(cat == c)[0]
            if len(idx) < MIN_PER_CAT: continue
            a = rng.choice(idx, N_PER_CAT); b = rng.choice(idx, N_PER_CAT)
            k = a != b
            ii += list(a[k]); jj += list(b[k])
        ii, jj = np.array(ii), np.array(jj)
        d_intra = np.abs(run[ii] - run[jj]); l_intra = np.abs(L[ii] - L[jj])
        # pool of different-category pairs, then match each intra pair on run distance and |dlen|
        pa = rng.integers(0, n, 400_000); pb = rng.integers(0, n, 400_000)
        ok = cat[pa] != cat[pb]
        pa, pb = pa[ok], pb[ok]
        d_pool = np.abs(run[pa] - run[pb]); l_pool = np.abs(L[pa] - L[pb])
        buckets = {}
        for key in np.unique(d_intra):
            sel = np.where(d_pool == key)[0]
            if len(sel): buckets[key] = sel
        mi, mj, keep = [], [], []
        for t, (a, b) in enumerate(zip(ii, jj)):
            sel = buckets.get(d_intra[t])
            if sel is None or not len(sel): continue
            cand = sel[np.abs(l_pool[sel] - l_intra[t]) <= 1]
            if not len(cand): cand = sel
            q = cand[rng.integers(len(cand))]
            mi.append(pa[q]); mj.append(pb[q]); keep.append(t)
        mi, mj, keep = np.array(mi), np.array(mj), np.array(keep)
        cc = cat[ii[keep]]
        for phase, key in (("imagined", "imagined"), ("reading", "read")):
            V = variants(Z[key][gi].astype(np.float64), run)
            for vname, Xn in V.items():
                r_intra = np.einsum("ij,ij->i", Xn[ii[keep]], Xn[jj[keep]])
                r_inter = np.einsum("ij,ij->i", Xn[mi], Xn[mj])
                u = rng.integers(0, len(pa), len(keep))
                r_un = np.einsum("ij,ij->i", Xn[pa[u]], Xn[pb[u]])
                for mname, dd, ri in (("matched", r_intra - r_inter, r_inter),
                                      ("unmatched", r_intra - r_un, r_un)):
                    rows.append(dict(cohort=cohort, subject=sub, phase=phase, variant=vname,
                                     matching=mname, n_pairs=len(dd), intra=float(r_intra.mean()),
                                     inter=float(ri.mean()), delta=float(dd.mean()),
                                     frac_pos=float((dd > 0).mean())))
                    for c in np.unique(cc):
                        k = cc == c
                        bycat.append(dict(cohort=cohort, subject=sub, phase=phase, variant=vname,
                                          matching=mname, category=int(c), n=int(k.sum()),
                                          delta=float(dd[k].mean())))
            del V
        print(cohort, sub, "done", flush=True)

pd.DataFrame(rows).to_csv("p2r_interintra.csv", index=False)
pd.DataFrame(bycat).to_csv("p2r_interintra_bycat.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
