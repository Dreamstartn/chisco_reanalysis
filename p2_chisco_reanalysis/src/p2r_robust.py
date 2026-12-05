"""P2 revision (reviewer 'further methodological points'): robustness of the nested length test and frequency control,
and a fairer repetition analysis. Day-held-out folds with purge (chisco_data.day_held_out), discovery cohort.
L: length (<=7 vs >=11 chars). Arms read | imag | read+imag (paired) | read+imag (mispaired, random trial) |
   read+imag (mispaired, ADJACENT trial in the same run). lambda fixed at 20 (as published) and nested-tuned
   (inner leave-one-training-day-out over {2, 20, 200, 2000}, criterion balanced accuracy; shuffled-label models reuse
   the lambda chosen for real labels).
F: frequency control for imagined length: <40 Hz (1,830) | >40 Hz (366) | both, lambda fixed and nested.
R: repetition: correlation of repeated-sentence pairs vs length- and run-matched different-sentence pairs, for raw,
   run-centred, and run-centred + Ledoit-Wolf-whitened features.
Outputs: p2r_robust_length.csv, p2r_robust_repeat.csv"""
import os, sys, time, numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.covariance import LedoitWolf
sys.path.insert(0, os.getcwd()); import chisco_data as cd
from baseline_run import softmax_fit, predict_proba, zscore
Z = np.load("chisco_matched_features.npz"); FR_all, FI_all = Z["read"].astype(np.float64), Z["imagined"].astype(np.float64); H_all = np.load("p2r_highband.npy").astype(np.float64)
META = pd.read_csv("chisco_matched_meta.csv"); GRID = [2.0, 20.0, 200.0, 2000.0]
def bacc(p, y): return float(np.mean([(p[y == c] == c).mean() for c in (0, 1)]))
def fit_eval(Xtr, ytr, Xte, yte, lam):
    A, B = zscore(Xtr, Xte); W, b = softmax_fit(A, ytr, 2, l2=lam, steps=300); return bacc(predict_proba(B, W, b).argmax(1), yte)
def nested_lam(X, y, days):
    best, bl = -1, 20.0
    for lam in GRID:
        s = np.mean([fit_eval(X[days != d], y[days != d], X[days == d], y[days == d], lam) for d in np.unique(days)])
        if s > best: best, bl = s, lam
    return bl
rows, rep = ([] if not os.path.exists("p2r_robust_length.csv") else pd.read_csv("p2r_robust_length.csv").to_dict("records")), []
DONE_F = {(r["subject"], r["fold"]) for r in rows}
rng = np.random.default_rng(7)
with threadpool_limits(4):
  for sub in ["sub-01", "sub-02", "sub-03"]:
    m = META[META.subject == sub].reset_index(); gi = m["index"].values
    FR, FI, H = FR_all[gi], FI_all[gi], H_all[gi]
    # adjacent mispairing: imagined features of the next matched trial in the same run (previous for the last)
    adj = np.arange(len(m)); o = m.sort_values(["run", "position"]).index.values
    for r, g in m.loc[o].groupby("run", sort=False):
        ix = g.index.values; nxt = np.r_[ix[1:], ix[-2]] if len(ix) > 1 else ix; adj[ix] = nxt
    y_all = (m.n_chars >= 11).astype(int).values; keep = ((m.n_chars <= 7) | (m.n_chars >= 11)).values
    for sp in cd.day_held_out(m):
        if (sub, sp.name) in DONE_F: continue
        t0 = time.time(); tr = sp.train[keep[sp.train]]; te = sp.test[keep[sp.test]]; ytr, yte = y_all[tr], y_all[te]
        prm_tr, prm_te = rng.permutation(len(tr)), rng.permutation(len(te)); ysh = rng.permutation(ytr)
        arms = {"L_read": FR, "L_imag": FI, "L_read+imag": np.c_[FR, FI],
                "L_read+imag_mispair_random": None, "L_read+imag_mispair_adjacent": np.c_[FR, FI[adj]],
                "F_imag_lt40": FI, "F_imag_gt40": H, "F_imag_both": np.c_[FI, H]}
        for arm, X in arms.items():
            if arm == "L_read+imag_mispair_random":
                Xtr = np.c_[FR[tr], FI[tr][prm_tr]]; Xte = np.c_[FR[te], FI[te][prm_te]]
            else:
                Xtr, Xte = X[tr], X[te]
            dtr = m.day.values[tr]
            lam_n = nested_lam(Xtr, ytr, dtr)
            for lam_mode, lam in (("fixed20", 20.0), ("nested", lam_n)):
                if arm.startswith("L_") and lam_mode == "fixed20" and arm == "L_read+imag_mispair_adjacent": pass
                rows.append(dict(subject=sub, fold=sp.name, arm=arm, lam_mode=lam_mode, lam=lam, n_train=len(tr), n_test=len(te),
                                 real=fit_eval(Xtr, ytr, Xte, yte, lam), shuffled=fit_eval(Xtr, ysh, Xte, yte, lam)))
        print(sub, sp.name, f"{time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv("p2r_robust_length.csv", index=False)
    # ---- repetition analysis
    txt = m.text.values; nch = m.n_chars.values; run = m.run.values
    for phase, F in (("imagined", FI), ("read", FR)):
        Fc = F.copy()
        for r in np.unique(run): Fc[run == r] -= Fc[run == r].mean(0)
        Zr = (F - F.mean(0)) / (F.std(0) + 1e-8); Zc = Fc / (Fc.std(0) + 1e-8)
        lw = LedoitWolf().fit(Zc); w, V = np.linalg.eigh(lw.covariance_); Zw = Zc @ V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-6))) @ V.T
        groups = pd.Series(np.arange(len(m))).groupby(txt).apply(list); pairs = [(a, b) for g in groups if len(g) > 1 for i, a in enumerate(g) for b in g[i + 1:]]
        for a, b in pairs:
            cand = np.where((run == run[b]) & (np.abs(nch - nch[b]) <= 1) & (txt != txt[a]))[0]
            if len(cand) == 0: continue
            k = cand[rng.integers(len(cand))]
            for var, ZZ in (("raw", Zr), ("run_centred", Zc), ("run_centred_whitened", Zw)):
                r_same = np.corrcoef(ZZ[a], ZZ[b])[0, 1]; r_diff = np.corrcoef(ZZ[a], ZZ[k])[0, 1]
                rep.append(dict(subject=sub, phase=phase, variant=var, a=a, b=b, ctrl=k, same_run=int(run[a] == run[b]),
                                r_same=r_same, r_diff=r_diff, delta=r_same - r_diff))
    pd.DataFrame(rep).to_csv("p2r_robust_repeat.csv", index=False); print(sub, "repeat pairs done", flush=True)
print("DONE", flush=True)
