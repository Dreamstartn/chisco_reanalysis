"""P2 revision, reviewer comment 5: graded semantic probe. Ridge regression from window features to LaBSE sentence
embeddings, day-held-out (purged), discovery cohort sub-01..03 and confirmation sub-04/05.
Targets: LaBSE embeddings residualised on sentence length (n_chars, n_chars^2; fitted on training trials), then
L2-normalised. Ridge lambda by inner leave-one-training-day-out over {1e1,1e2,1e3,1e4} (criterion mean NRA).
Retrieval: cosine between predicted and every test-fold sentence embedding; NRA of the true sentence (1 = top, 0.5 = chance),
over (a) all test-fold sentences and (b) only test-fold sentences of equal length. Control: training targets permuted.
Arms: read | imag | read+imag (paired) | read+imag (imagined from the ADJACENT trial).
Output: p2r_retrieval.csv"""
import os, sys, time, numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0, os.getcwd()); import chisco_data as cd
E = np.load("p2r_labse_emb.npy"); T = pd.read_csv("p2r_labse_texts.csv").text.astype(str).tolist(); tix = {t: i for i, t in enumerate(T)}
GRID = [1e1, 1e2, 1e3, 1e4]
def ridge(X, Y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-8; Xs = (X - mu) / sd; ym = Y.mean(0)
    W = np.linalg.solve(Xs.T @ Xs + lam * np.eye(Xs.shape[1]), Xs.T @ (Y - ym)); return lambda Z: ((Z - mu) / sd) @ W + ym
def residualise(Ytr, Yte, ltr, lte):
    D = lambda l: np.c_[np.ones(len(l)), l, l ** 2]
    B = np.linalg.lstsq(D(ltr), Ytr, rcond=None)[0]; f = lambda Y, l: (lambda R: R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9))(Y - D(l) @ B)
    return f(Ytr, ltr), f(Yte, lte)
def nra(P, Yte, lens=None):
    P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9); S = P @ Yte.T; out = []
    for i in range(len(S)):
        c = np.arange(len(S)) if lens is None else np.where(lens == lens[i])[0]
        if len(c) < 2: continue
        out.append(1 - ((S[i, c] > S[i, i]).sum()) / (len(c) - 1))
    return float(np.mean(out))
def run(FR, FI, m, tag, rows, rng):
    adj = np.arange(len(m)); o = m.sort_values(["run", "position"]).index.values
    for r, g in m.loc[o].groupby("run", sort=False):
        ix = g.index.values; adj[ix] = np.r_[ix[1:], ix[-2]] if len(ix) > 1 else ix
    Y0 = E[[tix[str(t)] for t in m.text]]; L = m.n_chars.values.astype(float)
    arms = {"read": FR, "imag": FI, "read+imag": np.c_[FR, FI], "read+imag_mispair_adjacent": np.c_[FR, FI[adj]]}
    for sp in cd.day_held_out(m):
        t0 = time.time(); tr, te = sp.train, sp.test
        Ytr, Yte = residualise(Y0[tr], Y0[te], L[tr], L[te]); dtr = m.day.values[tr]; Ysh = Ytr[rng.permutation(len(tr))]
        for arm, X in arms.items():
            best, bl = -1, GRID[0]
            for lam in GRID:
                s = []
                for d in np.unique(dtr):
                    a, b = dtr != d, dtr == d
                    s.append(nra(ridge(X[tr][a], Ytr[a], lam)(X[tr][b]), Ytr[b]))
                if np.mean(s) > best: best, bl = np.mean(s), lam
            f, fc = ridge(X[tr], Ytr, bl), ridge(X[tr], Ysh, bl)
            P, Pc = f(X[te]), fc(X[te])
            rows.append(dict(cohort=tag, subject=m.subject.iloc[0], fold=sp.name, arm=arm, lam=bl, n_train=len(tr), n_test=len(te),
                             nra_all=nra(P, Yte), nra_all_ctrl=nra(Pc, Yte), nra_lenmatched=nra(P, Yte, L[te]), nra_lenmatched_ctrl=nra(Pc, Yte, L[te])))
        print(tag, m.subject.iloc[0], sp.name, f"{time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv("p2r_retrieval.csv", index=False)
rows = []; rng = np.random.default_rng(11)
with threadpool_limits(4):
    Z = np.load("chisco_matched_features.npz"); meta = pd.read_csv("chisco_matched_meta.csv")
    for sub in ["sub-01", "sub-02", "sub-03"]:
        m = meta[meta.subject == sub].reset_index(); gi = m["index"].values
        run(Z["read"][gi], Z["imagined"][gi], m.drop(columns="index"), "discovery", rows, rng)
    Zc = np.load("confirm_features.npz"); mc = pd.read_csv("confirm_meta.csv")
    for sub in ["sub-04", "sub-05"]:
        m = mc[mc.subject == sub].reset_index(); gi = m["index"].values
        run(Zc["read"][gi], Zc["imagined"][gi], m.drop(columns="index"), "confirmation", rows, rng)
print("DONE", flush=True)
