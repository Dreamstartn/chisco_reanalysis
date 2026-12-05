"""P2 revision: structure-preserving control for the retrieval probe. For each day-held-out fold and arm (read, imag),
refit the ridge at the lambda selected in p2r_retrieval.csv and score each test prediction against
(a) its own sentence embedding, (b) the embedding of the ADJACENT trial in the same run (neighbour), and
(c) a random other trial from the same run. NRA over all test sentences and over length-matched candidates.
If own ~ neighbour, retrieval reflects run-local state/topic structure rather than trial-specific content.
Output: p2r_retrieval_nb.csv"""
import os, sys, time, numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0, os.getcwd()); import chisco_data as cd
exec(open("p2r_retrieval.py", encoding="utf8").read().split("def run(")[0])
def nra_t(P, Yte, tgt, lens=None):
    P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9); S = P @ Yte.T; out = []
    for i in range(len(S)):
        j = tgt[i]
        c = np.arange(len(S)) if lens is None else np.where(lens == lens[j])[0]
        if len(c) < 2: continue
        out.append(1 - ((S[i, c] > S[i, j]).sum()) / (len(c) - 1))
    return float(np.mean(out))
sel = pd.read_csv("p2r_retrieval.csv")
rows = []; rng = np.random.default_rng(5)
def run(FR, FI, m, tag):
    sub = m.subject.iloc[0]
    Y0 = E[[tix[str(t)] for t in m.text]]; L = m.n_chars.values.astype(float)
    for sp in cd.day_held_out(m):
        tr, te = sp.train, sp.test
        Ytr, Yte = residualise(Y0[tr], Y0[te], L[tr], L[te])
        mt = m.iloc[te].reset_index(drop=True); own = np.arange(len(te)); nbr = own.copy(); rnd = own.copy()
        for r, g in mt.sort_values(["run", "position"]).groupby("run", sort=False):
            ix = g.index.values
            if len(ix) < 3: continue
            nbr[ix] = np.r_[ix[1:], ix[-2]]
            for k, i in enumerate(ix):
                cand = ix[np.abs(np.arange(len(ix)) - k) > 1]; rnd[i] = rng.choice(cand) if len(cand) else nbr[i]
        for arm, X in {"read": FR, "imag": FI}.items():
            q = sel[(sel.subject == sub) & (sel.fold == sp.name) & (sel.arm == arm)]
            if not len(q): continue
            P = ridge(X[tr], Ytr, float(q.lam.iloc[0]))(X[te]); Lt = L[te]
            d = dict(cohort=tag, subject=sub, fold=sp.name, arm=arm, lam=float(q.lam.iloc[0]), n_test=len(te))
            for nm, tg in [("own", own), ("neighbour", nbr), ("samerun_random", rnd)]:
                d["nra_" + nm] = nra_t(P, Yte, tg); d["nra_len_" + nm] = nra_t(P, Yte, tg, Lt)
            rows.append(d)
        print(tag, sub, sp.name, flush=True); pd.DataFrame(rows).to_csv("p2r_retrieval_nb.csv", index=False)
with threadpool_limits(2):
    Z = np.load("chisco_matched_features.npz"); meta = pd.read_csv("chisco_matched_meta.csv")
    for sub in ["sub-01", "sub-02", "sub-03"]:
        m = meta[meta.subject == sub].reset_index(); gi = m["index"].values
        run(Z["read"][gi], Z["imagined"][gi], m.drop(columns="index"), "discovery")
    Zc = np.load("confirm_features.npz"); mc = pd.read_csv("confirm_meta.csv")
    for sub in ["sub-04", "sub-05"]:
        m = mc[mc.subject == sub].reset_index(); gi = m["index"].values
        run(Zc["read"][gi], Zc["imagined"][gi], m.drop(columns="index"), "confirmation")
print("DONE", flush=True)
