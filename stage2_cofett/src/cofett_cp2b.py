"""cofett_cp2b.py - Stage 2 Checkpoint 2 diagnostics for one subject.

Three things the main run left open:
  C0  within-para1 retrieval (sentence-disjoint, position-shared). The alpha-selection step scored
      NRA 0.76 on held-out TRAINING sentences. This quantifies it properly and asks whether it is
      positional: NRA is recomputed with the candidate set restricted to sentences whose within-day
      position is near the true one. A day-disjoint variant separates session drift from position.
  C7b stronger pipeline validity: 200 shuffles, plus a continuous n_chars correlation.
  oracle alpha sweep on the test split: a descriptive upper bound on the k=16 score.
"""
import json, os, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cofett_epochs as ce
from cofett_cp2 import band_power, time_bins, _z, ridge_path, nra, ALPHAS, EMB, REPO


def main(subject):
    t0 = time.time(); rng = np.random.default_rng(0)
    I = pd.read_csv(os.path.join(ce.CACHE, f"{subject}_index.csv"))
    Xr = np.load(os.path.join(ce.CACHE, f"{subject}_recall.npy"), mmap_mode="r")
    keep = I.recall_dur.values >= 2.80
    I = I[keep].reset_index(drop=True); Xr = np.asarray(Xr[keep])
    I["pos"] = (I.run.values - 1) * 281 + I.trial.values

    sent_all = pd.read_csv(os.path.join(EMB, "emb_sentences.csv"))
    E = np.load(os.path.join(EMB, "emb_labse.npy"))
    emb = dict(zip(sent_all.iloc[:, 0], E))

    def space_fit(texts):
        A = np.stack([emb[t] for t in sorted(set(texts))]); mu = A.mean(0)
        _, sv, Vt = np.linalg.svd(A - mu, full_matrices=False)
        k = int(np.searchsorted(np.cumsum(sv ** 2) / (sv ** 2).sum(), 0.95, side="right") + 1)
        return mu, Vt[:k].T

    p1 = I.index[I.task == "para1"].values
    F1 = band_power(Xr[p1]); I1 = I.loc[p1].reset_index(drop=True)
    print(f"para1 {len(p1)} trials, {I1.sentence.nunique()} sentences [{time.time()-t0:.0f}s]", flush=True)
    out = {"subject": subject}

    # ---------------------------------------------------------------- C0
    sents = np.array(sorted(I1.sentence.unique())); rng.shuffle(sents)
    folds = np.array_split(sents, 5)
    wins = [10 ** 9, 200, 100, 50, 20]
    for tag, trday, teday in [("C0a_all_days", (1, 2, 3, 4), (1, 2, 3, 4)),
                              ("C0b_day_disjoint", (1, 2), (3, 4))]:
        acc = {w: [] for w in wins}; acc_sh = []
        for f in folds:
            te_s = set(f.tolist())
            trm = (~I1.sentence.isin(te_s)) & I1.day.isin(trday)
            tem = I1.sentence.isin(te_s) & I1.day.isin(teday)
            cand = sorted(te_s)
            mu, W = space_fit(I1.sentence[trm])
            def tgt(tx):
                Z = (np.stack([emb[t] for t in tx]) - mu) @ W
                return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
            Ztr, Zte = _z(F1[trm.values], F1[tem.values])
            B, b0 = ridge_path(Ztr, tgt(I1.sentence[trm].tolist()), [316.228])[0]
            P = Zte @ B + b0
            C = tgt(cand); ci = {s: i for i, s in enumerate(cand)}
            ti = np.array([ci[s] for s in I1.sentence[tem]])
            cand_pos = np.array([I1.pos[I1.sentence == s].iloc[0] for s in cand])
            tpos = I1.pos[tem].values
            Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12); S = Pn @ C.T
            for w in wins:
                v = []
                for i in range(len(S)):
                    m = np.abs(cand_pos - tpos[i]) <= w
                    if m.sum() < 5: continue
                    s_ = S[i][m]; t_ = S[i][ti[i]]
                    v.append((m.sum() - ((s_ > t_).sum() + 1)) / (m.sum() - 1))
                acc[w].append(float(np.mean(v)))
            acc_sh.append(float(nra(P, rng.permutation(ti), C)[0].mean()))
        out[tag] = {("nra_all" if w > 1e8 else f"nra_pos{w}"): round(float(np.mean(acc[w])), 4) for w in wins}
        out[tag]["nra_shuffled"] = round(float(np.mean(acc_sh)), 4)
        out[tag]["n_cand_per_fold"] = int(np.mean([len(f) for f in folds]))
        print(f"{tag}: {out[tag]} [{time.time()-t0:.0f}s]", flush=True)

    # ---------------------------------------------------------------- C7b, 200 shuffles
    te_sent = sorted(I[I.task == "para2"].sentence.unique())
    tr = I.index[(I.task == "para1") & (~I.sentence.isin(te_sent))].values
    te = I.index[I.task == "para2"].values
    Xg = np.asarray(np.load(os.path.join(ce.CACHE, f"{subject}_reading.npy"), mmap_mode="r")[keep])
    nchar = I.n_chars.values
    sel = (nchar <= 7) | (nchar >= 10)
    tr7 = np.intersect1d(tr, np.where(sel)[0]); te7 = np.intersect1d(te, np.where(sel)[0])
    F7tr = np.hstack([band_power(Xg[tr7]), time_bins(Xg[tr7])])
    F7te = np.hstack([band_power(Xg[te7]), time_bins(Xg[te7])])
    y7 = (nchar >= 10).astype(float)
    Z7, Z7e = _z(F7tr, F7te)
    ba = lambda y, p: 0.5 * ((p[y == 1] > 0).mean() + (p[y == 0] <= 0).mean())
    B7, b7 = ridge_path(Z7, (y7[tr7] - y7[tr7].mean())[:, None], [100.0])[0]
    real7 = ba(y7[te7], (Z7e @ B7 + b7).ravel())
    null7 = []
    for i in range(200):
        yp = np.random.default_rng(300 + i).permutation(y7[tr7])
        Bn, bn = ridge_path(Z7, (yp - yp.mean())[:, None], [100.0])[0]
        null7.append(ba(y7[te7], (Z7e @ Bn + bn).ravel()))
    p7 = (1 + sum(n >= real7 for n in null7)) / (1 + len(null7))
    # continuous: predict n_chars on all trials
    Fc_tr = np.hstack([band_power(Xg[tr]), time_bins(Xg[tr])])
    Fc_te = np.hstack([band_power(Xg[te]), time_bins(Xg[te])])
    Zc, Zce = _z(Fc_tr, Fc_te)
    yc = nchar[tr].astype(float)
    Bc, bc = ridge_path(Zc, (yc - yc.mean())[:, None], [100.0])[0]
    rc = float(np.corrcoef((Zce @ Bc + bc).ravel(), nchar[te])[0, 1])
    nullc = []
    for i in range(200):
        yp = np.random.default_rng(900 + i).permutation(yc)
        Bn, bn = ridge_path(Zc, (yp - yp.mean())[:, None], [100.0])[0]
        nullc.append(float(np.corrcoef((Zce @ Bn + bn).ravel(), nchar[te])[0, 1]))
    pc = (1 + sum(n >= rc for n in nullc)) / (1 + len(nullc))
    out["C7b"] = dict(bal_acc=round(real7, 4), shuffled_mean=round(float(np.mean(null7)), 4),
                      shuffled_p95=round(float(np.percentile(null7, 95)), 4), p=round(p7, 4), n_shuffle=200)
    out["C7b_continuous"] = dict(r=round(rc, 4), shuffled_mean=round(float(np.mean(nullc)), 4),
                                 shuffled_p95=round(float(np.percentile(nullc, 95)), 4), p=round(pc, 4))
    print("C7b", out["C7b"], out["C7b_continuous"], f"[{time.time()-t0:.0f}s]", flush=True)

    # ---------------------------------------------------------------- oracle alpha at k=16
    mu, W = space_fit(I.sentence[tr])
    def tgt(tx):
        Z = (np.stack([emb[t] for t in tx]) - mu) @ W
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    Ttr = tgt(I.sentence[tr].tolist()); C = tgt(te_sent)
    Ftr = band_power(Xr[tr])
    items = np.stack([np.asarray(Xr[I.index[(I.task == "para2") & (I.sentence == s)].values]).mean(0)
                      for s in te_sent])
    Fi = band_power(items)
    Ztr, Zi = _z(Ftr, Fi)
    ti = np.arange(len(te_sent))
    orc = [(float(a), round(float(nra(Zi @ B + b0, ti, C)[0].mean()), 4))
           for a, (B, b0) in zip(ALPHAS, ridge_path(Ztr, Ttr, ALPHAS))]
    out["oracle_alpha_k16"] = orc
    print("oracle k=16 best", max(o[1] for o in orc), orc, flush=True)

    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(REPO, "results", f"cp2b_{subject}.json"), "w"), indent=1)
    print("WROTE")


if __name__ == "__main__":
    main(sys.argv[1])
