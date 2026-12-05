"""cofett_cp2.py - Stage 2 Checkpoint 2: one subject, band-power ridge, split A'.

Split A' (decision E1): train on para1 days 1-4 with the 252 test sentences purged (872 sentences,
3,488 trials); test on para2 days 5-8 (252 sentences, 16 renditions each). Day-disjoint and
sentence-disjoint, and the two tasks order the same sentences differently.

Task: retrieval of the test sentence among the 252 unique test sentences, scored by normalised-rank
accuracy (chance 0.5). The test item for repetition count k is the MEAN OF k EPOCHS of the same
sentence, drawn without replacement, repeated `n_draw` times.

Controls at this checkpoint (decision set of the Stage 2 brief):
  C1   white noise with the training channel variances, averaged over the same k
  C3   sentence labels permuted within the test set
  C7b  reading-window length decoding, band power + time bins: pipeline validity
  C8b  epoch duration only: must be at chance by construction after the fixed crop
  C9   rendition identity from the averaged signal: is averaging pooling recording state?
  split-half reliability: correlate the mean of half a sentence's renditions with the other half
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
from scipy.signal import welch
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[2]))
import repo_paths as rp  # local data folders: see paths.example.cfg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cofett_epochs as ce

FS = 250.0
BANDS = dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30), gamma=(30, 100))
ALPHAS = 10.0 ** np.arange(-1, 5.01, 0.5)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMB = rp.COFETT_EMB_DIR


# ----------------------------------------------------------------- features
def band_power(X, fs=FS):
    nper = min(int(fs), X.shape[-1])
    f, P = welch(X, fs=fs, nperseg=nper, noverlap=nper // 2, axis=-1)
    out = []
    for lo, hi in BANDS.values():
        m = (f >= lo) & (f < hi) & ~((f >= 48) & (f <= 52))
        out.append(np.log10(P[..., m].mean(-1) + 1e-20))
    return np.stack(out, -1).reshape(len(X), -1).astype(np.float64)


def time_bins(X, n=10):
    k = X.shape[-1] // n
    return np.log10(X[..., :k * n].reshape(len(X), X.shape[1], n, k).std(-1) + 1e-12).reshape(len(X), -1)


# ----------------------------------------------------------------- ridge
def _z(Xtr, *rest):
    m, s = Xtr.mean(0), Xtr.std(0) + 1e-8
    return [(Xtr - m) / s] + [(r - m) / s for r in rest]


def ridge_path(X, Y, alphas):
    xm, ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - xm, Y - ym
    G = Xc.T @ Xc; R = Xc.T @ Yc
    lam, V = np.linalg.eigh(G); VR = V.T @ R
    return [(V @ (VR / (lam + a)[:, None]), ym - xm @ (V @ (VR / (lam + a)[:, None]))) for a in alphas]


def nra(P, true_idx, C):
    Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
    S = Pn @ C.T
    t = S[np.arange(len(true_idx)), true_idx]
    rank = (S > t[:, None]).sum(1) + 1
    N = C.shape[0]
    return ((N - rank) / (N - 1)), rank


# ----------------------------------------------------------------- main
def main(subject, n_draw=20, seed=0, ks=(1, 2, 4, 8, 16)):
    rng = np.random.default_rng(seed); t0 = time.time()
    I = pd.read_csv(os.path.join(ce.CACHE, f"{subject}_index.csv"))
    Xr = np.load(os.path.join(ce.CACHE, f"{subject}_recall.npy"), mmap_mode="r")
    assert len(I) == len(Xr)
    # E2: drop the two 4-character sentences (their window is shorter than the 2.80 s crop)
    keep = I.recall_dur.values >= 2.80
    I = I[keep].reset_index(drop=True); Xr = np.asarray(Xr[keep])
    print(f"{subject}: {len(I)} trials after the crop rule ({(~keep).sum()} dropped)", flush=True)

    te_sent = sorted(I[I.task == "para2"].sentence.unique())
    tr = I.index[(I.task == "para1") & (~I.sentence.isin(te_sent))].values
    te = I.index[I.task == "para2"].values
    assert not set(I.sentence[tr]) & set(te_sent)
    print(f"A': train {len(tr)} trials / {I.sentence[tr].nunique()} sentences; test {len(te)} trials / {len(te_sent)} sentences", flush=True)

    # text targets: LaBSE, PCA 95% fitted on training sentences only
    sent_all = pd.read_csv(os.path.join(EMB, "emb_sentences.csv"))
    E = np.load(os.path.join(EMB, "emb_labse.npy"))
    emb = dict(zip(sent_all.iloc[:, 0], E))
    def space_fit(texts):
        A = np.stack([emb[t] for t in sorted(set(texts))]); mu = A.mean(0)
        _, sv, Vt = np.linalg.svd(A - mu, full_matrices=False)
        k = int(np.searchsorted(np.cumsum(sv ** 2) / (sv ** 2).sum(), 0.95, side="right") + 1)
        return mu, Vt[:k].T
    mu, W = space_fit(I.sentence[tr])
    def tgt(texts):
        Z = (np.stack([emb[t] for t in texts]) - mu) @ W
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)

    Ttr = tgt(I.sentence[tr].tolist())
    C = tgt(te_sent); s2i = {s: i for i, s in enumerate(te_sent)}

    # training features (single trials throughout)
    Ftr = band_power(Xr[tr])
    # alpha chosen on a held-out slice of the TRAINING sentences (never the test task)
    sent_tr = np.array(sorted(set(I.sentence[tr]))); rng.shuffle(sent_tr)
    va_s = set(sent_tr[: len(sent_tr) // 5])
    m_va = I.sentence[tr].isin(va_s).values
    Zt, Zv = _z(Ftr[~m_va], Ftr[m_va])
    Cva = tgt(sorted(va_s)); iva = np.array([sorted(va_s).index(s) for s in I.sentence[tr][m_va]])
    best, best_a = -1, None
    for a, (B, b0) in zip(ALPHAS, ridge_path(Zt, Ttr[~m_va], ALPHAS)):
        v = nra(Zv @ B + b0, iva, Cva)[0].mean()
        if v > best: best, best_a = v, a
    print(f"alpha = {best_a:g} (validation NRA {best:.4f} on held-out TRAINING sentences)", flush=True)

    Ztr, = _z(Ftr)
    m, s = Ftr.mean(0), Ftr.std(0) + 1e-8
    B, b0 = ridge_path(Ztr, Ttr, [best_a])[0]

    # ---------------- test items: mean of k epochs, n_draw draws
    by_sent = {sv: I.index[(I.task == "para2") & (I.sentence == sv)].values for sv in te_sent}
    ch_var = Xr[tr].reshape(len(tr), Xr.shape[1], -1).var(-1).mean(0)
    rows = []
    for k in ks:
        acc_real, acc_c1, acc_c3, acc_c9 = [], [], [], []
        nd = 1 if k >= 16 else n_draw   # at k=16 every sentence uses all renditions: draws are identical
        for d in range(nd):
            r2 = np.random.default_rng(1000 * k + d)
            items, noise, which = [], [], []
            for sv in te_sent:
                ix = by_sent[sv]; pick = r2.choice(ix, size=min(k, len(ix)), replace=False)
                items.append(np.asarray(Xr[pick]).mean(0))
                noise.append((r2.standard_normal((len(pick),) + Xr.shape[1:]) * np.sqrt(ch_var)[None, :, None]).mean(0))
                which.append(I.rep.values[pick].mean())
            Fi = band_power(np.stack(items)); Fn = band_power(np.stack(noise))
            ti = np.array([s2i[sv] for sv in te_sent])
            acc_real.append(nra(((Fi - m) / s) @ B + b0, ti, C)[0].mean())
            acc_c1.append(nra(((Fn - m) / s) @ B + b0, ti, C)[0].mean())
            acc_c3.append(nra(((Fi - m) / s) @ B + b0, r2.permutation(ti), C)[0].mean())
            if k in (ks[0], 4):     # C9: rendition index from the averaged signal. Undefined at k=16,
                #                     where every sentence uses all 16 renditions and the mean is constant.
                X9, y9 = ((Fi - m) / s), np.array(which)
                cut = len(X9) // 2; idx9 = r2.permutation(len(X9))
                a9, b9 = idx9[:cut], idx9[cut:]
                Bc, b0c = ridge_path(X9[a9], (y9[a9] - y9[a9].mean())[:, None], [best_a])[0]
                pred = X9[b9] @ Bc + b0c
                acc_c9.append(float(np.corrcoef(pred.ravel(), y9[b9])[0, 1]))
        rows.append(dict(k=k, n_draw=nd, eeg=float(np.mean(acc_real)), eeg_sd=float(np.std(acc_real)),
                         c1=float(np.mean(acc_c1)), c3=float(np.mean(acc_c3)),
                         c9_rendition_r=float(np.mean(acc_c9)) if acc_c9 else np.nan))
        print(f"  k={k:2d}  EEG {rows[-1]['eeg']:.4f}  C1 {rows[-1]['c1']:.4f}  C3 {rows[-1]['c3']:.4f}  [{time.time()-t0:.0f}s]", flush=True)
    S = pd.DataFrame(rows)

    # ---------------- split-half reliability of the averaged signal
    rel = []
    for sv in te_sent:
        ix = by_sent[sv]
        if len(ix) < 4: continue
        p = np.random.default_rng(7).permutation(ix); h = len(p) // 2
        A1 = np.asarray(Xr[p[:h]]).mean(0).ravel(); A2 = np.asarray(Xr[p[h:2 * h]]).mean(0).ravel()
        rel.append(np.corrcoef(A1, A2)[0, 1])
    # null: halves drawn from DIFFERENT sentences
    rel0 = []
    r0 = np.random.default_rng(8)
    for _ in range(len(rel)):
        s1, s2 = r0.choice(te_sent, 2, replace=False)
        A1 = np.asarray(Xr[r0.choice(by_sent[s1], 8, replace=False)]).mean(0).ravel()
        A2 = np.asarray(Xr[r0.choice(by_sent[s2], 8, replace=False)]).mean(0).ravel()
        rel0.append(np.corrcoef(A1, A2)[0, 1])
    print(f"split-half reliability: same sentence r = {np.mean(rel):+.4f}, different sentences r = {np.mean(rel0):+.4f}", flush=True)

    # ---------------- C8b: epoch duration only
    dur = I.recall_dur.values[te][:, None]
    item_dur = np.array([I.recall_dur.values[by_sent[sv]].mean() for sv in te_sent])[:, None]
    Zd, Zdte = _z(I.recall_dur.values[tr][:, None], item_dur)
    Bd, b0d = ridge_path(Zd, Ttr, [best_a])[0]
    c8b = nra(Zdte @ Bd + b0d, np.array([s2i[sv] for sv in te_sent]), C)[0].mean()
    print(f"C8b duration-only NRA = {c8b:.4f} (chance 0.5)", flush=True)

    # ---------------- C7b: reading-window length decoding (pipeline validity)
    Xg = np.load(os.path.join(ce.CACHE, f"{subject}_reading.npy"), mmap_mode="r")
    Xg = np.asarray(Xg[keep])
    nchar = I.n_chars.values
    sel = (nchar <= 7) | (nchar >= 10)
    tr7 = np.intersect1d(tr, np.where(sel)[0]); te7 = np.intersect1d(te, np.where(sel)[0])
    F7tr = np.hstack([band_power(Xg[tr7]), time_bins(Xg[tr7])]); F7te = np.hstack([band_power(Xg[te7]), time_bins(Xg[te7])])
    y7 = (nchar >= 10).astype(float)
    Z7, Z7e = _z(F7tr, F7te)
    B7, b7 = ridge_path(Z7, (y7[tr7] - y7[tr7].mean())[:, None], [100.0])[0]
    pr7 = (Z7e @ B7 + b7).ravel()
    ba = lambda y, p: 0.5 * ((p[y == 1] > 0).mean() + (p[y == 0] <= 0).mean())
    real7 = ba(y7[te7], pr7)
    null7 = []
    for i in range(20):
        yp = np.random.default_rng(300 + i).permutation(y7[tr7])
        Bn, bn = ridge_path(Z7, (yp - yp.mean())[:, None], [100.0])[0]
        null7.append(ba(y7[te7], (Z7e @ Bn + bn).ravel()))
    print(f"C7b reading length: {real7:.4f} vs shuffled mean {np.mean(null7):.4f} max {np.max(null7):.4f}", flush=True)

    out = dict(subject=subject, alpha=float(best_a), n_train=int(len(tr)), n_test_items=len(te_sent),
               n_dropped_by_crop=int((~keep).sum()), scaling=S.to_dict("records"),
               split_half_same=float(np.mean(rel)), split_half_diff=float(np.mean(rel0)),
               c8b_duration_nra=float(c8b), c7b_real=float(real7), c7b_shuffled_mean=float(np.mean(null7)),
               c7b_shuffled_max=float(np.max(null7)), seconds=round(time.time() - t0, 1))
    os.makedirs(os.path.join(REPO, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(REPO, "results", f"cp2_{subject}.json"), "w"), indent=1)
    S.to_csv(os.path.join(REPO, "results", f"cp2_{subject}_scaling.csv"), index=False)
    print("WROTE", out["seconds"], "s")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("subject"); p.add_argument("--draws", type=int, default=20)
    a = p.parse_args(); main(a.subject, n_draw=a.draws)
