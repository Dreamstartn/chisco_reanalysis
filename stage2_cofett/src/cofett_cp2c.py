"""cofett_cp2c.py - averaging-order variant of the Stage 2 Checkpoint 2 curve.

Checkpoint 2 built test items as the mean of k EPOCHS and took band power afterwards. That is
time-domain averaging: it helps only for activity phase-locked to recall onset and drives induced
power toward zero. This rerun averages the BAND-POWER VECTORS across renditions instead, which is
the operation appropriate for induced activity, and reports both orders side by side.

It also replaces the waveform split-half reliability with three feature-space versions:
  - same- vs different-sentence correlation of half-means in feature space
  - EEG-to-EEG identification: match half A of a sentence to half B among all 250 candidates,
    with no text model anywhere in the loop
  - the same identification with candidates restricted by within-run position, and with the two
    halves drawn from DISJOINT DAYS, because every para2 sentence sits at the same within-run
    position in all 32 runs and shared position/session drift would otherwise explain a hit.
"""
import json, os, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cofett_epochs as ce
from cofett_cp2 import band_power, _z, ridge_path, nra, EMB, REPO

ALPHA = 316.22776601683796   # as selected at Checkpoint 2, on training sentences only


def ident(A, B, pos, win=None, cand=None):
    """Normalised-rank accuracy of matching row i of A to row i of B by correlation."""
    A = A - A.mean(0); B = B - B.mean(0)
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    S = A @ B.T
    v = []
    for i in range(len(S)):
        m = np.ones(len(S), bool) if win is None else (np.abs(pos - pos[i]) <= win)
        if m.sum() < 5: continue
        s_ = S[i][m]; t_ = S[i, i]
        v.append((m.sum() - ((s_ > t_).sum() + 1)) / (m.sum() - 1))
    return float(np.mean(v))


def main(subject, n_draw=20):
    t0 = time.time()
    I = pd.read_csv(os.path.join(ce.CACHE, f"{subject}_index.csv"))
    Xr = np.load(os.path.join(ce.CACHE, f"{subject}_recall.npy"), mmap_mode="r")
    keep = I.recall_dur.values >= 2.80
    I = I[keep].reset_index(drop=True); Xr = np.asarray(Xr[keep])
    te_sent = sorted(I[I.task == "para2"].sentence.unique())
    tr = I.index[(I.task == "para1") & (~I.sentence.isin(te_sent))].values
    te = I.index[I.task == "para2"].values

    sent_all = pd.read_csv(os.path.join(EMB, "emb_sentences.csv"))
    E = np.load(os.path.join(EMB, "emb_labse.npy")); emb = dict(zip(sent_all.iloc[:, 0], E))
    A = np.stack([emb[t] for t in sorted(set(I.sentence[tr]))]); mu = A.mean(0)
    _, sv, Vt = np.linalg.svd(A - mu, full_matrices=False)
    kdim = int(np.searchsorted(np.cumsum(sv ** 2) / (sv ** 2).sum(), 0.95, side="right") + 1)
    W = Vt[:kdim].T
    def tgt(tx):
        Z = (np.stack([emb[t] for t in tx]) - mu) @ W
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)

    Ftr = band_power(Xr[tr]); m, s = Ftr.mean(0), Ftr.std(0) + 1e-8
    B, b0 = ridge_path((Ftr - m) / s, tgt(I.sentence[tr].tolist()), [ALPHA])[0]
    C = tgt(te_sent)
    print(f"train {len(tr)} trials, {kdim} target dims [{time.time()-t0:.0f}s]", flush=True)

    # per-trial band power for every test trial, plus a matched white-noise pool
    Fte = band_power(Xr[te])
    ch_var = Xr[tr].var(-1).mean(0)
    Fn = np.empty_like(Fte)
    for a in range(0, len(te), 400):
        b = min(a + 400, len(te))
        Fn[a:b] = band_power(np.random.default_rng(50 + a).standard_normal((b - a,) + Xr.shape[1:])
                             * np.sqrt(ch_var)[None, :, None])
    print(f"test features {Fte.shape} + noise pool [{time.time()-t0:.0f}s]", flush=True)

    Ite = I.loc[te].reset_index(drop=True)
    rows_of = {sv_: np.where(Ite.sentence.values == sv_)[0] for sv_ in te_sent}
    pos = np.array([Ite.trial.values[rows_of[sv_][0]] for sv_ in te_sent])
    ti = np.arange(len(te_sent))

    # --------------------------------------------------- scaling curve, feature-space averaging
    out = {"subject": subject, "alpha": ALPHA, "n_items": len(te_sent)}
    rows = []
    for k in (1, 2, 4, 8, 16):
        nd = 1 if k >= 16 else n_draw
        a_log, a_lin, a_c1, a_c3 = [], [], [], []
        for d in range(nd):
            r2 = np.random.default_rng(1000 * k + d)
            pick = [r2.choice(rows_of[sv_], size=k, replace=False) for sv_ in te_sent]
            Flog = np.stack([Fte[p].mean(0) for p in pick])                      # mean of log power
            Flin = np.stack([np.log10(np.power(10.0, Fte[p]).mean(0)) for p in pick])  # mean of power
            Fnz = np.stack([Fn[p].mean(0) for p in pick])
            a_log.append(nra(((Flog - m) / s) @ B + b0, ti, C)[0].mean())
            a_lin.append(nra(((Flin - m) / s) @ B + b0, ti, C)[0].mean())
            a_c1.append(nra(((Fnz - m) / s) @ B + b0, ti, C)[0].mean())
            a_c3.append(nra(((Flog - m) / s) @ B + b0, r2.permutation(ti), C)[0].mean())
        rows.append(dict(k=k, n_draw=nd, feat_logmean=float(np.mean(a_log)), feat_logmean_sd=float(np.std(a_log)),
                         feat_powmean=float(np.mean(a_lin)), c1=float(np.mean(a_c1)), c3=float(np.mean(a_c3))))
        print(f"  k={k:2d}  feature-space {rows[-1]['feat_logmean']:.4f} "
              f"(power-mean {rows[-1]['feat_powmean']:.4f})  C1 {rows[-1]['c1']:.4f}  C3 {rows[-1]['c3']:.4f}"
              f"  [{time.time()-t0:.0f}s]", flush=True)
    S = pd.DataFrame(rows); out["scaling_feature_space"] = S.to_dict("records")

    # --------------------------------------------------- feature-space split-half + EEG-to-EEG
    day = Ite.day.values
    rel = {}
    # k is capped at 4: at k=8 the two halves exhaust all 16 renditions, so B = 2*mean - A and the
    # halves are anti-correlated by construction. Only non-exhaustive, independent halves are valid.
    for tag, mk in [("random_halves", "rand"), ("day_disjoint_halves", "day")]:
        for k in (1, 2, 4):
            acc = {q: [] for q in ("r_same", "r_diff", "ident_all", "ident_pos20")}
            for d in range(20):
                r3 = np.random.default_rng(11 + d)
                Ah, Bh = [], []
                for sv_ in te_sent:
                    ix = rows_of[sv_]
                    if mk == "rand":
                        p_ = r3.permutation(ix); a_, b_ = p_[:k], p_[k:2 * k]
                    else:
                        lo = ix[np.isin(day[ix], np.unique(day)[:2])]; hi = ix[np.isin(day[ix], np.unique(day)[2:])]
                        a_ = r3.choice(lo, k, replace=False); b_ = r3.choice(hi, k, replace=False)
                    Ah.append(Fte[a_].mean(0)); Bh.append(Fte[b_].mean(0))
                Ah = np.stack(Ah); Bh = np.stack(Bh)
                Ac, Bc = Ah - Ah.mean(0), Bh - Bh.mean(0)
                Ac /= np.linalg.norm(Ac, axis=1, keepdims=True); Bc /= np.linalg.norm(Bc, axis=1, keepdims=True)
                Sm = Ac @ Bc.T
                acc["r_same"].append(float(np.mean(np.diag(Sm))))
                acc["r_diff"].append(float((Sm.sum() - np.trace(Sm)) / (Sm.size - len(Sm))))
                acc["ident_all"].append(ident(Ah, Bh, pos))
                acc["ident_pos20"].append(ident(Ah, Bh, pos, win=20))
            rel[f"{tag}_k{k}"] = {q: round(float(np.mean(v)), 4) for q, v in acc.items()}
            rel[f"{tag}_k{k}"]["n_draw"] = 20
            print(f"{tag} k={k}: {rel[f'{tag}_k{k}']} [{time.time()-t0:.0f}s]", flush=True)
    out["feature_space_reliability"] = rel

    # time-domain counterpart of the same identification, for the comparison the report needs
    ta, tp = [], []
    for d in range(5):
        r4 = np.random.default_rng(11 + d); Ah, Bh = [], []
        for sv_ in te_sent:
            p_ = r4.permutation(rows_of[sv_]); a_, b_ = p_[:4], p_[4:8]
            Ah.append(band_power(np.asarray(Xr[te[a_]]).mean(0)[None])[0])
            Bh.append(band_power(np.asarray(Xr[te[b_]]).mean(0)[None])[0])
        Ah = np.stack(Ah); Bh = np.stack(Bh)
        ta.append(ident(Ah, Bh, pos)); tp.append(ident(Ah, Bh, pos, win=20))
    out["time_domain_ident_k4"] = dict(ident_all=round(float(np.mean(ta)), 4),
                                       ident_pos20=round(float(np.mean(tp)), 4), n_draw=5)
    print("time-domain identification k=4:", out["time_domain_ident_k4"], flush=True)

    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(REPO, "results", f"cp2c_{subject}.json"), "w"), indent=1)
    S.to_csv(os.path.join(REPO, "results", f"cp2c_{subject}_scaling.csv"), index=False)
    print("WROTE")


if __name__ == "__main__":
    main(sys.argv[1])
