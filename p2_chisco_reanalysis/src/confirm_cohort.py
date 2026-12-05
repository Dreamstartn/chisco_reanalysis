"""Confirmation cohort: the headline tests on sub-04 and sub-05, never analysed before.

Predictions were fixed in confirmation_predictions.md before this ran. The pipeline is
unchanged from the discovery cohort: the same features (<40 Hz band power + 10 time-bin
log-RMS), classifier, folds and controls. Semantic pairs use the same nine categories as
discovery; they are not re-selected on the new participants.

Steps (each checkpointed, so a restart resumes):
  1. matched read/imagined feature cache  -> confirm_features.npz, confirm_meta.csv
  2. nested sentence-length test           -> confirm_length.csv
  3. pairwise semantic categories (nested) -> confirm_pairs.csv
"""
import os, sys, time, itertools
import numpy as np, pandas as pd
from scipy.signal import welch
sys.path.insert(0, os.getcwd())
import chisco_data as cd
from baseline_run import softmax_fit, predict_proba, zscore

SUBJECTS = ["sub-04", "sub-05"]
CATS9 = [2, 10, 13, 19, 21, 24, 26, 31, 32]          # discovery cohort's nine categories
LOWB = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 40)]
N_SAMP = 1651


def feats(X):
    f, P = welch(X, fs=500.0, nperseg=512, axis=2)
    bp = np.log10(np.concatenate([P[:, :, (f >= lo) & (f < hi)].sum(2) for lo, hi in LOWB], 1) + 1e-12)
    bins = np.array_split(np.arange(X.shape[2]), 10)
    tb = np.log10(np.concatenate([np.sqrt((X[:, :, b] ** 2).mean(2)) for b in bins], 1) + 1e-12)
    return np.concatenate([bp, tb], 1).astype(np.float32)


def build_cache():
    if os.path.exists("confirm_features.npz"):
        z = np.load("confirm_features.npz"); return z["read"], z["imagined"], pd.read_csv("confirm_meta.csv")
    stim = cd.load_stimulus_table()
    by_run = {r: g.sort_values("position").text.tolist() for r, g in stim.groupby("run")}
    catmap = cd.load_category_map()
    FR, FI, metas, skipped = [], [], [], []
    for sub in SUBJECTS:
        t0 = time.time()
        day = cd.run_session_map().query("subject == @sub").set_index("run").day.to_dict()
        for r in range(1, 46):
            try:
                Xi, ti = cd.load_pkl_run(sub, r, task="imagine", channels=slice(0, 122))
                Xr, trd = cd.load_pkl_run(sub, r, task="read", channels=slice(0, 122))
            except Exception as e:
                skipped.append((sub, r, type(e).__name__)); continue
            pi, pr = cd.align_run_positions(ti, by_run[r]), cd.align_run_positions(trd, by_run[r])
            if pi is None or pr is None:
                skipped.append((sub, r, "unalignable")); continue
            common = sorted(set(pi) & set(pr))
            ii = [pi.index(p) for p in common]; ir = [pr.index(p) for p in common]
            FI.append(feats(Xi[ii])); FR.append(feats(Xr[ir][:, :, -N_SAMP:]))
            metas.append(pd.DataFrame(dict(subject=sub, run=r, day=day[r], position=common,
                                           text=[ti[k] for k in ii])))
            del Xi, Xr
        print(f"{sub} cached in {time.time()-t0:.0f}s", flush=True)
    meta = pd.concat(metas, ignore_index=True)
    meta["n_chars"] = meta.text.str.len(); meta["category"] = meta.text.map(catmap)
    FR, FI = np.concatenate(FR), np.concatenate(FI)
    assert len(meta) == len(FR) == len(FI) and meta.category.notna().all()
    np.savez_compressed("confirm_features.npz", read=FR, imagined=FI)
    meta.to_csv("confirm_meta.csv", index=False)
    pd.DataFrame(skipped, columns=["subject", "run", "reason"]).to_csv("confirm_skipped_runs.csv", index=False)
    print("skipped runs:", skipped, flush=True)
    return FR, FI, meta


def arms(FR, FI, tr, te, rng):
    ptr, pte = rng.permutation(len(tr)), rng.permutation(len(te))
    return {"read only": (FR[tr], FR[te]),
            "imagined only": (FI[tr], FI[te]),
            "read + imagined": (np.concatenate([FR[tr], FI[tr]], 1), np.concatenate([FR[te], FI[te]], 1)),
            "read + mismatched imagined": (np.concatenate([FR[tr], FI[tr][ptr]], 1),
                                           np.concatenate([FR[te], FI[te][pte]], 1))}


def bal_acc(y, p):
    return np.mean([np.mean(p[y == c] == c) for c in np.unique(y)])


def fit_eval(A, B, ytr, yte, rng):
    Xtr, Xte = zscore(A, B)
    out = {}
    for shuffled in (False, True):
        t = rng.permutation(ytr) if shuffled else ytr
        W, b = softmax_fit(Xtr, t, 2, l2=20.0, steps=300)
        out["shuffled" if shuffled else "real"] = bal_acc(yte, predict_proba(Xte, W, b).argmax(1))
    return out


def length_test(FR, FI, meta):
    if os.path.exists("confirm_length.csv"): return pd.read_csv("confirm_length.csv")
    rng = np.random.default_rng(0); rows = []
    for sub in SUBJECTS:
        m = meta[meta.subject == sub].reset_index(drop=True); idx = np.where(meta.subject == sub)[0]
        R, I = FR[idx], FI[idx]
        keep = ((m.n_chars <= 7) | (m.n_chars >= 11)).values; y = (m.n_chars >= 11).astype(int).values
        for sp in cd.day_held_out(m):
            tr, te = sp.train[keep[sp.train]], sp.test[keep[sp.test]]
            for arm, (A, B) in arms(R, I, tr, te, rng).items():
                res = fit_eval(A, B, y[tr], y[te], rng)
                rows += [dict(subject=sub, fold=sp.name, arm=arm, labels=k, balanced_accuracy=v,
                              n_train=len(tr), n_test=len(te)) for k, v in res.items()]
        print(f"{sub} length test done", flush=True)
    d = pd.DataFrame(rows); d.to_csv("confirm_length.csv", index=False); return d


def pair_test(FR, FI, meta):
    path = "confirm_pairs.csv"
    done = set()
    if os.path.exists(path):
        d0 = pd.read_csv(path); done = set(zip(d0.subject, d0.cat_a, d0.cat_b))
    rng = np.random.default_rng(1)
    for sub in SUBJECTS:
        m_all = meta[meta.subject == sub]
        for a, b in itertools.combinations(CATS9, 2):
            if (sub, a, b) in done: continue
            sel = m_all[m_all.category.isin([a, b])]
            m = sel.reset_index(drop=True); idx = sel.index.values
            R, I = FR[idx], FI[idx]; y = (m.category == b).astype(int).values
            rows = []
            for sp in cd.day_held_out(m):
                tr, te = sp.train, sp.test
                if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2: continue
                for arm, (A, B) in arms(R, I, tr, te, rng).items():
                    res = fit_eval(A, B, y[tr], y[te], rng)
                    rows += [dict(subject=sub, cat_a=a, cat_b=b, fold=sp.name, arm=arm, labels=k,
                                  balanced_accuracy=v, n_train=len(tr), n_test=len(te)) for k, v in res.items()]
            pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        print(f"{sub} pairs done", flush=True)
    return pd.read_csv(path)


if __name__ == "__main__":
    t0 = time.time()
    FR, FI, meta = build_cache()
    print("matched trials:", meta.subject.value_counts().to_dict(),
          "| per-category counts in the nine:", meta[meta.category.isin(CATS9)].groupby(["subject", "category"]).size().unstack(0).to_dict(),
          flush=True)
    length_test(FR, FI, meta)
    pair_test(FR, FI, meta)
    print(f"all done in {(time.time()-t0)/60:.0f} min", flush=True)
