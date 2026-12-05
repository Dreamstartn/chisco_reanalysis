"""run_linear.py - Stage 1 linear model, one subject: EEG + controls, both tasks.

Usage (kernel):  import run_linear as rl; res = rl.run_subject('sub-01')
Writes results/linear_<sub>_rows.csv (one row per task/condition/fold/seed/perm),
results/linear_<sub>_summary.csv, results/linear_<sub>_curves.csv and
results/linear_<sub>_preds.npz.
"""
import os, sys, pickle, json, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(__file__))
import chisco_data as cd, preprocess as pp, splits as sp, linear_stage as ls

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "results"); os.makedirs(RES, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]
PUNCT = "，。？！、,.?!；;：:“”\"' "

def nchar(t):
    return sum(ch not in PUNCT for ch in t)

# ------------------------------------------------------------------ data
def load_task(subject, task):
    st = cd.load_stimulus_table(); cmap = cd.load_category_map()
    smap = pd.read_csv(os.path.join(REPO, "data", "audit", "session_map_runs.csv"))
    smap = smap[smap.subject == subject].set_index("run")
    d = os.path.join(pp.CACHE, subject); X, rows = [], []
    for r in range(1, 46):
        fb = os.path.join(d, f"{task}_run-{r:02d}_bp.npy")
        if not os.path.exists(fb) or (subject, r) in pp.EXCLUDE:
            continue
        bp = np.load(fb); texts = pickle.load(open(os.path.join(d, f"{task}_run-{r:02d}_texts.pkl"), "rb"))
        pos = cd.align_run_positions(texts, st[st.run == r].text.tolist())
        assert pos is not None and len(pos) == len(bp), (subject, task, r)
        X.append(bp.reshape(len(bp), -1))
        for e, (t, p) in enumerate(zip(texts, pos)):
            rows.append(dict(run=r, epoch=e, pos=p, text=t, category=cmap[t], nchar=nchar(t),
                             session=int(smap.loc[r, "session"])))
    return np.concatenate(X).astype(np.float64), pd.DataFrame(rows)

def channel_var(subject, task, runs):
    """Per-run per-channel sum, sumsq, count of the cleaned time series (for C1)."""
    d = os.path.join(pp.CACHE, subject); out = {}
    for r in sorted(set(runs)):
        assert (subject, r) not in pp.EXCLUDE
        Xr = np.load(os.path.join(d, f"{task}_run-{r:02d}.npy"), mmap_mode="r")
        s = np.zeros(Xr.shape[1]); s2 = np.zeros(Xr.shape[1]); n = 0
        for i in range(0, len(Xr), 200):
            b = np.asarray(Xr[i:i + 200], dtype=np.float64)
            s += b.sum((0, 2)); s2 += (b ** 2).sum((0, 2)); n += b.shape[0] * b.shape[2]
        out[r] = (s, s2, n)
    return out

def noise_bp(n_epochs, n_ch, n_t, seed):
    """Band power of standard Gaussian white noise epochs, (n, ch, 5)."""
    rng = np.random.default_rng(1000 + seed); out = []
    for i in range(0, n_epochs, 400):
        m = min(400, n_epochs - i)
        out.append(pp.band_power(rng.standard_normal((m, n_ch, n_t), dtype=np.float32)))
    return np.concatenate(out)

def train_psd(subject, train_runs, n_ch=122, n_t=826):
    """C2: Gaussian noise whose per-channel average power spectrum matches the training sessions.

    White noise is shaped in the frequency domain by the square root of the mean Welch spectrum of the
    training runs, so each surrogate channel has the training spectrum but no cross-channel structure,
    no trial structure and no relation to the labels. train_psd() returns the per-channel amplitude
    spectrum of the training sessions; coloured_features() draws surrogate epochs from it."""
    from scipy.signal import welch
    d = os.path.join(pp.CACHE, subject)
    acc = None; n_used = 0
    for r in sorted(set(train_runs)):
        Xr = np.load(os.path.join(d, f"imagine_run-{r:02d}.npy"), mmap_mode="r")
        f, P = welch(np.asarray(Xr[:, :n_ch], dtype=np.float64), fs=pp.FS, nperseg=n_t, axis=-1)
        acc = P.sum(0) if acc is None else acc + P.sum(0); n_used += len(Xr)
    P = acc / n_used                                              # (ch, n_t//2+1) mean PSD
    return np.sqrt(P * pp.FS * n_t / 2.0)                         # -> amplitude of the rfft bins


def coloured_features(amp, n_epochs, seed, n_ch=122, n_t=826):
    rng = np.random.default_rng(5000 + seed); out = []
    for i in range(0, n_epochs, 200):
        m = min(200, n_epochs - i)
        W = np.fft.rfft(rng.standard_normal((m, n_ch, n_t)), axis=-1)
        W *= amp[None, :, :] / np.sqrt(n_t)
        x = np.fft.irfft(W, n=n_t, axis=-1).astype(np.float32)
        out.append(pp.band_power(x))
    return np.concatenate(out).reshape(n_epochs, -1).astype(np.float64)


def noise_features(bpZ, cv, train_runs):
    s = sum(cv[r][0] for r in train_runs); s2 = sum(cv[r][1] for r in train_runs); n = sum(cv[r][2] for r in train_runs)
    var = s2 / n - (s / n) ** 2
    return (bpZ + np.log10(var)[None, :, None]).reshape(len(bpZ), -1).astype(np.float64)

def meta_features(meta):
    pos = meta.pos.values.astype(float); b = meta.run.values.astype(float)
    bins = np.eye(20)[np.minimum(meta.pos.values // 10, 19)]
    return np.column_stack([b, pos, pos ** 2, bins])

def length_features(meta):
    return np.eye(17)[np.clip(meta.nchar.values, 0, 16)]

def perm_within(values, sessions, rng):
    v = np.array(values, dtype=object).copy() if not np.issubdtype(np.asarray(values).dtype, np.number) else np.asarray(values).copy()
    for s in np.unique(sessions):
        g = np.where(sessions == s)[0]; v[g] = v[g][rng.permutation(len(g))]
    return v

# ------------------------------------------------------------------ Task A
def select_alpha_A(X, y, folds, K):
    curves = []
    for f in folds:
        Ztr, Zva, Zte = ls._z(X[f["train"]], X[f["val"]], X[f["test"]])
        S = ls.fit_predict_A(Ztr, y[f["train"]], [Ztr, Zva, Zte], K, ls.ALPHAS)
        for a, (str_, sva, ste) in zip(ls.ALPHAS, S):
            curves.append(dict(fold=f["test_session"], alpha=a,
                               train=ls.bal_acc(y[f["train"]], str_.argmax(1)),
                               val=ls.bal_acc(y[f["val"]], sva.argmax(1)),
                               test=ls.bal_acc(y[f["test"]], ste.argmax(1))))
    c = pd.DataFrame(curves); best = c.groupby("alpha").val.mean().idxmax()
    return float(best), c

def run_A(X, y, folds, K, alpha, Xtest_override=None):
    """Fit on train+val, predict test; returns pooled score matrix in meta order."""
    S = np.full((len(y), K), np.nan)
    for i, f in enumerate(folds):
        trv = np.r_[f["train"], f["val"]]
        Xte = X[f["test"]] if Xtest_override is None else Xtest_override[i]
        Ztr, Zte = ls._z(X[trv], Xte)
        S[f["test"]] = ls.fit_predict_A(Ztr, y[trv], [Zte], K, [alpha])[0][0]
    return S

# ------------------------------------------------------------------ Task B
def select_alpha_B(X, texts, folds, space_kind, emb):
    curves = []
    for f in folds:
        sp_ = ls.TextSpace(space_kind, emb).fit(texts[f["train"]])
        Ztr, Zva, Zte = ls._z(X[f["train"]], X[f["val"]], X[f["test"]])
        P = ls.fit_predict_B(Ztr, sp_.transform(texts[f["train"]]), [Zva, Zte], ls.ALPHAS)
        for a, (pva, pte) in zip(ls.ALPHAS, P):
            mv, _ = ls.metrics_B(pva, texts[f["val"]], sp_); mt, _ = ls.metrics_B(pte, texts[f["test"]], sp_)
            curves.append(dict(fold=f["test_session"], alpha=a, val=mv["norm_rank_acc"], test=mt["norm_rank_acc"],
                               val_top10=mv["top10"], test_top10=mt["top10"]))
    c = pd.DataFrame(curves); best = c.groupby("alpha").val.mean().idxmax()
    return float(best), c

def run_B(X, texts_train, texts_truth, folds, alpha, space_kind, emb, cats, Xtest_override=None):
    """texts_train: sentence labels used for training targets (permuted for C3);
    texts_truth: sentence labels used for scoring. Returns pooled per-trial results."""
    ranks = np.zeros(len(texts_truth)); hit10 = np.zeros(len(texts_truth)); per_fold = []
    for i, f in enumerate(folds):
        trv = np.r_[f["train"], f["val"]]
        sp_ = ls.TextSpace(space_kind, emb).fit(texts_train[trv])
        Xte = X[f["test"]] if Xtest_override is None else Xtest_override[i]
        Ztr, Zte = ls._z(X[trv], Xte)
        P = ls.fit_predict_B(Ztr, sp_.transform(texts_train[trv]), [Zte], [alpha])[0][0]
        m, rk = ls.metrics_B(P, list(texts_truth[f["test"]]), sp_, cats)
        ranks[f["test"]] = rk; hit10[f["test"]] = rk <= 10; m["fold"] = f["test_session"]; per_fold.append(m)
    return ranks, hit10, pd.DataFrame(per_fold)

# ------------------------------------------------------------------ driver
def run_subject(subject, n_perm_C3=100, n_boot=10000, n_null_A=10000, n_null_B=1000, do_tfidf=True, log=print):
    t0 = time.time(); rows = []; preds = {}
    X, meta = load_task(subject, "imagine"); Xr, meta_r = load_task(subject, "read")
    emb_tab = dict(zip(pd.read_csv(os.path.join(REPO, "data", "embeddings", "unique_sentences.csv")).text,
                       np.load(os.path.join(REPO, "data", "embeddings", "labse_unique.npy"))))
    cats = cd.load_category_map()
    y = meta.category.values; yr = meta_r.category.values; K = 39
    texts = meta.text.values.astype(object); texts_r = meta_r.text.values.astype(object)
    folds = sp.loso_folds(meta); folds_r = sp.loso_folds(meta_r)
    for f in folds: sp.check_fold(meta, f)
    for f in folds_r: sp.check_fold(meta_r, f)
    blocks = meta.run.values; sess = meta.session.values
    log(f"{subject}: imagine {X.shape}, read {Xr.shape}, folds {len(folds)}  [{time.time()-t0:.0f}s]")

    # noise features (C1), per seed and fold
    bpZ = {s: noise_bp(len(X), 122, 826, s) for s in SEEDS}
    cv = channel_var(subject, "imagine", meta.run.unique())
    def noise_X(seed, f):
        trv = np.r_[f["train"], f["val"]]
        return noise_features(bpZ[seed], cv, np.unique(meta.run.values[trv]))
    log(f"noise ready [{time.time()-t0:.0f}s]")

    # ---------------- Task A
    aA, curA = select_alpha_A(X, y, folds, K); curA["condition"] = "EEG"
    Xn0 = [noise_X(0, f) for f in folds]
    curs = [curA]
    # C1 learning curve (seed 0): uses fold-specific noise for all rows
    cn = []
    for f, Xn in zip(folds, Xn0):
        Ztr, Zva, Zte = ls._z(Xn[f["train"]], Xn[f["val"]], Xn[f["test"]])
        S = ls.fit_predict_A(Ztr, y[f["train"]], [Ztr, Zva, Zte], K, ls.ALPHAS)
        for a, (s1, s2, s3) in zip(ls.ALPHAS, S):
            cn.append(dict(fold=f["test_session"], alpha=a, train=ls.bal_acc(y[f["train"]], s1.argmax(1)),
                           val=ls.bal_acc(y[f["val"]], s2.argmax(1)), test=ls.bal_acc(y[f["test"]], s3.argmax(1))))
    cn = pd.DataFrame(cn); cn["condition"] = "C1"; curs.append(cn)
    log(f"Task A alpha={aA:g} [{time.time()-t0:.0f}s]")

    def recA(cond, S, yy=y, ss=sess, extra=None):
        for f in (folds if yy is y else folds_r):
            pass
        m = ls.metrics_A(yy, S); m.update(task="A", condition=cond, fold="pooled", seed="avg", **(extra or {}))
        rows.append(m); return m

    S_eeg = run_A(X, y, folds, K, aA); preds["A_EEG"] = S_eeg; recA("EEG", S_eeg)
    for f in folds:
        m = ls.metrics_A(y[f["test"]], S_eeg[f["test"]]); m.update(task="A", condition="EEG", fold=f["test_session"], seed="na"); rows.append(m)
    # C1 and C4 over seeds
    S_c1 = np.zeros_like(S_eeg); S_c4 = np.zeros_like(S_eeg)
    for s in SEEDS:
        Xn_f = [noise_X(s, f) for f in folds]
        Sn = np.full_like(S_eeg, np.nan)
        for i, f in enumerate(folds):
            trv = np.r_[f["train"], f["val"]]; Xn = Xn_f[i]
            Ztr, Zte = ls._z(Xn[trv], Xn[f["test"]])
            Sn[f["test"]] = ls.fit_predict_A(Ztr, y[trv], [Zte], K, [aA])[0][0]
        S4 = run_A(X, y, folds, K, aA, Xtest_override=[Xn_f[i][f["test"]] for i, f in enumerate(folds)])
        m = ls.metrics_A(y, Sn); m.update(task="A", condition="C1", fold="pooled", seed=s); rows.append(m)
        m = ls.metrics_A(y, S4); m.update(task="A", condition="C4", fold="pooled", seed=s); rows.append(m)
        S_c1 += Sn / len(SEEDS); S_c4 += S4 / len(SEEDS)
    preds["A_C1"] = S_c1; preds["A_C4"] = S_c4; recA("C1", S_c1); recA("C4", S_c4)
    # C2 coloured noise: one training-session spectrum per fold, surrogate epochs per seed
    amps = [train_psd(subject, np.unique(meta.run.values[np.r_[f["train"], f["val"]]])) for f in folds]
    S_c2 = np.zeros_like(S_eeg)
    for s_ in SEEDS:
        Xc_f = [coloured_features(a, len(X), s_) for a in amps]
        Sc = np.full_like(S_eeg, np.nan)
        for i, f in enumerate(folds):
            trv = np.r_[f["train"], f["val"]]
            Ztr, Zte = ls._z(Xc_f[i][trv], Xc_f[i][f["test"]])
            Sc[f["test"]] = ls.fit_predict_A(Ztr, y[trv], [Zte], K, [aA])[0][0]
        m = ls.metrics_A(y, Sc); m.update(task="A", condition="C2", fold="pooled", seed=s_); rows.append(m)
        S_c2 += Sc / len(SEEDS)
    preds["A_C2"] = S_c2; recA("C2", S_c2)
    log(f"Task A C2 done [{time.time()-t0:.0f}s]")

    # C6 rest window from the raw EDF, with its matched raw imagined window
    rawf = os.path.join(pp.CACHE, "raw_windows", f"raw_{subject}_bp.npz")
    if os.path.exists(rawf):
        z = np.load(rawf)
        key = {(int(r), int(p)): i for i, (r, p) in enumerate(zip(z["run"], z["pos"]))}
        idx = np.array([key.get((int(r), int(p)), -1) for r, p in zip(meta.run, meta.pos)])
        keep = np.where(idx >= 0)[0]
        folds_raw = [dict(f, train=f["train"][np.isin(f["train"], keep)], val=f["val"][np.isin(f["val"], keep)],
                          test=f["test"][np.isin(f["test"], keep)]) for f in folds]
        te6 = np.concatenate([f["test"] for f in folds_raw])
        for cond, arr in (("C6_rest", "rest"), ("C6_imagined_raw", "imagined")):
            Xr6 = np.zeros((len(meta), z[arr].shape[1] * 5))
            Xr6[keep] = z[arr][idx[keep]].reshape(len(keep), -1)
            S6 = run_A(Xr6, y, folds_raw, K, aA); preds[f"A_{cond}"] = S6
            m = ls.metrics_A(y[te6], S6[te6]); m.update(task="A", condition=cond, fold="pooled", seed="na", n=len(te6))
            rows.append(m)
            null6 = []
            for p_ in range(20):
                yp = perm_within(y, sess, np.random.default_rng(40000 + p_)).astype(int)
                Sp = run_A(Xr6, yp, folds_raw, K, aA); null6.append(ls.bal_acc(yp[te6], Sp[te6].argmax(1)))
            rows.append(dict(task="A", condition=cond + "_shuffled", fold="pooled", seed="20 perms",
                             bal_acc=float(np.mean(null6)), c3_p95=float(np.percentile(null6, 95)), n=len(te6)))
        log(f"Task A C6 done [{time.time()-t0:.0f}s]")
    else:
        log(f"C6 skipped: {rawf} not found")

    # C5 metadata, C8 length
    S_c5 = run_A(meta_features(meta), y, folds, K, aA); preds["A_C5"] = S_c5; recA("C5", S_c5)
    S_c8 = run_A(length_features(meta), y, folds, K, aA); preds["A_C8"] = S_c8; recA("C8", S_c8)
    # C7 reading window
    S_c7 = run_A(Xr, yr, folds_r, K, aA); preds["A_C7"] = S_c7
    m = ls.metrics_A(yr, S_c7); m.update(task="A", condition="C7", fold="pooled", seed="avg"); rows.append(m)
    log(f"Task A EEG/C1/C4/C5/C7/C8 done [{time.time()-t0:.0f}s]")
    # C3 permutations
    rngp = np.random.default_rng(7); c3A = []
    for p in range(n_perm_C3):
        yp = perm_within(y, sess, np.random.default_rng(10000 + p)).astype(int)
        Sp = run_A(X, yp, folds, K, aA); c3A.append(ls.bal_acc(yp, Sp.argmax(1)))
    c3A = np.array(c3A)
    rows.append(dict(task="A", condition="C3", fold="pooled", seed=f"{n_perm_C3} perms", bal_acc=float(c3A.mean()),
                     c3_p95=float(np.percentile(c3A, 95)), c3_sd=float(c3A.std())))
    log(f"Task A C3 done [{time.time()-t0:.0f}s]")
    # length (C7b): short<=7 vs long>=11, reading and imagined windows, 20-perm shuffled control each
    for cond, XX, mm, ff in (("C7b_read_length", Xr, meta_r, folds_r), ("imagine_length", X, meta, folds)):
        sel = (mm.nchar.values <= 7) | (mm.nchar.values >= 11); yl = (mm.nchar.values >= 11).astype(int)
        fsel = [dict(f, train=f["train"][sel[f["train"]]], val=f["val"][sel[f["val"]]], test=f["test"][sel[f["test"]]]) for f in ff]
        Sl = run_A(XX, yl, fsel, 2, aA); idx = np.where(sel)[0]
        ba = ls.bal_acc(yl[idx], Sl[idx].argmax(1)); null = []
        for p in range(20):
            ylp = perm_within(yl, mm.session.values, np.random.default_rng(20000 + p)).astype(int)
            Slp = run_A(XX, ylp, fsel, 2, aA); null.append(ls.bal_acc(ylp[idx], Slp[idx].argmax(1)))
        rows.append(dict(task="A_len", condition=cond, fold="pooled", seed="na", bal_acc=ba, n=len(idx),
                         shuffled_mean=float(np.mean(null)), shuffled_max=float(np.max(null))))
    log(f"length controls done [{time.time()-t0:.0f}s]")
    # random 5-fold reference (no purge, descriptive)
    skf = StratifiedKFold(5, shuffle=True, random_state=0); S_rnd = np.full_like(S_eeg, np.nan)
    for tr, te in skf.split(X, y):
        Ztr, Zte = ls._z(X[tr], X[te]); S_rnd[te] = ls.fit_predict_A(Ztr, y[tr], [Zte], K, [aA])[0][0]
    m = ls.metrics_A(y, S_rnd); m.update(task="A", condition="EEG_random5fold", fold="pooled", seed="na"); rows.append(m)

    # Task A statistics
    pe, pn = S_eeg.argmax(1), S_c1.argmax(1)
    obs, ci, p = ls.block_bootstrap_diff(y, pe, pn, blocks, ls.bal_acc, n=n_boot)
    o2, null, p2 = ls.label_perm_null(y, pe, sess, ls.bal_acc, n=n_null_A)
    statsA = dict(task="A", metric="bal_acc", eeg=ls.bal_acc(y, pe), c1=ls.bal_acc(y, pn), diff=obs, ci_lo=ci[0], ci_hi=ci[1],
                  p_eeg_gt_c1=p, p_eeg_gt_chance=p2, chance_null_mean=float(null.mean()), chance_null_p95=float(np.percentile(null, 95)),
                  c3_mean=float(c3A.mean()), c3_p95=float(np.percentile(c3A, 95)), eeg_gt_c3_p95=bool(ls.bal_acc(y, pe) > np.percentile(c3A, 95)),
                  c8=ls.bal_acc(y, S_c8.argmax(1)), multiple_of_chance=ls.bal_acc(y, pe) / (1 / 39))
    o3, ci3, p3 = ls.block_bootstrap_diff(y, pe, S_c8.argmax(1), blocks, ls.bal_acc, n=n_boot)
    statsA.update(diff_vs_c8=o3, p_eeg_gt_c8=p3)
    log(f"Task A stats done [{time.time()-t0:.0f}s]")

    # ---------------- Task B (LaBSE primary)
    statsB = []
    for space in (["labse", "tfidf"] if do_tfidf else ["labse"]):
        aB, curB = select_alpha_B(X, texts, folds, space, emb_tab); curB["condition"] = f"EEG_{space}"; curB["task"] = "B"
        curs.append(curB)
        rk, h_eeg, pf = run_B(X, texts, texts, folds, aB, space, emb_tab, cats)
        pf["condition"] = "EEG"; pf["space"] = space; pf["task"] = "B"; rows += pf.to_dict("records")
        preds[f"B_{space}_EEG_rank"] = rk
        def recB(cond, rk_, h_):
            rows.append(dict(task="B", space=space, condition=cond, fold="pooled", top10=float(h_.mean()), top1=float((rk_ == 1).mean()),
                             median_rank=float(np.median(rk_))))
        recB("EEG", rk, h_eeg)
        # C1 / C4 (average predictions over seeds is done at the hit level: mean hit rate over seeds)
        h_c1 = np.zeros(len(texts)); h_c4 = np.zeros(len(texts)); rk_c1 = np.zeros(len(texts))
        for s in SEEDS:
            Xn_f = [noise_X(s, f) for f in folds]
            rkn = np.zeros(len(texts))
            for i, f in enumerate(folds):
                Xn = Xn_f[i]; ff = [f]
                r_, h_, _ = run_B(Xn, texts, texts, ff, aB, space, emb_tab, None)
                rkn[f["test"]] = r_[f["test"]]
            r4, h4, _ = run_B(X, texts, texts, folds, aB, space, emb_tab, None, Xtest_override=[Xn_f[i][f["test"]] for i, f in enumerate(folds)])
            h_c1 += (rkn <= 10) / len(SEEDS); h_c4 += h4 / len(SEEDS); rk_c1 += rkn / len(SEEDS)
        recB("C1", rk_c1, h_c1); recB("C4", rk_c1 * np.nan, h_c4)
        if space == "labse":
            for cond, XX in (("C5", meta_features(meta)), ("C8", length_features(meta))):
                r_, h_, _ = run_B(XX, texts, texts, folds, aB, space, emb_tab, None); recB(cond, r_, h_)
            r7, h7, pf7 = run_B(Xr, texts_r, texts_r, folds_r, aB, space, emb_tab, cats); recB("C7", r7, h7)
        # C3: re-pair sentences within session
        nP = n_perm_C3 if space == "labse" else 20; c3B = []
        for p in range(nP):
            tp = perm_within(texts, sess, np.random.default_rng(30000 + p))
            _, hp, _ = run_B(X, tp, tp, folds, aB, space, emb_tab, None); c3B.append(hp.mean())
        c3B = np.array(c3B)
        rows.append(dict(task="B", space=space, condition="C3", fold="pooled", top10=float(c3B.mean()), c3_p95=float(np.percentile(c3B, 95))))
        # statistics: block bootstrap on per-trial top-10 hits (C1 hits are seed-averaged probabilities)
        mean_metric = lambda yy, pp_: float(np.mean(pp_))
        obs, ci, p = ls.block_bootstrap_diff(np.zeros(len(texts)), h_eeg, h_c1, blocks, mean_metric, n=n_boot)
        chance = float(np.mean([10 / len(set(texts[f["test"]])) for f in folds for _ in f["test"]]))
        statsB.append(dict(task="B", space=space, metric="top10", alpha=aB, eeg=float(h_eeg.mean()), c1=float(h_c1.mean()), diff=obs,
                           ci_lo=ci[0], ci_hi=ci[1], p_eeg_gt_c1=p, analytic_chance=chance, c3_mean=float(c3B.mean()),
                           c3_p95=float(np.percentile(c3B, 95)), eeg_gt_c3_p95=bool(h_eeg.mean() > np.percentile(c3B, 95)),
                           multiple_of_chance=float(h_eeg.mean() / chance),
                           eeg_norm_rank_acc=float(pf.norm_rank_acc.mean()), eeg_within_cat=float(pf.within_cat_norm_rank_acc.mean()),
                           eeg_2v2=float(pf.two_v_two.mean())))
        log(f"Task B {space} done [{time.time()-t0:.0f}s]")

    rows_df = pd.DataFrame(rows); rows_df.insert(0, "subject", subject); rows_df.insert(1, "model", "linear")
    rows_df.to_csv(os.path.join(RES, f"linear_{subject}_rows.csv"), index=False)
    summ = pd.DataFrame([statsA] + statsB); summ.insert(0, "subject", subject); summ["alpha_A"] = aA
    summ.to_csv(os.path.join(RES, f"linear_{subject}_summary.csv"), index=False)
    pd.concat(curs).assign(subject=subject).to_csv(os.path.join(RES, f"linear_{subject}_curves.csv"), index=False)
    np.savez_compressed(os.path.join(RES, f"linear_{subject}_preds.npz"), y=y, run=blocks, session=sess, **preds)
    meta.to_csv(os.path.join(RES, f"linear_{subject}_meta.csv"), index=False, encoding="utf-8")
    log(f"done [{time.time()-t0:.0f}s]")
    return rows_df, summ


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Stage 1 final run, one subject (linear primary model).")
    ap.add_argument("subject")
    ap.add_argument("--perm", type=int, default=100); ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    import warnings; warnings.filterwarnings("ignore")
    fh = open(os.path.join(RES, f"linear_{a.subject}_log.txt"), "w")
    def _log(m):
        print(m, flush=True); fh.write(m + "\n"); fh.flush()
    run_subject(a.subject, n_perm_C3=a.perm, n_boot=a.boot, n_null_A=a.boot, n_null_B=1000, do_tfidf=True, log=_log)
    fh.close()
