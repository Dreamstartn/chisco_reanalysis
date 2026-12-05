"""Routes A/B: per-session recentering and the boundary-matched category test for Chisco 39-way category.

Split: leave-one-session-out within subject, sentence purge (train/val trials whose sentence occurs in the
test session are dropped), validation session = next session (k+1 mod n), alpha chosen on validation balanced
accuracy, then refit on train+val (Stage-1 convention).
Decoder: dual ridge on z-scored features, class-balanced one-hot targets (column k scaled 1/n_k).
Nulls (per fold, alpha frozen at the real-label choice): circular shift of training labels within each training
session (shift >= 150 trials) and plain permutation of training labels.

Boundary test (route B): at each within-run category switch a->b, A = last <=3 trials of the a-block, B = first
<=3 trials of the b-block. Pair correct if mean_A[s_a - s_b] > mean_B[s_a - s_b]; chance 0.5.
Placebo: an a-block of >= 4 trials split into first/second half, scored against the NEXT block's category b with
the same rule. It measures pure 'what comes next' time bias; the category effect is boundary minus placebo.
"""
import numpy as np, pandas as pd
import scipy.linalg as sla

ALPHAS = 10.0 ** np.arange(-1, 5.01, 0.5)
P = 122
IU = np.triu_indices(P)
OFF = np.where(IU[0] != IU[1], np.sqrt(2.0), 1.0)
KB = 3


def full_from_tri(tri):
    n = tri.shape[0]
    C = np.zeros((n, P, P), dtype=np.float64)
    C[:, IU[0], IU[1]] = tri
    C[:, IU[1], IU[0]] = tri
    return C


def shrink(C, g=0.1):
    tr = np.trace(C, axis1=1, axis2=2) / P
    return (1 - g) * C + g * tr[:, None, None] * np.eye(P)[None]


def inv_sqrt(R):
    w, V = np.linalg.eigh(R)
    return (V / np.sqrt(w)) @ V.T


def logm_batch(C):
    w, V = np.linalg.eigh(C)
    return np.einsum('nij,nj,nkj->nik', V, np.log(np.clip(w, 1e-12, None)), V, optimize=True)


def features(cov_tri, sessions, variant):
    """cov_tri: (n, nb, 7503) float32 -> (n, d) float32."""
    n, nb, _ = cov_tri.shape
    out = []
    for b in range(nb):
        C = shrink(full_from_tri(cov_tri[:, b].astype(np.float64)))
        if variant in ('logbp', 'logbp_rc'):
            f = np.log(np.diagonal(C, axis1=1, axis2=2)).copy()
            if variant == 'logbp_rc':
                for s in np.unique(sessions):
                    m = sessions == s
                    f[m] -= f[m].mean(0)
            out.append(f.astype(np.float32))
            continue
        if variant == 'tangent_rc':
            for s in np.unique(sessions):
                m = sessions == s
                W = inv_sqrt(C[m].mean(0))
                C[m] = W @ C[m] @ W
        else:
            W = inv_sqrt(C.mean(0))
            C = W @ C @ W
        L = logm_batch(C)
        out.append((L[:, IU[0], IU[1]] * OFF).astype(np.float32))
        del C, L
    return np.concatenate(out, 1)


def bal_acc(y, yhat):
    return float(np.mean([np.mean(yhat[y == c] == c) for c in np.unique(y)]))


def targets(y, K=39):
    T = np.zeros((len(y), K))
    T[np.arange(len(y)), y] = 1.0
    cnt = T.sum(0); cnt[cnt == 0] = 1
    return T / cnt


class Ridge:
    """Ridge with kernel normalised by d. Primal when d <= n, dual (Cholesky) otherwise; both give identical scores."""
    def __init__(self, Xtr):
        self.mu = Xtr.mean(0); self.sd = Xtr.std(0) + 1e-6
        self.Z = ((Xtr - self.mu) / self.sd).astype(np.float32)
        n, d = self.Z.shape; self.d = d
        self.primal = d <= n
        if self.primal:
            self.G = (self.Z.T @ self.Z).astype(np.float64) / d
        else:
            self.G = (self.Z @ self.Z.T).astype(np.float64) / d

    def scores(self, Xte, T, alpha):
        """T: (n_train, m) target matrix (may stack many label sets)."""
        Zt = ((Xte - self.mu) / self.sd).astype(np.float32)
        cf = sla.cho_factor(self.G + alpha * np.eye(self.G.shape[0]))
        if self.primal:
            W = sla.cho_solve(cf, (self.Z.T.astype(np.float64) @ T) / self.d)
            return Zt.astype(np.float64) @ W
        A = sla.cho_solve(cf, T)
        return ((Zt @ self.Z.T).astype(np.float64) / self.d) @ A


def circ_shift(y, sess, rng, min_shift=150):
    y2 = y.copy()
    for s in np.unique(sess):
        idx = np.where(sess == s)[0]; n = len(idx)
        sh = rng.integers(1, n) if n <= 2 * min_shift else rng.integers(min_shift, n - min_shift + 1)
        y2[idx] = np.roll(y[idx], sh)
    return y2


def boundary_sets(mte):
    """mte: test-session meta (row order = order of test rows). Returns lists of index arrays + category pairs."""
    BA, BB, PA, PB, ca, cb, pa_, pb_ = [], [], [], [], [], [], [], []
    loc = np.arange(len(mte))
    for _, g in mte.assign(_i=loc).groupby('run', sort=False):
        g = g.sort_values('epoch'); c = g.category.values; ii = g._i.values
        cut = np.r_[0, np.where(c[1:] != c[:-1])[0] + 1, len(c)]
        segs = [(cut[j], cut[j + 1]) for j in range(len(cut) - 1)]
        for j in range(len(segs) - 1):
            (s0, e0), (s1, e1) = segs[j], segs[j + 1]
            a, b = c[s0], c[s1]
            BA.append(ii[max(s0, e0 - KB):e0]); BB.append(ii[s1:min(e1, s1 + KB)]); ca.append(a); cb.append(b)
            L = e0 - s0
            if L >= 2:
                h = L // 2
                PA.append(ii[s0:s0 + h]); PB.append(ii[s0 + h:e0]); pa_.append(a); pb_.append(b)
    return dict(A=BA, B=BB, a=np.array(ca), b=np.array(cb)), dict(A=PA, B=PB, a=np.array(pa_), b=np.array(pb_))


def two_afc(sc, d):
    if len(d['a']) == 0:
        return np.nan
    ok = [(sc[A, a] - sc[A, b]).mean() > (sc[B, a] - sc[B, b]).mean() for A, B, a, b in zip(d['A'], d['B'], d['a'], d['b'])]
    return float(np.mean(ok))


def split_masks(meta, i):
    sess = meta.session.values; txt = meta.text.values; S = np.unique(sess)
    st, sv = S[i], S[(i + 1) % len(S)]
    te = sess == st
    test_txt = set(txt[te]); purge = np.isin(txt, list(test_txt))
    va = (sess == sv) & ~purge
    tr = (~te) & (sess != sv) & ~purge
    return st, sv, tr, va, te


def evaluate(F, meta, n_null=100, seed=0, K=39, label_col='category'):
    rng = np.random.default_rng(seed)
    sess = meta.session.values; y = meta[label_col].values
    rows = []
    for i in range(meta.session.nunique()):
        st, sv, tr, va, te = split_masks(meta, i)
        m = Ridge(F[tr]); Ttr = targets(y[tr], K)
        sc_va = [bal_acc(y[va], np.argmax(m.scores(F[va], Ttr, a), 1)) for a in ALPHAS]
        a_best = ALPHAS[int(np.argmax(sc_va))]
        trv = tr | va
        m = Ridge(F[trv])
        mte = meta[te].copy(); mte['category'] = y[te]
        bd, pl = boundary_sets(mte)
        Ts = [targets(y[trv], K)]
        Ts += [targets(circ_shift(y[trv], sess[trv], rng), K) for _ in range(n_null)]
        Ts += [targets(rng.permutation(y[trv]), K) for _ in range(n_null)]
        SC = m.scores(F[te], np.concatenate(Ts, 1), a_best)
        res = []
        for j in range(len(Ts)):
            sc = SC[:, j * K:(j + 1) * K]
            res.append((bal_acc(y[te], np.argmax(sc, 1)), two_afc(sc, bd), two_afc(sc, pl)))
        res = np.array(res)
        rows.append(dict(test_session=int(st), val_session=int(sv), n_train=int(trv.sum()), n_test=int(te.sum()),
                         n_boundaries=len(bd['a']), n_placebo=len(pl['a']), alpha=float(a_best),
                         bal_acc=res[0, 0], bnd_2afc=res[0, 1], plc_2afc=res[0, 2],
                         circ=res[1:1 + n_null], perm=res[1 + n_null:]))
        del m, SC
    return rows


def evaluate_primal(F, meta, K=39, label_col='category'):
    """Small-feature decoder (e.g. C8 length-only) in the same folds; also reports boundary/placebo 2AFC."""
    y = meta[label_col].values; out = []
    for i in range(meta.session.nunique()):
        st, sv, tr, va, te = split_masks(meta, i)
        def fit(a, trm):
            X = F[trm]; mu = X.mean(0); Xc = X - mu
            W = np.linalg.solve(Xc.T @ Xc + a * np.eye(X.shape[1]), Xc.T @ targets(y[trm], K))
            return mu, W
        sc = []
        for a in ALPHAS:
            mu, W = fit(a, tr); sc.append(bal_acc(y[va], np.argmax((F[va] - mu) @ W, 1)))
        a = ALPHAS[int(np.argmax(sc))]
        mu, W = fit(a, tr | va); s = (F[te] - mu) @ W
        mte = meta[te].copy(); mte['category'] = y[te]
        bd, pl = boundary_sets(mte)
        out.append(dict(test_session=int(st), bal_acc=bal_acc(y[te], np.argmax(s, 1)), bnd_2afc=two_afc(s, bd), plc_2afc=two_afc(s, pl)))
    return out
