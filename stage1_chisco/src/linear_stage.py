
"""linear_stage.py - band-power ridge models, controls and statistics for Stage 1.

Model: log band power (122 ch x 5 bands) -> z-score fitted on training rows ->
  Task A: class-balanced ridge classifier (one-vs-rest +/-1 targets, sample weight n/(K n_k));
  Task B: ridge regression onto PCA(95%)-reduced, L2-normalised sentence embeddings.
Ridge is solved for a whole alpha grid from one eigendecomposition.
"""
import os, pickle, numpy as np, pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix

ALPHAS = 10.0 ** np.arange(-1, 5.01, 0.5)

# ---------------------------------------------------------------- ridge core
def _ridge_path(X, Y, w, alphas):
    """Weighted ridge with intercept for every alpha. Returns list of (B, b0)."""
    w = w / w.sum()
    xm = w @ X; ym = w @ Y
    Xc = X - xm; Yc = Y - ym
    G = Xc.T @ (Xc * w[:, None]); R = Xc.T @ (Yc * w[:, None])
    lam, V = np.linalg.eigh(G); VR = V.T @ R
    out = []
    for a in alphas:
        a_eff = a / len(X)                       # alpha on the sum-of-squares scale
        B = V @ (VR / (lam + a_eff)[:, None]); out.append((B, ym - xm @ B))
    return out

def _z(Xtr, *others):
    m = Xtr.mean(0); s = Xtr.std(0) + 1e-8
    return [(Xtr - m) / s] + [(o - m) / s for o in others]

def class_weights(y, K):
    cnt = np.bincount(y, minlength=K).astype(float)
    return len(y) / (np.count_nonzero(cnt) * np.maximum(cnt, 1))[y]

def onehot_pm(y, K):
    Y = -np.ones((len(y), K)); Y[np.arange(len(y)), y] = 1; return Y

# ---------------------------------------------------------------- Task A
def fit_predict_A(Xtr, ytr, Xte_list, K, alphas):
    """Returns scores[alpha_index][j] for each matrix in Xte_list (already z-scored)."""
    path = _ridge_path(Xtr, onehot_pm(ytr, K), class_weights(ytr, K), alphas)
    return [[Xe @ B + b0 for Xe in Xte_list] for B, b0 in path]

def metrics_A(y, S):
    pred = S.argmax(1); top5 = (np.argsort(-S, 1)[:, :5] == y[:, None]).any(1).mean()
    return dict(bal_acc=balanced_accuracy_score(y, pred), top5=top5,
                macro_f1=f1_score(y, pred, average="macro", labels=np.unique(y)), acc=(pred == y).mean())

# ---------------------------------------------------------------- Task B
class TextSpace:
    """Per-fold target space: PCA(95%) on training sentences of a fixed embedding table, or a
    char 1-3-gram TF-IDF + SVD(256) fitted on training sentences (offline second space)."""
    def __init__(self, kind, emb_table=None):
        self.kind, self.emb = kind, emb_table   # emb_table: dict text -> vector
    def fit(self, texts):
        texts = sorted(set(texts))
        if self.kind == "labse":
            E = np.stack([self.emb[t] for t in texts]); self.pca = PCA(0.95, svd_solver="full").fit(E)
        else:
            self.vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True).fit(texts)
            self.svd = TruncatedSVD(256, random_state=0).fit(self.vec.transform(texts))
        return self
    def transform(self, texts):
        if self.kind == "labse":
            Z = self.pca.transform(np.stack([self.emb[t] for t in texts]))
        else:
            Z = self.svd.transform(self.vec.transform(texts))
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)

def fit_predict_B(Xtr, Ttr, Xte_list, alphas):
    path = _ridge_path(Xtr, Ttr, np.ones(len(Xtr)), alphas)
    return [[Xe @ B + b0 for Xe in Xte_list] for B, b0 in path]

def metrics_B(P, test_texts, space, cats=None):
    """Retrieval of each trial's sentence among the unique test sentences."""
    cand = sorted(set(test_texts)); idx = {t: i for i, t in enumerate(cand)}
    C = space.transform(cand); Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
    S = Pn @ C.T; ti = np.array([idx[t] for t in test_texts])
    true = S[np.arange(len(ti)), ti]
    rank = (S > true[:, None]).sum(1) + 1                       # 1 = best
    N = len(cand)
    out = dict(top1=(rank == 1).mean(), top10=(rank <= 10).mean(), median_rank=float(np.median(rank)),
               norm_rank_acc=float(((N - rank) / (N - 1)).mean()), n_cand=N, mean_cos=float(true.mean()))
    # 2v2 over all trial pairs with different sentences
    T = C[ti]; A = Pn @ T.T; d = np.diag(A)
    ok = (d[:, None] + d[None, :]) > (A + A.T); diff = ti[:, None] != ti[None, :]
    iu = np.triu(diff, 1); out["two_v_two"] = float(ok[iu].mean())
    if cats is not None:  # rank among same-category candidates only
        cc = np.array([cats[t] for t in cand]); tc = cc[ti]; acc = []
        for i in range(len(ti)):
            m = cc == tc[i]; n = m.sum()
            if n > 1: acc.append(((S[i, m] < true[i]).sum()) / (n - 1))
        out["within_cat_norm_rank_acc"] = float(np.mean(acc))
    return out, rank

# ---------------------------------------------------------------- statistics
def block_bootstrap_diff(y, pred_a, pred_b, blocks, metric, n=10000, seed=0):
    """Resample blocks with replacement; return observed diff, 95% CI and one-sided p (a<=b)."""
    rng = np.random.default_rng(seed); ub = np.unique(blocks)
    groups = [np.where(blocks == b)[0] for b in ub]; diffs = np.empty(n)
    for i in range(n):
        ix = np.concatenate([groups[j] for j in rng.integers(0, len(ub), len(ub))])
        diffs[i] = metric(y[ix], pred_a[ix]) - metric(y[ix], pred_b[ix])
    obs = metric(y, pred_a) - metric(y, pred_b)
    return obs, np.percentile(diffs, [2.5, 97.5]), (np.sum(diffs <= 0) + 1) / (n + 1)

def label_perm_null(y, pred, sessions, metric, n=10000, seed=0):
    rng = np.random.default_rng(seed); null = np.empty(n); yp = y.copy()
    groups = [np.where(sessions == s)[0] for s in np.unique(sessions)]
    for i in range(n):
        for g in groups: yp[g] = y[g][rng.permutation(len(g))]
        null[i] = metric(yp, pred)
    obs = metric(y, pred)
    return obs, null, (np.sum(null >= obs) + 1) / (n + 1)

def bal_acc(y, pred):
    return balanced_accuracy_score(y, pred)
