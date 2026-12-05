
import os, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import run_linear as rl, splits as sp, linear_stage as ls
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = []
for sub in ["sub-01", "sub-02", "sub-03", "sub-04", "sub-05"]:
    X, meta = rl.load_task(sub, "imagine")
    y = meta.category.values; sess = meta.session.values; folds = sp.loso_folds(meta)
    aA = float(pd.read_csv(os.path.join(REPO, "results", f"linear_{sub}_summary.csv")).alpha_A.iloc[0])
    P = np.load(os.path.join(REPO, "results", f"linear_{sub}_preds.npz"))
    mf = rl.meta_features(meta)
    cand = {"EEG": P["A_EEG"].argmax(1), "C5": P["A_C5"].argmax(1), "C8": P["A_C8"].argmax(1),
            "C5_block_only": rl.run_A(mf[:, [0]], y, folds, 39, aA).argmax(1),
            "C5_position_only": rl.run_A(mf[:, 1:], y, folds, 39, aA).argmax(1),
            "C6_rest": P["A_C6_rest"].argmax(1), "C6_imagined_raw": P["A_C6_imagined_raw"].argmax(1)}
    groups = [np.where(sess == s)[0] for s in np.unique(sess)]
    rng = np.random.default_rng(2)
    null = {k: np.empty(2000) for k in cand}
    for i in range(2000):
        yp = y.copy()
        for g in groups:
            k = rng.integers(150, len(g) - 150); yp[g] = np.roll(y[g], k)
        for k2, pr in cand.items():
            null[k2][i] = ls.bal_acc(yp, pr)
    for k2, pr in cand.items():
        o = ls.bal_acc(y, pr); n = null[k2]
        out.append(dict(subject=sub, predictor=k2, bal_acc=o, circ_null_mean=n.mean(),
                        circ_p95=np.percentile(n, 95), p=(np.sum(n >= o) + 1) / 2001))
    print(sub, "done", flush=True)
pd.DataFrame(out).to_csv(os.path.join(REPO, "results", "final_circular_nulls.csv"), index=False)
print(pd.DataFrame(out).round(4).to_string(index=False))
