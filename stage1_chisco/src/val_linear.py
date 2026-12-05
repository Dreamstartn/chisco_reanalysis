
"""val_linear.py - validation-only scores of the linear model (Checkpoint 3 model selection).
Never indexes a test session: each fold fits on its training sessions and scores its validation session."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import run_linear as rl, splits as sp, linear_stage as ls

def val_only(subject, emb_tab):
    X, meta = rl.load_task(subject, "imagine")
    y = meta.category.values; texts = meta.text.values.astype(object); folds = sp.loso_folds(meta); rows = []
    for f in folds:
        sp.check_fold(meta, f)
        tr, va = f["train"], f["val"]
        assert not (set(tr) | set(va)) & set(f["test"])
        Ztr, Zva = ls._z(X[tr], X[va])
        SA = ls.fit_predict_A(Ztr, y[tr], [Zva], 39, ls.ALPHAS)
        space = ls.TextSpace("labse", emb_tab).fit(texts[tr])
        PB = ls.fit_predict_B(Ztr, space.transform(texts[tr]), [Zva], ls.ALPHAS)
        for a, sa, pb in zip(ls.ALPHAS, SA, PB):
            mb, _ = ls.metrics_B(pb[0], list(texts[va]), space)
            rows.append(dict(subject=subject, fold=f["test_session"], val_session=f["val_session"], alpha=a,
                             A_val_bal_acc=ls.bal_acc(y[va], sa[0].argmax(1)),
                             B_val_nra=mb["norm_rank_acc"], B_val_top10=mb["top10"], B_n_cand=mb["n_cand"]))
    return pd.DataFrame(rows)
