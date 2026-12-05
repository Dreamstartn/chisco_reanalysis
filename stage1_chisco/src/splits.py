
"""splits.py - leave-one-session-out folds on clock-based sittings (audit D1)."""
import numpy as np, pandas as pd

def loso_folds(meta):
    """meta: one row per epoch with columns session, run, text. Yields dicts of index arrays.
    test = one session; val = next session in rotation; train = the rest.
    Epochs whose sentence occurs in the test session are purged from train and val."""
    S = sorted(meta.session.unique()); n = len(S); out = []
    for i, k in enumerate(S):
        v = S[(i + 1) % n]
        te = np.where(meta.session.values == k)[0]
        test_txt = set(meta.text.values[te])
        keep = ~meta.text.isin(test_txt).values
        va = np.where((meta.session.values == v) & keep)[0]
        tr = np.where((meta.session.values != k) & (meta.session.values != v) & keep)[0]
        out.append(dict(test_session=k, val_session=v, train=tr, val=va, test=te,
                        n_purged=int(((meta.session.values != k) & ~keep).sum())))
    return out

def check_fold(meta, f):
    """Unit test: no block (run) and no sentence on both sides; sets disjoint."""
    a, b, c = f["train"], f["val"], f["test"]
    assert not (set(a) & set(b)) and not (set(a) & set(c)) and not (set(b) & set(c))
    for x, y in ((a, c), (b, c), (a, b)):
        assert not (set(meta.run.values[x]) & set(meta.run.values[y])), "block shared"
    assert not (set(meta.text.values[np.r_[a, b]]) & set(meta.text.values[c])), "sentence shared"
    return True
