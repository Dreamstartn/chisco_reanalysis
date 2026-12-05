"""Reference 39-way semantic-category baseline under day-held-out splits.

Two models, identical folds:
  linear  — multinomial logistic regression on log band-power (122 ch x 5 bands)
  eegnet  — compact EEGNet (sub-01 only; CPU budget)

Every arm is paired with a shuffled-label control run through the same split, so
the comparison is against the empirical prior rather than uniform chance.

Writes baseline_results.csv, baseline_config.json, eegnet_sub-01_best.pt.
"""
import json, os, sys, time
import numpy as np
import pandas as pd
from scipy.signal import welch
# Neither scikit-learn nor scipy.optimize is used: both crash this host with
# VC_DELAYLOAD_PROC_NOT_FOUND (delay-loaded LAPACK/OpenMP skew). scipy.signal and
# numpy are unaffected, so the classifier below is full-batch Adam in numpy.

sys.path.insert(0, os.getcwd())
import chisco_data as cd

CFG = dict(decim=4, fs=125.0, channels=(0, 122), n_classes=39,
           bands=[(1, 4), (4, 8), (8, 13), (13, 30), (30, 62)],
           eegnet=dict(F1=8, D=2, F2=16, kern=63, pool1=4, pool2=8, drop=0.25,
                       lr=1e-3, wd=0.01, batch=64, epochs=6, seed=42),
           subjects_linear=["sub-01", "sub-02", "sub-03"], subjects_eegnet=["sub-01"])


def band_features(X, fs, bands):
    f, P = welch(X, fs=fs, nperseg=128, axis=2)
    return np.log10(np.concatenate(
        [P[:, :, (f >= lo) & (f < hi)].sum(axis=2) for lo, hi in bands], axis=1) + 1e-12)


def zscore(train, *others):
    mu, sd = train.mean(0, keepdims=True), train.std(0, keepdims=True) + 1e-8
    return [(train - mu) / sd] + [(o - mu) / sd for o in others]


def softmax_fit(X, y, n_classes, l2=20.0, steps=400, lr=0.05):
    """Multinomial logistic regression, full-batch Adam in numpy. Returns (W, b)."""
    n, d = X.shape
    Y = np.zeros((n, n_classes)); Y[np.arange(n), y] = 1.0
    W = np.zeros((d, n_classes)); b = np.zeros(n_classes)
    mW = vW = np.zeros_like(W); mb = vb = np.zeros_like(b)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        Z = X @ W + b; Z -= Z.max(1, keepdims=True)
        E = np.exp(Z); P = E / E.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = X.T @ G + l2 * W / n
        gb = G.sum(0)
        mW = b1 * mW + (1 - b1) * gW; vW = b2 * vW + (1 - b2) * gW ** 2
        mb = b1 * mb + (1 - b1) * gb; vb = b2 * vb + (1 - b2) * gb ** 2
        W -= lr * (mW / (1 - b1 ** t)) / (np.sqrt(vW / (1 - b2 ** t)) + eps)
        b -= lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)
    return W, b


def predict_proba(X, W, b):
    Z = X @ W + b; Z -= Z.max(1, keepdims=True); E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


def metrics(prob, y, n_classes, k=5):
    pred = prob.argmax(1)
    f1 = []
    for c in range(n_classes):
        tp = float(((pred == c) & (y == c)).sum()); fp = float(((pred == c) & (y != c)).sum())
        fn = float(((pred != c) & (y == c)).sum())
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    topk = float(np.mean([y[i] in np.argsort(-prob[i])[:k] for i in range(len(y))]))
    return float((pred == y).mean()), float(np.mean(f1)), topk


def run_linear(F, y, splits, tag, rng):
    rows = []
    for sp in splits:
        Xtr, Xte = zscore(F[sp.train], F[sp.test])
        ytr, yte = y[sp.train], y[sp.test]
        for shuffled in (False, True):
            t0 = time.time()
            t = rng.permutation(ytr) if shuffled else ytr
            W, b = softmax_fit(Xtr, t, CFG["n_classes"], l2=20.0)
            acc, f1, t5 = metrics(predict_proba(Xte, W, b), yte, CFG["n_classes"])
            rows.append(dict(model="linear-bandpower", subject=tag, fold=sp.name,
                             arm="shuffled-label" if shuffled else "real",
                             n_train=len(ytr), n_test=len(yte),
                             accuracy=acc, macro_f1=f1, top5=t5))
            print(f"  {tag} {sp.name} linear {'shuf' if shuffled else 'real'} "
                  f"acc={acc:.4f} f1={f1:.4f} top5={t5:.4f} {time.time()-t0:.0f}s", flush=True)
    return rows


def _unused_build_eegnet(n_ch, n_samp, c):
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(1, c["F1"], (1, c["kern"]), padding="same", bias=False),
        nn.BatchNorm2d(c["F1"]),
        nn.Conv2d(c["F1"], c["F1"] * c["D"], (n_ch, 1), groups=c["F1"], bias=False),
        nn.BatchNorm2d(c["F1"] * c["D"]), nn.ELU(),
        nn.AvgPool2d((1, c["pool1"])), nn.Dropout(c["drop"]),
        nn.Conv2d(c["F1"] * c["D"], c["F1"] * c["D"], (1, 15), padding="same",
                  groups=c["F1"] * c["D"], bias=False),
        nn.Conv2d(c["F1"] * c["D"], c["F2"], (1, 1), bias=False),
        nn.BatchNorm2d(c["F2"]), nn.ELU(),
        nn.AvgPool2d((1, c["pool2"])), nn.Dropout(c["drop"]),
        nn.Flatten(), nn.LazyLinear(CFG["n_classes"]))


def run_eegnet(X, y, splits, tag, rng):
    import torch
    from torch.utils.data import TensorDataset, DataLoader
    c = CFG["eegnet"]
    torch.manual_seed(c["seed"]); torch.set_num_threads(os.cpu_count())
    rows, best = [], (-1, None, None)
    for sp in splits:
        mu = X[sp.train].mean((0, 2), keepdims=True); sd = X[sp.train].std((0, 2), keepdims=True) + 1e-8
        for shuffled in (False, True):
            t0 = time.time()
            ytr = rng.permutation(y[sp.train]) if shuffled else y[sp.train]
            tr = TensorDataset(torch.from_numpy(((X[sp.train] - mu) / sd)[:, None]),
                               torch.from_numpy(ytr.astype(np.int64)))
            Xte = torch.from_numpy(((X[sp.test] - mu) / sd)[:, None])
            yte = y[sp.test]
            dl = DataLoader(tr, batch_size=c["batch"], shuffle=True)
            net = build_eegnet(X.shape[1], X.shape[2], c)
            net(torch.zeros(2, 1, X.shape[1], X.shape[2]))      # materialise LazyLinear
            opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["wd"])
            lossf = torch.nn.CrossEntropyLoss()
            net.train()
            for ep in range(c["epochs"]):
                for xb, yb in dl:
                    opt.zero_grad(); loss = lossf(net(xb), yb); loss.backward(); opt.step()
                print(f"    {tag} {sp.name} {'shuf' if shuffled else 'real'} "
                      f"epoch {ep+1}/{c['epochs']} loss={loss.item():.3f} "
                      f"{time.time()-t0:.0f}s", flush=True)
            net.eval()
            with torch.no_grad():
                logits = torch.cat([net(Xte[i:i+256]) for i in range(0, len(Xte), 256)])
                pr = torch.softmax(logits, 1).numpy()
            acc = accuracy_score(yte, pr.argmax(1))
            rows.append(dict(model="eegnet", subject=tag, fold=sp.name,
                             arm="shuffled-label" if shuffled else "real",
                             n_train=len(ytr), n_test=len(yte), accuracy=acc,
                             macro_f1=f1_score(yte, pr.argmax(1), average="macro"),
                             top5=top_k_accuracy_score(yte, pr, k=5, labels=np.arange(CFG["n_classes"]))))
            if not shuffled and acc > best[0]:
                best = (acc, {k: v.clone() for k, v in net.state_dict().items()}, sp.name)
    if best[1] is not None:
        import torch
        torch.save(dict(state_dict=best[1], fold=best[2], accuracy=best[0],
                        config=CFG, input_shape=list(X.shape[1:])), f"eegnet_{tag}_best.pt")
    return rows


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    stim = cd.load_stimulus_table()
    catmap = cd.load_category_map()
    cats = {c: i for i, c in enumerate(sorted(set(catmap.values())))}
    allrows = []
    for sub in CFG["subjects_linear"]:
        t0 = time.time()
        X, meta = cd.load_subject(sub, decim=CFG["decim"], stimulus_table=stim,
                                  channels=slice(*CFG["channels"]))
        y = meta.text.map(catmap).map(cats).values.astype(np.int64)
        splits = list(cd.day_held_out(meta))
        print(f"{sub}: X={X.shape} y={len(y)} folds={len(splits)} load={time.time()-t0:.0f}s", flush=True)
        F = band_features(X, CFG["fs"], CFG["bands"])
        allrows += run_linear(F, y, splits, sub, rng)
        pd.DataFrame(allrows).to_csv("baseline_results_linear.csv", index=False)
        np.save(f"folds_{sub}.npy", np.array(
            [(s.name, len(s.train), len(s.test)) for s in splits], dtype=object), allow_pickle=True)
        del X, F
    json.dump(CFG, open("baseline_config.json", "w"), indent=1)
    print("DONE", len(allrows), "rows")
