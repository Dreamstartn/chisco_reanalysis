"""Compact EEGNet on the 39-way semantic-category task, day-held-out, sub-01.

Kept free of scipy/sklearn: importing them alongside torch triggers a delay-loaded
DLL conflict on this Windows host (VC_DELAYLOAD_PROC_NOT_FOUND). Metrics are numpy.
"""
import os, json, sys, time
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.getcwd())
import chisco_data as cd

C = dict(decim=4, n_classes=39, F1=8, D=2, F2=16, kern=63, pool1=4, pool2=8,
         drop=0.25, lr=1e-3, wd=0.01, batch=64, epochs=6, seed=42, subject="sub-01")


def metrics(prob, y, k=5):
    pred = prob.argmax(1)
    acc = float((pred == y).mean())
    f1 = []
    for c in range(C["n_classes"]):
        tp = float(((pred == c) & (y == c)).sum()); fp = float(((pred == c) & (y != c)).sum())
        fn = float(((pred != c) & (y == c)).sum())
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    topk = float(np.mean([y[i] in np.argsort(-prob[i])[:k] for i in range(len(y))]))
    return acc, float(np.mean(f1)), topk


def build(n_ch):
    return nn.Sequential(
        nn.Conv2d(1, C["F1"], (1, C["kern"]), padding="same", bias=False), nn.BatchNorm2d(C["F1"]),
        nn.Conv2d(C["F1"], C["F1"] * C["D"], (n_ch, 1), groups=C["F1"], bias=False),
        nn.BatchNorm2d(C["F1"] * C["D"]), nn.ELU(), nn.AvgPool2d((1, C["pool1"])), nn.Dropout(C["drop"]),
        nn.Conv2d(C["F1"] * C["D"], C["F1"] * C["D"], (1, 15), padding="same",
                  groups=C["F1"] * C["D"], bias=False),
        nn.Conv2d(C["F1"] * C["D"], C["F2"], (1, 1), bias=False), nn.BatchNorm2d(C["F2"]), nn.ELU(),
        nn.AvgPool2d((1, C["pool2"])), nn.Dropout(C["drop"]), nn.Flatten(),
        nn.LazyLinear(C["n_classes"]))


if __name__ == "__main__":
    torch.manual_seed(C["seed"]); torch.set_num_threads(5)
    rng = np.random.default_rng(0)
    sub = C["subject"]
    X, meta = cd.load_subject(sub, decim=C["decim"], channels=slice(0, 122))
    catmap = cd.load_category_map()
    cats = {c: i for i, c in enumerate(sorted(set(catmap.values())))}
    y = meta.text.map(catmap).map(cats).values.astype(np.int64)
    mode = sys.argv[1] if len(sys.argv) > 1 else "day"
    splits = ([cd.interleaved_index_split(meta)] if mode == "interleaved"
              else list(cd.day_held_out(meta)))
    print(f"{sub}: X={X.shape} mode={mode} folds={len(splits)}", flush=True)
    rows, best = [], (-1, None, None)
    for sp in splits:
        mu = X[sp.train].mean((0, 2), keepdims=True); sd = X[sp.train].std((0, 2), keepdims=True) + 1e-8
        Xte = torch.from_numpy(((X[sp.test] - mu) / sd)[:, None]); yte = y[sp.test]
        for shuffled in (False, True):
            t0 = time.time()
            ytr = rng.permutation(y[sp.train]) if shuffled else y[sp.train]
            dl = DataLoader(TensorDataset(torch.from_numpy(((X[sp.train] - mu) / sd)[:, None]),
                                          torch.from_numpy(ytr)), batch_size=C["batch"], shuffle=True)
            net = build(X.shape[1]); net(torch.zeros(2, 1, X.shape[1], X.shape[2]))
            opt = torch.optim.AdamW(net.parameters(), lr=C["lr"], weight_decay=C["wd"])
            lf = nn.CrossEntropyLoss(); net.train()
            for ep in range(C["epochs"]):
                tot = 0.0
                for xb, yb in dl:
                    opt.zero_grad(); loss = lf(net(xb), yb); loss.backward(); opt.step()
                    tot += float(loss) * len(xb)
                print(f"  {sp.name} {'shuf' if shuffled else 'real'} epoch {ep+1}/{C['epochs']} "
                      f"loss={tot/len(ytr):.3f} {time.time()-t0:.0f}s", flush=True)
            net.eval()
            with torch.no_grad():
                lg = torch.cat([net(Xte[i:i + 256]) for i in range(0, len(Xte), 256)])
                prob = torch.softmax(lg, 1).numpy()
            acc, f1, t5 = metrics(prob, yte)
            rows.append(dict(model="eegnet", subject=sub, fold=sp.name,
                             arm="shuffled-label" if shuffled else "real",
                             n_train=len(ytr), n_test=len(yte), accuracy=acc, macro_f1=f1, top5=t5))
            print(f"  -> {sp.name} {'shuf' if shuffled else 'real'} acc={acc:.4f} f1={f1:.4f}", flush=True)
            pd.DataFrame(rows).assign(split_mode=mode).to_csv(
                f"baseline_results_eegnet_{mode}.csv", index=False)
            if not shuffled and acc > best[0]:
                best = (acc, {k: v.clone() for k, v in net.state_dict().items()}, sp.name)
    torch.save(dict(state_dict=best[1], fold=best[2], accuracy=best[0], config=C,
                    input_shape=list(X.shape[1:]), categories=cats), f"eegnet_{sub}_best.pt")
    json.dump(C, open("baseline_config.json", "w"), indent=1)
    print("DONE")
