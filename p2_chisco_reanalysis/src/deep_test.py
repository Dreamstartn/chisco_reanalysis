"""Capacity test: does a deep model find what the linear spectral features missed?

Everything concluded so far rests on <40 Hz band power plus time-binned RMS. This runs
EEGNet on the raw (125 Hz, 122-channel) imagined epochs for the two targets that
matter, under the same day-held-out folds and with a shuffled-label control in every
cell:

  length    short (<=7 chars) vs long (>=11)  — linear gives +4.95 pp, so this doubles
                                                as a positive control for the deep path
  category  the 9 categories with >=150 matched trials in every subject — linear gives
                                                +0.9 pp, i.e. nothing

A null here means the negative result holds across model classes, not just across
features. A positive on category would reopen the question.

torch only — no scipy/sklearn in this process (they crash this host).
Usage: python3 deep_test.py <raw125.npz> <meta.csv> <out.csv> [subject] [phase]
"""
import csv, os, sys, time
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

CFG = dict(F1=8, D=2, F2=16, kern=63, pool1=4, pool2=8, drop=0.25,
           lr=1e-3, wd=0.01, batch=64, epochs=6, seed=42, threads=6)


def build(n_ch, n_out):
    return nn.Sequential(
        nn.Conv2d(1, CFG["F1"], (1, CFG["kern"]), padding="same", bias=False),
        nn.BatchNorm2d(CFG["F1"]),
        nn.Conv2d(CFG["F1"], CFG["F1"] * CFG["D"], (n_ch, 1), groups=CFG["F1"], bias=False),
        nn.BatchNorm2d(CFG["F1"] * CFG["D"]), nn.ELU(),
        nn.AvgPool2d((1, CFG["pool1"])), nn.Dropout(CFG["drop"]),
        nn.Conv2d(CFG["F1"] * CFG["D"], CFG["F1"] * CFG["D"], (1, 15), padding="same",
                  groups=CFG["F1"] * CFG["D"], bias=False),
        nn.Conv2d(CFG["F1"] * CFG["D"], CFG["F2"], (1, 1), bias=False),
        nn.BatchNorm2d(CFG["F2"]), nn.ELU(),
        nn.AvgPool2d((1, CFG["pool2"])), nn.Dropout(CFG["drop"]),
        nn.Flatten(), nn.LazyLinear(n_out))


def fit_eval(Xtr, ytr, Xte, yte, n_out, tag):
    mu = Xtr.mean((0, 2), keepdims=True); sd = Xtr.std((0, 2), keepdims=True) + 1e-8
    dl = DataLoader(TensorDataset(torch.from_numpy(((Xtr - mu) / sd)[:, None]),
                                  torch.from_numpy(ytr)), batch_size=CFG["batch"], shuffle=True)
    Xte_t = torch.from_numpy(((Xte - mu) / sd)[:, None])
    net = build(Xtr.shape[1], n_out); net(torch.zeros(2, 1, Xtr.shape[1], Xtr.shape[2]))
    opt = torch.optim.AdamW(net.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"])
    lf = nn.CrossEntropyLoss(); net.train()
    t0 = time.time()
    for ep in range(CFG["epochs"]):
        for xb, yb in dl:
            opt.zero_grad(); lf(net(xb), yb).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        logits = torch.cat([net(Xte_t[i:i + 256]) for i in range(0, len(Xte_t), 256)])
    pred = logits.argmax(1).numpy()
    bal = float(np.mean([(pred[yte == c] == c).mean() for c in range(n_out) if (yte == c).any()]))
    print(f"    {tag} bal={bal:.4f} acc={(pred==yte).mean():.4f} {time.time()-t0:.0f}s", flush=True)
    return bal, float((pred == yte).mean())


if __name__ == "__main__":
    npz_path, meta_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    subject = sys.argv[4] if len(sys.argv) > 4 else "sub-01"
    phase = sys.argv[5] if len(sys.argv) > 5 else "imagined"
    torch.manual_seed(CFG["seed"]); torch.set_num_threads(CFG["threads"])
    rng = np.random.default_rng(0)

    z = np.load(npz_path); X_all = z[phase]
    subj, cat, day, nch = [], [], [], []
    with open(meta_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            subj.append(row["subject"]); cat.append(int(float(row["category"])))
            day.append(int(row["day"])); nch.append(int(row["n_chars"]))
    subj = np.array(subj); cat = np.array(cat); day = np.array(day); nch = np.array(nch)
    m = subj == subject
    X = X_all[m].astype(np.float32); cat, day, nch = cat[m], day[m], nch[m]
    del z, X_all
    print(f"{subject} {phase}: X={X.shape}", flush=True)

    cats9 = sorted([c for c in np.unique(cat) if (cat == c).sum() >= 150])[:9]
    targets = {
        "length": (((nch <= 7) | (nch >= 11)), (nch >= 11).astype(np.int64), 2),
        "category9": (np.isin(cat, cats9),
                      np.array([cats9.index(c) if c in cats9 else -1 for c in cat], dtype=np.int64),
                      len(cats9)),
    }
    rows = []
    for tname, (keep, y, n_out) in targets.items():
        for d in sorted(np.unique(day)):
            tr = np.where(keep & (day != d))[0]; te = np.where(keep & (day == d))[0]
            if len(te) < 20:
                continue
            for shuffled in (False, True):
                ytr = rng.permutation(y[tr]) if shuffled else y[tr]
                bal, acc = fit_eval(X[tr], ytr, X[te], y[te], n_out,
                                    f"{tname} day-{d} {'shuf' if shuffled else 'real'}")
                rows.append(dict(subject=subject, phase=phase, target=tname, n_classes=n_out,
                                 fold=int(d), labels="shuffled" if shuffled else "real",
                                 n_train=len(tr), n_test=len(te),
                                 balanced_accuracy=bal, accuracy=acc))
            with open(out_path, "w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                wr.writeheader(); wr.writerows(rows)
    print("DONE", len(rows), flush=True)
