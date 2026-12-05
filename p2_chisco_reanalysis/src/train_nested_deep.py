"""Nested deep-model test: does capacity find anything beyond the reading cue?

Every conclusion so far rests on linear features (<40 Hz band power + time-binned RMS).
This runs EEGNet on the RAW 125 Hz, 122-channel epochs, keeping the nested design that
the linear tests established:

  arms     read only | imagined only | read + imagined (paired) | read + imagined (MISpaired)
  targets  length (short <=7 chars vs long >=11)  — linear: +4.95 pp, a positive control
           category9 (9 categories with >=150 matched trials in every subject) — linear: ~0
  folds    day-held-out, per subject
  control  shuffled labels in every cell

The two-phase arms use a two-branch EEGNet: one branch per phase, features concatenated
before the linear head. The mispaired arm permutes the imagined branch across trials, so
it has identical capacity and only the trial correspondence is destroyed. The headline
statistic is paired minus mispaired.

Usage: python3 train_nested_deep.py <raw125.npz> <meta.csv> <out.csv> [epochs] [subjects]
"""
import csv, os, sys, time
import numpy as np
import torch
import torch.nn as nn

CFG = dict(F1=8, D=2, F2=16, kern=63, pool1=4, pool2=8, drop=0.25,
           lr=1e-3, wd=0.01, batch=64, epochs=6, seed=42)
ARMS = ["read only", "imagined only", "read + imagined", "read + mismatched imagined"]


class Branch(nn.Module):
    """EEGNet feature extractor for one phase."""
    def __init__(self, n_ch):
        super().__init__()
        F1, D, F2 = CFG["F1"], CFG["D"], CFG["F2"]
        self.net = nn.Sequential(
            nn.Conv2d(1, F1, (1, CFG["kern"]), padding="same", bias=False), nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D), nn.ELU(), nn.AvgPool2d((1, CFG["pool1"])), nn.Dropout(CFG["drop"]),
            nn.Conv2d(F1 * D, F1 * D, (1, 15), padding="same", groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False), nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, CFG["pool2"])), nn.Dropout(CFG["drop"]), nn.Flatten())

    def forward(self, x):
        return self.net(x)


class Model(nn.Module):
    def __init__(self, n_ch, n_out, two_branch):
        super().__init__()
        self.b1 = Branch(n_ch)
        self.b2 = Branch(n_ch) if two_branch else None
        self.head = nn.LazyLinear(n_out)

    def forward(self, x1, x2=None):
        h = self.b1(x1) if self.b2 is None else torch.cat([self.b1(x1), self.b2(x2)], dim=1)
        return self.head(h)


def zstats(A):
    a = A.astype(np.float32)
    return a.mean((0, 2), keepdims=True), a.std((0, 2), keepdims=True) + 1e-8


def batches(n, bs, shuffle, rng):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def fit_eval(A_tr, B_tr, y_tr, A_te, B_te, y_te, n_out, dev, tag, rng):
    two = B_tr is not None
    muA, sdA = zstats(A_tr)
    if two:
        muB, sdB = zstats(B_tr)
    model = Model(A_tr.shape[1], n_out, two).to(dev)
    with torch.no_grad():   # materialise LazyLinear
        d1 = torch.zeros(2, 1, A_tr.shape[1], A_tr.shape[2], device=dev)
        model(d1, d1 if two else None)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"])
    lf = nn.CrossEntropyLoss()
    t0 = time.time()
    model.train()
    for ep in range(CFG["epochs"]):
        for bi in batches(len(y_tr), CFG["batch"], True, rng):
            xa = torch.from_numpy(((A_tr[bi].astype(np.float32) - muA) / sdA)[:, None]).to(dev)
            xb = (torch.from_numpy(((B_tr[bi].astype(np.float32) - muB) / sdB)[:, None]).to(dev)
                  if two else None)
            yb = torch.from_numpy(y_tr[bi]).to(dev)
            opt.zero_grad(); lf(model(xa, xb), yb).backward(); opt.step()
    model.eval(); preds = []
    with torch.no_grad():
        for bi in batches(len(y_te), 256, False, rng):
            xa = torch.from_numpy(((A_te[bi].astype(np.float32) - muA) / sdA)[:, None]).to(dev)
            xb = (torch.from_numpy(((B_te[bi].astype(np.float32) - muB) / sdB)[:, None]).to(dev)
                  if two else None)
            preds.append(model(xa, xb).argmax(1).cpu().numpy())
    pred = np.concatenate(preds)
    bal = float(np.mean([(pred[y_te == c] == c).mean() for c in range(n_out) if (y_te == c).any()]))
    print(f"    {tag} bal={bal:.4f} acc={(pred == y_te).mean():.4f} {time.time()-t0:.0f}s", flush=True)
    return bal, float((pred == y_te).mean())


if __name__ == "__main__":
    npz_path, meta_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    CFG["epochs"] = int(sys.argv[4]) if len(sys.argv) > 4 else CFG["epochs"]
    subjects = sys.argv[5].split(",") if len(sys.argv) > 5 else ["sub-01", "sub-02", "sub-03"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(CFG["seed"])
    print(f"device={dev} epochs={CFG['epochs']} subjects={subjects}", flush=True)
    if dev == "cuda":
        print(torch.cuda.get_device_name(0), flush=True)

    # per-subject .npy files (the provider caps a single staged input at 1 GB)
    PHASE = {s: {"read": f"rd_{s}.npy", "imag": f"im_{s}.npy"} for s in subjects}
    subj, cat, day, nch = [], [], [], []
    with open(meta_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            subj.append(row["subject"]); cat.append(int(float(row["category"])))
            day.append(int(row["day"])); nch.append(int(row["n_chars"]))
    subj = np.array(subj); cat = np.array(cat); day = np.array(day); nch = np.array(nch)

    rows = []
    for sub in subjects:
        m = np.where(subj == sub)[0]
        c_s, d_s, n_s = cat[m], day[m], nch[m]
        READ = np.load(PHASE[sub]["read"], mmap_mode="r")
        IMAG = np.load(PHASE[sub]["imag"], mmap_mode="r")
        assert len(READ) == len(IMAG) == len(m), (READ.shape, IMAG.shape, len(m))
        print(f"{sub}: read={READ.shape} imagined={IMAG.shape}", flush=True)
        cats9 = sorted([c for c in np.unique(c_s) if (c_s == c).sum() >= 150])[:9]
        targets = {
            "length": (((n_s <= 7) | (n_s >= 11)), (n_s >= 11).astype(np.int64), 2),
            "category9": (np.isin(c_s, cats9),
                          np.array([cats9.index(c) if c in cats9 else -1 for c in c_s],
                                   dtype=np.int64), len(cats9)),
        }
        for tname, (keep, y, n_out) in targets.items():
            for d in sorted(np.unique(d_s)):
                tr_l = np.where(keep & (d_s != d))[0]; te_l = np.where(keep & (d_s == d))[0]
                if len(te_l) < 20:
                    continue
                tr, te = tr_l, te_l        # per-subject arrays use local indices
                ytr, yte = y[tr_l], y[te_l]
                rng = np.random.default_rng(abs(hash((sub, tname, int(d)))) % (2 ** 31))
                ptr, pte = rng.permutation(len(tr)), rng.permutation(len(te))
                for arm in ARMS:
                    if arm == "read only":
                        A = (READ[tr], None, READ[te], None)
                    elif arm == "imagined only":
                        A = (IMAG[tr], None, IMAG[te], None)
                    elif arm == "read + imagined":
                        A = (READ[tr], IMAG[tr], READ[te], IMAG[te])
                    else:
                        A = (READ[tr], IMAG[tr][ptr], READ[te], IMAG[te][pte])
                    for shuffled in (False, True):
                        yy = rng.permutation(ytr) if shuffled else ytr
                        bal, acc = fit_eval(A[0], A[1], yy, A[2], A[3], yte, n_out, dev,
                                            f"{sub} {tname} day-{d} {arm} "
                                            f"{'shuf' if shuffled else 'real'}", rng)
                        rows.append(dict(subject=sub, target=tname, n_classes=n_out, fold=int(d),
                                         arm=arm, labels="shuffled" if shuffled else "real",
                                         n_train=len(tr), n_test=len(te),
                                         balanced_accuracy=bal, accuracy=acc))
                        with open(out_path, "w", newline="", encoding="utf-8") as fh:
                            wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                            wr.writeheader(); wr.writerows(rows)
    print("DONE", len(rows), flush=True)
