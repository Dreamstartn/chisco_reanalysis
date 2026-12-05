"""P2 revision, reviewer comment 3: the 2x2 protocol factorial (split x selection) for the compact EEGNet, repeated over
5 seeds (seed also re-draws the selection/report half-split and the shuffled-label permutation), sub-01, 125 Hz.
Training, selection and control exactly as repro_protocol.py (AdamW 1e-3/0.01, batch 64, 10 epochs, normalisation from a
training subsample, purge of repeated sentences, shuffled control = permuted labels). One task = (seed, cell, fold, labels).
Writes one JSON per task to ./res/ ; usage: python p2r_factorial_hpc.py <n_workers> <threads_per_worker>"""
import os, sys, csv, json, time, itertools, numpy as np
from multiprocessing import get_context
X = None; META = None
def load():
    global X, META
    X = np.load("repro_sub-01_X125.npy", mmap_mode="r")
    with open("repro_sub-01_meta.csv", newline="", encoding="utf-8") as fh: rows = list(csv.DictReader(fh))
    META = dict(day=np.array([int(r["day"]) for r in rows]), text=np.array([r["text"] for r in rows], dtype=object),
                y=np.array([int(r["category"]) for r in rows], dtype=np.int64), idx=np.array([int(r["index_in_subject"]) for r in rows]))
def splits():
    # one training per split; the selection factor (max-over-epochs vs honest half-split) is applied afterwards to the
    # stored per-epoch predictions, so both selection cells share the same trained network (paired comparison)
    idx = META["idx"]; out = [("interleaved", np.where(idx % 5 != 1)[0], np.where(idx % 5 == 1)[0])]
    for d in sorted(set(META["day"].tolist())):
        out.append((f"day-{d}", np.where(META["day"] != d)[0], np.where(META["day"] == d)[0]))
    return out
def purge(tr, te):
    seen = set(META["text"][te].tolist()); return tr[np.array([t not in seen for t in META["text"][tr]])]
def task(args):
    seed, k, labels, threads = args
    import torch, torch.nn as nn
    torch.set_num_threads(threads)
    if X is None: load()
    fold, tr, ev = splits()[k]; tr = purge(tr, ev)
    y = META["y"] if labels == "real" else np.random.default_rng([seed, k, 99]).permutation(META["y"])
    torch.manual_seed(seed); np.random.seed(seed)
    F1, D, F2, kern, n_ch = 8, 2, 16, 63, X.shape[1]
    net = nn.Sequential(nn.Conv2d(1, F1, (1, kern), padding="same", bias=False), nn.BatchNorm2d(F1),
        nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(0.25),
        nn.Conv2d(F1 * D, F1 * D, (1, 15), padding="same", groups=F1 * D, bias=False), nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
        nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(0.25), nn.Flatten(), nn.LazyLinear(39))
    sub = tr[:: max(1, len(tr) // 500)]; xs = np.asarray(X[sub], np.float32)
    mu = xs.mean((0, 2), keepdims=True); sd = xs.std((0, 2), keepdims=True) + 1e-6
    with torch.no_grad(): net(torch.zeros(2, 1, n_ch, X.shape[2]))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01); lossf = nn.CrossEntropyLoss()
    def batches(ix, shuffle):
        o = np.random.permutation(ix) if shuffle else ix
        for i in range(0, len(o), 64):
            b = np.sort(o[i:i + 64]); yield torch.from_numpy((np.asarray(X[b], np.float32) - mu) / sd).unsqueeze(1), torch.from_numpy(y[b]).long()
    @torch.no_grad()
    def predict(ix):
        net.eval(); out = []
        for xb, yb in batches(ix, False): out.append(net(xb).argmax(1).numpy().astype(np.int8))
        return np.concatenate(out)
    t0 = time.time(); P = []
    for ep in range(10):
        net.train()
        for xb, yb in batches(tr, True): opt.zero_grad(); lossf(net(xb), yb).backward(); opt.step()
        P.append(predict(ev)); print(f"  s{seed} k{k} {labels} ep{ep+1} acc={np.mean(P[-1] == y[ev]):.4f} t={time.time()-t0:.0f}s", flush=True)
    os.makedirs("res", exist_ok=True)
    np.savez(f"res/s{seed}_k{k}_{labels}.tmp.npz", pred=np.stack(P), ev=ev, y=y[ev], n_train=len(tr), wall_s=time.time() - t0)
    os.replace(f"res/s{seed}_k{k}_{labels}.tmp.npz", f"res/s{seed}_k{k}_{labels}.npz")
    return fold
if __name__ == "__main__":
    nw, th = int(sys.argv[1]), int(sys.argv[2]); load(); K = len(splits())
    todo = [(s, k, l, th) for s in [int(v) for v in os.environ.get('P2R_SEEDS', '42,1,2').split(',')] for k in range(K) for l in ("real", "shuffled") if not os.path.exists(f"res/s{s}_k{k}_{l}.npz")]
    sh, nsh = [int(v) for v in os.environ.get("P2R_SHARD", "0/1").split("/")]
    todo = todo[sh::nsh]; print("tasks", len(todo), flush=True)
    for t in todo: task(t)
    print("ALL DONE", flush=True)
