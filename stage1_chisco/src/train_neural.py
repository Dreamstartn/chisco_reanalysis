"""train_neural.py - one neural training for Stage 1 (numpy + torch only; no pandas / sklearn).

mode 'val' (Checkpoint 3): train on the training sessions, early-stop on the validation session and
report validation metrics. The test session's EEG is never read: every array access goes through
`Guard`, which raises if a test-session row is requested. Test-set evaluation (mode 'test') is locked
until config/prereg.yaml exists and is added at Checkpoint 4.

Data layout (<data_dir>):  X_<sub>.npy  float32 (n, 122, 826), rows in (run, epoch) order
                           runstats_<sub>.npz  per-run per-channel sum, sum of squares, sample count
Meta CSV columns: subject, session, run, epoch, pos, category, nchar, text  (same row order as X).
"""
import argparse, csv, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(_HERE, "models"), _HERE]      # repo layout or flat cluster bundle
import nets

K_CLASSES = 39
BATCH, WD, TAU = 64, 0.01, 0.1


# ----------------------------------------------------------------------------- data
def load_meta(path, subject):
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["subject"] == subject]
    g = lambda k, t: np.array([t(r[k]) for r in rows])
    return dict(session=g("session", int), run=g("run", int), category=g("category", int),
                text=np.array([r["text"] for r in rows], dtype=object))


def make_fold(meta, test_session):
    S = sorted(set(meta["session"].tolist())); i = S.index(test_session); val_session = S[(i + 1) % len(S)]
    ses = meta["session"]; test_txt = set(meta["text"][ses == test_session].tolist())
    keep = np.array([t not in test_txt for t in meta["text"]])
    tr = np.where((ses != test_session) & (ses != val_session) & keep)[0]
    va = np.where((ses == val_session) & keep)[0]
    te = np.where(ses == test_session)[0]
    assert not set(meta["run"][tr]) & set(meta["run"][va]) and not set(meta["run"][np.r_[tr, va]]) & set(meta["run"][te])
    assert not set(meta["text"][np.r_[tr, va]].tolist()) & test_txt
    return tr, va, te, val_session


class Guard:
    """Array access that refuses test-session rows."""
    def __init__(self, X, forbidden):
        self.X, self.forbidden = X, np.zeros(len(X), bool); self.forbidden[forbidden] = True
    def __call__(self, idx):
        assert not self.forbidden[idx].any(), "attempt to read a test-session row"
        return np.asarray(self.X[idx], dtype=np.float32)


def channel_stats(stats, runs):
    m = np.isin(stats["runs"], runs); n = stats["n"][m].sum()
    mean = stats["s"][m].sum(0) / n; var = stats["s2"][m].sum(0) / n - mean ** 2
    return mean.astype(np.float32)[None, :, None], np.sqrt(var).astype(np.float32)[None, :, None]


# ----------------------------------------------------------------------------- text space (Task B)
class TextSpace:
    """PCA (95% variance) of the frozen sentence embeddings, fitted on training sentences, then L2 norm."""
    def __init__(self, emb_dir):
        texts = [r["text"] for r in csv.DictReader(open(os.path.join(emb_dir, "unique_sentences.csv"), encoding="utf-8"))]
        E = np.load(os.path.join(emb_dir, "labse_unique.npy")).astype(np.float64)
        self.emb = dict(zip(texts, E))
    def fit(self, texts):
        E = np.stack([self.emb[t] for t in sorted(set(texts))]); self.mu = E.mean(0)
        # torch.linalg.svd, not np.linalg.svd: on this host numpy's LAPACK needs the conda
        # Library\\bin on PATH, and putting it there breaks torch (shm.dll, WinError 127).
        # torch ships its own LAPACK. Right singular vectors are unique up to sign, and a sign
        # flip in the target basis is absorbed by training, so this is equivalent.
        _sv, _Vt = torch.linalg.svd(torch.from_numpy(E - self.mu), full_matrices=False)[1:]
        sv, Vt = _sv.numpy(), _Vt.numpy()
        ratio = np.cumsum(sv ** 2) / np.sum(sv ** 2); k = int(np.searchsorted(ratio, 0.95, side="right") + 1)
        self.W = Vt[:k].T; self.k = k; return self
    def transform(self, texts):
        # torch matmul, not numpy: numpy's BLAS is missing a delay-loaded procedure on this
        # host (0xC06D007F) and torch ships its own. Identical arithmetic in float64.
        Z = (torch.from_numpy(np.stack([self.emb[t] for t in texts]) - self.mu)
             @ torch.from_numpy(np.ascontiguousarray(self.W))).numpy()
        return (Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


# ----------------------------------------------------------------------------- metrics
def balanced_accuracy(y, pred):
    return float(np.mean([(pred[y == k] == k).mean() for k in np.unique(y)]))


def retrieval(P, texts, space):
    cand = sorted(set(texts)); idx = {t: i for i, t in enumerate(cand)}
    C = space.transform(cand); Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
    S = (torch.from_numpy(np.ascontiguousarray(Pn)) @ torch.from_numpy(np.ascontiguousarray(C.T))).numpy()
    ti = np.array([idx[t] for t in texts]); true = S[np.arange(len(ti)), ti]
    rank = (S > true[:, None]).sum(1) + 1; N = len(cand)
    return dict(nra=float(((N - rank) / (N - 1)).mean()), top10=float((rank <= 10).mean()),
                top1=float((rank == 1).mean()), median_rank=float(np.median(rank)), n_cand=N)


def loss_B(pred, target):
    p = F.normalize(pred, dim=1)
    cos = 1 - (p * target).sum(1).mean()
    logits = p @ target.T / TAU
    same = (target @ target.T) > 0.9999          # identical sentences in the batch are not negatives
    logits = logits.masked_fill(same & ~torch.eye(len(p), dtype=torch.bool), -1e9)
    return cos + F.cross_entropy(logits, torch.arange(len(p)))


# ----------------------------------------------------------------------------- one training
def run(a):
    if a.mode not in ("val", "test"):
        raise SystemExit("mode must be 'val' or 'test'")
    if a.mode == "test" and not os.path.exists(a.prereg):
        raise SystemExit(f"test-set evaluation needs the registered {a.prereg} (Checkpoint 3)")
    tag = f"{a.subject}_{a.model}_{a.task}_f{a.fold}_lr{a.lr:g}_s{a.seed}" + ("_test" if a.mode == "test" else "")
    out = os.path.join(a.out_dir, tag + ".json")
    if os.path.exists(out):
        print("exists", tag); return
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    meta = load_meta(a.meta, a.subject)
    Xmm = np.load(os.path.join(a.data_dir, f"X_{a.subject}.npy"), mmap_mode="r"); assert len(Xmm) == len(meta["run"])
    tr, va, te, val_session = make_fold(meta, a.fold)
    if a.limit:                                   # smoke tests only
        tr = np.sort(rng.choice(tr, min(a.limit, len(tr)), replace=False)); va = va[: a.limit]
    fit_idx = np.r_[tr, va] if a.mode == "test" else tr    # test mode refits on train+validation
    X = Guard(Xmm, [] if a.mode == "test" else te)   # in val mode every read of a test row raises
    mean, std = channel_stats(np.load(os.path.join(a.data_dir, f"runstats_{a.subject}.npz")), np.unique(meta["run"][fit_idx]))
    get = lambda idx: torch.from_numpy((X(idx) - mean) / std)

    if a.task == "A":
        y = meta["category"]; cnt = np.bincount(y[fit_idx], minlength=K_CLASSES).astype(np.float64)
        w = torch.tensor(len(fit_idx) / (np.count_nonzero(cnt) * np.maximum(cnt, 1)), dtype=torch.float32)
        n_out = K_CLASSES; target = torch.from_numpy(y)
        loss_fn = lambda out_, idx: F.cross_entropy(out_, target[idx], weight=w)
    else:
        space = TextSpace(a.emb_dir).fit(meta["text"][fit_idx].tolist()); n_out = space.k
        T = np.zeros((len(meta["text"]), n_out), np.float32); use = np.r_[tr, va, te] if a.mode == "test" else np.r_[tr, va]
        T[use] = space.transform(meta["text"][use].tolist()); target = torch.from_numpy(T)
        loss_fn = lambda out_, idx: loss_B(out_, target[idx])

    model = nets.build(a.model, n_out); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=WD)
    best = dict(loss=np.inf, epoch=-1); curves = []; t_start = time.time(); state = None
    for ep in range(a.max_epochs):
        model.train(); perm = rng.permutation(fit_idx); tl = []; t0 = time.time()
        for i in range(0, len(perm), BATCH):
            b = np.sort(perm[i:i + BATCH])
            if len(b) < 8: continue
            opt.zero_grad(); loss = loss_fn(model(get(b)), b); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); model.apply_constraints()
            tl.append(loss.item())
        model.eval(); outs = []; vl = []
        with torch.no_grad():
            for i in range(0, len(va), BATCH):
                b = va[i:i + BATCH]; o = model(get(b)); outs.append(o)
                if len(b) > 1: vl.append(loss_fn(o, b).item() * len(b))
        O = torch.cat(outs).numpy(); val_loss = float(np.sum(vl) / len(va))
        if a.task == "A":
            m = dict(bal_acc=balanced_accuracy(meta["category"][va], O.argmax(1)))
        else:
            m = retrieval(O, meta["text"][va].tolist(), space)
        row = dict(epoch=ep, train_loss=float(np.mean(tl)), val_loss=val_loss, sec=round(time.time() - t0, 1), **m)
        curves.append(row)
        if a.fixed_epochs >= 0:
            # Test mode refits on train+validation, so the validation loss is IN-SAMPLE and
            # early stopping cannot fire: the loss keeps falling, best_epoch keeps advancing,
            # and the run reaches max_epochs with the most overfit checkpoint selected. The
            # stopping epoch is instead the one frozen at Checkpoint 3 (best_epoch of the
            # validation sweep, seed 0), so no new selection is introduced.
            best = dict(loss=val_loss, epoch=ep, **m)
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if ep >= a.fixed_epochs:
                break
            continue
        if val_loss < best["loss"] - 1e-6:
            best = dict(loss=val_loss, epoch=ep, **m)
            if a.mode == "test":
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep - best["epoch"] >= a.patience:
            break
    test_metrics = {}
    if a.mode == "test":
        model.load_state_dict(state); model.eval(); outs = []
        with torch.no_grad():
            for i in range(0, len(te), BATCH):
                outs.append(model(get(te[i:i + BATCH])))
        O = torch.cat(outs).numpy()
        test_metrics = (dict(bal_acc=balanced_accuracy(meta["category"][te], O.argmax(1)))
                        if a.task == "A" else retrieval(O, meta["text"][te].tolist(), space))
        np.save(os.path.join(a.out_dir, tag + "_testpred.npy"), O.astype(np.float32))
    primary = "bal_acc" if a.task == "A" else "nra"
    res = dict(tag=tag, subject=a.subject, model=a.model, task=a.task, fold=a.fold, val_session=int(val_session), lr=a.lr,
               seed=a.seed, mode=a.mode, n_train=int(len(tr)), n_val=int(len(va)), n_out=int(n_out),
               n_params=nets.n_params(model), epochs_run=len(curves), best_epoch=best["epoch"],
               val_loss_best=best["loss"], val_primary=best[primary], val_primary_name=primary,
               val_top10=best.get("top10"), val_n_cand=best.get("n_cand"),
               val_primary_max_over_epochs=max(c[primary] for c in curves),
               sec_per_epoch=float(np.mean([c["sec"] for c in curves])), wall_s=round(time.time() - t_start, 1),
               threads=a.threads, torch=torch.__version__, test_rows_read=int(len(te)) if a.mode == "test" else 0,
               n_test=int(len(te)), **{f"test_{k}": v for k, v in test_metrics.items()}, curves=curves)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(out + ".tmp", "w") as fh: json.dump(res, fh)
    os.replace(out + ".tmp", out)
    print(tag, a.mode, "best_epoch", best["epoch"], primary, round(best[primary], 4),
          ("test " + str(round(test_metrics.get(primary, float("nan")), 4))) if test_metrics else "", "epochs", len(curves), "s/ep", round(res["sec_per_epoch"], 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True); p.add_argument("--meta", required=True); p.add_argument("--emb_dir", required=True)
    p.add_argument("--out_dir", required=True); p.add_argument("--subject", required=True)
    p.add_argument("--model", required=True, choices=list(nets.MODELS)); p.add_argument("--task", required=True, choices=["A", "B"])
    p.add_argument("--fold", type=int, required=True); p.add_argument("--lr", type=float, required=True)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max_epochs", type=int, default=100); p.add_argument("--patience", type=int, default=15)
    p.add_argument("--mode", default="val"); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--prereg", default="prereg.yaml")
    p.add_argument("--fixed_epochs", type=int, default=-1)
    run(p.parse_args())
