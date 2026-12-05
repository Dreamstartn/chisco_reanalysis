"""Factorial reproduction of the Chisco published evaluation protocol.

The descriptor reports 13.6-14.0% on 39-way semantic category against a
5.5-5.9% shuffled-label control. Two features of its protocol can inflate that
number independently of the architecture:

  SPLIT      the released code validates on `index % 5 == 1` within subject,
             which is temporally interleaved, so each validation trial sits
             between two training trials recorded seconds earlier and later.
  SELECTION  it reports the MAXIMUM validation accuracy over 10 epochs, with
             no separate test set, so the reported number is the best of ten
             draws on the same data it is reported on.

This runs the same architecture through all four combinations, each with a
matched shuffled-label control, so the gap between the published number and an
honest one can be attributed:

    cell                      split            selection
    published                 index % 5 == 1   max over 10 epochs
    split_fixed               day-held-out     max over 10 epochs
    selection_fixed           index % 5 == 1   held-out half, epoch chosen on the other half
    honest                    day-held-out     held-out day, epoch chosen inside training days

Rows are appended to repro_results.csv as each cell finishes; a rerun skips
cells already present, so a crash costs one cell and not the sweep.

    python repro_protocol.py sub-01 [cell ...]
"""
import os, sys, json, time
import numpy as np, pandas as pd

RESULTS = "p2r_factorial_results.csv"
EPOCHS = 10            # the authors' budget
BATCH = 64
SEED = 42
N_CLASSES = 39


# ----------------------------------------------------------------- protocol
def interleaved_eval(meta, modulus=5, residue=1):
    """The released split: validate on index % 5 == 1 within the subject."""
    idx = meta.index_in_subject.values
    ev = np.where(idx % modulus == residue)[0]
    tr = np.where(idx % modulus != residue)[0]
    return [("interleaved", tr, ev)]


def day_folds(meta):
    """Leave-one-recording-day-out."""
    out = []
    for d in sorted(meta.day.unique()):
        te = np.where(meta.day.values == d)[0]
        tr = np.where(meta.day.values != d)[0]
        out.append((f"day-{d}", tr, te))
    return out


def purge_shared_texts(meta, tr, te):
    """83 sentences recur in the corpus; drop their training copies so no test
    sentence has been seen. Costs ~1.7% of training trials."""
    seen = set(meta.text.values[te])
    keep = np.array([t not in seen for t in meta.text.values[tr]])
    return tr[keep]


def halve(ev, rng):
    """Split an evaluation set into a selection half and a reporting half."""
    p = rng.permutation(len(ev))
    return ev[p[: len(ev) // 2]], ev[p[len(ev) // 2 :]]


CELLS = {
    # name            split fn           honest selection?
    "published":       (interleaved_eval, False),
    "split_fixed":     (day_folds,        False),
    "selection_fixed": (interleaved_eval, True),
    "honest":          (day_folds,        True),
}


# ----------------------------------------------------------------- training
def run_one(model_fn, X, y, tr, sel, rep, epochs=EPOCHS, seed=SEED, log=None):
    """Train for `epochs`, scoring `sel` after each. Returns (best_sel, rep_at_best).

    When `rep is sel` this reproduces max-over-epochs reporting; when they are
    disjoint, the epoch is chosen on `sel` and reported on `rep`, which is the
    same budget with the selection leak removed.
    """
    import torch
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model_fn(n_classes=N_CLASSES, n_channels=X.shape[1], n_samples=X.shape[2]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    lossf = torch.nn.CrossEntropyLoss()

    mu = np.asarray(X[tr[:: max(1, len(tr) // 500)]], np.float32).mean((0, 2), keepdims=True)
    sd = np.asarray(X[tr[:: max(1, len(tr) // 500)]], np.float32).std((0, 2), keepdims=True) + 1e-6

    def batches(idx, shuffle):
        order = np.random.permutation(idx) if shuffle else idx
        for i in range(0, len(order), BATCH):
            b = np.sort(order[i : i + BATCH])
            xb = (np.asarray(X[b], np.float32) - mu) / sd
            yield torch.from_numpy(xb).to(dev), torch.from_numpy(y[b]).long().to(dev)

    @torch.no_grad()
    def score(idx):
        model.eval()
        ok = n = 0
        for xb, yb in batches(idx, False):
            ok += (model(xb).argmax(1) == yb).sum().item()
            n += len(yb)
        return ok / n

    best_sel, best_rep, best_ep = -1.0, None, -1
    for ep in range(epochs):
        model.train()
        for xb, yb in batches(tr, True):
            opt.zero_grad()
            lossf(model(xb), yb).backward()
            opt.step()
        s = score(sel)
        r = s if rep is sel else score(rep)
        if s > best_sel:
            best_sel, best_rep, best_ep = s, r, ep
        if log:
            print(f"    {log} epoch {ep + 1:2d}/{epochs}  sel {s:.4f}  rep {r:.4f}", flush=True)
    return best_sel, best_rep, best_ep


def get_model(name):
    """Architectures are kept separate so a results row always says which one
    produced it. 'authors' is the published EEGNet+transformer from the Chisco
    repo (eegcnn.py); 'compact-eegnet' is the smaller net used throughout this
    project's own experiments, kept as a reference point."""
    if name == "compact-eegnet":
        import torch, eegnet_run

        class Wrapped(torch.nn.Module):
            """run_one hands models (batch, channels, samples); this net wants
            a leading conv dimension."""
            def __init__(self, n_channels):
                super().__init__()
                self.net = eegnet_run.build(n_channels)

            def forward(self, x):
                return self.net(x.unsqueeze(1))

        return lambda n_classes, n_channels, n_samples: Wrapped(n_channels)
    if name == "authors":
        import authors_model
        return authors_model.build_model
    raise KeyError(name)


def main(subject, cells, model_fn, model_name, rate=500):
    """`rate` selects the cached input: 500 Hz is the authors' native pkl rate,
    125 Hz is the decimated cache this project's own models were tuned on.
    Decimation is plain slicing, matching every earlier experiment here (the
    release is high-passed at 1 Hz with no low-pass, so this aliases, but it
    aliases identically in every cell of the factorial)."""
    suffix = "" if rate == 500 else f"{rate}"
    X = np.load(f"repro_{subject}_X{suffix}.npy", mmap_mode="r")
    meta = pd.read_csv(f"repro_{subject}_meta.csv")
    assert len(meta) == len(X), (len(meta), len(X))
    y_real = meta.category.values.astype(np.int64)

    done = set()
    if os.path.exists(RESULTS):
        d = pd.read_csv(RESULTS)
        done = set(zip(d.model, d.rate_hz, d.subject, d.cell, d.fold, d.labels, d.seed))

    rng = np.random.default_rng(SEED); np.random.seed(SEED)
    for cell in cells:
        split_fn, honest_sel = CELLS[cell]
        for fold, tr, ev in split_fn(meta):
            tr = purge_shared_texts(meta, tr, ev)
            sel, rep = halve(ev, rng) if honest_sel else (ev, ev)
            for labels in ("real", "shuffled"):
                if (model_name, rate, subject, cell, fold, labels, SEED) in done:
                    continue
                y = y_real if labels == "real" else rng.permutation(y_real)
                t0 = time.time()
                s, r, ep = run_one(model_fn, X, y, tr, sel, rep, seed=SEED, log=None)
                row = dict(seed=SEED, model=model_name, rate_hz=rate, subject=subject, cell=cell,
                           fold=fold, labels=labels,
                           split="interleaved" if split_fn is interleaved_eval else "day",
                           selection="honest" if honest_sel else "max-over-epochs",
                           n_train=len(tr), n_sel=len(sel), n_report=len(rep),
                           sel_accuracy=s, accuracy=r, best_epoch=ep,
                           wall_s=round(time.time() - t0, 1))
                pd.DataFrame([row]).to_csv(RESULTS, mode="a", header=not os.path.exists(RESULTS),
                                           index=False)
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    import torch
    torch.set_num_threads(int(os.environ.get("P2R_THREADS", "4")))
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    subject = args[0] if args else "sub-01"
    cells = args[1:] or list(CELLS)
    model_name = opts.get("model", "compact-eegnet")
    SEED = int(opts.get("seed", 42))
    main(subject, cells, get_model(model_name), model_name, int(opts.get("rate", 500)))
