"""Run the Chisco authors' own model and training loop through the four
protocol cells.

Everything about the optimisation is theirs, taken from EEGclassify.py:
AdamW(lr=1e-3, weight_decay=0.01), a linear schedule with 10% warmup, 10 epochs,
batch 16, seed 42, plain cross-entropy (their logit adjustment is log(freq**tau)
with tau=0, i.e. identically zero), and **no input normalisation** — the raw
microvolt epochs go straight in, with the first BatchNorm doing that work.

Two details of their evaluation are reproduced exactly, because they are the
thing under test:

  * the validation set is scored every `evals_log` = 100 optimiser steps, and
    the reported figure is `max_accuracy` over every one of those evaluations.
    At ~4,994 training trials and batch 16 that is 312 steps per epoch, 3,120
    steps, so the published number is the best of ~31 draws — not of 10.
  * their random baseline (`rand_guess=1`) shuffles the TRAINING inputs only,
    leaving the validation set intact, so the control model still sees the true
    class prior at validation time. That is why their "random" sits near the
    4.83% majority class rather than at 2.56% uniform chance.

What this script varies is only the protocol: their interleaved split vs
day-held-out, and their max-over-evaluations reporting vs choosing the
evaluation point on data it is not reported on.

    python repro_authors.py sub-01 [cell ...] [--layer=0] [--epochs=10]
"""
import os, sys, csv, json, time, math, random
import numpy as np
import torch

from authors_model import EEGclassification, DEFAULTS

RESULTS = "repro_authors_results.csv"
N_CLASSES = 39

# numpy + stdlib only (no pandas), so this runs unchanged on a cluster node
# whose environment may carry nothing beyond torch and numpy.


def read_meta(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return dict(day=np.array([int(r["day"]) for r in rows]),
                text=np.array([r["text"] for r in rows], dtype=object),
                category=np.array([int(r["category"]) for r in rows], dtype=np.int64),
                index_in_subject=np.array([int(r["index_in_subject"]) for r in rows]),
                n=len(rows))


def interleaved_eval(meta, modulus=5, residue=1):
    """The released split: validate on index % 5 == 1 within the subject."""
    idx = meta["index_in_subject"]
    return [("interleaved", np.where(idx % modulus != residue)[0],
             np.where(idx % modulus == residue)[0])]


def day_folds(meta):
    """Leave-one-recording-day-out."""
    d = meta["day"]
    return [(f"day-{v}", np.where(d != v)[0], np.where(d == v)[0]) for v in sorted(set(d.tolist()))]


def purge_shared_texts(meta, tr, te):
    """83 sentences recur in the corpus; drop their training copies so that no
    test sentence has been seen. Costs ~1.7% of training trials."""
    seen = set(meta["text"][te].tolist())
    return tr[np.array([t not in seen for t in meta["text"][tr]])]


def halve(ev, rng):
    """Split an evaluation set into a selection half and a reporting half."""
    p = rng.permutation(len(ev))
    return ev[p[: len(ev) // 2]], ev[p[len(ev) // 2:]]


CACHE_SUFFIX = ""   # set to "_read" to run the same cells on reading-phase epochs

CELLS = {"published":       (interleaved_eval, False),
         "selection_fixed": (interleaved_eval, True),
         "split_fixed":     (day_folds,        False),
         "honest":          (day_folds,        True)}


def run_one(X, y, tr, sel, rep, layer, epochs, batch, seed, rand_guess, log=None, ckpt=None):
    """Their loop. Returns (best_sel, rep_at_best, n_evals, step_at_best)."""
    def get_linear_schedule_with_warmup(opt, n_warmup, n_total):
        """Same schedule as transformers.get_linear_schedule_with_warmup, written
        out so the run does not need the huggingface package installed."""
        def f(step):
            if step < n_warmup:
                return step / max(1, n_warmup)
            return max(0.0, (n_total - step) / max(1, n_total - n_warmup))
        return torch.optim.lr_scheduler.LambdaLR(opt, f)

    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    model = EEGclassification(chans=X.shape[1], timestamp=X.shape[2] // 10,
                              cls=N_CLASSES, dropout1=DEFAULTS["dropout1"],
                              dropout2=DEFAULTS["dropout2"], layer=layer,
                              pooling=DEFAULTS["pooling"], size1=DEFAULTS["size1"],
                              size2=DEFAULTS["size2"], feel1=DEFAULTS["feel1"],
                              feel2=DEFAULTS["feel2"]).to(dev)

    # their rand_guess: permute the training inputs, leave validation untouched
    tr_x = np.random.permutation(tr) if rand_guess else tr
    mask_len = X.shape[2] // 10

    steps_per_epoch = math.ceil(len(tr) / batch)
    total = steps_per_epoch * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=DEFAULTS["lr1"], weight_decay=DEFAULTS["wd1"])
    sched = get_linear_schedule_with_warmup(opt, math.ceil(total * DEFAULTS["warmup_ratio"]), total)

    def fetch(idx_x, idx_y):
        xb = torch.from_numpy(np.asarray(X[idx_x], np.float32)).to(dev)
        return xb, torch.from_numpy(y[idx_y]).long().to(dev), torch.ones(len(idx_x), mask_len, device=dev)

    @torch.no_grad()
    def score(idx):
        model.eval(); ok = n = 0
        for i in range(0, len(idx), 64):
            b = idx[i:i + 64]
            xb, yb, mb = fetch(b, b)
            ok += (model(xb, mb).argmax(1) == yb).sum().item(); n += len(b)
        return ok / n

    best_sel, best_rep, best_step, n_evals = -1.0, None, -1, 0
    step = 0
    # --- resume support -----------------------------------------------------
    # The optimisation is unchanged; this only lets a run that was killed (the
    # laptop sleeping, a kernel being reclaimed) continue from its last
    # evaluation instead of restarting a ~2.5 h training from scratch. State is
    # written every `evals_log` steps and removed when the run completes.
    start_ep, start_i, order = 0, 0, None
    if ckpt and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        step, best_sel, best_rep, best_step, n_evals = st["step"], st["best_sel"], st["best_rep"], st["best_step"], st["n_evals"]
        start_ep, start_i, order = st["ep"], st["i"], st["order"]
        if log:
            print(f"    {log} resumed at step {step} (epoch {start_ep}, best {best_sel:.4f})", flush=True)

    def save_ckpt(ep, i, order):
        if not ckpt: return
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step,
                        best_sel=best_sel, best_rep=best_rep, best_step=best_step, n_evals=n_evals,
                        ep=ep, i=i, order=order), ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)

    for ep in range(start_ep, epochs):
        if ep == start_ep and order is not None:
            i0 = start_i
        else:
            order, i0 = np.random.permutation(len(tr)), 0
        model.train()
        for i in range(i0, len(order), batch):
            j = order[i:i + batch]
            bx, by = np.sort(tr_x[j]), np.sort(tr[j])
            xb, yb, mb = fetch(bx, by)
            opt.zero_grad()
            torch.nn.functional.cross_entropy(model(xb, mb), yb).backward()
            opt.step(); sched.step()
            step += 1
            if step % DEFAULTS["evals_log"] == 0:
                s = score(sel); r = s if rep is sel else score(rep)
                n_evals += 1
                if s > best_sel:
                    best_sel, best_rep, best_step = s, r, step
                if log:
                    print(f"    {log} step {step}/{total} sel {s:.4f} rep {r:.4f} best {best_sel:.4f}",
                          flush=True)
                save_ckpt(ep, i + batch, order)
            model.train()
    if n_evals == 0:
        # Their loop scores only every `evals_log` steps, so a run shorter than
        # one evaluation interval would report nothing. Cannot happen in the
        # real cells (3,120 steps gives ~31 evaluations); this only keeps short
        # smoke runs from returning None.
        best_sel = score(sel)
        best_rep = best_sel if rep is sel else score(rep)
        n_evals, best_step = 1, step
    if ckpt and os.path.exists(ckpt):
        os.remove(ckpt)
    return best_sel, best_rep, n_evals, best_step


def main(subject, cells, layer, epochs):
    X = np.load(f"repro_{subject}{CACHE_SUFFIX}_X.npy", mmap_mode="r")
    meta = read_meta(f"repro_{subject}{CACHE_SUFFIX}_meta.csv")
    assert meta["n"] == len(X) and X.shape[2] == 1651, (meta["n"], X.shape)
    y_real = meta["category"]

    done = set()
    if os.path.exists(RESULTS):
        with open(RESULTS, newline="", encoding="utf-8") as fh:
            done = {(int(r["layer"]), r["subject"], r["cell"], r["fold"], r["labels"])
                    for r in csv.DictReader(fh)}

    rng = np.random.default_rng(DEFAULTS["seed"])
    for cell in cells:
        split_fn, honest_sel = CELLS[cell]
        for fold, tr, ev in split_fn(meta):
            tr = purge_shared_texts(meta, tr, ev)
            sel, rep = halve(ev, rng) if honest_sel else (ev, ev)
            for labels in ("real", "rand_guess"):
                if (layer, subject, cell, fold, labels) in done:
                    continue
                t0 = time.time()
                s, r, nev, bstep = run_one(X, y_real, tr, sel, rep, layer, epochs,
                                           DEFAULTS["batch"], DEFAULTS["seed"],
                                           rand_guess=(labels == "rand_guess"),
                                           log=f"{cell}/{fold}/{labels}",
                                           ckpt=f"ckpt_{subject}{CACHE_SUFFIX}_L{layer}_{cell}_{fold}_{labels}.pt")
                row = dict(model="authors", layer=layer, subject=subject, cell=cell,
                           fold=fold, labels=labels,
                           split="interleaved" if split_fn is interleaved_eval else "day",
                           selection="honest" if honest_sel else "max-over-evals",
                           n_train=len(tr), n_sel=len(sel), n_report=len(rep),
                           n_evals=nev, best_step=bstep, sel_accuracy=s, accuracy=r,
                           wall_s=round(time.time() - t0, 1))
                new = not os.path.exists(RESULTS)
                with open(RESULTS, "a", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(row))
                    if new:
                        w.writeheader()
                    w.writerow(row)
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(8)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    main(args[0] if args else "sub-01",
         args[1:] or list(CELLS),
         int(opts.get("layer", 0)),
         int(opts.get("epochs", DEFAULTS["epoch"])))
