"""Run the authors' published cell on READING-phase epochs (reviewer point 3).

The release does not record which window produced the published 13.88%, and the reading window
carries far more signal than the imagined one. This runs the authors' own network, at the
released default depth, under the released interleaved split with the maximum taken over
evaluations -- the published cell -- on reading-phase epochs cut to the same 1,651 samples.
The imagined-phase caches are not touched.

    python repro_authors_read.py sub-01 [out.csv] [--threads=2]

Each subject writes its own CSV so that two subjects can run concurrently without racing on
the same file. Finished trainings are skipped and interrupted ones resume from ckpt_*.pt.
"""
import os, sys, torch
import repro_authors as RA
from authors_model import DEFAULTS

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
subject = args[0] if args else "sub-01"
out = args[1] if len(args) > 1 else f"p2r_authors_read_{subject}.csv"
for s in ("_X.npy", "_meta.csv"):
    p = f"repro_{subject}_read{s}"
    assert os.path.exists(p), f"missing {p} -- run build_repro_cache_read.py {subject} first"
RA.CACHE_SUFFIX = "_read"
RA.RESULTS = out
torch.set_num_threads(int(opts.get("threads", 2)))
print(f"=== {subject}: published cell on reading epochs -> {out} ===", flush=True)
RA.main(subject, ["published"], layer=0, epochs=DEFAULTS["epoch"])
print("DONE", flush=True)
