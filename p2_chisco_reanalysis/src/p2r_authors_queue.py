"""Run the Chisco authors' network through named protocol cells for named subjects, one task at a time,
resuming from its own results CSV.

    python p2r_authors_queue.py <tasks> <results.csv> <threads>

<tasks> is a semicolon-separated list of  subject:cell:folds  where cell is one of repro_authors.CELLS
(published | selection_fixed | split_fixed | honest) and folds is 'all' or a comma-separated list of fold names
('interleaved' for the interleaved cells, 'day-1'.. for the day cells).

Example: "sub-02:published:all;sub-03:published:all;sub-02:honest:day-1,day-2"
"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import repro_authors as R

tasks, results, threads = sys.argv[1], sys.argv[2], int(sys.argv[3])
R.RESULTS = results
torch.set_num_threads(threads)
BASE = {k: v for k, v in R.CELLS.items()}

for task in [t for t in tasks.split(";") if t.strip()]:
    subject, cell, folds = task.split(":")
    split_fn, honest = BASE[cell]
    if folds != "all":
        want = set(folds.split(","))
        R.CELLS[cell] = (lambda meta, _f=split_fn, _w=want: [f for f in _f(meta) if f[0] in _w], honest)
    else:
        R.CELLS[cell] = BASE[cell]
    print(f"=== {subject} {cell} {folds}", flush=True)
    R.main(subject, [cell], 0, R.DEFAULTS["epoch"])
print("QUEUE DONE", flush=True)
