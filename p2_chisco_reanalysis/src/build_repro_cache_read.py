"""Cache one subject's READING-phase epochs, cut to their final 1,651 samples so the input shape and
duration match the imagined window exactly (122 ch, 500 Hz, microvolts),
streaming to disk so peak RAM stays near one run. Same output as build_repro_cache.py: repro_<subject>_X.npy (float16)
and repro_<subject>_meta.csv.

    python build_repro_cache_read.py sub-01
"""
import os, sys, json, shutil, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chisco_data as cd

subject = sys.argv[1]
runs = list(range(1, cd.CORPUS["runs_per_subject"] + 1))
stim = cd.load_stimulus_table()
stim_by_run = {r: g.sort_values("position").text.tolist() for r, g in stim.groupby("run")}
cat_of = cd.load_category_map()
day_of = cd.run_session_map().query("subject == @subject").set_index("run").day.to_dict()

tmp = f"repro_{subject}_read_X.bin"
rows, n, shape_tail = [], 0, None
with open(tmp, "wb") as fh:
    for r in runs:
        try:
            X, texts = cd.load_pkl_run(subject, r, "read")
        except FileNotFoundError:
            print(f"run {r:02d}  MISSING, skipped", flush=True); continue
        pos = cd.align_run_positions(texts, stim_by_run[r])
        if pos is None:
            print(f"run {r:02d}  NOT ALIGNED, skipped", flush=True); continue
        X = np.ascontiguousarray(X[:, :, -1651:].astype(np.float16))   # final 3.302 s, matching the imagined window
        if shape_tail is None: shape_tail = X.shape[1:]
        assert X.shape[1:] == shape_tail, (r, X.shape)
        fh.write(X.tobytes()); n += len(X)
        start, _ = cd.sentence_index_range(r)
        rows += [dict(subject=subject, run=r, trial_in_run=i, position_in_run=p, corpus_index=start + p,
                      text=t, day=day_of.get(r, -1), category=cat_of.get(t, -1))
                 for i, (p, t) in enumerate(zip(pos, texts))]
        print(f"run {r:02d}  {X.shape[0]:3d} trials", flush=True)
        del X

meta = pd.DataFrame(rows); meta["index_in_subject"] = np.arange(len(meta))
assert len(meta) == n, (len(meta), n)
assert (meta.category >= 0).all(), "unmapped sentence text"
meta.to_csv(f"repro_{subject}_read_meta.csv", index=False)

out = f"repro_{subject}_read_X.npy"
with open(out, "wb") as fo:
    np.lib.format.write_array_header_2_0(fo, dict(descr="<f2", fortran_order=False, shape=(n,) + tuple(shape_tail)))
    with open(tmp, "rb") as fi: shutil.copyfileobj(fi, fo, 64 << 20)
os.remove(tmp)
A = np.load(out, mmap_mode="r"); assert A.shape == (n,) + tuple(shape_tail) and np.isfinite(A[0]).all()
print(json.dumps(dict(subject=subject, trials=n, shape=list(A.shape), gb=round(A.nbytes / 1e9, 2),
                      categories=int(meta.category.nunique()), days=int(meta.day.nunique()),
                      runs=int(meta.run.nunique()))))
