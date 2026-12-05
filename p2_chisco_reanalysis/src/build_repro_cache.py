"""Cache one subject's task-imagine epochs at the authors' native rate.

The published pipeline trains on the released pkl epochs as-is: 122 channels,
1,651 samples at 500 Hz (3.302 s), volts scaled to microvolts. Nothing is
decimated or re-filtered here, so a reproduction of their architecture sees
exactly the input their loader would hand it.

Written as float16 to keep a subject under 3 GB; batches are cast back to
float32 at training time.

    python build_repro_cache.py sub-01
"""
import sys, json, numpy as np, pandas as pd
import chisco_data as cd

subject = sys.argv[1] if len(sys.argv) > 1 else "sub-01"
runs = list(range(1, cd.CORPUS["runs_per_subject"] + 1))

stim = cd.load_stimulus_table()
stim_by_run = {r: g.sort_values("position").text.tolist() for r, g in stim.groupby("run")}
cat_of = cd.load_category_map()
day_of = cd.run_session_map().query("subject == @subject").set_index("run").day.to_dict()

chunks, rows = [], []
for r in runs:
    X, texts = cd.load_pkl_run(subject, r, "imagine")
    pos = cd.align_run_positions(texts, stim_by_run[r])
    if pos is None:
        raise ValueError(f"{subject} run {r}: labels are not an in-order subsequence")
    start, _ = cd.sentence_index_range(r)
    chunks.append(X.astype(np.float16))
    rows += [dict(subject=subject, run=r, trial_in_run=i, position_in_run=p,
                  corpus_index=start + p, text=t, day=day_of.get(r, -1),
                  category=cat_of.get(t, -1))
             for i, (p, t) in enumerate(zip(pos, texts))]
    print(f"run {r:02d}  {X.shape[0]:3d} trials", flush=True)

X = np.concatenate(chunks, 0)
del chunks
meta = pd.DataFrame(rows)
meta["index_in_subject"] = np.arange(len(meta))
assert len(meta) == len(X), (len(meta), len(X))
assert (meta.category >= 0).all(), "unmapped sentence text"

np.save(f"repro_{subject}_X.npy", X)
meta.to_csv(f"repro_{subject}_meta.csv", index=False)
print(json.dumps(dict(subject=subject, trials=int(len(X)), shape=list(X.shape),
                      gb=round(X.nbytes / 1e9, 2), categories=int(meta.category.nunique()),
                      days=int(meta.day.nunique()))))
