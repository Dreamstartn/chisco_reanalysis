"""Leave-one-out version of the run-modal-category rule, on the same trial set as the rest of
the descriptive section (the full repro caches, all trials of the release)."""
import json, numpy as np, pandas as pd
meta = pd.concat([pd.read_csv(f"repro_{s}_meta.csv").assign(subject=s)
                  for s in ["sub-01","sub-02","sub-03","sub-04","sub-05"]], ignore_index=True)
rows = []
for s, d in meta.groupby("subject"):
    inc = loo = n = 0
    for r, g in d.groupby("run"):
        cnt = g.category.value_counts()
        mode_all = cnt.idxmax()
        for c in g.category:
            n += 1
            inc += (c == mode_all)
            c2 = cnt.copy(); c2[c] -= 1
            loo += (c == c2.idxmax())
    rows.append(dict(subject=s, n=n, incl_trial=round(100*inc/n, 2), leave_one_out=round(100*loo/n, 2)))
R = pd.DataFrame(rows)
R.to_csv("p2r_eda_modal.csv", index=False)
eda = json.load(open("p2r_eda.json"))
eda["pred_loo"] = dict(zip(R.subject, R.leave_one_out))
json.dump(eda, open("p2r_eda.json", "w"), indent=1)
print(R.to_string(index=False))
