"""Collect the reading-phase published-cell results and compare them with the imagined-phase run.

Reads p2r_authors_read*.csv (one file per subject, plus the single-file form the first sub-01 run
used) and prints real vs permuted-control accuracy against the descriptor's published values.
"""
import glob, json, pandas as pd
PUB = {"sub-01": 13.88, "sub-02": 13.59, "sub-03": 14.02}
IMAG = {"sub-01": dict(real=4.64, ctrl=7.29)}          # imagined-phase published cell, layer 0
files = sorted(set(glob.glob("p2r_authors_read*.csv")))
if not files:
    raise SystemExit("no reading-phase results yet")
D = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates(
        subset=["layer", "subject", "cell", "fold", "labels"])
D["acc_pct"] = 100 * D.accuracy
W = D.pivot_table(index=["subject", "layer"], columns="labels", values="acc_pct")
W["published"] = [PUB.get(s) for s, _ in W.index]
W["imagined_real"] = [IMAG.get(s, {}).get("real") for s, _ in W.index]
W["imagined_ctrl"] = [IMAG.get(s, {}).get("ctrl") for s, _ in W.index]
W.round(2).to_csv("p2r_authors_read_summary.csv")
print(W.round(2).to_string())
json.dump({f"{s}_L{l}": dict(real=float(r.get("real", float("nan"))),
                             rand_guess=float(r.get("rand_guess", float("nan"))),
                             published=PUB.get(s))
           for (s, l), r in W.iterrows()}, open("p2r_authors_read.json", "w"), indent=1)
