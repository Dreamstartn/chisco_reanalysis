"""analyze_final.py - Stage 1 final aggregation: decision table, Holm correction, summary tables.

Reads results/linear_<sub>_rows.csv and _summary.csv for every subject and writes
results/final_decision.csv, final_conditions_A.csv, final_conditions_B.csv.
The decision rule is the one registered in config/stage1_config.yaml and config/prereg.yaml:
  pass  =  EEG > C1 (block bootstrap, Holm across the 10 subject x task tests)
           AND EEG above the 95th percentile of the C3 shuffled-label null.
  A Task A pass additionally needs EEG > C8 (length only) to count as semantic.
"""
import os, sys, glob
import numpy as np, pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "results")


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); n = len(p)
    adj = np.empty(n); run = 0.0
    for i, k in enumerate(o):
        run = max(run, (n - i) * p[k]); adj[k] = min(run, 1.0)
    return adj


def main():
    subs = sorted({os.path.basename(f).split("_")[1] for f in glob.glob(os.path.join(RES, "linear_sub-*_summary.csv"))})
    S = pd.concat([pd.read_csv(os.path.join(RES, f"linear_{s}_summary.csv")) for s in subs], ignore_index=True)
    Rw = pd.concat([pd.read_csv(os.path.join(RES, f"linear_{s}_rows.csv")) for s in subs], ignore_index=True)
    S = S[(S.task == "A") | (S.space == "labse")].copy()            # Task B primary space
    S["p_holm"] = holm(S.p_eeg_gt_c1.values)
    S["beats_c1"] = S.p_holm < 0.05
    S["beats_c3"] = S.eeg_gt_c3_p95
    S["passed"] = S.beats_c1 & S.beats_c3
    S.loc[S.task == "A", "semantic"] = S.loc[S.task == "A", "eeg"] > S.loc[S.task == "A", "c8"]
    cols = ["subject", "task", "metric", "eeg", "c1", "diff", "ci_lo", "ci_hi", "p_eeg_gt_c1", "p_holm",
            "c3_p95", "beats_c1", "beats_c3", "passed", "semantic", "c8", "multiple_of_chance"]
    dec = S[[c for c in cols if c in S.columns]].sort_values(["task", "subject"])
    dec.to_csv(os.path.join(RES, "final_decision.csv"), index=False)

    def cond_table(task, metric):
        d = Rw[(Rw.task == task) & (Rw.fold == "pooled")]
        if task == "B":
            d = d[d.space == "labse"]
        d = d[d.seed.isin(["avg", "na"]) | d.condition.isin(["C3"]) | d.seed.astype(str).str.contains("perm")]
        return d.pivot_table(index="condition", columns="subject", values=metric, aggfunc="first")

    cond_table("A", "bal_acc").to_csv(os.path.join(RES, "final_conditions_A.csv"))
    cond_table("B", "top10").to_csv(os.path.join(RES, "final_conditions_B.csv"))

    per = S.groupby("task")["passed"].sum().to_dict()
    n_pass = int(S["passed"].sum())
    outcome = ("STRONG GO" if all(v == len(subs) for v in per.values()) and len(per) == 2 else
               "GO" if max(per.values(), default=0) == len(subs) else
               "PARTIAL" if n_pass else "NO GO")
    print(dec.to_string(index=False))
    print("\nsubjects:", len(subs), " passes per task:", per, " OUTCOME:", outcome)
    return dec, outcome


if __name__ == "__main__":
    main()
