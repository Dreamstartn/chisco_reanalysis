"""make_tasks.py - write the validation-sweep task list (one training per line).
Order: learning rate 3e-4 first for every model, task and fold, then 1e-3, then 1e-4, so that an
interrupted job still leaves a complete single-rate comparison. Within a rate, models are interleaved."""
import csv, sys
meta, out = sys.argv[1], sys.argv[2]
sess = {}
for r in csv.DictReader(open(meta, encoding="utf-8")):
    sess.setdefault(r["subject"], set()).add(int(r["session"]))
lines = []
for lr in ("0.0003", "0.001", "0.0001"):
    for sub in sorted(sess):
        for fold in sorted(sess[sub]):
            for task in "AB":
                for model in ("eegnet", "convtrans", "hybrid"):
                    lines.append(f"{sub} {model} {task} {fold} {lr}")
open(out, "w").write("\n".join(lines) + "\n"); print(len(lines), "tasks")
