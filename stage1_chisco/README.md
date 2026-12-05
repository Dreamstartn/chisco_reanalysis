# chisco-stage1

Stage 1 honest baseline on Chisco (ds005170 v1.1.2). Status: **Checkpoint 1 (data audit) complete; awaiting review.**

Reproduce the audit:

```
python src/audit_edf.py   # hashes + parses 225 raw EDFs  (~20 min, E:)
python src/audit_pkl.py   # hashes + scans 450 pkl files  (~18 min, D:)
```

Then see `reports/00_data_audit.md`. Paths to the data roots are set at the top of each script and in `src/chisco_data.py`.
