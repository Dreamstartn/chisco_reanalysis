# data/MANIFEST.md — Stage 2 (COFETT)

- Dataset: **OpenNeuro ds006317 v1.1.1**, "Chisco-2.0" / COFETT, CC0, DOI `10.18112/openneuro.ds006317.v1.1.1`.
- Not downloaded: the release was already present at `E:\chisco2.0` from earlier work on this corpus.

| Check | Result |
|---|---|
| Files in the v1.1.1 release | 334 |
| Present locally | 334 (100%) |
| Size mismatches | 0 |
| Total | 56.82 GB |
| Verified against | OpenNeuro GraphQL file listing, 2026-11-16 |

Per-file sizes: `data/audit/openneuro_v1.1.1_files.csv` (column `local` holds the local size).

OpenNeuro exposes git hashes rather than SHA-256, so this is a size-and-count match to the release, not a hash match. An earlier session additionally compared this copy against the DataLad manifest and found 334/335 files byte-identical, the exception being `.datalad/config`.

**Not part of the release, present locally:**
- `ds006317_trial_labels.csv`, `chisco2_epoch.py`, `chisco2_splits.py`, `chisco2_channels.py`, `channels2.json` — earlier analysis files.
- `derivatives/`, `cache2/`, `splits2/` — 69.5 GB of earlier preprocessing, not released data.
- `sub-02/ses-04/eeg/sub-02_ses-04_task-para1_run-01_eeg.edf.crswap` (0.90 GB) — an interrupted browser download; safe to delete.

**Stimulus source:** sentence lists are recovered in `data/audit/trial_table.csv`. The COFETT repository (github.com/baoyudu/COFETT) supplies `psychopy/text1-1..4.xlsx` and `text2.xlsx`; the trial table was reconstructed from trigger order and verified against the timing rule (reading duration = 0.4 x characters, r = 0.98–0.99 per run).
