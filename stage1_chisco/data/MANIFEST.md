# data/MANIFEST.md

- Dataset: Chisco, OpenNeuro **ds005170 v1.1.2** (doi:10.18112/openneuro.ds005170.v1.1.2), CC0. This is the latest release, dated 2024-12-12 (versions 1.0.0 to 1.1.2).
- Not downloaded in this stage: the data were already local and were verified file-by-file against the v1.1.2 listing from the OpenNeuro GraphQL API (`audit/openneuro_v1.1.2_files.csv`).

| Local root | Contents | Files | Bytes | Match to v1.1.2 |
|---|---|---|---|---|
| `E:\paper-3\chisco-preprocessing\raw_chisco_data` | 225 raw EDF, 45 stimulus sheets, montage.csv | 271 | 97,416,518,173 | 225/225 EDF and 45/45 sheets, all sizes equal |
| `D:\paper2\preprocessed_pkl` | 450 pkl (imagine + read), classnumber.json, textmaps.json, misc | 504 | 122,594,135,317 | 450/450 pkl, all sizes equal |

Total local data: 220.01 GB.

**SHA-256 of every local file:**
- `audit/checksums_raw.csv`
- `audit/checksums_pkl.csv`

OpenNeuro does not expose SHA-256 through its API (its file ids are git hashes), and the S3 bucket is not reachable from this machine. So this is a **local fingerprint** plus a size match to the release, not a hash match.

**Differences from the release:**
- 46 local pkl filenames are zero-padded differently from OpenNeuro (`run-001` locally vs `run-01` upstream). Sizes are equal.
- Local `classnumber.json` is 1,223 B vs 1,261 B upstream. The category map is taken from `textmaps.json`, which matches upstream in size (248,277 B).
- Not present locally: `derivatives/preprocessed_fif` (448 files, 61.06 GB), `README`, `CHANGES`, `dataset_description.json`, `participants.tsv`.

**Release defect:**
- `sub-05_task-{imagine,read}_run-011_eeg.pkl` is byte-identical to run-010, both locally and in upstream sizes. Excluded.
