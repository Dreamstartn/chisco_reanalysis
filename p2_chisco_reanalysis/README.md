# p2_chisco_reanalysis — code and result tables for the P2 manuscript

Scripts and aggregated results behind `../paper_p2/main.tex` ("Recording drift and evaluation leakage account
for the semantic benchmark of the Chisco imagined-speech EEG corpus"). The revision analyses added in v0.8
(drift sufficiency, per-session alignment, superclasses, switch test) live in `../chisco_routes/`.

- `src/chisco_data.py` — canonical Chisco loader (pkl/EDF readers, channels 0-121, uV conversion, trigger dedupe,
  label alignment, run-to-day map).
- `src/repro_protocol.py`, `src/repro_authors.py`, `src/authors_model.py` — protocol factorial and the authors'
  network transcribed from their repository (MIT licence).
- `src/p2r_*.py` — every revision analysis (run identity, EDA, inter/intra similarity, EMG, retrieval, TOST,
  confirmation cohort) and the figure scripts; `p2r_fill_tex.py` writes numbers into the manuscript.
- `results/` — the CSV/JSON/MD tables every figure and table is generated from.

Paths to the local data copy (`CHISCO_PKL_ROOT`, `CHISCO_RAW_ROOT` in `repo_paths.py`)
are set once for the whole repository: copy `paths.example.cfg` to `paths.local.cfg` at the
repository root and edit it, or set environment variables of the same names. Raw EEG, feature caches (`*.npy`,
`*.npz`), model checkpoints and logs are not included. Peer-review correspondence is deliberately excluded.
