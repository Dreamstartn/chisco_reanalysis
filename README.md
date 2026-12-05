# Generalizable and Explainable Imagined Speech Recognition from EEG

Pre-registered, leakage-free re-evaluation of whether sentence-level imagined speech is
decodable from EEG, run as two staged studies. **Both stages returned NO GO**: no model
cleared its registered controls under a session-/day-held-out split. This repository holds
the full analysis code, frozen pre-registrations, deviation ledgers, result tables, figures,
and the manuscript, in that order of evidentiary weight.

## Headline result

| Stage | Dataset | Primary outcome |
|---|---|---|
| 1 | Chisco (OpenNeuro ds005170 v1.1.2, 5 subjects; 6,681 presentations per subject by design, 29,336 imagined epochs in the preprocessed release: 6,243 / 6,395 / 5,132 / 6,241 / 5,325) | Linear ridge selected as primary by a pre-registered sweep; held-out test balanced accuracy 2.31-4.01% vs chance 2.56%, Holm-corrected p >= 0.108 in all subjects. Three neural nets (EEGNet, Conv-Transformer, DV-EEGFormer; 780 held-out-test trainings) clear 0 of 15 cells against the shuffled-label control. |
| 2 | COFETT (OpenNeuro ds006317 v1.1.1, 2 subjects, 17,056 trials) | Repetition-count slope (k=1->16) is -0.0061 to +0.0096 against a pre-registered detectable effect of +0.045. A secondary above-chance identification score in one subject is shown to be positional/day leakage (C0a/C0b) and does not transfer across task context at a repetition count matched to the cross-task test (k=4). |
| P2 | Chisco re-analysis (`p2_chisco_reanalysis/`) | Under the released interleaved split, recording-run identity alone reaches 11.9-16.0% (published 13.88%); the benchmark disappears with days held out. |
| Routes | Chisco, all 5 subjects (`chisco_routes/`) | Drift-only synthetic features score 10.90–11.35% under random 5-fold vs 2.29–3.09% with sittings held out; per-session alignment, LaBSE superclasses and a time-matched switch test all stay at a circular-shift null. |

Both findings are about the sentence-level decoding claim under *session-held-out*
evaluation specifically; within-session / interleaved-split numbers reported elsewhere in
the literature are not reproduced or disputed here - see `stage1_chisco/reports/` and
`stage2_cofett/reports/` for the full reasoning chain, and the manuscript that
ties both stages together (distributed separately from this code release).

## Repository layout

```
stage1_chisco/          Chisco (sentence-level imagined speech, 5 subjects)
  src/                   Data loading, preprocessing, splits, linear + neural models, tests
  hpc/                   SLURM/local batch-training scripts and task manifests
  config/                prereg.yaml (frozen pre-registration) + PREREG_LEDGER.md
  data/                  Audit tables (session map, trial table, checksums) - NOT raw EEG
  data/embeddings/       Unique-sentence LaBSE text-space inputs (unique_sentences.csv)
  results/               Per-checkpoint and final CSV/JSON result tables
  reports/               Checkpoint reports (data audit, CP2, CP3, final decision, neural test)
  figures/               Headline figure also embedded in the paper
  DEVIATIONS.md           35-entry ledger of every deviation from the brief, with reasons
  tests/                 EEGNetFast <-> reference EEGNet numerical-equivalence test

stage2_cofett/           COFETT (ds006317, 2 subjects, repetition-controlled re-evaluation)
  src/                   Epoching, checkpoint 2/2b/2c, representation sweep, k-ladder, etc.
  config/                prereg.yaml (frozen, sha256 in DEVIATIONS.md) + approved_decisions.md
  data/                  Audit tables (session map, trial table, split/crop options)
  results/               Per-checkpoint CSV/JSON result tables
  reports/               Audit, checkpoint 2, and final decision reports
  figures/
  DEVIATIONS.md           20-entry ledger of every deviation from the brief, with reasons

p2_chisco_reanalysis/    Code + result tables for the P2 Chisco manuscript (protocol factorial, run identity,
                         decodability ladder, confirmation cohort)
chisco_routes/           Why 39-way semantics fails on Chisco: ranked causes, literature sweep, and routes A-D
                         (session alignment, switch test, superclasses, drift sufficiency); see its README
common/chisco_data.py    The one shared Chisco loader (stage1 and p2 `src/chisco_data.py` are thin shims to it)
repo_paths.py            Every local data/model path, read from env vars or paths.local.cfg
paths.example.cfg        Template for paths.local.cfg
```

## What is deliberately NOT in this repository

Raw and preprocessed EEG (Chisco: ~262 GB of EDF/.fif/.pkl; COFETT: multi-GB per-subject
caches) are not included - both datasets are openly available on OpenNeuro at the
accessions above (CC0) and are reconstructed by `stage*_chisco/src/*_epochs.py` /
`chisco_data.py` from a local copy. Per-training raw model outputs (1,560 JSON files from
the Stage 1 neural test, ~347 MB) and large intermediate prediction arrays (`*_preds.npz`,
~67 MB) are also omitted; the aggregated CSV/JSON tables that summarise them are kept in
`results/` and are what every figure and table in the paper is generated from.

## Reading order

1. `stage1_chisco/DEVIATIONS.md` and `stage2_cofett/DEVIATIONS.md` - what changed from each
   pre-registration and why, in the order it happened.
2. `stage1_chisco/config/prereg.yaml` and `stage2_cofett/config/prereg.yaml` - what was
   committed to before seeing the relevant result.
3. `stage1_chisco/reports/` and `stage2_cofett/reports/` - the checkpoint-by-checkpoint
   narrative, each with its own figure.
4. `chisco_routes/reports/chisco_39class_solutions_report.md` - the Chisco-specific analysis of why the
   39-way semantic benchmark does not survive held-out evaluation.

## Setup

```
pip install -r requirements.txt
```

### Point the code at your data (once)

Download Chisco (ds005170 v1.1.2) and COFETT (ds006317 v1.1.1) from OpenNeuro, then either

```
copy paths.example.cfg paths.local.cfg      # Windows   (cp on Linux/macOS)
# edit paths.local.cfg: CHISCO_RAW_ROOT, CHISCO_PKL_ROOT, COFETT_ROOT
python repo_paths.py                        # prints each path and flags any that do not exist
```

or set the same names as environment variables. Every script reads its folders from
`repo_paths.py`; none hard-codes a drive letter. The HPC job scripts in `stage1_chisco/hpc/`
read the cluster scratch folder from `$SCRATCH`.

`stage1_chisco/data/embeddings/labse_unique.npy` (LaBSE vectors for `unique_sentences.csv`) is not
included because `*.npy` files are excluded; rebuild it with the LaBSE model set in `LABSE_MODEL`
before running the Task B (text-space) analyses.
API keys for `chisco_routes/src/lit_sweep.py` are read from the environment (`SCOPUS_API_KEY`,
`OPENALEX_API_KEY`); none are stored in this repository.

## Licence and citation

Code: MIT (see `LICENSE`). Result tables, reports and figures: CC BY 4.0. Both EEG datasets are
CC0 on OpenNeuro and are not redistributed here. If you use this code, please cite it as described
in `CITATION.cff`.

## Known issue (read before re-running the p2 confirmation cohort)

`chisco_data.day_held_out()` builds one fold per `ses-NN` folder. For sub-01 to sub-03 the folders
match the recording sittings, but for sub-04 and sub-05 some sittings span two folders (see
`stage1_chisco/data/audit/session_map_sessions.csv`), so trials from one sitting can fall on both
sides of a split. The p2 confirmation-cohort numbers for sub-04/05 should be re-run with the
sitting-based folds in `stage1_chisco/src/splits.py` (`loso_folds`) before they are reported.
