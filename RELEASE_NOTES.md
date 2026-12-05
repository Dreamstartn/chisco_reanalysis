# Release notes: cleaned copy of imagined_speech_repo (2026-12-05)

Built from the working repository without changing it. Differences from the original:

- Added `LICENSE` (MIT for code, CC BY 4.0 for tables/reports/figures) and `CITATION.cff`.
- Added `repo_paths.py` + `paths.example.cfg`: one place for every data/model path
  (environment variable, then `paths.local.cfg`, then `./data/...`).
- Removed hard-coded drive letters and home folders from: `chisco_data.py`, `p2r_embed.py`,
  `p2r_emg_extract.py`, `run_confirm.py`, `run_final_local.py`, `run_final_local_pass2.py`,
  `audit_pkl.py`, `audit_edf.py`, `extract_raw_windows.py`, `preprocess.py`, `cofett_cp2.py`,
  `cofett_epochs.py`, `scan_edf.py`, `stage1_config.yaml`, and the three HPC job scripts (now `$SCRATCH`).
- `run_final_local*.py`: read `meta_imagine_all.csv` from `stage1_chisco/hpc/` and embeddings from
  `stage1_chisco/data/embeddings/` (the duplicate copies in `hpc/bundle/` were removed).
- `chisco_data.py` was byte-identical in `stage1_chisco/src/` and `p2_chisco_reanalysis/src/`;
  it now lives once in `common/chisco_data.py`, and both folders keep a small shim so
  `import chisco_data as cd` still works.
- Removed duplicate files in `stage1_chisco/hpc/bundle/`, smoke-test result folders, `*.log`/`*.out`
  files and raw prediction pickles.
- Redacted local user/workspace paths from `stage1_chisco/data/audit/edf_log.txt`.
- README: corrected the Chisco trial count (6,681 is presentations per subject by design;
  the preprocessed release has 29,336 imagined epochs), removed the manuscript folders
  (`paper/`, `paper_p2/`; distributed separately), added setup steps and the sub-04/05 known issue.
- No secrets were found. API keys are read only from `SCOPUS_API_KEY` / `OPENALEX_API_KEY`.
