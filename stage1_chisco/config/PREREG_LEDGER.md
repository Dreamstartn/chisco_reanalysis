# config/PREREG_LEDGER.md

There is no git on this machine, so registration is by SHA-256. Each entry is appended, never edited.
A copy of each registered file is also saved as an artifact in the analysis app, which keeps its own timestamp.

| # | Time (local) | File | SHA-256 | State of knowledge when registered |
|---|---|---|---|---|
| 1 | 2026-11-15T23:47:29+05:30 | config/prereg_draft.yaml | 2714fd228515e43d111cf3652344da297e2edc9727cfc4f99e58bb4aad9166e1 | Linear model: sub-01 test scores seen (Checkpoint 2); validation scores for all five subjects seen. Neural models: no validation or test score computed; only 2-3 epoch smoke runs on 512 trials of sub-01 fold 1 to check that the code runs. |
| 2 | 2026-11-15T23:59:11+05:30 | hpc/bundle/run_sweep.sh (amendment) | 89ef3ad69728c10de709a5ad03898015f6f8773276e7d9d3e63e5dcee0ae164b | Resources only: 64 CPUs / 16 parallel trainings (was 100 / 25) and a 24 h limit (was 12 h), to fit the 76 idle CPUs; removed a redundant cd. No change to models, settings or the selection rule. Still no neural validation or test score. |
| 3 | 2026-11-16T05:33:56+05:30 | config/prereg.yaml | a9a4c53e2b9c432a9788a0b992154bb27e5761667b5cb0e9564cd686df98c5c7 | Validation sweep complete (468 trainings, nit-hpc job 15681699, 0 failures, 0 test rows read). The frozen rule selects the linear model for both tasks; learning rates and penalties per subject are fixed. Still no test-set score for any neural model. |
