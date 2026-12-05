# config/approved_decisions.md — Stage 2

Approved by the user on 2026-11-16, before any model was trained.

| # | Decision | Status |
|---|---|---|
| E1 | **Split A'**: train para1 days 1-4 excluding the 252 test sentences (3,488 trials, 872 sentences); test para2 days 5-8 (252 items, k up to 16) | adopted |
| E2 | Crop 2.80 s from inner-speech onset, dropping the two 4-character sentences; 2.0 s as a sensitivity check | adopted |
| E3 | C5' (position-only, trained para1, tested para2) is mandatory, not reassurance: para1-vs-para2 position correlation is -0.24, reduced but not zero | adopted |
| E4 | Report retrieval within category as well as overall | adopted |
| E5 | Select channels by `channels.tsv` type, never by index | adopted |
| E6 | Build one minimal pipeline from raw EDF, reusing the Stage 1 C6 code | adopted |
| E7 | Re-derive for Stage 2; use the earlier derivatives only for cross-checking | adopted |
| E8 | The leftover 0.90 GB `.crswap` file can be deleted by the user | noted |

Added by the user in the same message:

| # | Decision | Status |
|---|---|---|
| E9 | **The headline is the slope**: k = 1 versus k = 16 on the same test items under A'. Same model, same training data, same sentences; only the averaging changes. The absolute score is secondary and is NOT comparable with Stage 1's Chisco number, because A' also changes the text set and the paradigm | adopted |
| E10 | Pre-register the minimum detectable slope for 252 test items (computed below) | adopted |
| E11 | Keep Option A at k <= 4 as a recording-state check: its four repetitions come from one day, so if A beats A' at matched k, the gap is recording state rather than signal | adopted |

## E10: power, computed on the design (no EEG used)

Per-item normalised-rank accuracy is uniform on (0,1) under the null, so its SD is 0.289 and the standard error over 252 items is 0.0182.

| Correlation between the k=1 and k=16 scores | Smallest detectable k=1 -> k=16 gain (one-sided, 80% power) |
|---|---|
| 0.0 | 0.064 |
| 0.3 | 0.054 |
| 0.5 | 0.045 |
| 0.7 | 0.035 |

Because averaging k trials should improve the signal-to-noise ratio by about sqrt(k), a single-trial gain of d predicts roughly 4d at k = 16:

| Single-trial gain | Predicted gain at k = 16 | Detectable? |
|---|---|---|
| +0.005 | +0.020 | no |
| +0.010 | +0.040 | borderline |
| +0.020 | +0.080 | yes |

**So Stage 2 can only detect the effect it is looking for if the single-trial effect is about +0.01 NRA or larger.** For reference, the earlier work on this corpus measured single-trial NRA above its permutation mean at -0.0003 for sub-01 and +0.059 for sub-02, under a different (position-confounded) split.

Top-10 retrieval with 252 candidates: chance 3.97%, and the standard error of a proportion over 252 items is 1.23 pp.
