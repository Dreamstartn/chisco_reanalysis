# P2 revision — calibrated nulls and graded semantic retrieval (reviewer comments 3 and 5)

## Equivalence tests (two one-sided tests)
- Smallest effects of interest (pre-specified in the revision plan): 39-way 1 pp; 9-way 2 pp; pairwise 2 pp; paired − mispaired 2 pp; retrieval NRA 0.02.
- Intervals are 90% CIs (equivalent to two one-sided tests at α = 0.05), computed on fold-level values with df = folds − 1.
- Pairwise category: 36 pairs × 15 day-held-out folds were re-run so that fold means could be used (p2r_rung2_folds.csv). The published-summary rows (39-way, 9-way, length) are derived from the reported fold CIs.

| Test | Effect [90% CI] |
|---|---|
| 39-way topic, imagined, linear | +0.15 [-0.28, +0.58], TOST p = 0.00186, 6/15 folds positive |
| 39-way topic, imagined, EEGNet | +0.47 [-0.67, +1.60], TOST p = 0.186, 3/5 folds positive |
| 9-way category, imagined, EEGNet | +0.31 [-1.29, +1.91], TOST p = 0.0427, 6/10 folds positive |
| 9-way, imagined beyond reading, EEGNet | -0.70 [-2.37, +0.97], TOST p = 0.0943, 3/10 folds positive |
| Pairwise category, imagined only | +0.57 [+0.07, +1.06], TOST p = 8.41e-05, 10/15 folds positive |
| Pairwise, paired − mispaired | +0.14 [-0.83, +1.12], TOST p = 0.00241, 7/15 folds positive |
| Length, paired − mispaired, linear | +1.57 [+0.24, +2.89], TOST p = 0.287, 11/15 folds positive |
| Length, paired − mispaired, EEGNet | +1.34 [+0.28, +2.41], TOST p = 0.145, 8/10 folds positive |

Reading the table:
- **Bounded within the smallest effect.** Four of eight effects are bounded: the linear 39-way (upper limit +0.58 pp against 1 pp), 9-way imagined, and both pairwise tests.
- **Not shown equivalent, but not effects either.** The EEGNet 39-way (5 folds) and 9-way beyond reading have intervals too wide to show equivalence. Neither is a positive effect.
- **Length beyond reading is not excluded.** Its 90% CI lies above zero in both model classes (+0.24 to +2.89 pp linear; +0.28 to +2.41 pp EEGNet), although the pre-specified sign test was not significant (p = 0.059 and 0.055). The manuscript should describe this as a small, unresolved length residual of up to ~3 pp, not as a null. The nested-λ and adjacent-mispairing analyses (step 6) test it further.
- **Pairwise rerun.** Values differ slightly from v0.2 (imagined only +0.57 pp vs +0.87 pp; Adam/permutation stochasticity). The rerun's fold-level values replace the pair-fold pooled numbers.

## Retrieval of length-residualised LaBSE embeddings
Method:
- Ridge regression (inner leave-one-day-out λ) from window features to length-residualised LaBSE embeddings.
- Normalised rank accuracy (NRA) among length-matched test-day candidates.
- Two controls: (i) permuted training targets; (ii) a structure-preserving control that scores each prediction against the adjacent trial's sentence in the same run, or a random same-run trial (p2r_retrieval_nb.py).

| Contrast (length-matched NRA) | Discovery (15 folds) | Confirmation (12 folds) |
|---|---|---|
| Imagined vs permuted control | +0.0117 [+0.0060, +0.0173], TOST p = 0.0103, 13/15 folds positive | +0.0035 [-0.0040, +0.0109], TOST p = 0.00106, 8/12 folds positive |
| Imagined: own − neighbour sentence | -0.0011 [-0.0055, +0.0033], TOST p = 1.31e-06, 7/15 folds positive | -0.0024 [-0.0071, +0.0023], TOST p = 1.7e-05, 4/12 folds positive |
| Read+imagined: paired − adjacent-mispaired | +0.0021 [-0.0047, +0.0088], TOST p = 0.00018, 8/15 folds positive | -0.0040 [-0.0084, +0.0005], TOST p = 2.51e-05, 5/12 folds positive |
| Reading vs permuted control | +0.0158 [+0.0062, +0.0254], TOST p = 0.226, 11/15 folds positive | +0.0142 [+0.0027, +0.0256], TOST p = 0.19, 9/12 folds positive |
| Reading: own − neighbour sentence | +0.0014 [-0.0032, +0.0059], TOST p = 2.35e-06, 9/15 folds positive | +0.0050 [+0.0019, +0.0081], TOST p = 1.29e-06, 10/12 folds positive |

Interpretation:
- In the discovery cohort, imagined-window retrieval is above the permuted-target control by about 0.012 NRA (13/15 folds).
- It is equally good at retrieving the **neighbouring** trial's sentence (own − neighbour −0.001, 90% CI ±0.004).
- The signal is therefore run-local: slowly varying EEG state co-varying with locally clustered sentence content. It carries no trial-specific semantic content.
- Adding the imagined window to reading gives nothing over adjacent mispairing.
- Reading shows a small trial-specific component in the confirmation cohort (+0.005, 10/12).

## Implication for the manuscript
- The graded semantic probe asked for by the reviewer is reported.
- The naive permuted-target control would have produced a spurious "semantic" imagined effect of +0.012 NRA. Only the structure-preserving control removes it, which reinforces the paper's thesis.
- The length residual beyond reading must be described honestly as not excluded.
