# Stage 1 · Checkpoint 3 — pre-registration

Date: 2026-11-16. The validation sweep ran on nit-hpc (job `15681699`): **468 trainings, 0 failures, 0 test-session rows read**. The frozen rule in `config/prereg_draft.yaml` has been applied and its outcome registered as `config/prereg.yaml`. No test-set score exists for any neural model.

## Outcome

**The rule selects the linear model for both tasks.** The hybrid is the best of the three networks on both tasks but does not beat band-power ridge regression.

![Model selection](figures/03_checkpoint3_selection.png)

*(a, b) Validation scores: one open circle per subject (each already the mean over that subject's folds at its best learning rate), the bar is the mean over subjects. (c) Mean training and validation loss per epoch over all 78 Task A runs of each network; the dotted line is the loss of predicting the class prior.*

### Task A — 39-way category, validation balanced accuracy (%), chance 2.564

| model | sub-01 | sub-02 | sub-03 | sub-04 | sub-05 | mean |
|---|---|---|---|---|---|---|
| linear (band power) | 3.766 | 2.678 | 3.047 | 2.862 | 2.790 | 3.029 |
| EEGNet | 2.641 | 2.611 | 2.705 | 2.274 | 2.960 | 2.638 |
| Conv-Transformer | 2.314 | 2.630 | 2.976 | 2.421 | 2.294 | 2.527 |
| hybrid (DV-EEGFormer) | 2.737 | 3.114 | 3.153 | 2.937 | 2.728 | 2.934 |

### Task B — LaBSE retrieval, validation normalised-rank accuracy, chance 0.5

| model | sub-01 | sub-02 | sub-03 | sub-04 | sub-05 | mean |
|---|---|---|---|---|---|---|
| linear (band power) | 0.5189 | 0.5197 | 0.5047 | 0.4985 | 0.5026 | 0.5089 |
| EEGNet | 0.5108 | 0.5042 | 0.5020 | 0.5086 | 0.4986 | 0.5049 |
| Conv-Transformer | 0.5039 | 0.4997 | 0.5079 | 0.5032 | 0.5011 | 0.5031 |
| hybrid (DV-EEGFormer) | 0.5053 | 0.5143 | 0.5099 | 0.5031 | 0.5000 | 0.5065 |

Per-subject learning rates and penalties are in `config/prereg.yaml` and `results/val/selected_hyperparameters.csv`.

## Three observations recorded now, so they cannot be invented later

1. **The larger linear grid does not explain the ranking.** The linear model is tuned over 13 penalties against 3 learning rates for the networks. Restricting it to 3 penalties chosen by position rather than by score (1e-1, 1e2, 1e5) gives 3.008% on Task A and 0.5066 on Task B, against 3.029% and 0.5089 with all 13.
2. **Fold by fold the models are nearly indistinguishable.** At each model's selected setting, the hybrid beats the linear model in 13 of 26 folds on Task A (mean -0.088 pp) and 11 of 26 on Task B. EEGNet and the Conv-Transformer win 8 to 11 folds. The ordering in the tables above rests on differences of a few tenths of a percentage point.
3. **The networks overfit from the first epoch.** Validation loss is lowest at epoch 0 or 1 in most runs (52 of 78 hybrid runs stop at epoch 0) and then rises while training loss keeps falling. Capacity is not what limits them: with about 4,100 training trials and 100k weights, they memorise before they generalise. This is the neural counterpart of the Checkpoint 2 learning curves, where the linear model reached 70% training accuracy with validation at chance.

Every candidate sits within about 0.5 pp of chance on Task A and within 0.01 of chance on Task B. **These are selection scores, not evidence of decoding.** Whether any of it is real is what Checkpoint 4 tests, against the controls.

## About the hybrid (DV-EEGFormer)

You asked for a model that might outperform. It was added before any neural score existed, and it is the best network of the three: +0.30 pp over EEGNet and +0.41 pp over the Conv-Transformer on Task A, best of the three in 4 of 5 subjects. Those margins are small, and it still loses to band power. The design choices are the ones the audit suggested: per-trial standardisation (against the session drift measured on day-held-out folds), filters at three time scales, and separate waveform and log-power views of each window so that phase-locked and induced activity reach the Transformer separately.

I would not claim novelty for the architecture class — convolution-plus-Transformer models for EEG are well established. What is defensible is that it was pre-registered as a candidate, selected by a rule fixed in advance, and measured against the same controls as everything else.

## Compute

| | |
|---|---|
| Data | 11.8 GB of cleaned arrays uploaded from this PC in 49 pieces, each verified by SHA-256; reassembled and verified per subject |
| Sweep | 64 CPUs, 16 trainings at a time, 23.5 CPU-hours total, about 2.6 h wall clock |
| Speed | 10 s per epoch for EEGNet, 9 s for the Conv-Transformer, 13 s for the hybrid, on full folds |
| Cleanup | All inputs, workdirs and job folders deleted; scratch is back to 0 bytes |

EEGNet's fast form was re-verified on the cluster: largest relative difference from the reference 1.6e-6.

## Next: Checkpoint 4

The primary model is the linear one, which is already implemented and controlled (`src/run_linear.py`). The final run is:

1. All five subjects, EEG plus C1–C8, 5 seeds, on the test sessions.
2. The three networks reported as secondary, EEG only, at the frozen learning rates.
3. C6 needs the rest window re-derived from the raw recordings, with a matched imagined window.
4. Block bootstrap, permutation nulls, Holm correction across the ten subject-by-task cells, then the decision table.

Task A for five subjects took about 50 minutes on this PC at Checkpoint 2, so the full control set is feasible locally; the neural secondary runs would go back to the cluster.

Files: `config/prereg.yaml`, `config/PREREG_LEDGER.md`, `results/val/sweep_val.csv`, `sweep_curves.csv`, `selection_taskA.csv`, `selection_taskB.csv`, `selected_hyperparameters.csv`, `reports/figures/03_checkpoint3_selection.png`.
