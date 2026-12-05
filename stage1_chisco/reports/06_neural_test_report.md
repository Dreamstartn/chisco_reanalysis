# Chisco Stage 1, secondary analysis: the three neural models on the held-out test sessions

Registered at Checkpoint 3 and never run until now. 3 models x 2 tasks x 26 folds x 5 seeds =
**780 trainings, 0 failures**, run locally on the cached epochs. Hyperparameters were frozen before
the run, so there is no selection risk. This analysis is **descriptive**: the Stage 1 NO GO rests on
the registered linear primary model.

![Neural test results]({{artifact:1f8e5711-a77b-4a5f-badb-225ba9973765}})

## Result: no network clears its controls in any subject

**Task A — category, test balanced accuracy (%), chance 2.564**

| subject | EEGNet | Conv-Transformer | DV-EEGFormer | linear primary | C1 noise | C3 95th pct | C8 length only |
|---|---|---|---|---|---|---|---|
| S1 | 2.579 | 2.654 | 2.861 | 2.862 | 2.685 | 3.188 | 3.247 |
| S2 | 2.479 | 2.625 | 2.680 | 2.844 | 2.362 | 3.192 | 3.217 |
| S3 | 2.587 | 2.939 | 2.812 | 4.007 | 2.771 | 3.638 | 3.330 |
| S4 | 2.409 | 2.398 | 2.484 | 2.475 | 2.302 | 3.274 | 3.302 |
| S5 | 2.561 | 2.339 | 2.606 | 2.311 | 2.277 | 3.281 | 3.508 |

- **0 of 15** model x subject cells beat the shuffled-label 95th percentile — the registered bar.
- **0 of 15** beat the sentence-length-only baseline (C8).
- 12 of 15 exceed the white-noise control C1, all by less than 0.4 points, which is well inside the
  C3 spread.
- The best cell is the Conv-Transformer on sub-03 at **2.939 %**, below that subject's linear
  primary (4.007 %) and far below its C3 95th percentile (3.638 %).
- The three networks beat the linear primary in only 4 of 15 cells, and never where it mattered.

**Task B — sentence retrieval, test NRA, chance 0.5**

| subject | EEGNet | Conv-Transformer | DV-EEGFormer |
|---|---|---|---|
| S1 | 0.5018 | 0.5005 | 0.5034 |
| S2 | 0.5000 | 0.5037 | 0.5129 |
| S3 | 0.5036 | 0.5046 | 0.5033 |
| S4 | 0.4998 | 0.4984 | 0.5019 |
| S5 | 0.5025 | 0.4968 | 0.4969 |

Largest deviation from chance in any cell: **+0.013** (DV-EEGFormer, sub-02). Ten of 15 are
nominally above 0.5 and five below — the scatter of a null.

## What this settles

The new hybrid, DV-EEGFormer, does not rescue the result: it is the best of the three networks in
9 of 15 Task A cells, and it is still at chance. **O2 has no object to explain on this corpus** —
there is no condition in which a model exceeds its noise, shuffled-label and metadata controls, so
there is nothing whose importance maps would be meaningful.

## "You barely trained them" — the objection, and the answer

Because the stopping epoch is the frozen Checkpoint 3 `best_epoch`, most networks trained for about
one epoch (mean frozen epochs: Conv-Transformer A 1.54, EEGNet B 1.38, EEGNet A 1.00,
Conv-Transformer B 0.88, hybrid A 0.38, hybrid B 0.00 in every fold). Stated bare that reads as
undertraining. It is not: it is what early stopping on a held-out session selected, and the
excluded smoke-test run shows what happens when the model is trained 100x longer.

**sub-01, EEGNet, Task A, fold 1 — the one run under the original code (100 epochs, best_epoch 96):**

| quantity | value |
|---|---|
| in-sample "validation" balanced accuracy at epoch 0 | 4.55 % |
| in-sample "validation" balanced accuracy at epoch 96 | **27.01 %** |
| **held-out test-session balanced accuracy** | **2.07 %** |
| chance | 2.564 % |

Training 100x longer multiplies the apparent score by six and leaves the honest score **below
chance**. The short training schedules are the registered rule working, not a shortcut.

## Two defects found while preparing this run

Both would have corrupted the result silently had it run on the cluster as prepared.

**1. Early stopping could not fire in test mode.** `run_final_neural.sh` refits on train+validation
but still early-stops on the validation loss, which is then in-sample. The loss keeps falling,
`best_epoch` keeps advancing, the patience break never triggers, and every training runs to
`max_epochs = 100` with the lowest-in-sample-loss checkpoint selected. Checkpoint 3 had already
established that these networks overfit from epoch 0-1, so this would have scored the most overfit
model available. Evidence is kept at `results/_excluded_smoketest/`: one run under the original code
reached **100 epochs with best_epoch 96**.

The fix uses only frozen numbers: refit on train+validation for exactly the epoch count selected at
Checkpoint 3 (`best_epoch` from `sweep_val.csv`, seed 0). All 780 tasks matched a frozen epoch
count, 0 unmatched. Total work fell from 78,000 epochs to 1,455. Verified afterwards: every one of
the 780 outputs has `epochs == best_epoch + 1`.

**2. Every Task B training crashed** with `0xC06D007F` (delay-load: procedure not found) and empty
stderr — 390 cells, the entire retrieval half. On this host numpy has no working BLAS/LAPACK when
the interpreter is launched outside the kernel's activated environment; Task A touches neither,
Task B calls `np.linalg.svd` in `TextSpace.fit` and `@` matmuls in `transform` and `retrieval`.
Putting conda's `Library\bin` on PATH fixes numpy and **breaks torch** (`shm.dll`, WinError 127),
so both cannot be satisfied at once. Those three operations now go through torch, which ships its
own BLAS/LAPACK. Identical float64 arithmetic; SVD right singular vectors are unique up to sign and
a sign flip in the target basis is absorbed by training.

## Verification of the torch BLAS path

All 390 Task B cells ran through code that did not exist when the Stage 1 validation sweep was
produced, so the rerouting was checked rather than argued.

Note first that the **linear primary was never affected**: it builds its target space with
scikit-learn's `PCA(0.95, svd_solver="full")` in `linear_stage.py`, not with the `train_neural.py`
`TextSpace`. The code that changed is the one that produced the Checkpoint 3 validation sweep, so
that is what the new path is compared against.

**Direct comparison on sub-01, fold 1** (5,130 training sentences), numpy path recomputed in an
environment where numpy's BLAS works:

| quantity | result |
|---|---|
| PCA dimension k | 157 both |
| mean vector, max abs difference | **0.0** |
| basis W, max abs difference after per-column sign alignment | **0.0** |
| per-column abs cosine, minimum | 0.99999999999999 |
| targets, max abs difference after sign alignment | **0.0** |
| `retrieval()` on identical predictions | bit-identical in all five metrics |

**Against the cluster, on every fold.** The PCA dimension is a deterministic function of the
singular values through the 95 %-variance rule, so it is a sharp test of the SVD. Recomputing it
locally through the torch path for all 26 Task B folds and comparing with `n_out` as recorded by the
cluster's numpy code: **26 of 26 match exactly** (`results/blas_path_check.csv`).

A full cross-platform rerun of a trained cell was deliberately not used as the check: training
determinism across Linux and Windows with different BLAS is not what changed here, so a mismatch
there would have been uninformative.

## Files

- [06_neural_test.png]({{artifact:1f8e5711-a77b-4a5f-badb-225ba9973765}}) — the figure
- [final_neural_vs_controls.csv]({{artifact:37e82a73-52d4-4179-8569-fb0723422f48}}) — every cell against its registered controls
- [final_neural_taskA.csv]({{artifact:02ff67bd-6c89-4df3-a1e6-d9e0d2b316a5}}), [final_neural_taskB.csv]({{artifact:d213f101-8996-4c49-a4f7-14584ecce7ef}}) — per subject x model
- [final_neural_rows.csv]({{artifact:9c89ec8d-0c14-44e2-a250-a775d6b3e81c}}) — all 780 trainings
- [blas_path_check.csv]({{artifact:1b49793b-c6aa-46dc-87fa-be5d2b27f2b7}}) — PCA dimension, torch path vs cluster, all 26 Task B folds
