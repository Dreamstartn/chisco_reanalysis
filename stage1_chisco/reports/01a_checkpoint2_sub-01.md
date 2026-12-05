# Stage 1 · Checkpoint 2 — pipeline check (sub-01, linear model)

Date: 2026-11-15. On the user's instruction, the eight Checkpoint-1 decisions (D1–D8) were adopted as proposed (`config/stage1_config.yaml`). This checkpoint covers one subject (sub-01), the linear model, both tasks, real EEG and controls C1, C3, C4, C5, C7, C7b and C8. C2 and C6 belong to the final run. No neural model has been trained, so the Checkpoint-3 pre-registration is still clean.

## Verdict

**The pipeline is valid. sub-01 shows no evidence of imagined-sentence information under the linear model.**

The checks that define a working pipeline pass:
- C3 sits at chance.
- C4 falls to chance.
- The splits share no block or sentence.
- Same-seed reruns are identical.
- The reading-window length reference (C7b) clears its shuffled control.

On the decision rule (EEG > C1, and EEG above the C3 95th percentile):
- **Task A (category): fail.** EEG 2.86% vs C1 2.68%: difference +0.18 pp, 95% block-bootstrap CI [-0.59, +0.96], p = 0.315. EEG is below the C3 95th percentile (3.19%) and below the length-only control C8 (3.25%).
- **Task B, LaBSE (primary space): fail.** Top-10 0.95% vs C1 0.79% (analytic chance 0.80%): p = 0.159, below the C3 95th percentile (0.98%).
- **Task B, TF-IDF (offline second space): nominal pass, but driven by length.** Top-10 1.07% vs C1 0.73%: p = 0.0024, above the C3 95th percentile (0.91%). When retrieval is restricted to candidates of the same character count, it disappears: normalised-rank accuracy 0.5071, CI [0.4945, 0.5197], p = 0.1326. Length is the one stimulus property already known to be decodable here, and character n-grams encode it directly.

The effect sizes are small. The best EEG cell is 1.12× chance on Task A and 1.18× on Task B (LaBSE).

![Checkpoint 2](figures/02_checkpoint2_sub-01.png)

*(a) Task A pooled balanced accuracy over 6,243 held-out imagined trials (5 leave-one-session-out folds). The dotted line is uniform chance (2.56%); the grey band reaches the 95th percentile of the C3 null (100 permutations). (b) Task B top-10 retrieval among unique test-session sentences (LaBSE space); the dotted line is analytic chance. (c) Train (dashed) and validation (solid) balanced accuracy along the ridge path, mean of 5 folds; the vertical line marks the α selected on validation (α = 0.316228) and frozen for every control.*

## Task A: 39-way category (sub-01, α = 0.316228)

| Condition | Balanced acc. | Top-5 | Macro-F1 | Note |
|---|---|---|---|---|
| EEG | 2.86% | 12.5% | 2.35% | imagined window |
| C1 | 2.68% | 12.0% | 2.32% | Gaussian noise, 5 seeds averaged |
| C3 | 2.75% |  |  | 100 perms; 95th pct 3.19% |
| C4 | 2.76% | 11.9% | 1.08% | EEG model tested on C1 noise |
| C5 | 3.49% | 16.2% | 2.09% | circular-shift null p = 0.1589 |
| C7 | 2.90% | 12.8% | 2.43% | reading window |
| C8 | 3.25% | 13.1% | 1.59% | character count only |
| EEG_random5fold | 9.21% | 24.9% | 7.44% | random 5-fold, no purge (reference) |

Statistics:
- EEG vs chance (10,000 within-session label permutations): p = 0.141.
- EEG vs C8: -0.38 pp, p = 0.770.
- Per-fold EEG balanced accuracy: 3.75%, 3.81%, 1.70%, 2.92%, 3.02%.
- The random 5-fold split inflates the score from 2.86% to 9.21%. That gap is itself a finding: same model, same alpha, only the split differs.

## Task B: sentence-embedding retrieval (LaBSE α = 31622.8; TF-IDF α = 3162.28)

| Condition | LaBSE top-10 | LaBSE median rank | TF-IDF top-10 |
|---|---|---|---|
| EEG | 0.95% | 592 | 1.07% |
| C1 | 0.79% | 626 | 0.73% |
| C3 | 0.80% |  | 0.77% |
| C4 | 0.81% |  | 0.81% |
| C5 | 0.90% | 611 |  |
| C7 | 0.92% | 593 |  |
| C8 | 1.99% | 421 |  |

EEG secondary metrics (LaBSE, mean of folds):
- Normalised-rank accuracy 0.518.
- Within-category normalised-rank accuracy 0.516.
- 2v2 accuracy 0.529.

Length dominates the LaBSE space. The length-only control reaches top-10 1.99% and normalised-rank accuracy 0.6114, far above EEG. Restricted to same-length candidates, EEG keeps 0.5146 (CI [0.4981, 0.5318], one-sided p = 0.043, exploratory and uncorrected). That is the only hint of non-length information in this subject. It is not a decision-rule metric.

## Length references (C7b)

Short (≤ 7 characters) vs long (≥ 11 characters), balanced accuracy:

| Window | EEG | Shuffled mean (20) | Shuffled max |
|---|---|---|---|
| Reading (C7b) | 53.0% | 50.1% | 52.5% |
| Imagined | 51.1% | 49.8% | 52.2% |

The reading window clears every shuffle, so the pipeline can find a stimulus effect where one is expected. The margin is much smaller than the +9.75 pp the project measured earlier with band-power **plus time-bin** features: band power alone discards the timing that carries length. The neural models see the time series, so this reference should strengthen there.

## C5 time confound

The brief says to stop if C5 is above chance. The pre-specified C5 (block index, position, position², position bins) is **not** above chance:
- 3.49% vs a circular-shift null with 95th percentile 3.75%, p = 0.1589;
- within-session permutation null: p = 0.0965.

Its components, however, show that category is weakly predictable from time (exploratory, circular-shift null):
- block index alone 3.75% (p = 0.0005);
- within-block position alone 3.33% (p = 0.0335).

So an EEG model that tracked slow drift could earn a little above chance without reading content. The real-EEG model does not even reach that level (2.86%). For the final report, **block-index-only and position-only are added as descriptive C5 variants**. The decision rule is unchanged.

A circular shift (≥ 150 trials) is the right null for any predictor that varies smoothly in time. A plain within-session label permutation destroys the strong category clustering (adjacent same-category rate 19.8%) and is anti-conservative for such predictors. For EEG it gives the same answer: circular p = 0.1564 vs permutation p = 0.1594.

## Learning curves

Panel (c) shows the expected shape. Both EEG and noise reach about 70% training balanced accuracy at weak penalty: with 610 features and about 4,900 trials, the linear model can memorise. At the selected α, EEG validation balanced accuracy is 3.77% against 2.07% for noise. EEG on the test sessions, from models fitted on the training sessions only, is 2.71%, and the refit train+validation model gives the pooled 2.86%. The validation figure is the maximum over 13 α values on one adjacent session, so it is optimistic by construction; the test score is the one that counts. The noise model sits slightly below uniform chance on validation (2.07–2.27%) because it falls back to training-set class frequencies, which differ from each validation session's mix.

## Unit tests

| Test | Result |
|---|---|
| Splits share no block and no sentence (all 5 folds, imagined and reading) | pass |
| Rerun, same seed: EEG Task A predictions | identical (max abs diff 0.0) |
| Rerun, same seed: C1 seed 0 | 2.5696% vs saved 2.5696% |
| C3 at chance | mean 2.75% vs label-permutation null mean 2.61% |
| C4 falls to chance | 2.76% |

## Implementation notes

All are logged in DEVIATIONS.md:
- "Linear" is a class-balanced ridge classifier rather than logistic regression; the brief allows either. Ridge has a closed-form path, which makes 100 C3 permutations cheap.
- After α is selected on the validation session, the model is refit on train + validation.
- C1 is computed exactly in feature space. Band power of μ + σZ equals band power of Z plus log σ², so white-noise features are generated once per seed and shifted per fold by the training-session channel variances.
- Task B α is selected on validation normalised-rank accuracy, which is smoother than top-10 near chance.
- No second neural encoder is reachable offline. A character 1–3-gram TF-IDF + SVD-256 space stands in. The cell above shows why a length-blind second space matters.

## Next: Checkpoint 3

1. Cache the remaining four subjects (about 8 min each).
2. Run EEGNet and the Conv-Transformer on validation data only, pick the primary model per task by mean validation score across subjects, and write `config/prereg.yaml` with its SHA-256 ledger entry before any neural test score is computed.

On CPU, the neural sweep (2 models × 26 folds × 5 seeds, plus 20 C3 permutations each) is the expensive part. It must run in the python kernel, because the sandbox kills detached processes.

Files:
- `results/linear_sub-01_rows.csv`, `linear_sub-01_summary.csv`, `linear_sub-01_curves.csv`, `linear_sub-01_preds.npz`
- `results/checkpoint2_extra_sub-01.csv` (circular-shift nulls, within-length retrieval)
- `src/preprocess.py`, `splits.py`, `linear_stage.py`, `run_linear.py`
