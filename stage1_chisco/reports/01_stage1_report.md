# Stage 1 · Final report — honest baseline on Chisco

Date: 2026-11-16 · Dataset: OpenNeuro ds005170 v1.1.2 · Primary model: band-power ridge (registered in `config/prereg.yaml` before any test score existed) · 5 subjects, 26 held-out sessions, 29,336 imagined trials.

# Outcome: **NO GO**

No subject passes on either task. The rule, fixed before the run, required EEG to beat the noise-input control after Holm correction across the ten subject-by-task tests **and** to exceed the 95th percentile of the shuffled-label null.

| Subject | Task | EEG | C1 noise | Difference | 95% CI | p | Holm p | > C3 95th | Outcome |
|---|---|---|---|---|---|---|---|---|---|
| S01 | A | 2.86% | 2.68% | +0.18 pp | [-0.59, +0.96] | 0.315 | 1.000 | no | fail |
| S02 | A | 2.84% | 2.36% | +0.48 pp | [-0.13, +1.11] | 0.062 | 0.562 | no | fail |
| S03 | A | 4.01% | 2.77% | +1.24 pp | [+0.16, +2.32] | 0.011 | 0.108 | yes | fail |
| S04 | A | 2.47% | 2.30% | +0.17 pp | [-0.55, +0.90] | 0.310 | 1.000 | no | fail |
| S05 | A | 2.31% | 2.28% | +0.03 pp | [-0.61, +0.72] | 0.450 | 1.000 | no | fail |
| S01 | B | 0.95% | 0.79% | +0.15 pp | [-0.13, +0.44] | 0.159 | 1.000 | no | fail |
| S02 | B | 0.77% | 0.87% | -0.10 pp | [-0.36, +0.17] | 0.776 | 1.000 | no | fail |
| S03 | B | 1.03% | 0.94% | +0.09 pp | [-0.25, +0.46] | 0.327 | 1.000 | no | fail |
| S04 | B | 0.90% | 1.07% | -0.17 pp | [-0.41, +0.08] | 0.915 | 1.000 | no | fail |
| S05 | B | 0.77% | 0.97% | -0.20 pp | [-0.62, +0.27] | 0.816 | 1.000 | no | fail |

One cell comes close. **sub-03 Task A** reaches 4.01% against 2.77% for noise, +1.24 pp with a 95% interval excluding zero and an uncorrected p of 0.011. It also clears its shuffled-label null and the length control. It does not survive correction for the ten tests (Holm p = 0.108), and it is one subject out of five. It is a near-miss, not a result.

Effect sizes are small everywhere: the best cell is 1.56× chance, the median 1.02×.

![Decision](figures/04_final_decision.png)

*(a, b) One circle per subject, bar at the mean across subjects. Grey: controls that should be at chance. Blue: conditions that are expected to carry information and serve as references. (c) EEG minus noise with 95% block-bootstrap intervals; the decision reads off whether an interval clears zero after correction.*

## The pipeline is not broken

This matters because a null is only interpretable if the same pipeline can find a signal that must be there.

| Condition | S01 | S02 | S03 | S04 | S05 |
|---|---|---|---|---|---|
| **C7b reading window** | 53.0 | 59.0 | 56.5 | 54.1 | 52.7 |
|   shuffled max | 52.5 | 53.1 | 54.1 | 53.1 | 52.4 |
| **Imagined window** | 51.1 | 54.2 | 57.2 | 49.3 | 54.3 |
|   shuffled max  | 52.2 | 54.8 | 54.1 | 52.1 | 53.5 |

Short versus long sentences in the **reading** window (C7b) beats the largest of 20 shuffled runs in every subject, by +0.3 to +6.0 points. The pipeline recovers a genuine stimulus effect from the same recordings, the same preprocessing and the same splits. In the imagined window the same contrast is weaker and clears its shuffled maximum in only 2 of 5 subjects.

The other validity checks behave as specified:

- **C3 shuffled labels** sits at 2.75–3.01%, close to chance, in every subject.
- **C4**, the EEG-trained model tested on noise, falls to 2.52–2.95%.
- **C2 coloured noise**, matching each channel's training spectrum, stays at 2.32–2.94%, so spectral shape alone buys nothing.
- Reruns with the same seed reproduce exactly; splits share no recording block and no sentence.

## Task A — 39-way category, balanced accuracy (%), chance 2.564

| Condition | S01 | S02 | S03 | S04 | S05 |
|---|---|---|---|---|---|
| **EEG (imagined)** | 2.86 | 2.84 | 4.01 | 2.47 | 2.31 |
| C1 white noise | 2.68 | 2.36 | 2.77 | 2.30 | 2.28 |
| C2 coloured noise | 2.52 | 2.73 | 2.94 | 2.32 | 2.56 |
| C3 shuffled labels | 2.75 | 2.81 | 3.01 | 2.76 | 2.80 |
| C4 noise at test | 2.76 | 2.52 | 2.95 | 2.77 | 2.52 |
| C5 time position only | 3.49 | 3.80 | 3.49 | 3.21 | 3.50 |
| C6 rest window | 2.42 | 3.15 | 3.32 | 3.10 | 3.30 |
| C6b raw imagined window | 3.32 | 3.22 | 3.02 | 2.49 | 3.09 |
| C7 reading window | 2.90 | 3.13 | 4.58 | 2.95 | 2.63 |
| C8 sentence length only | 3.25 | 3.22 | 3.33 | 3.30 | 3.51 |
| EEG, random 5-fold (reference) | 9.21 | 8.96 | 8.14 | 7.88 | 8.73 |

## Task B — retrieval among the held-out session's sentences, top-10 (%), chance ≈ 0.90

| Condition | S01 | S02 | S03 | S04 | S05 |
|---|---|---|---|---|---|
| **EEG (imagined)** | 0.945 | 0.766 | 1.033 | 0.897 | 0.770 |
| C1 white noise | 0.794 | 0.866 | 0.943 | 1.070 | 0.969 |
| C3 shuffled labels | 0.804 | 0.782 | 0.990 | 0.974 | 0.944 |
| C4 noise at test | 0.807 | 0.747 | 0.959 | 0.981 | 0.928 |
| C5 time position only | 0.897 | 0.766 | 1.033 | 1.009 | 0.977 |
| C7 reading window | 0.924 | 1.001 | 1.070 | 0.928 | 0.867 |
| C8 sentence length only | 1.986 | 2.127 | 2.533 | 1.618 | 1.446 |

In LaBSE space, EEG is **below** the noise control in 3 of 5 subjects. The offline TF-IDF stand-in nominally beats noise in sub-01 (p = 0.002) and sub-02 (p = 0.031), but that space encodes character counts directly, and the Checkpoint 2 analysis showed the effect vanishes when candidates are matched for length. Pooled over all 29,336 trials the rank of the true sentence is almost uniform (mean normalised rank 0.505 against 0.5 for chance).

![Diagnostics](figures/05_final_diagnostics.png)

*(a) EEG balanced accuracy per held-out session. (b) The same model and penalty under the registered split and under a random 5-fold split. (c) Row-normalised confusion matrix for sub-03, the strongest subject; the brightest cell is 0.50 and one category absorbs 23% of all predictions. (d) Rank of the true sentence pooled over subjects, against the uniform expectation.*

## What does carry information

Three things predict the semantic category better than the imagined EEG does, and they are all properties of the experiment rather than of inner speech.

**Sentence length.** C8, a model given only the character count, reaches 3.22–3.51% on Task A — above EEG in 4 of 5 subjects — and 1.45–2.53% top-10 on Task B, roughly twice EEG in every subject.

**Position in time.** C5, a model given only the block index and the position of the trial within its block, reaches 3.21–3.80%, above EEG in 4 of 5 subjects.

**Recording state generally.** A random 5-fold split lifts the same model and the same penalty from 2.31–4.01% to 7.88–9.21%, a factor of 2.0 to 3.8. This reproduces, under a registered protocol, the leakage effect that explains the published Chisco benchmark.

Because a permutation of labels destroys the strong temporal clustering of categories (neighbouring trials share a category 19.8% of the time), these time-structured predictors were also tested against a circular-shift null, which preserves it. One-sided p-values:

| Predictor | S01 | S02 | S03 | S04 | S05 |
|---|---|---|---|---|---|
| **EEG (imagined)** | 0.156 | 0.423 | 0.039 | 0.738 | 0.982 |
| C5 full metadata model | 0.159 | 0.069 | 0.221 | 0.184 | 0.265 |
|   block index only | 0.000 | 0.000 | 0.076 | 0.720 | 0.637 |
|   within-block position only | 0.033 | 0.015 | 0.242 | 0.005 | 0.006 |
| C8 sentence length | 0.101 | 0.108 | 0.007 | 0.037 | 0.040 |
| C6 rest window | 0.926 | 0.107 | 0.108 | 0.135 | 0.027 |
| C6b raw imagined window | 0.006 | 0.063 | 0.759 | 0.757 | 0.211 |

Read carefully, this says:

- The pre-specified C5 model is **not** significant against the circular null in any subject, so the brief's stop rule for a time confound does not fire.
- Its components are: within-block position alone is significant in 4 of 5 subjects, block index alone in 2 of 5. A model that tracked slow drift could therefore earn a little above chance without reading content.
- Sentence length is significant in 3 of 5 subjects.
- **EEG itself is significant in 1 of 5 subjects** (sub-03, p = 0.039), the same near-miss cell as in the main table.

## The rest-window control, and one exploratory observation

C6 compares the post-imagery rest gap with a matched imagined window, both re-derived from the raw recordings under one minimal pipeline (128 channels, no ICA, no autoreject).

| Condition | S01 | S02 | S03 | S04 | S05 |
|---|---|---|---|---|---|
| C6b raw imagined window | 3.32 | 3.22 | 3.02 | 2.49 | 3.09 |
|   C6b raw, shuffled | 2.61 | 2.75 | 3.22 | 2.72 | 2.63 |
| C6 rest window | 2.42 | 3.15 | 3.32 | 3.10 | 3.30 |
|   C6 rest, shuffled | 2.77 | 2.76 | 3.01 | 2.74 | 2.74 |

The rest window is not distinguishable from its own shuffled control in 4 of 5 subjects, so the scores are not slow drift or carry-over from the preceding trial. sub-05 is the exception (p = 0.027 against the circular null).

Worth flagging for Stage 2 rather than for this decision: the **raw** imagined window — which still contains the ocular and muscular components that ICA removes from the released derivatives — is significant against the circular null in sub-01 (3.32%, p = 0.006), while the cleaned window for the same subject is not (2.86%, p = 0.156). One subject, exploratory, not in the decision rule. The natural reading is that the artefacts ICA removes carry a little category-correlated information, which is a reason to keep the cleaning, not to drop it.

## Limitations

- **Linear primary model.** The three networks were compared on validation sessions at Checkpoint 3 and none beat band power; their test-set evaluation is a secondary analysis that has not yet run (it needs the cluster).
- **Selection is not nested.** Each session serves as validation in one fold and as test in the next.
- **Upstream cleaning.** ICA and autoreject were fitted by the dataset authors within each run, so they do not leak across sessions, but they are data-dependent cleaning inside each test session.
- **Band power discards timing.** The primary features are five band powers per channel; the reading-window length effect is much larger with time-resolved features (+9.75 pp in earlier project work against +0.3 to +6.0 points here).
- **Channel identity** in the released derivatives is not established, so no topographic claim is made.
- **Five subjects**, one corpus, one language, one imagined-speech paradigm.

## What this supports, and what it does not

Supported: under leakage-free evaluation, with the pipeline validated on a positive control from the same recordings, **semantic category and sentence identity are not recoverable from the Chisco imagined-speech window with linear spectral features**, while sentence length and recording position are. The published benchmark's headline numbers are reproduced only when the split rule allows recording state to leak.

Not supported: any claim that inner speech is absent from EEG, or that no model could decode it. This is a statement about this corpus, this window, this feature set and this model class.

By the brief's own rule, Stage 2 does not start: "No go — no subject passes, and C7 reading window works → write up as a negative result with the protocol."

## Unit test log

| Test | Result |
|---|---|
| Splits share no recording block and no sentence (all 26 folds, both windows) | pass |
| Same seed reproduces predictions exactly | pass (max abs difference 0.0) |
| C3 at chance | 2.75–3.01% against 2.56% |
| C4 falls to chance | 2.52–2.95% |
| C2 at chance | 2.32–2.94% |
| Frozen penalties reproduce those registered in `config/prereg.yaml` | pass (5/5 subjects) |
| sub-01 reproduces its Checkpoint 2 numbers | pass (2.8625% both times) |

## Files

- `results/final_decision.csv` — the table above, with intervals and corrected p-values.
- `results/final_conditions_A.csv`, `final_conditions_B.csv` — every condition by subject.
- `results/final_circular_nulls.csv` — circular-shift nulls.
- `results/linear_<subject>_rows.csv`, `_summary.csv`, `_preds.npz`, `_curves.csv` — per subject.
- `config/prereg_draft.yaml`, `config/prereg.yaml`, `config/PREREG_LEDGER.md` — what was fixed, and when.
- `reports/00_data_audit.md`, `01a_checkpoint2_sub-01.md`, `01b_checkpoint3_prereg.md` — the earlier checkpoints.
- `DEVIATIONS.md` — every change from the original plan, with its reason.
