# Stage 2, Checkpoint 2 — repetition-based decoding on COFETT, sub-01

Dataset: OpenNeuro **ds006317 v1.1.1** (COFETT / "Chisco-2.0"), subject **sub-01**.
Split: **Option A'** as approved — train on `para1` (recording days 1–4) with the 252 test
sentences purged; test on `para2` (days 5–8), where each of those sentences was imagined
**16 times**. The split is day-disjoint, sentence-disjoint, and task-disjoint.

Primary question (decision E9): does the retrieval score **rise with the number of renditions
averaged**, k = 1 → 16? The absolute score is secondary and is not comparable with Stage 1.

**Outcome: no. The scaling curve is flat at chance in every averaging order tested**, and a
direct EEG-to-EEG test — which uses no text model at all — finds no sentence-specific signal to
average in the first place, while the same procedure identifies the recording run from the same
features without difficulty.

![Checkpoint 2, sub-01]({{artifact:db275ace-a118-4bd6-a5ef-914d447c3f18}})

---

## 1. What was built

**Epochs** (`cofett_epochs.py`). 124 EEG channels selected by `channels.tsv` type — VEO/HEO sit at
indices 63–64, not at the end, so positional slicing would have been wrong. Per epoch: 0.5 s pad,
50 Hz notch, 1–100 Hz band-pass, resample 500 → 250 Hz, trim the pad, EOG regression on VEO/HEO,
common average reference. Windows: **recall 2.80 s** from `recall_onset`, reading 1.50 s from
`read_onset`.

All 8,528 sub-01 trials were extracted (4,496 `para1` + 4,032 `para2`), matching the design with
none missing. Cache: `E:\chisco2.0\stage2_cache\sub-01_{recall,reading}.npy` (2.96 + 1.59 GB).

**Crop rule (E2).** The recall window is `0.4 × (chars + 1)` seconds, so it is shorter than 2.80 s
for sentences of five characters or fewer. 68 trials were dropped — **9 whole `para1` sentences and
2 whole `para2` sentences**, never a partial sentence. The audit had reported only the two `para2`
cases; the other nine are `para1`-only sentences and were not in that count. Final split:
**3,460 training trials / 865 sentences; 4,000 test trials / 250 sentences.**

**Model.** Band-power ridge (log₁₀ Welch in delta/theta/alpha/beta/gamma, 48–52 Hz excluded;
124 ch × 5 bands = 620 features) onto LaBSE sentence embeddings, PCA-95% fitted on the training
sentences only. Ridge penalty chosen on a held-out fifth of the **training** sentences
(α = 316); no test-day data entered any choice. Test items are the mean of k epochs of the same
sentence, drawn without replacement, 20 draws per k (1 at k = 16, where the draw is unique).
Scoring: normalised-rank accuracy among the 250 test sentences, chance 0.5.

## 2. The scaling curve, in both averaging orders (panel a)

Checkpoint 2 as first run built each test item as the mean of k **epochs** and took band power
afterwards. That is time-domain averaging: it helps only for activity phase-locked to recall onset,
and it drives induced power — the signal class most likely to carry imagined speech — toward zero.
The curve was therefore rerun with the averaging done on the **band-power vectors** instead, which
is the operation appropriate for induced activity, and with a third variant that averages linear
power before taking the logarithm. Training is identical in all three; only the construction of the
test item changes.

| k | band power averaged | power averaged | waveform averaged | C1 white noise | C3 shuffled |
|---|---|---|---|---|---|
| 1 | 0.4948 | 0.4948 | 0.4975 | 0.5014 | 0.4988 |
| 2 | 0.4950 | 0.5004 | 0.4949 | 0.5015 | 0.5047 |
| 4 | 0.4937 | 0.4953 | 0.4941 | 0.5026 | 0.5075 |
| 8 | 0.4897 | 0.5010 | 0.4962 | 0.4980 | 0.5006 |
| 16 | 0.4888 | 0.5044 | 0.5047 | 0.4989 | 0.5116 |

k = 1 → 16 gain: **−0.0060** (band power averaged), **+0.0096** (power averaged), **+0.0072**
(waveform averaged). The pre-registered minimum detectable gain at 80 % power — one-sided, 250
items, correlation 0.5 between the two scores — is **+0.045**, the shaded band in panel (a). All
three orders are inside the noise, none is monotone, and the feature-space order is if anything the
flattest. An oracle sweep over all 13 ridge penalties **on the test split** — an upper bound, never
a selection — tops out at 0.5075.

The averaging-order objection is therefore answered: the flat curve is not an artefact of
suppressing induced activity.

## 3. Is there any sentence-specific signal to average? (panel d)

The first version of this section rested on waveform split-half reliability (r = +0.0008 same
sentence, +0.0014 different sentences). Under induced activity that result is expected and proves
little, so the test was redone as a direct **EEG-to-EEG identification**: average 4 renditions of a
sentence from days 5-6, average 4 from days 7-8, and ask whether the second set's nearest
neighbour among the candidates is its own sentence. **No text model is involved**, so the test is
not limited by LaBSE, and no model is trained, so it cannot be limited by a decoder either. Every
figure below is the mean of 20 random draws.

### 3.1 Across five representations

Band power discards phase, cross-channel structure and temporal detail, so the test was repeated on
representations built to carry exactly those. The candidate set is matched to the run control at 16
candidates in the figure; the 250-candidate version is given here too. Chance is 0.5 and the
standard error over 250 items is **0.018**.

| representation | dims | sentence, 250 cand. | z | sentence, 16 cand. | position-matched | **same run, 16 cand.** |
|---|---|---|---|---|---|---|
| band power (5 bands) | 620 | 0.5050 | +0.27 | 0.5044 | 0.4943 | 0.767 |
| time-resolved band power | 4,340 | 0.5059 | +0.32 | 0.5056 | 0.4947 | 0.754 |
| random CNN (untrained) | 2,048 | 0.5149 | +0.82 | 0.5149 | 0.5024 | 0.700 |
| channel covariance | 7,750 | 0.5211 | +1.16 | 0.5217 | 0.4959 | 0.873 |
| covariance 8–30 Hz | 7,750 | 0.5134 | +0.73 | 0.5134 | 0.4937 | 0.843 |

Sentence identification is at chance in every representation - the largest deviation is channel
covariance at z = +1.16, which does not clear a one-sided 5 % threshold - and **position-matched
identification is at chance in all five** (0.4937 to 0.5024). The same features, the same metric and
the same four trials per half identify **which recording run** a set came from at 0.70 to 0.87.

Two things follow. The null is no longer specific to band power: it survives channel covariance
(which carries the cross-channel structure band power discards), its 8-30 Hz variant,
time-resolved power, and an untrained random-projection CNN embedding. And the small positive
drift in the 250-candidate column, which disappears under position matching, is the same positional
confound that panel (b) measures - visible here with no model trained at all.

### 3.2 Dependence on k, in band power

| halves drawn | k per half | r same | r different | identification, 250 | position-matched |
|---|---|---|---|---|---|
| random | 1 | -0.0055 | +0.0055 | 0.4900 | 0.4813 |
| random | 2 | +0.0023 | +0.0047 | 0.4974 | 0.4775 |
| random | 4 | -0.0202 | +0.0040 | 0.4819 | 0.4458 |
| different days | 1 | +0.0112 | +0.0048 | 0.5043 | 0.5026 |
| different days | 2 | +0.0098 | +0.0050 | 0.5052 | 0.5004 |
| different days | 4 | +0.0105 | +0.0040 | 0.5050 | 0.4943 |

The **different-days** rows are the ones to read: random halves drawn from the same pool of 16 are
weakly negatively dependent by construction, which is why those cells sit below chance. In the
clean rows the same-sentence correlation is +0.010 against +0.004 for different sentences, and
identification does not improve from k = 1 to k = 4. The waveform version of the same test is also
at chance (0.4861 across 250 candidates, 0.4573 position-matched).

**k is capped at 4 here for a mechanical reason** (deviation #14). At k = 8 the two halves exhaust
all 16 renditions, so the second is 2 x (sentence mean) - the first and the halves are
anti-correlated by construction; the k = 8 cell in the first run of this test (0.3732) is that
artefact, not a result.

## 4. Controls

| control | result | reading |
|---|---|---|
| **C1** white noise with training channel variances, averaged over the same k | 0.490–0.504 | at chance at every k |
| **C3** test labels permuted | 0.494–0.507 | at chance at every k |
| **C9** rendition identity from the averaged signal | r = +0.749 (k=1), +0.393 (k=4) | features are informative — about recording state |
| **C7b** reading-window length, ≤7 vs ≥10 characters | 0.5228 vs shuffled mean 0.4998, p95 0.5165, **p = 0.020** (200 shuffles) | pipeline validity: passes |
| **C7b continuous** predicted vs true character count | r = **+0.0545**, shuffled p95 0.0254, **p = 0.005** | passes more clearly than the binary form |
| **C8b** sentence duration alone → embedding | **0.6524** | see below |

**C8b needs re-labelling.** The brief expected duration-only retrieval to be *at chance by
construction* after the fixed crop. That expectation conflated two things. The crop does prevent
the **EEG features** from encoding duration — every epoch is exactly 2.80 s. But a predictor that
knows only the sentence's duration still ranks the 250 candidates at **0.652**, because duration is
a deterministic function of character count and character count is informative about which sentence
it is. This is a property of the retrieval task, not a leak in the pipeline. It is recorded as a
clarification, not a failure: the correct reading is that **a one-number metadata baseline scores
0.652 where the EEG scores 0.505** (panel c).

## 5. The within-`para1` positive control (panel b)

The penalty-selection step scored **0.76** on held-out *training* sentences. That number is worth
reporting, because it reproduces the regime in which high COFETT-style scores are obtained.

Retrained properly as a five-fold, sentence-disjoint split inside `para1` (223 candidates per fold):

| candidate restriction | train and test share the days (C0a) | days held out (C0b) |
|---|---|---|
| all 223 candidates | **0.7436** | 0.5158 |
| within ±200 positions | 0.6494 | 0.4973 |
| within ±100 positions | 0.5945 | 0.4969 |
| within ±50 positions | 0.5509 | 0.4996 |
| within ±20 positions | **0.5211** | 0.4930 |
| shuffled labels | 0.4950 | 0.4969 |

Two conclusions, both from this subject alone:

1. **Position accounts for most of it.** The score decays monotonically as the candidate set is
   restricted to sentences near the true one in the run. The sentence order is identical in every
   run and sentences sit in contiguous category blocks, so "where in the run" is close to "which
   category", and a model that only tracks slow drift can rank distant candidates well.
2. **Recording day accounts for the rest.** Holding the days out collapses the all-candidate score
   from 0.744 to 0.516, and the position-matched scores to chance.

This is the same confound the prior work (`derivatives/p3`) identified from the position side; what
is added here is the decomposition — position and day separately — and the demonstration that under
the day- **and** task-disjoint split of Option A′ nothing survives.

## 6. What this means for Stage 2

The hypothesis under test was that Chisco's null arose because each sentence was presented once,
and that averaging several renditions would recover a signal single trials cannot show. For sub-01
that hypothesis is **not supported**, and the rerun makes the statement stronger rather than
weaker: the curve is flat whether renditions are averaged as waveforms, as power, or as band-power
features; sentence identity cannot be recovered from EEG even when EEG is matched directly against
EEG; and the signal that is unambiguously present in the same features is recording state.

The remaining honest caveat is the **feature set**, not the averaging order. Everything here is
5-band log power on 124 channels. A null in that space does not exclude a signal in a
representation it discards — fine temporal structure, cross-channel phase, or a learned
representation. That is a bounded claim and belongs in the pre-registration, not a reason to
withhold the result.

Nothing here is a Stage 2 decision — Checkpoint 2 is one subject, and the registered decision is
taken at Checkpoint 4 on both subjects.

## 7. Deviations recorded at this checkpoint

- **#8** Crop rule drops 11 whole sentences (9 `para1`, 2 `para2`), 68 trials; the audit had
  counted only the 2 `para2` cases. Test item count is **250**, not 252; chance NRA is unchanged
  at 0.5.
- **#9** C9 is evaluated at k ∈ {1, 4} only. At k = 16 every sentence uses all 16 renditions, so
  the mean rendition index is constant across items and the correlation is undefined.
- **#10** C8b is reported as a metadata reference baseline, not as an at-chance check. Rationale in
  §4.
- **#11** C7b was strengthened to 200 shuffles plus a continuous character-count variant after the
  20-shuffle version cleared its maximum by only 0.0008.
- **#12** The within-`para1` positive control (C0a/C0b) and the oracle-penalty upper bound were
  added at this checkpoint; neither was in the pre-registered control list. Both are descriptive
  and neither feeds a decision rule.
- **#13** The scaling curve is reported in three averaging orders (waveform, power, band-power
  feature), not the one the brief specified. Time-domain averaging attenuates induced activity, so
  the feature-space order is the one appropriate to the hypothesis; all three are reported.
- **#14** Waveform split-half reliability is superseded by feature-space reliability and by a
  direct EEG-to-EEG identification test with a matched run-identity positive control. The
  identification test is capped at k = 4 per half: at k = 8 the halves exhaust all 16 renditions
  and are anti-correlated by construction.
- **#16** The EEG-to-EEG identification test was extended to five representations (band power,
  time-resolved band power, channel covariance, covariance on 8-30 Hz, untrained random CNN) with
  a matched 16-candidate sentence variant, so the run control and the sentence test have the same
  candidate-set resolution. Exploratory, on sub-01, and run before the pre-registration was frozen.
- **#17** All identification and run-control figures are the mean of 20 draws. A single draw of the
  run control varies by more than 0.2 because it has only 16 candidates; the first reported value
  (0.667) was one such draw.
- **#15** The C8b metadata baseline (0.652) is nominated as the comparator any positive Stage 2
  claim must beat, the role C8 played in Stage 1. To be written into `config/prereg.yaml` at
  Checkpoint 3.

## 8. Files

- [01_cp2_sub-01.png]({{artifact:db275ace-a118-4bd6-a5ef-914d447c3f18}}) — the four-panel figure
- [cp2_sub-01_scaling.csv]({{artifact:eb3f2fd8-5f2a-42fd-be62-296993ef39b8}}) — the k curve
- [cp2_sub-01_controls.csv]({{artifact:0b01e947-993d-4701-81d4-3cea50604904}}) — every control value
- [cp2_sub-01.json]({{artifact:3f4dd7e5-6dc4-465c-ba6d-7074cb6bf9b7}}) / [cp2b_sub-01.json]({{artifact:5e9f0fe7-9e39-4e97-873c-1e3ef48f63dc}}) — raw results
- [cp2c_sub-01.json]({{artifact:cfea7987-a7c7-45e2-b152-66fe526f1889}}) / [cp2c_sub-01_scaling.csv]({{artifact:b13ccf57-e873-4b7c-af47-bce456f78021}}) — the averaging-order rerun
- [repr_sub-01.csv]({{artifact:310574f6-15a9-4fe1-bdff-0a4b3f22d75f}}) - the representation sweep
- [cofett_epochs.py]({{artifact:014ff2ce-8a58-4aaf-92b0-8e079fcaf7b7}}), [cofett_cp2.py]({{artifact:a060ed69-9595-4afa-88af-df5eecf0b5c5}}), [cofett_cp2b.py]({{artifact:1b85cd3e-a9ee-401b-9458-3159d625ffd1}}), [cofett_cp2c.py]({{artifact:b8296ef5-4546-4498-8314-46d8479bcea7}}), [cofett_repr.py]({{artifact:f58ab9cc-20ec-4d27-a693-f2f622b4f7b2}}) — code

## 9. Checkpoint — stop and review

**Checkpoint 3 is complete.** `config/prereg.yaml` was frozen at sha256
`87b70407fc0c596df71de86ce632e993100c3fe70a10108447c4faa96ca1f481`, with the sub-02 cache
directory verified empty at the moment of freezing, so the confirmatory subject was untouched.
Everything in this report is exploratory sub-01 work by construction.

Checkpoint 4 follows: sub-02 epochs through the identical pipeline, the scaling curve, the
representation sweep as the confirmatory test, and C0a/C0b on both subjects.
