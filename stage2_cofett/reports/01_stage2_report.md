# Stage 2 report — repetition-based decoding on COFETT (ds006317 v1.1.1)

Pre-registration frozen at sha256 `87b70407fc0c596df71de86ce632e993100c3fe70a10108447c4faa96ca1f481`
before any sub-02 epoch existed. sub-01 is the exploratory subject, sub-02 the confirmatory one.
Split A′: train on `para1` (days 1–4) with the test sentences purged, test on `para2` (days 5–8),
16 renditions per sentence. 250 test items after the 2.80 s crop rule; chance NRA 0.5; the standard
error over 250 items is 0.018.

## Outcome: NO GO

The registered primary hypothesis — that averaging k imagined renditions raises retrieval — is
**not supported in either subject**. The one above-chance effect found, in sub-02, is confined to
the `para2` recording context and disappears when the same sentences are matched across tasks.

![Stage 2 decision]({{artifact:6f4bbdeb-7585-47a6-9e09-84ce952f308e}})

## 1. Primary result: the repetition slope

| k | sub-01 feature-space | sub-01 waveform | sub-02 feature-space | sub-02 waveform |
|---|---|---|---|---|
| 1 | 0.4948 | 0.4975 | 0.5272 | 0.5251 |
| 2 | 0.4950 | 0.4949 | 0.5280 | 0.5227 |
| 4 | 0.4937 | 0.4941 | 0.5404 | 0.5216 |
| 8 | 0.4897 | 0.4962 | 0.5384 | 0.5172 |
| 16 | 0.4888 | 0.5047 | 0.5361 | 0.5158 |

| subject | slope, band power averaged | slope, power averaged | slope, waveform averaged | minimum detectable |
|---|---|---|---|---|
| sub-01 | -0.0061 | +0.0096 | +0.0072 | +0.045 |
| sub-02 | +0.0089 | -0.0058 | -0.0093 | +0.045 |

Six slopes, three averaging orders, two subjects: the largest is **+0.0096**, about a fifth of the
pre-registered minimum detectable gain, and three of the six are negative. C1 (white noise) and C3
(shuffled labels) sit at chance at every k in both subjects. Averaging renditions does not help.

Under the registered rule this is a **NO GO on the primary hypothesis**. It is a null for an effect
of the registered size, not proof that no effect of any size exists.

## 2. The absolute score, and why sub-02 looked different

sub-02 is not a copy of sub-01. Its retrieval sits above chance at every k (0.5361 at
k = 16, z = 2.0), and sentence identification — EEG against EEG, no text
model, no trained decoder — is clearly above chance:

| quantity | sub-01 | z | sub-02 | z |
|---|---|---|---|---|
| identification, all 250 candidates | 0.5121 | +0.66 | 0.5612 | +3.35 |
| position-matched (±20) | 0.4962 | -0.21 | 0.5335 | +1.83 |
| position (±50) and length (±2 chars) matched | 0.5086 | +0.47 | 0.5376 | +2.06 |
| **cross-task, all 250** | 0.4847 | -0.84 | 0.5200 | +1.10 |
| **cross-task, position and length matched** | 0.4791 | -1.14 | 0.5058 | +0.32 |

Each figure is the mean over the five representations and 20 draws.

For sub-02 the effect survives **position matching** (z = +1.83) and survives
**length matching**, which rules out the obvious crop artefact: the 2.80 s window runs past the
speech into rest for a short sentence but not a long one, so two renditions of a short sentence
share a speech/rest profile. Restricting candidates to the same character count leaves the effect
intact (0.5569 averaged over representations).

It does **not** survive the cross-task test. The 250 test sentences also occur in `para1`, on
different days and in a different within-run order. Identifying a sentence's `para2` average from
its `para1` average gives 0.5200 raw and **0.5058** once position and
length are matched — chance.

| representation | sub-01 within-task | sub-01 cross-task | sub-02 within-task | sub-02 cross-task |
|---|---|---|---|---|
| band power | 0.5038 | 0.4840 | 0.5319 | 0.5107 |
| time-resolved band power | 0.5052 | 0.4854 | 0.5356 | 0.5100 |
| random CNN (untrained) | 0.5157 | 0.4750 | 0.5291 | 0.5073 |
| channel covariance | 0.5121 | 0.4696 | 0.5449 | 0.5003 |
| covariance 8–30 Hz | 0.5061 | 0.4816 | 0.5466 | 0.5006 |

This is the decisive comparison, because **within `para2` sentence identity and within-run position
are the same variable**: all 32 runs use one identical sentence order, so every sentence sits at a
fixed position in every run. Matching candidates on position narrows that confound but cannot
remove it — ±20 positions still spans several minutes of drift. Only the cross-task comparison
breaks the link, and there the effect is gone. The sub-02 residual is best read as finer-grained
positional and session structure, not sentence content.

## 3. How the published-style scores arise

This is the result that stands independently of the null, and it now has both subjects.

| candidates | sub-01 days shared | sub-01 days held out | sub-02 days shared | sub-02 days held out |
|---|---|---|---|---|
| all 223 | 0.7436 | 0.5158 | 0.7947 | 0.5591 |
| ±200 positions | 0.6494 | 0.4973 | 0.6930 | 0.5544 |
| ±100 | 0.5945 | 0.4969 | 0.6212 | 0.5351 |
| ±50 | 0.5509 | 0.4996 | 0.5659 | 0.5159 |
| ±20 | 0.5211 | 0.4930 | 0.5323 | 0.5034 |
| shuffled labels | 0.4950 | 0.4969 | 0.5010 | 0.4952 |

A sentence-disjoint split inside `para1` scores **0.744 and 0.795**. The score falls monotonically
as candidates are matched on within-run position, and holding the recording days out collapses it to
0.516 and 0.559. Position and recording day account for essentially all of it, in both subjects.

## 4. Comparators and controls

| quantity | sub-01 | sub-02 |
|---|---|---|
| EEG retrieval, best averaging order, k = 16 | 0.5047 | 0.5361 |
| **C8b — sentence duration alone** | 0.6524 | 0.6524 |
| C0a — within-`para1`, days shared | 0.7436 | 0.7947 |
| run identity from the same features | 0.7874 | 0.8244 |
| C7b — reading-window length (balanced accuracy) | 0.5228 (p = 0.0199) | 0.5804 (p = 0.005) |

The registered comparator is decisive: a predictor that knows **only the sentence's duration**
scores 0.652 in both subjects, far above the EEG in either. Per the frozen rule, an EEG score above
chance but below C8b does not beat metadata. C7b passes in both subjects, so the pipeline detects a
genuine stimulus-driven effect across days and tasks when one exists. Run identity is recovered at
0.79 and 0.82 from the same features that cannot recover the sentence.

## 5. Scope of the claim

- Five fixed representations were tested: band power, time-resolved band power, channel covariance
  (log-Euclidean tangent), covariance on 8–30 Hz, and an untrained random-projection CNN. The
  pattern is the same in all five, in both subjects.
- **No trained network was run.** A representation learned end to end on this corpus could in
  principle expose structure none of these fixed representations do. That is the one gap, and it
  was declared in the pre-registration rather than discovered afterwards.
- Two subjects. Every number is reported per subject; no pooled significance is claimed.
- The crop discards the part of the recall window beyond 2.80 s, which is 25 % of the mean window.

## 6. What Stage 2 adds to Stage 1

Stage 1 found a null on Chisco and attributed the published scores to split leakage. Stage 2 tested
the natural rescue — that Chisco failed because each sentence was presented once — on a corpus built
for repetition, and the rescue fails: the slope is flat in both subjects, and the only above-chance
identification does not generalise across tasks. The accompanying account of where high scores come
from is now quantitative on both corpora: random-split leakage on Chisco, position and recording day
on COFETT.

## 7. Files

- [02_stage2_decision.png]({{artifact:6f4bbdeb-7585-47a6-9e09-84ce952f308e}}) — the four-panel decision figure
- [01_cofett_cp2.md]({{artifact:c6ec5cea-d603-4817-b3f1-cdc260f627c4}}) — the sub-01 Checkpoint 2 report
- [prereg_stage2.yaml]({{artifact:07557b51-6ae8-44bc-a5a9-49b992ca2677}}) — the frozen pre-registration
- [stage2_decision.csv]({{artifact:f65940eb-84d7-4c6e-a356-029271ec2d71}}) — every number in this report
- `results/` — per-subject scaling, controls, representation sweep, length control, cross-task test
