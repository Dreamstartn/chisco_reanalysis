# Revised objectives O1-O3 - draft for the supervisor meeting

Prepared 2026-11-16 for Dr. Nidhi Gupta. Every number below is from this project's own runs and is
traceable to a saved artefact; nothing is taken from the literature's reported figures.

---

## 1. What the evidence now supports

Three sentence-level imagined-speech EEG corpora have been tested under leakage-free evaluation.

| corpus | primary result | the comparator it loses to |
|---|---|---|
| Chisco (ds005170), 5 subjects | Task A 2.31-4.01% vs white-noise control 2.28-2.77%; Holm-adjusted p = 0.108 at best (sub-03). NO GO | sentence length alone 3.22-3.51%; metadata 3.21-3.80% |
| COFETT (ds006317), 2 subjects | repetition slope k=1 -> k=16 between -0.0093 and +0.0096 across three averaging orders, against a pre-registered detectable slope of +0.045. NO GO | sentence duration alone 0.652 NRA vs EEG 0.505 / 0.536 |
| ds004279 (Spanish) | within-subject silent production did not clear its shuffled control on held-out sessions | perception, used as the positive control, did |

Two further results are positive and robust, and they are what the thesis can be built on:

- **Where the published numbers come from.** A sentence-disjoint split inside COFETT's `para1`
  scores 0.744 (sub-01) and 0.795 (sub-02). The score decays monotonically as candidates are
  matched on within-run position - 0.649, 0.595, 0.551, 0.521 at +-200, +-100, +-50, +-20 - and
  collapses to 0.516 / 0.559 when the recording days are held out. On Chisco the equivalent exhibit
  is the random 5-fold split at 7.88-9.21% against a session-held-out 2.31-4.01%.
- **What the recordings do carry.** The same features that cannot identify the sentence identify
  the recording run at 0.70-0.94 NRA and recover the rendition index at r = +0.749. Reading-window
  sentence length decodes across days and tasks in 5/5 Chisco subjects and in both COFETT subjects
  (balanced accuracy 0.523 and 0.580, p = 0.020 and 0.005).

## 2. Why O2 and O3 as written cannot be delivered

Both objectives presuppose a decoder that beats its controls. Saliency maps of a model at chance
are maps of noise, and "validating them against established neurophysiological knowledge" would
amount to finding plausible structure in nothing - the failure mode the field already has too much
of. This is the one part that effort cannot rescue: the obstacle is the decoding **target**, not
the architecture, the attribution method, or the evaluation protocol.

Everything else in both objectives survives intact.

## 3. The constraint this draft respects

You have stated twice that sentence-level imagined speech must remain the object of study, that
word- and syllable-level corpora (Spell-IT-Out, BCI 2020, KaraOne, FEIS) are not acceptable
substitutes, and that recording a new dataset is not possible. **This draft therefore does not move
the decoding target to a different linguistic unit.** Section 6 states the alternative honestly,
because it is a real choice and it belongs in the meeting rather than in a footnote.

What makes the objectives deliverable without changing the unit is that the validation target for
the explanation machinery moves **within the same recordings**: the reading / perception window of
the same sentences, in the same subjects, on the same electrodes. Left temporal and inferior
frontal involvement in reading is well established, so importance maps computed there have
something external to be right or wrong about. This is the pattern already adopted on ds004279,
where perception is the positive control and imagined speech is the object of study.

## 4. Revised objectives

**O1 - Systematic review.** *(unchanged in scope; one correction required in revision)*
Table 2 currently lists Chisco at "~13-14%, sentence-level". That figure comes from an interleaved
split, not a session-held-out one. Under session-held-out evaluation this project measures
2.31-4.01%. The entry should be reported with its split condition attached, as should every other
accuracy in the table - which is itself a contribution the review can make.

**O2 - Explainable framework, outcome-independent.**
> Design and evaluate an explainable deep-learning framework for sentence-level imagined-speech EEG
> decoding under session-controlled evaluation, reporting explanations only for conditions in which
> the model exceeds its noise, shuffled-label and metadata controls, and validating the framework
> on a within-recording positive control (the reading/perception window of the same sentences)
> where the expected neurophysiology is established.

Deliverable either way: a framework plus a demonstration that it produces correct, verifiable maps
on the positive control and declines to produce them where the model is at chance. The negative
cells are reported as negative cells, not as maps.

**O3 - Subject-invariant features: content or state?**
> Investigate whether XAI-derived importance maps reveal consistent subject-invariant features
> across individuals, and determine whether those features reflect linguistic content or recording
> and stimulus state, benchmarked across multiple sentence-level imagined-speech datasets under
> leave-one-subject-out evaluation.

This is the most important rewording. "Do invariant features track content or state?" has an answer
either way, and the C9 (r = +0.749), run-identity (0.70-0.94) and C0a/C0b results already indicate
the answer is state. That is a finding no one in this literature has measured, not a failure.

**O4 - optional, and the strongest candidate for a standalone paper.**
> Quantify how evaluation design inflates reported accuracy in imagined-speech EEG, by decomposing
> published-style scores into split leakage, within-run position, recording session and stimulus
> metadata, on two public corpora.

This is already largely done. It is the part of the work with positive, replicated, quantitative
results, and it is what the two nulls are evidence *for*.

## 5. What is lost and what is gained

Lost: the sentence "we decoded imagined sentences". Gained: a thesis whose every claim survives its
own controls, built on two pre-registered nulls, a quantitative account of where the published
numbers come from, and an explanation framework validated on a target where correctness is checkable.

## 6. The decision that belongs to you and your supervisor

The alternative route - moving the decoding target to word-level or small closed-vocabulary tasks,
where above-chance results have replicated more often - would give O2 and O3 a decoder with real
signal to explain. It is the scientifically safer path and it is the one an external reviewer is
most likely to suggest. It also contradicts the constraint you have set, and it changes the thesis
title's meaning.

The middle route in Section 3 keeps the sentence-level unit and borrows its positive control from
the perception window of the same recordings. It is weaker than a genuine imagined-speech decoder,
and the thesis must say so plainly.

Both are defensible. Choosing between them is a scope decision, and it should be settled before the
neural test-set results are written up rather than after.

## 7. Status of the outstanding run

The registered Chisco neural test (3 models x 2 tasks x 26 folds x 5 seeds = 780 trainings) is
running now. If any network clears its controls in any subject, O2 has a real object to explain and
Section 3 can be strengthened. Preparing it exposed a flaw worth recording: the prepared script
refits on train+validation but early-stops on the validation loss, which is then in-sample, so
early stopping never fires and the most overfit checkpoint would have been scored. It now stops at
the epoch count frozen at Checkpoint 3.
