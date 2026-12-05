# Stage 2 · Checkpoint 1 — COFETT (ds006317) data audit

Date: 2026-11-16 · Dataset: OpenNeuro **ds006317 v1.1.1**, "Chisco-2.0" / COFETT, CC0 · Scope: Step 0 and the audit. **No model has been trained.**

## 0. Verdict for the reviewer

The data support the repetition experiment, and the design is as the brief describes: 2 subjects, 8 days, 4 runs a day, 4 repetitions of 1,124 sentences on days 1–4 and 16 repetitions of 252 sentences on days 5–8. All 17,056 trials are present and intact.

Two things change the plan, and one of them changes the primary split.

1. **Within either task, sentence identity is the same thing as position in the run.** All 32 para2 runs present the 252 sentences in one identical order, and every sentence occupies exactly one within-run position in every repetition and in both subjects. The same holds for para1. On top of that the sentences are ordered in contiguous category blocks: 252 positions contain only 39 category change-points. So a model can "retrieve" a sentence from elapsed time alone, and a held-out sentence's neighbours in time share its category.
2. **The brief's Option A cannot test the central claim.** Testing on day 8 alone caps the repetition count at k = 4. Reaching k = 16 requires pooling days 5–8, which no day-held-out split inside para2 allows.

Both are solved by the same change, which I recommend as primary: **train on para1 (days 1–4) and test on para2 (days 5–8)**. It is day-disjoint, sentence-disjoint after the purge, reaches k = 16, and breaks the position confound, because the same 252 sentences sit at different positions in the two tasks (r = −0.24).

## 1. Release and local copy

No download was needed: the dataset is already on this machine at `E:\chisco2.0`.

- All **334 files of v1.1.1 are present and byte-size identical** (56.82 GB), checked against the OpenNeuro file listing.
- Extra local files: four analysis scripts and a label table from earlier work on this corpus, plus one leftover **`sub-02_ses-04_task-para1_run-01_eeg.edf.crswap` (0.90 GB)** from an interrupted browser download. It is not part of the release and can be deleted; I have not touched it.
- `dataset_description.json` gives DOI `10.18112/openneuro.ds006317.v1.1.1`, DatasetType `raw`, BIDS 1.10.0. `CHANGES` shows v1.1.1 (2026-04-08) only edited a GitHub link.

**Prior work on this corpus exists in this project** (a position-controlled re-evaluation, with cached preprocessing and LaBSE embeddings under `derivatives/p3`). Everything in this audit was recomputed from the released files; the earlier derivatives are noted where they can save work, not relied on for facts.

## 2. Day and session map

Recording times come from the BIDS `scans.tsv` (the EDF header clock agrees exactly). The dates are shifted to 1997, but the relative structure is intact: the largest gap inside a sitting is **0.13 h**, the smallest gap between sittings **18.83 h**.

| subject | day | task | folder | runs | date (shifted) | h recorded |
|---|---|---|---|---|---|---|
| sub-01 | 1 | para1 | ses-01 | 4 | 1997-06-12 | 3.6 |
| sub-01 | 2 | para1 | ses-02 | 4 | 1997-06-13 | 3.7 |
| sub-01 | 3 | para1 | ses-03 | 4 | 1997-06-14 | 3.8 |
| sub-01 | 4 | para1 | ses-04 | 4 | 1997-06-15 | 3.9 |
| sub-01 | 5 | para2 | ses-01 | 4 | 1997-06-16 | 3.6 |
| sub-01 | 6 | para2 | ses-02 | 4 | 1997-06-17 | 3.9 |
| sub-01 | 7 | para2 | ses-03 | 4 | 1997-06-18 | 3.9 |
| sub-01 | 8 | para2 | ses-04 | 4 | 1997-06-19 | 3.9 |
| sub-02 | 1 | para1 | ses-01 | 4 | 1997-06-20 | 3.9 |
| sub-02 | 2 | para1 | ses-02 | 4 | 1997-06-21 | 3.8 |
| sub-02 | 3 | para1 | ses-03 | 4 | 1997-06-22 | 4 |
| sub-02 | 4 | para1 | ses-04 | 4 | 1997-06-23 | 4 |
| sub-02 | 5 | para2 | ses-01 | 4 | 1997-06-24 | 3.8 |
| sub-02 | 6 | para2 | ses-02 | 4 | 1997-06-27 | 3.9 |
| sub-02 | 7 | para2 | ses-03 | 4 | 1997-06-28 | 4.1 |
| sub-02 | 8 | para2 | ses-04 | 4 | 1997-06-29 | 4.4 |

**The folder structure matches the recording sittings exactly**, so unlike Chisco, no correction is needed. Each `(task, session)` is one sitting of 4 back-to-back runs, about 3.6–4.4 h. sub-02 has a three-day break between day 5 and day 6.

## 3. Repetition map

Identical for both subjects:

| task | day | runs | trials | sentences | reps_per_sentence |
|---|---|---|---|---|---|
| para1 | 1 | 4 | 1124 | 1124 | 1 |
| para1 | 2 | 4 | 1124 | 1124 | 1 |
| para1 | 3 | 4 | 1124 | 1124 | 1 |
| para1 | 4 | 4 | 1124 | 1124 | 1 |
| para2 | 5 | 4 | 1008 | 252 | 4 |
| para2 | 6 | 4 | 1008 | 252 | 4 |
| para2 | 7 | 4 | 1008 | 252 | 4 |
| para2 | 8 | 4 | 1008 | 252 | 4 |

- para1: four lists (`text1-1` … `text1-4`) of **281 sentences each**; every day runs all four, so each day is one full pass. Four days give **4 repetitions** of all 1,124 sentences.
- para2: one list (`text2.xlsx`) of **252 sentences**; four runs a day, so each day gives 4 repetitions and four days give **16**.
- **All 252 para2 sentences are a subset of para1.** They come mostly from lists `text1-2` (84), `text1-3` (83) and `text1-4` (81); only 4 come from `text1-1`.
- Counts are exact: 281 trials in every para1 run, 252 in every para2 run, with no missing or extra trials. There is no epoch rejection yet, so these are design counts; the brief's warning about lower counts after rejection applies from Checkpoint 2.

## 4. The order confound, which outranks the timing one

| Check | para1 | para2 |
|---|---|---|
| Distinct presentation orders across all runs and both subjects | 1 per list | **1** |
| Within-run positions each sentence ever occupies | 1 | **1** |
| Adjacent trials sharing a category | 0.966 | **0.849** (0.251 when shuffled) |
| Category change-points in one run | — | **39** in 252 positions |

Sentence identity, within-run position and category are therefore interchangeable inside a task. Three consequences:

- Any retrieval test **inside** para2 can be solved by a clock. This is not something a control subtracts away; it is a property of the design.
- The brief's **Option B is compromised more than it looks**. A held-out sentence sits in a contiguous block of its own category, so its neighbours in training share its category and a position-based model can interpolate.
- Training on one task and testing on the other breaks the mapping, because the two tasks order the same sentences differently.

## 5. The timing confound

Confirmed exactly as the brief describes, and it is near-perfect: inner-speech window length is `0.4 × (characters + 1)` seconds, and **the correlation between recall-window duration and character count is r = 0.9989** (median residual 21 ms). Reading is `0.4 × characters` (r = 0.98–0.99).

Crop options, measured on para2:

| crop_s | trials_long_enough_pct | sentences_kept | mean_window_kept_pct | kept_shortest_pct | kept_longest_pct |
|---|---|---|---|---|---|
| 2 | 100 | 252 | 54.2 | 100 | 34 |
| 2.8 | 99.2 | 250 | 75.5 | 100 | 48 |
| 3 | 85.3 | 215 | 80 | 100 | 51 |
| 3.2 | 85.3 | 215 | 84.3 | 100 | 54 |

The shortest inner-speech window in the whole corpus is **2.001 s**, and it comes from just two sentences of 4 characters. Cropping everything to 2.0 s keeps on average 54% of each window and only 34% of the longest.

**Recommendation:** drop those two sentences (250 of 252 remain) and crop to **2.80 s**, which keeps 76% of the average window and 48% of the longest. Report the 2.0 s crop as a sensitivity check. Character counts in para2 range 4–13; the length-matched pools have 35–55 sentences at the common lengths (6–10 characters), which is enough for a within-length candidate pool.

## 6. Signal and integrity

- 64 runs, 1000 Hz, **127 channels: 124 EEG, 2 EOG, 1 trigger**. Recordings run 49.7–76.0 min; the tail after the last trial is 13.5 s to 14.5 min, and no trial's rest window runs past the end of its recording.
- **Channel-order trap:** `VEO` and `HEO` sit at indices **63 and 64**, in the middle of the EEG channels, and `Trigger` at 126. Slicing `channels[0:124]`, the Chisco-style convention, would silently include the two EOG channels and drop two real EEG channels. Select by `type` from `channels.tsv`.
- Quality, from the preprocessing run kept in `derivatives/p3` (median per run):

| subject | task | median_ch_sd_uV | muscle_ratio | line_ratio |
|---|---|---|---|---|
| sub-01 | para1 | 9.504 | 0.353 | 0.376 |
| sub-01 | para2 | 9.024 | 0.219 | 0.452 |
| sub-02 | para1 | 8.409 | 0.657 | 0.033 |
| sub-02 | para2 | 7.477 | 0.415 | 0.084 |

- **Zero flat channels** across all 64 runs; 36 channel-run pairs flagged as bad by a robust z > 5 criterion (Fp2, POO11h, AFz and a few others). Line noise is the one uneven measure: the 50 Hz ratio reaches 0.87 in some sub-01 runs against 0.02–0.08 for sub-02, so a notch is required rather than optional.
- Rest window: the gap from rest onset to the next reading onset is **1.827 s** (median), consistent with the 1.8 s the brief states, and available for every trial.

## 7. Split options, with counts

Per subject. "Items" are the averaged test units, one per sentence.

| option | train_trials | train_sentences | test_items | k_max | day_disjoint | sentence_disjoint | position_decorrelated |
|---|---|---|---|---|---|---|---|
| A (brief): train days 1-7 purged, test day 8 | 3488 | 872 | 252 | 4 | True | True | False |
| A' (recommended): train para1 minus the 252, test para2 days 5-8 | 3488 | 872 | 252 | 16 | True | True | True |
| B: sentence-disjoint inside para2 (5 folds) | 3216 | 201 | 51 | 16 | False | True | False |

Identical counts for sub-02.

- **Option A** (the brief's) is honest but caps k at 4, so it cannot test the repetition claim. Note also that its four repetitions all come from one day, so averaging them pools adjacent recording state — the artefact the brief's C9 is designed to catch.
- **Option A′** (recommended) trains on 3,488 para1 trials from 872 sentences, tests on all 4,032 para2 trials of 252 sentences, and reaches k = 16. Its 16 repetitions span four days, so averaging them removes day-specific state rather than pooling it.
- **Option B** keeps 3,216 training trials but yields only 51 test items per fold, is not day-disjoint, and inherits the position-interpolation problem of section 4.

Retrieval chance with a 252-sentence pool: top-1 0.40%, top-10 3.97%, normalised-rank accuracy 0.5.

## 8. Decisions needed before Checkpoint 2

| # | Issue | Proposal |
|---|---|---|
| E1 | Primary split | Adopt **Option A′** (train para1, test para2). Keep the brief's Option A as a k ≤ 4 sensitivity check and Option B only as a labelled weaker fallback |
| E2 | Crop length | **2.80 s** from inner-speech onset, dropping the two 4-character sentences; 2.0 s reported as a sensitivity check |
| E3 | Position confound | Add **C5′**: a position-only model trained on para1 and tested on para2, which measures directly how much of any cross-task result is a clock. This is the control that matters most here |
| E4 | Category blocking | Report retrieval **within category** as well as overall, as in Stage 1, since category and position are confounded |
| E5 | Channel selection | Select by `channels.tsv` type, never by index |
| E6 | Preprocessing | Build one minimal pipeline, reusing the Stage 1 raw-EDF code (notch 50 Hz, 1–100 Hz, 250 Hz, average reference, per-run EOG regression using VEO/HEO). No ICA, so nothing is inherited |
| E7 | Earlier derivatives | The cached 250 Hz arrays and LaBSE embeddings in `derivatives/p3` can be reused to save about a day of preprocessing, but they were made for a different analysis. My proposal is to re-derive for Stage 2 and use the cache only for cross-checking |
| E8 | The leftover 0.90 GB `.crswap` file | Delete it when convenient; it is not part of the release |

## 9. What this audit implies for the Stage 2 question

The brief's hypothesis is that Chisco's null came from single presentations. COFETT can test that, but only through the cross-task route: the within-para2 comparison that the repetition design invites is exactly the comparison that position decodes for free. If A′ shows a rising curve with k, that is evidence averaging helps. If A′ is flat while a within-para2 test looks positive, the within-para2 result is the clock.

One honest caveat to state now: this project's earlier work on this corpus, under a different but related protocol, did not find a surviving effect. That is a reason to pre-register the curve and its slope before running it, not a reason to skip the test.

## Files

- `data/MANIFEST.md`
- `data/audit/`: `session_map.csv`, `edf_headers.csv`, `openneuro_v1.1.1_files.csv`, `repetition_map.csv`, `trial_table.csv` (17,056 rows with sentence, category, rendition index and onsets), `split_options.csv`, `crop_options.csv`
- `DEVIATIONS.md`
