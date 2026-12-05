# Chisco 39-class semantic decoding: why it fails, what was tried, what can work

*Date 2026-12-01. Data: Chisco ds005170 v1.1.2, all five subjects, imagined window (5.000–8.302 s), Stage-1 cache. Every number below is read from the result tables linked in each section.*

## 1. Answer in one paragraph

Under session-held-out testing with a sentence purge, no method tested here recovers semantic category from Chisco EEG above what recording time and sentence length already give. Four new routes were run on all five subjects: per-session Riemannian/Euclidean recentering, confound residualisation plus LaBSE superclasses, a time-matched boundary test, and a synthetic-drift control. The primary recentred covariance decoder reached 2.04–3.19% balanced accuracy (chance 2.56%), and 0/5 subjects survive Holm correction against the circular-shift null. Removing time and length from the features gives 2.20–3.02%. The decisive new result is the synthetic control. Features containing only smooth drift, with no category information at all, score 10.90–11.35% under random 5-fold splits, higher than the real EEG (8.09–9.50%). Under session-held-out splits they score 2.29–3.09%. The published 10–14% figures need no neural content to arise.

![Causes versus solutions](../figures/fig_cause_solution_matrix.png)

## 2. Why the dataset does not give results (ranked)
Full table with sources: [why_chisco_39class_fails.csv](../results/why_chisco_39class_fails.csv); design statistics recomputed today: [chisco_design_stats.csv](../results/chisco_design_stats.csv).

| # | Cause | Measured evidence | Fix |
|---|---|---|---|
| 1 | Category is clustered in recording time | adjacent same-category 18.5-19.8% vs 6.0-6.2% within-run shuffle vs ~2.95% prior; Cramer's V session-category 0.243-0.257 | Session-held-out splits + circular-shift null (done); boundary-matched test (route B); time residualisation (route C) |
| 2 | Non-stationary signal: monotonic drift across runs and sessions | RMS-profile corr 0.60-0.73 adjacent runs vs 0.46-0.64 for runs 20+ apart; run identity decodable 95.7-99.5% | Per-session Riemannian recentering / Euclidean alignment (route A); session-held-out evaluation |
| 3 | Each sentence is shown once | 5066-6288 unique sentences per subject; only 51-78 occur more than once | Not fixable in-data; pool trials via superclasses (route C); new recording with repetitions |
| 4 | Few trials per class per fold, unequal classes | class size min 30-41, median 117-154; ~23.4-30.8 test trials per class per fold | Coarse superclasses (route C); pairwise rungs (done, null) |
| 5 | Weak, overlapping category labels | text-side nearest-centroid assignment of sentences to 6 LaBSE superclasses only 47% (chance 16.7%); text-embedding targets dominated by length | Data-driven superclasses from LaBSE centroids (route C); embedding regression (done) |
| 6 | Sentence length is decodable and predicts category | Kruskal p<1e-30 all subjects; eta^2 0.0407-0.0451; length short-vs-long decodable 0.539 BA (15/15 folds) | C8 control (done); length residualisation / length-matched evaluation (route C) |
| 7 | Same stimulus order for all five subjects | run corr 0.95-0.999, position corr 0.96-0.998 for shared sentences (sub-01/sub-02) | Not fixable in-data; cross-subject tests only under time-matched designs (route B) |
| 8 | Semantic category is not linearly accessible even in the reading phase | reading 3.09% vs 2.65% shuffled (3/5 folds); EEGNet gains +14.3 pp on reading-phase length but 0 on 9-way category | Report as a scalp-EEG limit; do not expect a new architecture to fix it |
| 9 | Small artefact-borne category information | raw window significant in sub-01 (3.32%, p=0.006) but ICA-cleaned not (2.86%, p=0.156) | ICA/EOG regression; report raw vs cleaned |
| 10 | Published protocol inflates and is not reproducible | authors' cell for sub-01: 4.64% real vs 7.29% permuted; shuffled control 5.5-5.9% vs 2.56% chance | Frozen protocol: session-held-out, test set looked at once, C1/C3/C8 controls |

## 3. What the literature has tried
Sweep: Scopus (COMPLETE view) + OpenAlex, 187 unique records; matrix [chisco_literature_matrix.csv](../literature/chisco_literature_matrix.csv), method map [literature_methods_map.md](../literature/literature_methods_map.md), per-paper ideas [chisco_method_ideas_from_sweep.csv](../literature/chisco_method_ideas_from_sweep.csv).

- Every positive Chisco number comes from a split where train and test share recording runs (10–14%). Sentence-disjoint splits give about 1–6%, session-held-out 2–4%, cross-subject 2–5% (Brain4FMs).
- New Chisco users found beyond the existing review: TFP-CTNet (ICIC 2026), MBCTN (2026), an ALS EEG-to-text paper (IEEE BCI 2026; BLEU-1 0.512, no noise-input control in the abstract) and a paradigm-fusion capsule network (Speech Communication 2025). None states its split in the abstract; read them in full before citing.
- Method families already closed on this programme: deeper architectures, EEG foundation models, EEG–text contrastive alignment. Families that were open before today: session alignment, hierarchical classes, time-matched designs. Section 4 closes them.

## 4. New experiments (all 5 subjects)

**Common protocol.** Leave-one-session-out; trials whose sentence occurs in the test session are removed from training; ridge penalty chosen on the next session only, then refit on train+val. Class-balanced ridge. Nulls: 100 within-session circular shifts of training labels (shift ≥150 trials; this keeps time structure and destroys item content) and 100 permutations. p = (#null ≥ observed + 1)/101, Holm across the 5 subjects. Controls in the same folds: length-only decoder (C8) and a metadata decoder (within-run position, run index, length; C5). Code: [routeA_eval.py](../src/routeA_eval.py).

### Route A — per-session Riemannian recentering (Zanini 2018; He & Wu 2020)
Shrinkage covariances in theta, alpha, beta and 30–40 Hz; each session whitened by its own mean covariance (label-free), then mapped to tangent space (4 × 7,503 features). Table: [routeA_riemann_results.csv](../results/routeA_riemann_results.csv).

| Features | Balanced acc. (5 subjects, %) | Raw p < 0.05 | Holm p < 0.05 |
|---|---|---|---|
| Band power | 2.43–3.47 | 1/5 | 0/5 |
| Band power, session-recentred | 2.81–3.67 | 1/5 | 1/5 |
| Covariance tangent, session-recentred (primary) | 2.04–3.19 | 1/5 | 0/5 |
| Recentred band power, time/length removed | 2.20–3.02 | 0/5 | 0/5 |

The only pass is sub-01 with recentred band power (3.67%, p = 0.0099, Holm 0.0495, the smallest attainable p with 100 nulls, so it passes only narrowly). Its metadata decoder alone reaches 3.00%. With time and length regressed out the result falls to 2.77% (p = 0.25), so the gain is carried by recording time and length. Recentering removes drift so that a signal could transfer between sessions; it cannot create a signal that is absent.

![Route A](../figures/fig_routeA_riemann.png)

### Route B — boundary-matched category test (new design)
At each within-run category switch a→b, the last ≤3 trials of the a-block are compared with the first ≤3 trials of the b-block. Both sides are seconds apart, so slow drift cannot separate them. The pair counts as correct if the a-side looks more a-like (relative to b) than the b-side; chance is 0.5. Placebo: one a-block split in halves, scored against the next block's category. 23,478 switches and 3,757 placebo pairs were tested.

- Band power, recentred: switch 2AFC 0.487–0.511, placebo 0.458–0.504, subjects passing Holm: 0/5.
- Covariance tangent, recentred: switch 2AFC 0.481–0.506, placebo 0.482–0.505, subjects passing Holm: 0/5.

The placebo falls below 0.5 in several subjects: later trials inside a block look more like that block's category than earlier ones. This is a slowly accumulating state, not trial-specific content. It is the mechanism by which random splits succeed.

![Route B](../figures/fig_routeB_boundary.png)

### Route C — LaBSE superclasses plus time/length residualisation
The 39 categories were clustered from LaBSE category centroids using text only, before any EEG result ([superclass_map.csv](../results/superclass_map.csv)). k = 6 was primary, with k = 4 and 8 as sensitivity. Even on text, nearest-centroid assignment reaches only 47% at k = 6 (chance 16.7%), so the labels are fuzzy at source. Table: [routeC_hierarchy_results.csv](../results/routeC_hierarchy_results.csv).

| Labels | Chance (%) | EEG, time/length removed (%) | Circular null mean (%) | Length only (%) | Holm passes |
|---|---|---|---|---|---|
| category | 2.56 | 2.20–3.02 | 2.50–2.68 | 2.70–3.30 | 0/5 |
| super_k4 | 25.00 | 23.80–26.06 | 24.91–25.26 | 29.42–30.66 | 0/5 |
| super_k6 | 16.67 | 14.42–17.09 | 16.61–16.73 | 20.92–22.75 | 0/5 |
| super_k8 | 12.50 | 11.66–14.36 | 12.32–12.56 | 15.43–16.24 | 1/5 |

Coarser classes give sentence length a stronger route to the label (3–6 pp above chance), while EEG stays at the circular null. One exploratory cell, sub-03 at k = 8, passes Holm narrowly (p = 0.0099, Holm 0.0495, 14.36% vs chance 12.50%), still below its own length-only decoder (16.24%); it was not the pre-specified k. Treat it as a lead to check, not a result.

![Route C](../figures/fig_routeC_hierarchy.png)

### Route D — synthetic-drift sufficiency control
Per session: a random walk across trials plus a per-run offset plus noise, in 488 dimensions, with no label information. These features were attached to the real metadata and scored with the same decoder. Table: [synthetic_drift_results.csv](../results/synthetic_drift_results.csv).

| Features | Random 5-fold (%) | Session held out (%) |
|---|---|---|
| synthetic drift only | 10.90–11.35 | 2.29–3.09 |
| real EEG band power | 8.09–9.50 | 2.81–3.67 |

![Synthetic drift](../figures/fig_synthetic_drift.png)

## 5. Which routes remain, and how to make 39-class semantics work

**Closed on Chisco (with today's evidence):** larger and foundation models, contrastive EEG–text alignment, session recentering, superclasses, residualisation, cross-subject pooling (shared order) and time-matched switch decoding.

**Still worth doing on Chisco:**
1. Publish it as a benchmark/protocol paper. Route D is a stronger headline than any decoder: drift alone reproduces the literature's numbers.
2. Use the measurable effects as positive controls: sentence length (balanced accuracy 0.539, 15/15 folds), run identity, and reading vs imagery.
3. Re-check sub-03 with a pre-registered single test. It is the near-miss in Stage 1 and in route C (k = 8).
4. Make the switch test and the placebo a standard check for any blocked-order corpus.

**A recording that could support 39-class semantics:**
1. Randomise stimulus order per subject and per session, with categories interleaved rather than blocked.
2. Repeat each sentence 4–16 times across sessions, so trials can be averaged and the same item tested in a different session.
3. Match sentence length (characters and imagery duration) across categories.
4. Use a small category set with clear boundaries, validated from text before recording.
5. Record rest and baseline epochs and more than 10 subjects; keep EOG/EMG channels.

## 6. Deviations and limits
- Route A runs for sub-01 and the sub-02 band-power variants used per-process `hash()` seeds for the null draws, so those exact draws cannot be regenerated; later runs use CRC32 seeds. With 100 draws per fold the null means are stable.
- The raw (non-recentred) tangent variant was run for sub-01 only (2.67%), to save compute.
- Recentering and within-session residualisation use the test session's own covariances and metadata, but never its labels. This is standard unsupervised alignment.
- The smallest attainable p with 100 nulls is 0.0099.
- Only linear decoders were used in routes A–D. Deep models were closed earlier on this programme.
- Raw results: [routeAB_raw.pkl](../results/raw/routeAB_raw.pkl), [routeC_syn_raw.pkl](../results/raw/routeC_syn_raw.pkl).
