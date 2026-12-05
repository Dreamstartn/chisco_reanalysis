# Stage 1 · Checkpoint 1 — Chisco data audit

Date: 2026-11-14 · Dataset: OpenNeuro ds005170 **v1.1.2** (CC0; latest release, 2024-12-12) · Scope: Step 0 of the Stage 1 brief. No model code has been run.

All numbers below were computed from the local files by `src/audit_edf.py`, `src/audit_pkl.py` and the audit notebook cells. The underlying tables are in `data/audit/`. Where the brief's "expected values" differ from the files, the files win, and the difference is logged in `DEVIATIONS.md`.

## 0. Verdict for the reviewer

The data support the brief's primary design (within-subject leave-one-session-out, 5–6 sessions per subject, all 39 categories in every session). Four findings need a decision before any model is run (Section 8). The two most important:

1. In sub-04 and sub-05 the `ses-` folders do not match the recording sittings.
2. Sentence length alone predicts category above chance. EEG could therefore beat the C1 noise control without any semantic content.

## 1. Brief vs files

| Property | Brief expects | Files show |
|---|---|---|
| Subjects | 3 + sub-04/05 | 5 (sub-01..05), all with 45 runs |
| Channels | ~125 scalp + external, 1000 Hz | Raw EDF: 133 channels at 1000 Hz (128 EEG + VEO, HEO, EKG, EMG, Trigger). pkl: 125 rows at 500 Hz = 122 EEG + VEO + HEO + Trigger (row 124 holds the trigger code 65,280) |
| Blocks | 45 × ~150 | 200 + 43 × 150 + 31 = 6,681 per subject |
| Trial | 5 s reading, then 3.3 s imagined | 5.000 s reading, 3.302 s imagined, ~1.78 s post-imagery rest; trigger interval median 10.077 s |
| Sentences | 6,681, each imagined once | 6,681 **presentations** of **6,567 unique** sentences: 83 recur (up to 6×), 114 duplicate presentations; same order for every subject |
| Sessions | (one per day) | sub-01..03: 5 · sub-04: 6 · **sub-05: 5 sittings, though stored in 6 folders** (Section 2) |
| Derivatives | preferred | pkl present locally (450 files); `.fif` derivatives (448 files, 61.1 GB) not downloaded |

## 2. Session map

A session is defined here as one **recording sitting**: a maximal run of blocks whose start times, taken from the EDF header clock, are separated by gaps under 6 h. The split is clean. The largest gap inside a sitting is 0.90 h and the smallest gap between sittings is 15.5 h.

- **sub-01..03:** sittings coincide exactly with the `ses-` folders. Several folders appear to straddle midnight only because the header clock is offset (EDF stores no timezone).
- **sub-04 and sub-05:** the folders follow a fixed 7-7-7-7-8-9 run pattern that cuts through sittings. Example: sub-04 runs 28 and 29 were recorded back to back (gap 0.0 h) but sit in folders 4 and 5. sub-05 has **5** sittings, not 6.

Splitting on folders would put same-sitting blocks on both sides of a "session" boundary, which is the leak this stage is designed to remove. The clock-based map is proposed as primary.

![Session map](figures/00_session_map.png)

Per-run table: `data/audit/session_map_runs.csv`. Per-session table (pkl counts exclude sub-05 run 11):

| subject | session | runs | ses- folder(s) | start (EDF clock) | h since prev | design trials | EDF triggers | pkl imagine | pkl read |
|---|---|---|---|---|---|---|---|---|---|
| sub-01 | 1 | 1-7 | 1 | 2024-01-25 01:08 |  | 1100 | 1100 | 1010 | 1009 |
| sub-01 | 2 | 8-15 | 2 | 2024-01-26 01:21 | 24.2 | 1200 | 1200 | 1111 | 1155 |
| sub-01 | 3 | 16-25 | 3 | 2024-01-27 00:29 | 23.1 | 1500 | 1500 | 1399 | 1411 |
| sub-01 | 4 | 26-35 | 4 | 2024-01-28 00:22 | 23.9 | 1500 | 1500 | 1417 | 1470 |
| sub-01 | 5 | 36-45 | 5 | 2024-01-29 00:21 | 24 | 1381 | 1381 | 1306 | 1342 |
| sub-02 | 1 | 1-7 | 1 | 2024-01-19 00:30 |  | 1100 | 1100 | 1067 | 1020 |
| sub-02 | 2 | 8-16 | 2 | 2024-01-19 23:59 | 23.5 | 1350 | 1350 | 1297 | 1315 |
| sub-02 | 3 | 17-25 | 3 | 2024-01-21 00:07 | 24.1 | 1350 | 1349 | 1267 | 1289 |
| sub-02 | 4 | 26-34 | 4 | 2024-01-21 23:43 | 23.6 | 1350 | 377 | 1264 | 1242 |
| sub-02 | 5 | 35-45 | 5 | 2024-01-23 23:59 | 48.3 | 1531 | 1510 | 1500 | 1526 |
| sub-03 | 1 | 1-7 | 1 | 2024-01-14 01:10 |  | 1100 | 1100 | 902 | 937 |
| sub-03 | 2 | 8-16 | 2 | 2024-01-15 00:04 | 22.9 | 1350 | 1350 | 1206 | 1238 |
| sub-03 | 3 | 17-26 | 3 | 2024-01-16 00:04 | 24 | 1500 | 1500 | 1103 | 940 |
| sub-03 | 4 | 27-36 | 4 | 2024-01-17 00:19 | 24.2 | 1500 | 1500 | 1144 | 1235 |
| sub-03 | 5 | 37-45 | 5 | 2024-01-18 01:15 | 24.9 | 1231 | 1231 | 777 | 885 |
| sub-04 | 1 | 1-7 | 1 | 2024-10-09 14:12 |  | 1100 | 1100 | 1026 | 1040 |
| sub-04 | 2 | 8-14 | 2 | 2024-10-10 19:18 | 29.1 | 1050 | 1050 | 1015 | 1016 |
| sub-04 | 3 | 15-21 | 3 | 2024-10-11 19:37 | 24.3 | 1050 | 1050 | 1014 | 1036 |
| sub-04 | 4 | 22-30 | 4,5 | 2024-10-12 14:40 | 19.1 | 1350 | 1350 | 1202 | 1236 |
| sub-04 | 5 | 31-37 | 5,6 | 2024-10-13 19:24 | 28.7 | 1050 | 1050 | 988 | 1005 |
| sub-04 | 6 | 38-45 | 6 | 2024-10-14 14:37 | 19.2 | 1081 | 1081 | 996 | 1026 |
| sub-05 | 1 | 1-5 | 1 | 2024-10-15 19:44 |  | 800 | 799 | 655 | 713 |
| sub-05 | 2 | 6-13 | 1,2 | 2024-10-16 19:04 | 23.3 | 1200 | 1200 | 863 | 768 |
| sub-05 | 3 | 14-21 | 2,3 | 2024-10-17 18:43 | 23.6 | 1200 | 1200 | 1031 | 935 |
| sub-05 | 4 | 22-33 | 4,5 | 2024-10-18 20:39 | 25.9 | 1800 | 1800 | 1454 | 1493 |
| sub-05 | 5 | 34-45 | 5,6 | 2024-10-20 10:53 | 38.2 | 1681 | 1681 | 1322 | 1168 |

Notes:
- In sub-02 session 4, 377 EDF triggers against 1,350 design trials: raw EDFs for runs 26–32 and 45 are truncated at ~142 s, while their pkl derivatives are complete.
- sub-02 run 23 and sub-05 run 4 each have 149 triggers (one dropped trial).

## 3. Label map

- Every pkl epoch in all 450 runs aligns as an in-order subsequence of its run's stimulus sheet (`textdataset/split_data_<run>.xlsx`), so each epoch maps to a unique corpus position, sentence and category.
- **Exception: sub-05 run 11.** For both tasks, this pkl is **byte-identical (same SHA-256) to run 10**: 130 imagine epochs carrying run-10 sentences. OpenNeuro lists identical sizes, so the defect is in the release, not the local copy. The real run-11 EEG exists only in the raw EDF (290 duplicate triggers, deduplicating to 150). Proposed: exclude it.
- 39 categories (`classnumber.json`). Design sizes range 42–323 sentences. Uniform chance is 2.56%; a prior-matched guess gives 2.95%.
- Retained imagined epochs after upstream autoreject, with sub-05 run 11 excluded:

| subject | sessions | imagine_epochs | retention | cat_min | cat_median | cat_max | zero_cells | cells_lt5 | repeated_texts | texts_across_sessions | rest_available |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sub-01 | 5 | 6243 | 0.934 | 41 | 151 | 299 | 1 | 9 | 76 | 62 | 6243 |
| sub-02 | 5 | 6395 | 0.957 | 41 | 154 | 317 | 0 | 8 | 78 | 61 | 5465 |
| sub-03 | 5 | 5132 | 0.768 | 30 | 117 | 266 | 1 | 8 | 51 | 40 | 5132 |
| sub-04 | 6 | 6241 | 0.934 | 40 | 147 | 311 | 0 | 15 | 74 | 62 | 6241 |
| sub-05 | 5 | 5325 | 0.815 | 32 | 126 | 268 | 2 | 13 | 56 | 47 | 5325 |

Retention depends on category in 4 of 5 subjects (χ² p = 0.14, 8.6e-9, 4.3e-6, 2.4e-5, 8.0e-4 for sub-01..05). Drops cluster in time and categories cluster in time, so this is expected. It does mean that the class balance of each session differs from the design.

Per-category counts: `data/audit/category_by_session.csv`. Design-level list with mean length and kept counts per subject:

<details><summary>39 categories</summary>

| category | name | n | mean_len | per_subject_kept |
|---|---|---|---|---|
| 0 | 自然和天气 | 173 | 8.5 | 161/166/125/163/131 |
| 1 | 家庭关系和家庭事件 | 177 | 8.75 | 159/174/137/170/129 |
| 2 | 健康和安全建议 | 270 | 8.46 | 248/262/215/245/219 |
| 3 | 语言和学习 | 114 | 8.88 | 108/109/89/111/93 |
| 4 | 金融和付款 | 188 | 8.22 | 174/177/154/167/154 |
| 5 | 个人信息 | 182 | 8.48 | 174/178/151/172/155 |
| 6 | 提供和请求帮助 | 122 | 8.11 | 113/115/92/109/82 |
| 7 | 问候和情感状态 | 96 | 8.02 | 87/95/70/93/79 |
| 8 | 表演艺术 | 109 | 8.5 | 107/105/76/104/90 |
| 9 | 人际交往和情感表达 | 141 | 8.06 | 133/136/95/139/113 |
| 10 | 求职和职业发展 | 323 | 9.36 | 299/317/266/311/268 |
| 11 | 理发和美容护理 | 42 | 7.95 | 41/41/30/40/32 |
| 12 | 道歉和请求原谅 | 129 | 8.31 | 114/124/103/122/98 |
| 13 | 饮食和用餐 | 309 | 8.35 | 291/288/229/287/243 |
| 14 | 交通和出行 | 222 | 8.51 | 208/210/172/204/164 |
| 15 | 兴趣爱好 | 152 | 8.17 | 138/149/117/142/119 |
| 16 | 互联网和信息技术 | 113 | 9.34 | 107/110/85/108/95 |
| 17 | 节日和庆祝活动 | 116 | 8.66 | 110/109/78/106/88 |
| 18 | 衣物和服饰 | 208 | 8.5 | 197/195/151/185/168 |
| 19 | 询问和个人事务 | 265 | 7.98 | 251/252/191/247/202 |
| 20 | 娱乐和媒体消费 | 119 | 9.01 | 109/119/92/114/95 |
| 21 | 教育和学习 | 228 | 9.02 | 209/224/185/222/188 |
| 22 | 饮食习惯 | 96 | 7.86 | 90/92/72/87/78 |
| 23 | 时间和日程安排 | 210 | 8.41 | 200/203/161/198/168 |
| 24 | 情感和人际关系 | 271 | 8.69 | 256/265/208/252/220 |
| 25 | 预订和旅行安排 | 130 | 8.61 | 121/110/95/112/101 |
| 26 | 个人行为和日常活动 | 271 | 8.02 | 258/256/213/253/230 |
| 27 | 旅行和行李管理 | 115 | 8.67 | 109/101/75/100/81 |
| 28 | 旅游和度假 | 165 | 8.48 | 151/154/117/147/126 |
| 29 | 体育和运动 | 114 | 8.8 | 111/111/84/112/92 |
| 30 | 设备故障和环境问题 | 212 | 8.46 | 196/202/168/200/176 |
| 31 | 工作和职场交流 | 260 | 9.12 | 244/254/230/242/211 |
| 32 | 产品和质量保证 | 216 | 8.47 | 205/207/174/201/183 |
| 33 | 健康和身体不适 | 173 | 8.2 | 153/165/144/161/145 |
| 34 | 欢迎和感谢 | 134 | 7.88 | 122/130/93/130/111 |
| 35 | 价格和费用 | 129 | 8.63 | 126/123/103/118/103 |
| 36 | 健身 | 107 | 8.49 | 99/104/78/103/85 |
| 37 | 住房和设施 | 181 | 8.72 | 173/167/136/172/137 |
| 38 | 社交和聚会活动 | 99 | 8.88 | 91/96/78/92/73 |

</details>

## 4. Category by session

- At design level, all 39 categories occur in every session of every subject. After epoch drops, four subject×session cells are empty: sub-01 s1 cat 20, sub-03 s1 cat 17, sub-05 s1 cats 8 and 38.
- **No category is confined to one session**, so every category is testable across sessions.
- Categories are **strongly clustered in presentation order**. Two adjacent trials share a category 19.8% of the time, against 2.9% under a full shuffle and 6.0% under a within-run shuffle. Each held-out session therefore has its own category mix: the total-variation distance between test-session and training category distributions is 0.14–0.38. Two consequences:
  1. Balanced accuracy, not accuracy, must be the metric, as the brief already specifies.
  2. Trials within a block are correlated, so the block bootstrap in Step 4 is required, not optional.

## 5. Sentence repetition

- Per subject, 51–78 sentences recur among retained epochs, and 40–62 of them span more than one session. Session-held-out splits are therefore **not automatically sentence-disjoint**.
- Proposed: purge from the training side every epoch whose sentence appears in the test session. This removes 14–55 epochs per fold (`proposed_loso_folds.csv`).
- With the purge, Task B retrieval is fully zero-shot. The candidate pool is the unique test-session sentences: 655–1,494 per fold, so top-10 chance is 0.67–1.53%.

## 6. Signal checks

- **pkl:** 29,336 imagine epochs (125 × 1,651) and 29,450 read epochs (125 × 2,501), float64, in volts. Zero non-finite values.
- **Scalp rows 0–121:** no flat channels; median per-epoch SD 5.4 µV (imagine) and 6.1 µV (read). Rows 122–124 (EOG, trigger) are to be dropped.
- **Upstream preprocessing** (authors' `preprocessing.py`):
  - 500 Hz resampling;
  - pyprep with average reference and 50 Hz line-noise removal;
  - 1 Hz high-pass, no low-pass;
  - autoreject and 30-component ICA with ICLabel, **fitted per run and per phase**.
- Spectrum check on sub-01 run 24: the high-pass is present, but a **residual 50 Hz peak about 3 dB above its neighbours** remains. So the 50 Hz notch and the 100 Hz low-pass in the brief are still needed. Re-applying the common average reference is harmless.
- ICA and autoreject were fitted within single runs, and so within single sessions. They therefore **do not leak across sessions**. They are still data-dependent cleaning inside each test session, to be stated as a limitation.
- Raw EDF: 225 files, 1000 Hz, header high-pass 0 Hz and low-pass 500 Hz (unfiltered). Trigger codes: 65380 × 32,549, plus 7 stray codes (65280 × 5, 65343, 65376).
- **Channel identity:** pkl rows carry no names. An earlier comparison against raw suggested an offset of about +2 rows. Non-topographic analyses are unaffected; topographic claims need the `.fif` derivatives.

## 7. Rest segments (needed for C6)

- Each trial has a **post-imagery** rest of about 1.78 s (8.302–10.077 s after onset). It is not a pre-stimulus baseline: it follows imagery and precedes the next reading cue.
- It exists **only in the raw EDF**; the pkl holds just the reading and imagined windows.
- The rest window is available for all retained epochs except 923 in sub-02 (truncated EDFs) and 7 at run ends where the recording stops early.

## 8. Decisions needed before Checkpoint 2

| # | Issue | Proposal |
|---|---|---|
| D1 | sub-04/05 folders ≠ sittings | Use clock-based sittings (sub-05: 5 sessions). Folder-based splits only as a sensitivity check |
| D2 | sub-05 run 11 pkl = copy of run 10 | Exclude it (−130 epochs) rather than re-derive from raw |
| D3 | Sentence length predicts category: a length-only rule scores 3.45% balanced accuracy leave-one-session-out vs 2.56% chance (sub-01 design; Kruskal p = 1e-38). Prior project work shows length is decodable from the imagined window | Add **C8, a length-only control**: the same classifier fed only character count. Report EEG vs C8 alongside EEG vs C1. A Task A pass that does not also beat C8 should not count as semantic evidence |
| D4 | The go rule compares against C1 noise only. Shuffled labels (C3) are the stricter comparator, and in earlier day-held-out runs on this corpus real labels sat at or slightly below their shuffled control | Require EEG > C1 **and** EEG ≥ C3 null (95th percentile) for a pass |
| D5 | C7 reading window as the positive reference. In earlier day-held-out runs, reading-window category (9-way) was at chance, while reading-window **length** decoded strongly (+14.3 pp) | Keep C7 on category as specified, and add C7b, reading-window length decoding, as the pipeline-validity reference. Otherwise a null C7 would mark the run "Invalid" even when the pipeline is sound |
| D6 | C6 rest window exists only in raw EDF (different preprocessing from pkl) | Derive the rest window **and** a matched imagined window from raw EDF with one minimal pipeline, so C6 is compared like with like. sub-02 loses the rest window for 923 epochs |
| D7 | Task B encoders (LaBSE plus a second model) need a model download; this sandbox currently has no HuggingFace access | Grant `huggingface.co` at Checkpoint 2, or supply cached embeddings |
| D8 | No `git` on this machine | Pre-registration is "committed" as a SHA-256 ledger entry (`config/PREREG_LEDGER.md`) written before any test-set evaluation |

## 9. Proposed split (Step 1)

- **Primary:** within-subject leave-one-session-out on the clock-based sittings (5, 5, 5, 6, 5 folds).
- **Validation:** the next session in rotation (test k → validation k+1, wrapping round), so each session is validation exactly once.
- **Sentence purge:** applied to the training side, as described in Section 5.
- **Fit on training sessions only:** channel standardisation, PCA and embedding normalisation.
- The blocked-split fallback is not needed, since every subject has ≥ 5 sessions.
- Fold sizes: `data/audit/proposed_loso_folds.csv`.

| subject | test_session | val_session | n_test | unique test sentences | n_train_incl_val | purged from train | top-10 chance % | cats_in_test |
|---|---|---|---|---|---|---|---|---|
| sub-01 | 1 | 2 | 1010 | 1010 | 5233 | 23 | 0.99 | 38 |
| sub-01 | 2 | 3 | 1111 | 1106 | 5132 | 40 | 0.904 | 39 |
| sub-01 | 3 | 4 | 1399 | 1391 | 4844 | 53 | 0.719 | 39 |
| sub-01 | 4 | 5 | 1417 | 1410 | 4826 | 46 | 0.709 | 39 |
| sub-01 | 5 | 1 | 1306 | 1301 | 4937 | 50 | 0.769 | 39 |
| sub-02 | 1 | 2 | 1067 | 1067 | 5328 | 28 | 0.937 | 39 |
| sub-02 | 2 | 3 | 1297 | 1291 | 5098 | 42 | 0.775 | 39 |
| sub-02 | 3 | 4 | 1267 | 1260 | 5128 | 55 | 0.794 | 39 |
| sub-02 | 4 | 5 | 1264 | 1255 | 5131 | 45 | 0.797 | 39 |
| sub-02 | 5 | 1 | 1500 | 1494 | 4895 | 55 | 0.669 | 39 |
| sub-03 | 1 | 2 | 902 | 902 | 4230 | 18 | 1.109 | 38 |
| sub-03 | 2 | 3 | 1206 | 1200 | 3926 | 30 | 0.833 | 39 |
| sub-03 | 3 | 4 | 1103 | 1103 | 4029 | 37 | 0.907 | 39 |
| sub-03 | 4 | 5 | 1144 | 1138 | 3988 | 27 | 0.879 | 39 |
| sub-03 | 5 | 1 | 777 | 776 | 4355 | 29 | 1.289 | 39 |
| sub-04 | 1 | 2 | 1026 | 1026 | 5215 | 27 | 0.975 | 39 |
| sub-04 | 2 | 3 | 1015 | 1010 | 5226 | 39 | 0.99 | 39 |
| sub-04 | 3 | 4 | 1014 | 1011 | 5227 | 42 | 0.989 | 39 |
| sub-04 | 4 | 5 | 1202 | 1194 | 5039 | 51 | 0.838 | 39 |
| sub-04 | 5 | 6 | 988 | 985 | 5253 | 27 | 1.015 | 39 |
| sub-04 | 6 | 1 | 996 | 990 | 5245 | 47 | 1.01 | 39 |
| sub-05 | 1 | 2 | 655 | 655 | 4670 | 14 | 1.527 | 37 |
| sub-05 | 2 | 3 | 863 | 859 | 4462 | 15 | 1.164 | 39 |
| sub-05 | 3 | 4 | 1031 | 1030 | 4294 | 30 | 0.971 | 39 |
| sub-05 | 4 | 5 | 1454 | 1449 | 3871 | 41 | 0.69 | 39 |
| sub-05 | 5 | 1 | 1322 | 1315 | 4003 | 37 | 0.76 | 39 |


## 10. What prior project results predict (for calibration, not a substitute for the run)

This project has already tested 39-way category decoding under day-held-out splits on the same pkl data, with band-power logistic regression, EEGNet and the authors' network. In every subject the result was at or just below the shuffled-label control. An honest expectation for Task A is therefore **no-go**. Task B (embedding retrieval with leave-one-session-out and a sentence purge) has only been tried in a linear form, which gave a small effect that a neighbour-target control removed.

Stating this before the run is part of why the pre-registration at Checkpoint 3 matters: a pre-registered null is reportable.

## Files

- `data/MANIFEST.md`: version, sizes, checksums.
- `data/audit/`:
  - `edf_runs.csv`, `edf_trials.csv`, `pkl_runs.csv`, `pkl_trials.csv`;
  - `session_map_runs.csv`, `session_map_sessions.csv`, `category_by_session.csv`, `trials_imagine_meta.csv`, `proposed_loso_folds.csv`;
  - `checksums_raw.csv`, `checksums_pkl.csv`, `openneuro_v1.1.2_files.csv`.
- `DEVIATIONS.md`.
