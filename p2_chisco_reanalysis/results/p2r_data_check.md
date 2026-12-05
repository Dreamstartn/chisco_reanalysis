# P2 revision: data check (step 1), 2026-10-29

- **Reviewed source.** `Downloads\p2_confirm\P2_chisco_latex_v0.3.zip` (main.tex). Its numbers match the reviewed PDF
  `evaluation_of Chisco_P2.pdf`, which is labelled "Draft v0.2, Oct 21". The copy used for revision is
  `p2r_work\main_v03.tex`.
- **Discovery feature cache rebuilt.** `p2r_work\chisco_matched_features.npz`: 16,509 matched read/imagined trials,
  1,830 features per phase. This equals p2_numbers.json "matched" total 16,509 (sub-01 6,039, sub-02 6,153, sub-03 4,317).
- **Confirmation cache.** `confirm_features.npz` / `confirm_meta.csv`: 10,400 matched trials (sub-04/05).
- **Imagined epochs per subject (pkl):**

| Subject | Epochs | Unique sentences | Duplicate presentations |
|---|---|---|---|
| sub-01 | 6,243 | 6,140 | 103 |
| sub-02 | 6,395 | 6,288 | 107 |
| sub-03 | 5,132 | 5,066 | 66 |

  These match the manuscript (6,243 / 6,395 / 5,132).

## Reviewer point: 4,951 training trials
- Under the interleaved split (index % 5 == 1), sub-01 has 1,249 validation and 4,994 training trials.
- 43 of the 4,994 training trials repeat a sentence that also occurs in the validation set.
- Our reproduction removed these in **every** cell (`purge_shared_texts`), including the "published" cell:
  4,994 - 43 = **4,951**.
- This is a deviation from the authors' released protocol, which does not purge. It makes our published-protocol cell
  slightly more conservative than theirs.
- **Action:** state the purge explicitly in Section 3.3 and the Methods.
