# P2 revision — confirmation-cohort data quality (reviewer comment 4)

Source: imagined-window epochs from the preprocessed pkl (122 EEG channels; the three auxiliary channels 123–125 are excluded from interpretation). Script: p2r_qc_all.py. Outputs: p2r_qc_trials.csv (29,466 trials), p2r_qc_runs.csv (225 runs), p2r_channel_rms_by_run.csv.

## Trial-level medians
| Subject | Cohort | Trials | SD (µV) | 50 Hz line ratio | Muscle index (20–150 / 1–20 Hz) | Runs aligned |
|---|---|---|---|---|---|---|
| sub-01 | discovery | 6,243 | 4.98 | 0.38% | 0.190 | 45/45 |
| sub-02 | discovery | 6,395 | 7.08 | 0.33% | 0.218 | 45/45 |
| sub-03 | discovery | 5,132 | 4.73 | 0.24% | 0.182 | 45/45 |
| sub-04 | confirmation | 6,241 | 5.12 | 1.62% | 0.664 | 45/45 |
| sub-05 | confirmation | 5,455 | 7.01 | 1.33% | 0.507 | 44/45 |

## Findings
- **Amplitude.** Broadband amplitude is in the discovery range (4.7–7.1 µV). S05 has a wider distribution.
- **Muscle.** The muscle index is about 3× higher in the confirmation cohort (0.51–0.66 vs 0.18–0.22).
  - S04 is elevated from the first runs onward.
  - S05 starts near the discovery level and rises over the recording; most runs after run 20 are above 0.5.
- **Line noise.** The line-noise ratio is 4–5× higher (1.3–1.6% vs 0.24–0.38%).
- **Integrity.** No subject has non-finite samples or flat EEG channels.
- **Alignment.** Trigger-to-text alignment holds for every run except S05 run 11 (duplicate triggers; 130 trials), which is excluded.

## Suggested text for the manuscript
The confirmation recordings (S04, S05) were not described in the data descriptor and differ systematically in quality. Their high-frequency (20–150 Hz) to low-frequency (1–20 Hz) power ratio is about three times that of the discovery subjects, and their 50 Hz line ratio is four to five times higher (Fig. S3), while broadband amplitude is comparable. This is consistent with greater muscle and environmental contamination, and it plausibly explains the weaker reading positive control in this cohort. We therefore treat the confirmation null as a weaker test than the discovery null and do not pool the two cohorts.
