# P2 revision — run-identity leakage mechanism (reviewer comment 2)

Features: imagined-window band-power features from the matched cache (1,830 features); linear softmax, λ = 20; 39-way topic labels.
Splits: the authors' interleaved split (one fold) and five day-held-out folds per subject.

Routes:
- A, category decoder: EEG → topic.
- B, shuffled-label control: A trained on permuted labels.
- C, run-prior route: EEG → run identity → most frequent training topic of the predicted run.
- D, oracle run prior: C with the true run.
- E, training-set class prior.

## Run identity decoding (%)
| Subject | Interleaved | Day-held-out (5 folds) |
|---|---|---|
| sub-01 | 99.5 | 0.0 |
| sub-02 | 95.7 | 0.0 |
| sub-03 | 97.2 | 0.0 |

## 39-way topic accuracy (%; day = mean of 5 folds)
| subject   | split       |   A_category |   B_control |   C_runprior |   D_oracle_run |   E_global_prior |
|:----------|:------------|-------------:|------------:|-------------:|---------------:|-----------------:|
| sub-01    | day         |         2.34 |        2.7  |         2.98 |         nan    |             2.11 |
| sub-01    | interleaved |         7.2  |        2.57 |        14.4  |          14.4  |             4.3  |
| sub-02    | day         |         2.69 |        2.61 |         4.17 |         nan    |             2.42 |
| sub-02    | interleaved |         6.09 |        3.41 |        11.86 |          12.27 |             4.55 |
| sub-03    | day         |         2.71 |        2.5  |         4.22 |         nan    |             2.64 |
| sub-03    | interleaved |         6.37 |        3.7  |        15.97 |          15.62 |             5.9  |

Day-held-out difference from the control (fold mean, pp):
- C − B: sub-01 +0.29, sub-02 +1.55, sub-03 +1.72
- A − B: sub-01 -0.35, sub-02 +0.08, sub-03 +0.21

Agreement between A and C on the interleaved split is 13.9–14.4%, against 3.7–4.1% expected from their marginals. In sub-01, A is correct on 22.4% of trials where C is correct and on 4.6% where C is wrong (p2r_runid_agree.csv).

## Interpretation
- On the interleaved split, run identity is decodable at 95.7–99.5% from imagined-window features. Mapping the decoded run to its most frequent training topic gives 11.9–16.0% 39-way accuracy. That brackets the published 13.88% without any sentence information.
- The direct category decoder (6.1–7.2%) is correct mainly where the run route is correct, which is consistent with it learning part of the run route.
- On the day-held-out split, run decoding is 0% (test runs are unseen) and the category decoder is at the control (−0.35 to +0.21 pp).
- The run-prior route keeps a residual of +0.3 to +1.7 pp, consistent with neighbouring runs sharing topics. This is far below the 9–12 pp it reaches when interleaved.
- This answers the reviewer's "~7 pp unexplained": the published figure is reachable through run identity alone.
