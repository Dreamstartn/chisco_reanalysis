# Chisco 39-class: literature methods map (sweep 2026-12-01)

**Sources.** Scopus Search API (COMPLETE view; 7 topic queries + `REF("Chisco")`, 53 citing records), OpenAlex (`cites:W4404593219`, 60 citing records; full-text search, 55 records). After DOI/title deduplication: 187 unique records, 154 with abstracts from 2024 onward. Abstracts were classified with an LLM extraction pass (only abstract text, no invented numbers). The vetted base is the user's own review (11 studies); this sweep adds 5.

## 1. Who has used Chisco, and under which split
See `chisco_literature_matrix.csv`. The pattern in every row is the same: **the published number tracks the split, not the model.**

| Split family | Reported 39-way / retrieval result | Studies |
|---|---|---|
| Trial-level, shares runs | 10-14% accuracy | Chisco descriptor, NeuroSketch, Namdari (sentence-grouped but run-sharing) |
| Sentence-disjoint | Macro-F1 5.8%, Top-1 retrieval <1% | Mao et al. |
| Session/day-held-out (this project) | 2.31-4.01% (chance 2.56%, length-only bar 3.40%) | P2 / Stage 1 audit |
| Cross-subject | 2-5%, AUROC ~0.50 | Brain4FMs |
| Split not stated in abstract | no number, or BLEU/ROUGE only | TFP-CTNet (ICIC 2026), MBCTN (2026), ALS inner-speech translation (2026), paradigm-fusion capsule net (SpeCom 2025) |

New since the user's review: **TFP-CTNet, MBCTN, the ALS EEG-to-text paper, and the paradigm-fusion capsule network.** None is open access and none states its split in the abstract. They should be read in full before citing; the ALS paper reports BLEU-1 0.512 with no noise-input control in the abstract, which COFETT shows is required.

## 2. Method families proposed in the literature and their status on Chisco

| Family | Representative idea | Tested here already? | Which cause it can address | Expected value under honest split |
|---|---|---|---|---|
| Deeper / newer architectures (conv-Transformer, capsule, graph, tensor nets) | TFP-CTNet, MBCTN, DDGHFNet, FAST | Yes: EEGNet, authors' EEGNet+Transformer, 4 families in Stage 1 | none of the design confounds | Low: capacity helped only where signal existed (length), never on category |
| EEG foundation models | LaBraM/CBraMod/EEGPT, PRiSE-EEG, DeeperBrain | Cross-corpus pretraining run; Brain4FMs independent | small trials per class | Low: Brain4FMs at chance; our pretraining cells under the C8 bar |
| EEG-text contrastive alignment | Namdari, BELT, frozen text-encoder anchors | Yes: Stage 1 Task B, InfoNCE vs LaBSE, 5 subjects | label noise / overlapping categories | Low: at chance; length dominates embedding targets |
| Semantic units + LLM rebuild | BrainMosaic, Brain-CLIPLM | Not run under honest split | none | Low: LLM adds fluency not information; needs noise-input control |
| Hierarchical coarse-to-fine | Mao, "Thought-deciphering", capsule bidirectional transfer | **Not run on superclasses** | small n per class, overlapping categories | Open: route C of this plan |
| Cross-session alignment (Riemannian recentering, Euclidean alignment) | Zanini 2018 TBME; He & Wu 2020 TBME | **Not run** | session drift | Open: route A; removes drift, cannot create signal |
| Domain-adversarial state/session invariance | CNDNet, graded-invariance semantic BCI | Not run | drift, run identity | Partly covered by route A + C residualisation |
| Confidence-gated decoding | Namdari cosine-confidence (Top-1 doubles on top 20%) | Not run | none (reporting only) | Only meaningful if base effect exists |
| Time-matched designs (category switch boundaries) | not found in the Chisco literature | **Not run; novel here** | blocked order, drift | Route B: the only test where time cannot fake a positive |

## 3. Method references verified on Crossref
- Zanini2018_riemann_recentering: *Transfer Learning: A Riemannian Geometry Framework With Applications to Brain–Computer Int*, IEEE Transactions on Biomedical Engineer, 2018 (doi:10.1109/TBME.2017.2742541)
- He2020_euclidean_alignment: *Transfer Learning for Brain–Computer Interfaces: A Euclidean Space Data Alignment Approach*, IEEE Transactions on Biomedical Engineer, 2020 (doi:10.1109/TBME.2019.2913914)
- Barachant2012_tangent_space: *Multiclass Brain–Computer Interface Classification by Riemannian Geometry*, IEEE Transactions on Biomedical Engineer, 2012 (doi:10.1109/TBME.2011.2172210)
- Li2021_perils_block_design: *The Perils and Pitfalls of Block Design for EEG Classification Experiments*, IEEE Transactions on Pattern Analysis an, 2020 (doi:10.1109/TPAMI.2020.2973153)

Full-text check: the 'Limits of imagined-speech decoding' preprint (Research Square 2026) cites Chisco but does not analyse it; its cross-dataset conclusion (within-category decoding mostly at chance under nested CV) is independent support.
