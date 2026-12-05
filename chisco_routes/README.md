# chisco_routes — why Chisco 39-way semantic decoding fails, and four routes tested against it

Added 2026-12-01. All five Chisco participants, imagined window, one recording sitting held out per fold,
sentence purge, class-balanced ridge, 100 circular-shift + 100 permutation nulls, Holm across participants.
These analyses back the P2 manuscript sections "Revision analyses on all five participants", "Recording drift alone is sufficient" and "Session alignment, coarser classes and category switches" (`../paper_p2/`).

| Route | Question | Result (5 participants) |
|---|---|---|
| A | Does per-session Riemannian / Euclidean alignment recover category? | tangent, recentred: 2.04–3.19% (chance 2.56%), 0/5 Holm |
| B | Can EEG tell apart neighbouring trials across a category switch? | 2AFC 0.481–0.506 (chance 0.5), 0/5 Holm |
| C | Do LaBSE superclasses plus time/length residualisation help? | 6 classes: EEG 14.42–17.09% vs null 16.61–16.73%; length alone 20.92–22.75% |
| D | Is recording drift alone sufficient for the published numbers? | drift-only features: 10.90–11.35% random 5-fold, 2.29–3.09% sitting held out |

## Layout
```
src/
  build_cov_cache.py    per-band 122x122 covariances of the imagined window (input to everything else)
  routeA_eval.py        features, alignment, dual/primal ridge, circular-shift nulls, switch test + placebo
  make_superclasses.py  LaBSE-centroid Ward clustering of the 39 categories (text only)
  run_routes.py         routes A-D end to end -> results/raw/*.pkl (CRC32 seeds, reproducible)
  summarise_routes.py   p values, Holm, tables and figures from the pickles
  design_stats.py       corpus design statistics behind the ranked cause table
  lit_sweep.py          Scopus + OpenAlex sweep (keys from SCOPUS_API_KEY / OPENALEX_API_KEY env vars)
results/                CSV tables; raw/ holds the pickled per-fold results incl. every null draw
figures/                the five figures (cause x solution matrix, routes A-D)
reports/chisco_39class_solutions_report.md   full write-up: ranked causes, literature, routes, recommendations
literature/             Chisco study matrix, methods map, per-paper method ideas
```

## Reproduce
Requires the Stage-1 cache (`../stage1_chisco/src/preprocess.py` -> `X_<sub>.npy`, `linear_<sub>_meta.csv`) and
`classnumber.json` from the Chisco pkl release. Run from `src/`:
```
python build_cov_cache.py --x-dir <stage1_cache>/arrays --out-dir <cov_dir>            # ~4 min / participant
python make_superclasses.py --stage1-dir ../../stage1_chisco --classnumber <pkl_root>/classnumber.json --out ../results/superclass_map.csv
python run_routes.py --meta-dir ../../stage1_chisco/results --cov-dir <cov_dir> --superclass-map ../results/superclass_map.csv --out ../results/raw   # ~1 h
python summarise_routes.py --raw ../results/raw --out ../results
python design_stats.py --meta-dir ../../stage1_chisco/results --out ../results/chisco_design_stats.csv
```
Checks done before release: `summarise_routes.py` regenerates the three result tables from the pickles with
zero difference; `run_routes.py` on sub-01 reproduces the reported real-label scores exactly (recentred band power
3.6686%, switch 0.4869, residualised 2.7732%, six superclasses 16.5975%, synthetic 10.905% / 2.615%);
`make_superclasses.py` and `design_stats.py` reproduce their CSVs exactly.

## Caveats
- The null draws in the released pickles for sub-01 (all variants) and sub-02 (band-power variants) were generated
  with process-dependent seeds; `run_routes.py` now uses CRC32 seeds, so re-running gives different (equally valid)
  null draws for those cells. Real-label scores are seed-independent.
- The raw tangent variant was run for sub-01 only. Linear decoders only.
- The literature matrix was curated by hand from `lit_sweep.py` output plus full texts; it is not regenerated automatically.
