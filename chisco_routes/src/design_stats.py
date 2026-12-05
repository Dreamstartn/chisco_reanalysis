"""Corpus design statistics behind the ranked cause table (chisco_design_stats.csv).
Input: stage1_chisco/results/linear_<sub>_meta.csv (columns run, epoch, pos, text, category, nchar, session)."""
import argparse, os
import numpy as np, pandas as pd
from scipy import stats


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--meta-dir', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); rng = np.random.default_rng(0); rows = []
    for s in ['sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-05']:
        m = pd.read_csv(os.path.join(a.meta_dir, f'linear_{s}_meta.csv')).sort_values(['run', 'epoch'])
        adj = np.concatenate([g.category.values[1:] == g.category.values[:-1] for _, g in m.groupby('run')]).mean()
        shuf = np.mean([np.concatenate([(lambda c: c[1:] == c[:-1])(rng.permutation(g.category.values)) for _, g in m.groupby('run')]).mean() for _ in range(20)])
        cnt = m.category.value_counts(); p = cnt / cnt.sum()
        eta2 = 1 - m.groupby('category').nchar.transform(lambda x: (x - x.mean()) ** 2).sum() / ((m.nchar - m.nchar.mean()) ** 2).sum()
        ct = pd.crosstab(m.session, m.category); ctr = pd.crosstab(m.run, m.category)
        V = lambda t: np.sqrt(stats.chi2_contingency(t)[0] / (len(m) * (min(t.shape) - 1)))
        nrep = m.text.value_counts()
        rows.append(dict(subject=s, n_trials=len(m), n_sessions=m.session.nunique(), n_unique_sent=m.text.nunique(),
                         sent_repeated=int((nrep > 1).sum()), cls_min=int(cnt.min()), cls_median=int(cnt.median()), cls_max=int(cnt.max()),
                         test_per_class_per_fold_median=round(cnt.median() / m.session.nunique(), 1),
                         adj_same_cat=round(adj * 100, 1), adj_same_cat_shuffled_within_run=round(shuf * 100, 1),
                         prior_sum_p2=round((p ** 2).sum() * 100, 2),
                         switches_per_run=round(np.mean([(g.category.values[1:] != g.category.values[:-1]).sum() for _, g in m.groupby('run')]), 1),
                         cats_per_run_min=int(m.groupby('run').category.nunique().min()), cats_per_run_median=int(m.groupby('run').category.nunique().median()),
                         cats_per_session_min=int(m.groupby('session').category.nunique().min()),
                         cramerV_run_category=round(V(ctr), 3), cramerV_session_category=round(V(ct), 3),
                         length_eta2=round(eta2, 4), length_kruskal_p=stats.kruskal(*[g.nchar.values for _, g in m.groupby('category')]).pvalue))
    pd.DataFrame(rows).to_csv(a.out, index=False); print(pd.DataFrame(rows).T)


if __name__ == '__main__':
    main()
