"""Routes A-D on Chisco 39-way semantic category (all five participants).

A  per-session (sitting) alignment: band power and covariance tangent features, with/without recentering
B  time-matched test at within-run category switches + placebo (computed inside every evaluate() call)
C  within-sitting residualisation on position / trial index / length, and LaBSE superclasses (k = 4, 6, 8)
D  drift-sufficiency control: synthetic drift-only features under random 5-fold vs sitting held out

Protocol (see routeA_eval.py): leave-one-sitting-out, sentence purge, alpha on next sitting, refit
train+val, class-balanced ridge, 100 circular-shift + 100 permutation nulls with alpha frozen.
Seeds are CRC32 hashes of (subject, analysis), so every null draw is reproducible.

Outputs: <out>/routeAB_raw.pkl and <out>/routeC_syn_raw.pkl (inputs to summarise_routes.py).
Runtime on 8 cores: ~1 h for everything; the tangent variants dominate.
"""
import argparse, gc, os, pickle, time, zlib
import numpy as np, pandas as pd
import routeA_eval as RA

S_ALL = ['sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-05']


def seed(*a):
    return zlib.crc32('|'.join(map(str, a)).encode())


def resid_within_session(F, mm):
    F = F.astype(np.float64).copy()
    for s_ in np.unique(mm.session):
        idx = np.where(mm.session.values == s_)[0]; g = mm.iloc[idx]
        t = np.arange(len(idx)) / len(idx)
        D = np.column_stack([np.ones(len(idx)), g.pos, g.pos ** 2, t, t ** 2, t ** 3,
                             pd.get_dummies(g.nchar.clip(4, 18)).values]).astype(float)
        B, *_ = np.linalg.lstsq(D, F[idx], rcond=None); F[idx] -= D @ B
    return F.astype(np.float32)


def random_kfold(F, y, K, k=5, seed_=0, alpha=10.0):
    rng = np.random.default_rng(seed_); fold = rng.permutation(len(y)) % k; out = []
    for f in range(k):
        te = fold == f; tr = ~te
        m = RA.Ridge(F[tr]); sc = m.scores(F[te], RA.targets(y[tr], K), alpha)
        out.append(RA.bal_acc(y[te], np.argmax(sc, 1)))
    return float(np.mean(out))


def synthetic_drift(mm, d, rng):
    Fs = np.zeros((len(mm), d), np.float32)
    for s_ in np.unique(mm.session):
        idx = np.where(mm.session.values == s_)[0]
        w = np.cumsum(rng.standard_normal((len(idx), d)) * 0.05, 0)
        runs = mm.run.values[idx]; offs = {r: rng.standard_normal(d) for r in np.unique(runs)}
        Fs[idx] = w + np.stack([offs[r] for r in runs]) + rng.standard_normal((len(idx), d))
    return Fs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--meta-dir', required=True, help='stage1_chisco/results (linear_<sub>_meta.csv)')
    ap.add_argument('--cov-dir', required=True, help='output of build_cov_cache.py')
    ap.add_argument('--superclass-map', required=True, help='superclass_map.csv from make_superclasses.py')
    ap.add_argument('--out', required=True)
    ap.add_argument('--subjects', nargs='+', default=S_ALL)
    ap.add_argument('--variants', nargs='+', default=['logbp', 'logbp_rc', 'tangent', 'tangent_rc'])
    ap.add_argument('--n-null', type=int, default=100)
    ap.add_argument('--skip-route-c', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sup = pd.read_csv(a.superclass_map, encoding='utf-8-sig').set_index('category')
    RES, RC, SYN = {}, {}, []
    t0 = time.time()
    for s in a.subjects:
        mm = pd.read_csv(os.path.join(a.meta_dir, f'linear_{s}_meta.csv')).reset_index(drop=True)
        mm['run_in_sess'] = mm.groupby('session').run.rank(method='dense')
        for k in (4, 6, 8):
            mm[f'super_k{k}'] = mm.category.map(sup[f'super_k{k}']).values
        cov = np.asarray(np.load(os.path.join(a.cov_dir, f'cov_{s}.npy'), mmap_mode='r'))
        L8 = pd.get_dummies(mm.nchar.clip(4, 18)).values.astype(float)
        meta_feats = np.column_stack([mm.pos, mm.pos ** 2, mm.run_in_sess, L8]).astype(float)
        RES[(s, 'C8_length')] = RA.evaluate_primal(L8, mm)
        RES[(s, 'C5_metadata')] = RA.evaluate_primal(meta_feats, mm)
        # ---- route A / B
        for v in a.variants:
            F = RA.features(cov, mm.session.values, v)
            RES[(s, v)] = RA.evaluate(F, mm, n_null=a.n_null, seed=seed(s, v))
            r = RES[(s, v)]
            print(s, v, f"bal {np.mean([x['bal_acc'] for x in r]) * 100:.2f} "
                        f"circ {np.mean([x['circ'][:, 0].mean() for x in r]) * 100:.2f} "
                        f"switch {np.mean([x['bnd_2afc'] for x in r]):.3f} t={time.time() - t0:.0f}s", flush=True)
            if v == 'logbp_rc':
                Fbp = F
            else:
                del F
            gc.collect()
            pickle.dump(RES, open(os.path.join(a.out, 'routeAB_raw.pkl'), 'wb'))
        if a.skip_route_c:
            continue
        # ---- route C
        if 'logbp_rc' not in a.variants:
            Fbp = RA.features(cov, mm.session.values, 'logbp_rc')
        Fres = resid_within_session(Fbp, mm)
        for lab, K in [('category', 39), ('super_k4', 4), ('super_k6', 6), ('super_k8', 8)]:
            for fname, F in [('logbp_rc', Fbp), ('logbp_rc_resid', Fres)]:
                if lab == 'category' and fname == 'logbp_rc':
                    continue
                RC[(s, lab, fname)] = RA.evaluate(F, mm, n_null=a.n_null, seed=seed(s, lab, fname), K=K, label_col=lab)
            RC[(s, lab, 'C8_length')] = RA.evaluate_primal(L8, mm, K=K, label_col=lab)
            RC[(s, lab, 'C5_metadata')] = RA.evaluate_primal(meta_feats, mm, K=K, label_col=lab)
        # ---- route D
        Fs = synthetic_drift(mm, Fbp.shape[1], np.random.default_rng(seed('syn', s)))
        loso = RA.evaluate(Fs, mm, n_null=min(20, a.n_null), seed=seed('synloso', s))
        SYN.append(dict(subject=s, features='synthetic drift only',
                        random5fold=random_kfold(Fs, mm.category.values, 39, seed_=seed('k', s)),
                        session_held_out=float(np.mean([x['bal_acc'] for x in loso]))))
        SYN.append(dict(subject=s, features='real EEG band power',
                        random5fold=random_kfold(Fbp, mm.category.values, 39, seed_=seed('kr', s)),
                        session_held_out=float(np.mean([x['bal_acc'] for x in RES[(s, 'logbp_rc')]]))
                        if (s, 'logbp_rc') in RES else np.nan))
        print(s, 'route C/D done', f't={time.time() - t0:.0f}s', flush=True)
        pickle.dump(dict(RC=RC, SYN=SYN), open(os.path.join(a.out, 'routeC_syn_raw.pkl'), 'wb'))
        del cov, Fbp, Fres, Fs; gc.collect()
    print('done')


if __name__ == '__main__':
    main()
