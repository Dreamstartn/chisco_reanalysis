"""Tables and figures for routes A-D from the pickles written by run_routes.py.

Writes routeA_riemann_results.csv, routeC_hierarchy_results.csv, synthetic_drift_results.csv and
fig_routeA_riemann.png, fig_routeB_boundary.png, fig_routeC_hierarchy.png, fig_synthetic_drift.png.
p values: (#null >= observed + 1) / (n_null + 1) on the fold-mean score; Holm across participants.
"""
import argparse, os, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

S = ['sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-05']
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})


def pval(obs, null):
    return (np.sum(null >= obs) + 1) / (len(null) + 1)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


def subj_summary(rows):
    real = np.mean([r['bal_acc'] for r in rows]); circ = np.mean([r['circ'][:, 0] for r in rows], 0)
    perm = np.mean([r['perm'][:, 0] for r in rows], 0)
    bnd = np.mean([r['bnd_2afc'] for r in rows]); plc = np.nanmean([r['plc_2afc'] for r in rows])
    cb = np.mean([r['circ'][:, 1] for r in rows], 0); cp = np.nanmean([r['circ'][:, 2] for r in rows], 0)
    return dict(bal_acc=real * 100, circ_mean=circ.mean() * 100, circ_p95=np.percentile(circ, 95) * 100,
                p_circ=pval(real, circ), perm_mean=perm.mean() * 100, p_perm=pval(real, perm),
                bnd_2afc=bnd, plc_2afc=plc, bnd_minus_plc=bnd - plc, circ_bnd_p95=np.percentile(cb, 95),
                p_bnd=pval(bnd, cb), p_bnd_minus_plc=pval(bnd - plc, cb - cp),
                n_boundaries=sum(r['n_boundaries'] for r in rows), n_placebo=sum(r['n_placebo'] for r in rows))


def tables(RES, RC, SYN):
    A = []
    for s in S:
        c8 = np.mean([r['bal_acc'] for r in RES[(s, 'C8_length')]]) * 100
        c5 = np.mean([r['bal_acc'] for r in RES[(s, 'C5_metadata')]]) * 100
        c8b = np.mean([r['bnd_2afc'] for r in RES[(s, 'C8_length')]]); c5b = np.mean([r['bnd_2afc'] for r in RES[(s, 'C5_metadata')]])
        for v in ['logbp', 'logbp_rc', 'tangent', 'tangent_rc']:
            if (s, v) in RES:
                A.append(dict(subject=s, features=v, **subj_summary(RES[(s, v)]), C8_length=c8, C5_metadata=c5, C8_bnd_2afc=c8b, C5_bnd_2afc=c5b))
        if (s, 'category', 'logbp_rc_resid') in RC:
            A.append(dict(subject=s, features='logbp_rc_resid', **subj_summary(RC[(s, 'category', 'logbp_rc_resid')]),
                          C8_length=c8, C5_metadata=c5, C8_bnd_2afc=c8b, C5_bnd_2afc=c5b))
    A = pd.DataFrame(A)
    for v in A.features.unique():
        m = A.features == v; A.loc[m, 'p_circ_holm'] = holm(A.loc[m, 'p_circ']); A.loc[m, 'p_bnd_holm'] = holm(A.loc[m, 'p_bnd'])
    C = []
    for s in S:
        for lab, K in [('category', 39), ('super_k4', 4), ('super_k6', 6), ('super_k8', 8)]:
            if (s, lab, 'C8_length') not in RC:
                continue
            ent = dict(subject=s, labels=lab, n_classes=K, chance=100 / K)
            for f in ['logbp_rc', 'logbp_rc_resid']:
                rows = RES[(s, 'logbp_rc')] if (lab == 'category' and f == 'logbp_rc') else RC.get((s, lab, f))
                ss = subj_summary(rows)
                ent[f'{f}_bal'] = ss['bal_acc']; ent[f'{f}_circ_mean'] = ss['circ_mean']; ent[f'{f}_circ_p95'] = ss['circ_p95']; ent[f'{f}_p_circ'] = ss['p_circ']
            ent['C8_length'] = np.mean([r['bal_acc'] for r in RC[(s, lab, 'C8_length')]]) * 100
            ent['C5_metadata'] = np.mean([r['bal_acc'] for r in RC[(s, lab, 'C5_metadata')]]) * 100
            C.append(ent)
    C = pd.DataFrame(C)
    if len(C):
        for lab in C.labels.unique():
            m = C.labels == lab; C.loc[m, 'resid_p_holm'] = holm(C.loc[m, 'logbp_rc_resid_p_circ'])
    syn = pd.DataFrame(SYN)
    if len(syn):
        for s in S:
            if (s, 'logbp_rc') in RES:
                syn.loc[(syn.subject == s) & (syn.features == 'real EEG band power'), 'session_held_out'] = np.mean([r['bal_acc'] for r in RES[(s, 'logbp_rc')]])
        syn[['random5fold', 'session_held_out']] *= 100
    return A, C, syn


VAR = [('logbp', 'Band power', '#9aa5b1'), ('logbp_rc', 'Band power, session-recentred', '#4c78a8'),
       ('tangent_rc', 'Covariance tangent, session-recentred', '#1b3a5c'), ('logbp_rc_resid', 'Recentred + time/length removed', '#e45756')]


def figures(A, C, syn, out):
    tick = Line2D([0], [0], color='#555', lw=1.2)
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    for j, (v, lab, c) in enumerate(VAR):
        d = A[A.features == v].set_index('subject').reindex(S); x = np.arange(5) + (j - 1.5) * 0.16
        ax.scatter(x, d.bal_acc, color=c, s=22, zorder=3, label=lab); ax.hlines(d.circ_p95, x - 0.07, x + 0.07, color=c, lw=1)
    c8 = A[A.features == 'logbp'].set_index('subject').reindex(S).C8_length
    ax.scatter(np.arange(5) + 0.42, c8, marker='D', s=18, facecolor='white', edgecolor='#333', zorder=3, label='Length-only decoder (C8)')
    ax.axhline(100 / 39, color='#999', ls='--', lw=0.8)
    h, l = ax.get_legend_handles_labels(); ax.legend(h + [tick], l + ['Time-structure null, 95th percentile (same colour)'], frameon=False, loc='upper right', ncol=2)
    ax.set_xticks(range(5)); ax.set_xticklabels(S); ax.set_ylabel('39-way balanced accuracy (%)'); ax.set_ylim(1.8, 4.7)
    ax.set_title('Per-session alignment does not lift 39-way category above the time-structure null', loc='left')
    fig.tight_layout(); fig.savefig(os.path.join(out, 'fig_routeA_riemann.png'), bbox_inches='tight'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    for j, (v, lab, c) in enumerate(VAR[1:3]):
        d = A[A.features == v].set_index('subject').reindex(S); x = np.arange(5) + (j - 0.5) * 0.3
        ax.scatter(x - 0.05, d.bnd_2afc, color=c, s=24, zorder=3, label=f'{lab}: category switch')
        ax.scatter(x + 0.05, d.plc_2afc, facecolor='white', edgecolor=c, s=24, zorder=3, label=f'{lab}: placebo (same category)')
        ax.hlines(d.circ_bnd_p95, x - 0.1, x, color=c, lw=1)
    ax.axhline(0.5, color='#999', ls='--', lw=0.8)
    h, l = ax.get_legend_handles_labels(); ax.legend(h + [tick], l + ['Switch-test null, 95th percentile (same colour)'], frameon=False, loc='lower left')
    ax.set_xticks(range(5)); ax.set_xticklabels(S); ax.set_ylabel('Time-matched 2AFC accuracy'); ax.set_ylim(0.36, 0.56)
    ax.set_title('At category switches, EEG cannot tell neighbouring trials apart', loc='left')
    fig.tight_layout(); fig.savefig(os.path.join(out, 'fig_routeB_boundary.png'), bbox_inches='tight'); plt.close(fig)
    if len(C):
        fig, axs = plt.subplots(1, 3, figsize=(6.4, 2.6), sharey=True)
        for ax, (lab, K) in zip(axs, [('super_k4', 4), ('super_k6', 6), ('super_k8', 8)]):
            d = C[C.labels == lab]
            for j, (col, c, mk) in enumerate([('logbp_rc_resid_bal', '#e45756', 'o'), ('logbp_rc_resid_circ_mean', '#9aa5b1', 's'), ('C8_length', '#333', 'D')]):
                ax.scatter(np.full(len(d), j) + np.linspace(-0.12, 0.12, len(d)), d[col] - 100 / K, color=c, marker=mk, s=16, zorder=3)
            ax.axhline(0, color='#999', ls='--', lw=0.8); ax.set_xticks(range(3)); ax.set_xticklabels(['EEG', 'null', 'length'])
            ax.set_title(f'{K} superclasses', loc='left')
        axs[0].set_ylabel('Balanced accuracy - chance (pp)')
        fig.suptitle('Coarser classes help sentence length, not EEG', x=0.01, ha='left', fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(out, 'fig_routeC_hierarchy.png'), bbox_inches='tight'); plt.close(fig)
    if len(syn):
        fig, ax = plt.subplots(figsize=(4.4, 3.0))
        for j, (f, c) in enumerate([('synthetic drift only', '#f58518'), ('real EEG band power', '#4c78a8')]):
            d = syn[syn.features == f]
            for k, col in enumerate(['random5fold', 'session_held_out']):
                x = k + (j - 0.5) * 0.35
                ax.bar(x, d[col].mean(), width=0.3, color=c, alpha=0.85, label=f if k == 0 else None)
                ax.scatter(np.full(len(d), x) + np.linspace(-0.08, 0.08, len(d)), d[col], color='#222', s=8, zorder=3)
        ax.axhline(100 / 39, color='#999', ls='--', lw=0.8)
        ax.set_xticks([0, 1]); ax.set_xticklabels(['Random 5-fold\n(trials mixed)', 'Session held out'])
        ax.set_ylabel('39-way balanced accuracy (%)'); ax.legend(frameon=False, loc='upper right')
        ax.set_title('Pure drift, with no category signal, beats real EEG under random folds', loc='left', fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(out, 'fig_synthetic_drift.png'), bbox_inches='tight'); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True, help='folder with routeAB_raw.pkl and routeC_syn_raw.pkl')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    RES = pickle.load(open(os.path.join(a.raw, 'routeAB_raw.pkl'), 'rb'))
    pc = os.path.join(a.raw, 'routeC_syn_raw.pkl')
    d = pickle.load(open(pc, 'rb')) if os.path.exists(pc) else dict(RC={}, SYN=[])
    A, C, syn = tables(RES, d['RC'], d['SYN'])
    A.to_csv(os.path.join(a.out, 'routeA_riemann_results.csv'), index=False)
    C.to_csv(os.path.join(a.out, 'routeC_hierarchy_results.csv'), index=False)
    syn.to_csv(os.path.join(a.out, 'synthetic_drift_results.csv'), index=False)
    figures(A, C, syn, a.out)
    print('wrote tables and figures to', a.out)


if __name__ == '__main__':
    main()
