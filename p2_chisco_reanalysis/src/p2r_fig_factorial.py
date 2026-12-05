import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt, sys
sys.path.insert(0, ".")
exec(open("_figstyle.py").read()) if False else None
D = pd.read_csv("p2r_factorial_cells.csv"); S = pd.read_csv("p2r_factorial_summary.csv")
CELLS = [("Published", "interleaved", "max"), ("Selection fixed", "interleaved", "half"), ("Split fixed", "day", "max"), ("Honest", "day", "half")]
LAB = {"Published": "Published\n(interleaved,\nmax over epochs)", "Selection fixed": "Selection fixed\n(interleaved,\nheld-out half)",
       "Split fixed": "Split fixed\n(day held out,\nmax over epochs)", "Honest": "Honest\n(day held out,\nheld-out half)"}
def make(fig_path):
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.9), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.32))
    ax = axs[0]; x = np.arange(4); rng = np.random.default_rng(0)
    for i, (c, sp, sel) in enumerate(CELLS):
        d = D[D.split == sp]
        for j, (lab, col, off) in enumerate([("real", "#3b6fb6", -0.17), ("shuffled", "#9a9a9a", 0.17)]):
            if sp == "day": v = d[d.labels == lab].groupby("k")[sel].mean().values
            else: v = d[d.labels == lab][sel].values
            ax.scatter(i + off + rng.uniform(-0.05, 0.05, len(v)), v, s=9, color=col, alpha=0.6, lw=0, zorder=2)
            ax.plot([i + off - 0.11, i + off + 0.11], [v.mean()] * 2, color=col, lw=2, zorder=3)
    ax.axhline(4.83, color="#555", ls=":", lw=0.8); ax.text(3.55, 4.9, "majority class", fontsize=6, ha="right", va="bottom", color="#555")
    ax.axhline(2.56, color="#555", ls="--", lw=0.8); ax.text(3.55, 2.62, "uniform", fontsize=6, ha="right", va="bottom", color="#555")
    ax.set_xticks(x, [LAB[c[0]] for c in CELLS], fontsize=6); ax.set_ylabel("39-way accuracy (%)")
    ax.set_title("Real labels exceed the control only\nunder the interleaved split", loc="left")
    h = [mpl.lines.Line2D([], [], color="#3b6fb6", marker="o", ls="-", ms=3, label="Real labels"),
         mpl.lines.Line2D([], [], color="#9a9a9a", marker="o", ls="-", ms=3, label="Permuted labels")]
    ax.legend(handles=h, frameon=False, loc="upper right", fontsize=6)
    ax = axs[1]
    for i, (c, sp, sel) in enumerate(CELLS):
        q = S[S.cell == c].iloc[0]; col = "#d9711c" if c == "Published" else "#3b6fb6"
        ax.plot([q.lo, q.hi], [3 - i] * 2, color=col, lw=1.8); ax.scatter(q.margin, 3 - i, s=22, color=col, zorder=3, edgecolor="white", lw=0.5)
        ax.text(ax.get_xlim()[1] if False else 0, 0, "")
    ax.axvline(0, color="#222", lw=0.6); ax.set_yticks([3, 2, 1, 0], [c[0] for c in CELLS]); ax.set_xlabel("Margin over control (pp), 95% CI")
    ax.set_title("Margin by protocol cell", loc="left")
    for a, l in zip(axs, "ab"): panel_letter(a, l)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.27, top=0.83)
    fig.savefig(fig_path, dpi=300); fig.savefig(fig_path.replace(".png", ".pdf")); return fig
