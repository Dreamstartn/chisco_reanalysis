import os, glob, json, pandas as pd, numpy as np
import matplotlib as mpl, matplotlib.pyplot as plt
from scipy import stats

# Global state / figure style setup
def apply_figure_style(sizes=(8, 7, 6)):
    s, m, l = sizes
    mpl.rcParams.update({
        'font.size': s, 'axes.titlesize': s, 'axes.labelsize': s,
        'xtick.labelsize': s, 'ytick.labelsize': s,
        'legend.fontsize': s, 'figure.titlesize': m,
    })

def panel_letter(ax, letter):
    ax.text(-0.26, 1.14, letter, transform=ax.transAxes, fontsize=9,
            fontweight='bold', va='bottom', ha='left')

apply_figure_style(sizes=(8, 7, 6))

# Load metadata for all subjects
meta_frames = []
for s in ["sub-01", "sub-02", "sub-03", "sub-04", "sub-05"]:
    if s == "sub-01":
        df = pd.read_csv("repro_sub-01_meta.csv"); df["subject"] = s
    else:
        df = pd.read_csv(f"repro_{s}_meta.csv")
        df["subject"] = s
    meta_frames.append(df)
meta = pd.concat(meta_frames, ignore_index=True)
meta["n_chars"] = meta.text.astype(str).str.len()

# Run statistics
g = meta.groupby(["subject", "run"])
runstat = g.agg(
    n=("category", "size"),
    ncat=("category", "nunique"),
    top=("category", lambda c: c.value_counts(normalize=True).iloc[0])
).reset_index()

# Oracle run-modal-category accuracy
pred = []
for s, d in meta.groupby("subject"):
    hit = 0
    for r, gg in d.groupby("run"):
        m = gg.category.value_counts().idxmax()
        hit += (gg.category == m).sum()
    pred.append((s, round(100 * hit / len(d), 2)))

# the same rule with each trial excluded from the mode it is scored against
pred_loo = []
for s, d in meta.groupby("subject"):
    hit = 0
    for r, gg in d.groupby("run"):
        cnt = gg.category.value_counts()
        for c in gg.category:
            c2 = cnt.copy(); c2[c] -= 1
            hit += (c == c2.idxmax())
    pred_loo.append((s, round(100 * hit / len(d), 2)))

# Channel RMS by run for drift analysis
cr = pd.read_csv("p2r_channel_rms_by_run.csv")
# Filter to EEG channels only (< 122)
cr = cr[cr.channel < 122]

P = cr.pivot_table(index=["subject", "run"], columns="channel", values="rms")
day = meta.groupby(["subject", "run"]).day.first().rename("day")
P = P.join(day)

# Drift curves
curve = {}
for s, d in P.groupby(level=0):
    X = np.log(d.drop(columns="day").values)
    X = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
    C = np.corrcoef(X)
    runs = d.index.get_level_values(1).values
    iu = np.triu_indices(len(runs), 1)
    dr = np.abs(runs[iu[0]] - runs[iu[1]])
    cc = C[iu]
    bins = [(1, 2), (3, 5), (6, 10), (11, 20), (21, 44)]
    curve[s] = [(np.mean([a, b]), float(cc[(dr >= a) & (dr <= b)].mean())) for a, b in bins]

# Published values
pub = {"sub-01": 13.88, "sub-02": 13.59, "sub-03": 14.02}
pr = dict(pred)
pr_loo = dict(pred_loo)

S5 = ["sub-01", "sub-02", "sub-03", "sub-04", "sub-05"]
lbl = [s.replace("sub-", "S") for s in S5]
cc_colors = {s: ("#3b6fb6" if i < 3 else "#d9711c") for i, s in enumerate(S5)}

# Draw figure
plt.close("all")
fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.75),
                        gridspec_kw=dict(wspace=0.62, width_ratios=[1, 1, 1.1, 1.15]))

def box(ax, vals, ylab, title, hline=None, htxt=None, ylim=None):
    bp = ax.boxplot(vals, widths=0.6, showfliers=False, patch_artist=True,
                    medianprops=dict(color="k", lw=1))
    for p, s in zip(bp["boxes"], S5):
        p.set_facecolor(cc_colors[s]); p.set_alpha(.75); p.set_edgecolor("none")
    ax.set_xticks(range(1, 6), lbl); ax.set_ylabel(ylab); ax.set_title(title, loc="left")
    if ylim:
        ax.set_ylim(*ylim)
    if hline is not None:
        ax.axhline(hline, color="#222", ls="--", lw=0.8)
        ax.annotate(htxt, xy=(5.45, hline), ha="right", va="bottom", fontsize=6)

box(axs[0], [runstat[runstat.subject == s].ncat.values for s in S5],
    "Categories in a run",
    "No run holds all\n39 categories", 39, "all 39", (10, 42))
box(axs[1], [runstat[runstat.subject == s].top.values * 100 for s in S5],
    "Commonest category's share (%)",
    "One category holds\n~13% of a run", 4.98, "corpus-wide largest class", (2.5, 31))

ax = axs[2]
x = np.arange(5)
ax.bar(x, [pr_loo[s] for s in S5], 0.55, color=[cc_colors[s] for s in S5], alpha=.85)
ax.scatter(x, [pr[s] for s in S5], marker="o", s=16, facecolor="white",
           edgecolor=[cc_colors[s] for s in S5], linewidth=1.0, zorder=4)
for i, s in enumerate(S5):
    if s in pub:
        ax.plot([i - 0.33, i + 0.33], [pub[s]] * 2, color="#222", lw=1.5, zorder=3)
ax.set_xticks(x, lbl); ax.set_ylabel("39-way accuracy (%)"); ax.set_ylim(0, 19.5)
ax.legend(handles=[mpl.lines.Line2D([], [], color="#222", lw=1.5, label="published"),
                   mpl.lines.Line2D([], [], marker="o", ls="none", mfc="white", mec="#555",
                                    ms=4, label="trial included in mode")],
          frameon=False, fontsize=5.6, loc="upper left", handlelength=1.2,
          handletextpad=0.4, labelspacing=0.3, borderaxespad=0.2)
ax.set_title("A run-modal rule matches\nthe published value", loc="left")

ax = axs[3]
for s in S5:
    xs = [c[0] for c in curve[s]]
    ys = [c[1] for c in curve[s]]
    ax.plot(xs, ys, color=cc_colors[s], lw=1.1, marker="o", ms=2.5)
ax.text(34, 0.645, "S01", color=cc_colors["sub-01"], fontsize=6, va="center")
ax.text(34, 0.567, "S03", color=cc_colors["sub-03"], fontsize=6, va="center")
ax.text(34, 0.533, "S02", color=cc_colors["sub-02"], fontsize=6, va="center")
ax.text(34, 0.478, "S05", color=cc_colors["sub-05"], fontsize=6, va="center")
ax.text(34, 0.449, "S04", color=cc_colors["sub-04"], fontsize=6, va="center")
ax.set_xscale("log"); ax.set_xticks([1, 4, 8, 15, 32], ["1", "4", "8", "15", "32"])
ax.set_xlim(0.85, 52)
ax.set_xlabel("Runs apart"); ax.set_ylabel("Channel-amplitude $r$")
ax.set_title("Recordings drift apart\nover time", loc="left", pad=6)

fig.legend(
    handles=[mpl.patches.Patch(color="#3b6fb6", alpha=.75, label="Discovery (S01–S03)"),
             mpl.patches.Patch(color="#d9711c", alpha=.75, label="Confirmation (S04–S05)")],
    frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02), fontsize=6)

for a, l in zip(axs, "abcd"):
    panel_letter(a, l)
fig.subplots_adjust(left=0.075, right=0.985, bottom=0.26, top=0.76)

# Post-draw fixes
for t in list(axs[1].texts):
    t.remove()
axs[1].annotate("corpus-wide largest class", xy=(5.45, 2.9), ha="right", va="bottom", fontsize=6)
axs[1].set_ylim(2.6, 31)

fig.savefig("p2r_fig_eda.png", dpi=300)
fig.savefig("p2r_fig_eda.pdf")