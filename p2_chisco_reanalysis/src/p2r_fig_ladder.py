"""Regenerate the decodability-ladder figure (fig2_ladder) from p2_ladder_effects.csv,
with the three pairwise-category rows replaced by fold means (one value per participant x day
fold, each the mean over the 36 category pairs) instead of the v0.2 pair-fold treatment."""
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

F2 = pd.read_csv("p2_ladder_effects.csv")
G = pd.read_csv("p2r_rung2_folds.csv")
P = G.pivot_table(index=["subject","fold","cat_a","cat_b","arm"], columns="labels",
                  values="balanced_accuracy").reset_index()
P["d"] = 100*(P.real - P.shuffled)
pv = P.groupby(["subject","fold","arm"]).d.mean().reset_index().pivot_table(
        index=["subject","fold"], columns="arm", values="d")
def cell(v):
    v = np.asarray(v); n = len(v); se = v.std(ddof=1)/np.sqrt(n)
    lo, hi = stats.t.interval(0.90, n-1, loc=v.mean(), scale=se)
    k = int((v > 0).sum())
    return v.mean(), lo, hi, k, n, stats.binomtest(k, n, 0.5, alternative="greater").pvalue
NEW = {"Imagined window": pv["imagined only"].dropna().values,
       "Reading window": pv["read only"].dropna().values,
       "Imagined beyond reading (paired \u2212 mispaired)":
           (pv["read + imagined"] - pv["read + mismatched imagined"]).dropna().values}
m = F2.group == "Semantic category, pairwise (36 pairs)"
for lab, v in NEW.items():
    r = F2.index[m & (F2.label == lab)]
    assert len(r) == 1, lab
    F2.loc[r, ["mean","lo","hi","k","n","p","unit"]] = list(cell(v)[:3]) + [cell(v)[3], cell(v)[4], cell(v)[5], "fold"]
F2.to_csv("p2_ladder_effects_v06.csv", index=False)

# Plot
mpl.rcParams.update({"figure.dpi":300,"savefig.dpi":300,"font.size":8,"axes.titlesize":8,
    "axes.labelsize":8,"xtick.labelsize":6,"ytick.labelsize":6,"legend.fontsize":7,
    "axes.spines.top":False,"axes.spines.right":False,"xtick.direction":"out","ytick.direction":"out",
    "legend.frameon":False,"figure.autolayout":False})

COL = {"Reading": "#2563EB", "Imagined": "#C2410C", "beyond": "#7C3AED"}
def colr(lbl): return COL["beyond"] if "beyond" in lbl else (COL["Reading"] if lbl.startswith("Reading") else COL["Imagined"])
groups = list(dict.fromkeys(F2.group))

fig, ax = plt.subplots(figsize=(7.4, 6.4))
y, yt, ylab, heads = 0, [], [], []
for gname in groups:
    heads.append((y, gname)); y -= 1
    for r_ in F2[F2.group == gname].itertuples():
        c_ = colr(r_.label); mk = "o" if r_.model == "linear" else "D"
        ax.plot([r_.lo, r_.hi], [y, y], color=c_, lw=1.4, solid_capstyle="butt", zorder=2)
        ax.scatter([r_.mean], [y], marker=mk, s=30 if mk == "o" else 26, color=c_ if mk == "o" else "white", edgecolor=c_, linewidth=1.2, zorder=3)
        extra = " (accuracy)" if "39-way" in gname else ""
        yt.append(y); ylab.append(f"{r_.label}{extra} · {'EEGNet' if r_.model=='deep' else 'linear'}")
        ax.text(1.015, y, f"{r_.mean:+.1f}", transform=mpl.transforms.blended_transform_factory(ax.transAxes, ax.transData), va="center", ha="left", fontsize=6.4, color="#0F172A")
        ax.text(1.17, y, f"{r_.k}/{r_.n}", transform=mpl.transforms.blended_transform_factory(ax.transAxes, ax.transData), va="center", ha="left", fontsize=6.4, color="#475569")
        y -= 1
    y -= 0.35

ax.axvline(0, color="#1F2937", lw=0.9)
for yy, gname in heads:
    ax.text(-0.02, yy, gname, transform=mpl.transforms.blended_transform_factory(ax.transAxes, ax.transData), fontsize=7.4, fontweight="bold", va="center", ha="right", color="#0F172A")
ax.set_yticks(yt); ax.set_yticklabels(ylab, fontsize=6.5)
ax.set_xlim(-4, 23); ax.set_ylim(y + 0.3, 0.6)
tr_ = mpl.transforms.blended_transform_factory(ax.transAxes, ax.transData)
ax.text(1.015, 0.6, "effect", transform=tr_, ha="left", va="bottom", fontsize=6.3, color="#64748B")
ax.text(1.17, 0.6, "folds > control", transform=tr_, ha="left", va="bottom", fontsize=6.3, color="#64748B")
ax.set_xlabel("Decoding score minus shuffled-label control (percentage points)")
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.suptitle("Only sentence length survives, and it is largest while the sentence is on screen", x=0.02, ha="left", fontsize=8.4, y=0.985)

hl = [Line2D([], [], color=COL["Reading"], lw=1.6, label="reading window"),
      Line2D([], [], color=COL["Imagined"], lw=1.6, label="imagined window"),
      Line2D([], [], color=COL["beyond"], lw=1.6, label="imagined beyond reading"),
      Line2D([], [], marker="o", ls="none", color="#475569", label="linear spectral"),
      Line2D([], [], marker="D", ls="none", mfc="white", color="#475569", label="EEGNet, raw 125 Hz")]
ax.legend(handles=hl, loc="center right", fontsize=6.3, frameon=False, bbox_to_anchor=(0.93, 0.47))
fig.subplots_adjust(left=0.50, right=0.84, top=0.93, bottom=0.08)
fig.savefig("p2r_fig2_ladder.png", dpi=300)
fig.savefig("p2r_fig2_ladder.pdf")