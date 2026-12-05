"""Figure: inter-class versus intra-class similarity (P2 section 3.3)."""
import json, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt

mpl.rcParams.update({"font.size":8,"axes.titlesize":8,"axes.labelsize":8,"xtick.labelsize":8,
                     "ytick.labelsize":8,"legend.fontsize":8,"axes.spines.top":False,
                     "axes.spines.right":False,"figure.dpi":300,"savefig.dpi":300})
META_GREY = "#6b7280"
def panel_letter(ax, s):
    ax.text(-0.30, 1.10, s, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="bottom", ha="left")

dr = json.load(open("p2r_interintra_drift.json"))
S  = pd.read_csv("p2r_interintra_stats.csv").set_index(["subject","phase","variant","matching"])
subs = ["sub-01","sub-02","sub-03","sub-04","sub-05"]
cols = plt.cm.viridis(np.linspace(0.08, 0.80, 5))
b = np.array(dr["sub-01"]["bins"]) + 1.5
conds = [("unmatched","raw","No\ncontrol"),
         ("matched","raw","Separation\nmatched"),
         ("matched","run_centred_whitened","Matched +\nwhitened")]

fig = plt.figure(figsize=(7.2, 2.45))
gs = fig.add_gridspec(1, 3, width_ratios=[1,1,1.25], wspace=0.52,
                      left=0.085, right=0.985, bottom=0.33, top=0.80)
handles = []
ax = fig.add_subplot(gs[0,0])
for i, s in enumerate(subs):
    c = np.array([x if x is not None else np.nan for x in dr[s]["curve"]])
    ln, = ax.plot(np.array(dr[s]["bins"]) + 1.5, c, color=cols[i], lw=1.1, marker="o", ms=2.2)
    handles.append(ln)
ax.axhline(0, color=META_GREY, lw=0.6, zorder=0)
ax.set_xlabel("Runs between the two trials"); ax.set_ylabel("Mean pair similarity  $r$")
ax.set_title("Similarity decays with\nrecording separation", loc="left")
ax.set_xlim(-1, 46); ax.margins(y=0.06); panel_letter(ax, "a")

ax = fig.add_subplot(gs[0,1])
for i, s in enumerate(subs):
    ax.plot(b, 100*(np.array(dr[s]["hist_same"]) - np.array(dr[s]["hist_diff"])),
            color=cols[i], lw=1.1, marker="o", ms=2.2)
ax.axhline(0, color=META_GREY, lw=0.8, zorder=0)
ax.set_xlabel("Runs between the two trials")
ax.set_ylabel("Excess of same-category pairs (pp)")
ax.set_title("Same-category trials sit closer\ntogether in the recording", loc="left")
ax.set_xlim(-1, 46); ax.margins(y=0.10); panel_letter(ax, "b")

ax = fig.add_subplot(gs[0,2])
for j, (mt, vr, lab) in enumerate(conds):
    for i, s in enumerate(subs):
        r = S.loc[(s, "imagined", vr, mt)]
        ax.errorbar(j + (i-2)*0.11, r["mean"],
                    yerr=[[r["mean"]-r["lo"]], [r["hi"]-r["mean"]]],
                    fmt="o", ms=3.0, color=cols[i], lw=0.9, capsize=1.5)
ax.axhline(0, color=META_GREY, lw=0.8, zorder=0)
ax.set_xticks(range(3)); ax.set_xticklabels([c[2] for c in conds])
ax.set_ylabel("Intra $-$ inter  $\\Delta r$")
ax.set_title("What looks like class structure\nis recording separation", loc="left")
ax.set_xlim(-0.45, 2.45); ax.margins(y=0.12); panel_letter(ax, "c")

fig.legend(handles=handles, labels=[f"Participant {i+1}" for i in range(5)], frameon=False,
           ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.005), fontsize=6.5,
           handlelength=1.2, handletextpad=0.4, columnspacing=2.4)
fig.savefig("p2r_fig_interintra.png", dpi=300)
fig.savefig("p2r_fig_interintra.pdf")
