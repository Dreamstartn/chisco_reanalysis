"""Figure: the recorded EMG channel against the sentence-length effect (P2, reviewer point 6)."""
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
mpl.rcParams.update({"font.size":8,"axes.titlesize":8,"axes.labelsize":8,"xtick.labelsize":8,
                     "ytick.labelsize":8,"legend.fontsize":7,"axes.spines.top":False,
                     "axes.spines.right":False,"figure.dpi":300,"savefig.dpi":300})
def panel_letter(ax,s): ax.text(-0.22,1.13,s,transform=ax.transAxes,fontsize=9,fontweight="bold",va="bottom",ha="left")
MG = pd.read_csv("p2r_emg_merged.csv")
EL = pd.read_csv("p2r_emg_length.csv")
S5 = ["sub-01","sub-02","sub-03","sub-04","sub-05"]; lbl=[s.replace("sub-","S") for s in S5]
col = {s: ("#3b6fb6" if i<3 else "#d9711c") for i,s in enumerate(S5)}
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(wspace=0.40, width_ratios=[1, 1.25]))

ax = axs[0]
bp = ax.boxplot([MG[MG.subject==s].emg_muscle_ratio.values for s in S5], widths=0.6,
                showfliers=False, patch_artist=True, medianprops=dict(color="k", lw=1))
for p, s in zip(bp["boxes"], S5): p.set_facecolor(col[s]); p.set_alpha(.75); p.set_edgecolor("none")
ax.set_yscale("log"); ax.set_xticks(range(1,6), lbl)
ax.set_ylabel("EMG high/low frequency power")
ax.set_title("The held-out participants have\n25-95x the muscle activity", loc="left")
panel_letter(ax, "a")

ax = axs[1]
arms = ["eeg", "eeg | emg", "emg only"]
names = ["EEG", "EEG with EMG\nregressed out", "EMG alone"]
for j, coh in enumerate(["discovery", "confirmation"]):
    c = "#3b6fb6" if coh == "discovery" else "#d9711c"
    for i, a in enumerate(arms):
        r = EL[(EL.cohort == coh) & (EL.arm == a)].iloc[0]
        x = i + (j - 0.5)*0.26
        ax.errorbar(x, r["mean"], yerr=[[r["mean"]-r.ci95_lo],[r.ci95_hi-r["mean"]]], fmt="o",
                    ms=3.4, color=c, lw=1.0, capsize=2,
                    label=coh.capitalize() if i == 0 else None)
ax.axhline(0, color="#6b7280", lw=0.8, zorder=0)
ax.set_xticks(range(3)); ax.set_xticklabels(names)
ax.set_ylabel("Length decoding minus control (pp)")
ax.set_title("Muscle activity carries no\nlength information", loc="left")
ax.set_xlim(-0.45, 2.45); ax.legend(frameon=False, loc="upper right", handletextpad=0.4)
panel_letter(ax, "b")
fig.subplots_adjust(left=0.085, right=0.985, bottom=0.26, top=0.78)
fig.savefig("p2r_fig_emg.png", dpi=300); fig.savefig("p2r_fig_emg.pdf")
