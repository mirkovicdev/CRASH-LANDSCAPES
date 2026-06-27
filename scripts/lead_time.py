"""Early-warning view: the H1 landscape L1 norm aligned on a 'trading days to
crash' axis for the dot-com and Lehman episodes (event-study, cf. Gidea-Katz
Fig 10). The rise is read straight off the x-axis; the shaded band is the paper's
~250 trading-day (about one year) pre-crash rising-trend window.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FG = "#c9ced8"
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.9,
    "figure.facecolor": "#0e0e12", "axes.facecolor": "#0e0e12", "savefig.facecolor": "#0e0e12",
    "text.color": FG, "axes.edgecolor": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG,
})
LEAD, BEFORE, AFTER = 250, 500, 40
EPISODES = {"2000-03-10": ("dot-com crash", "#4f86f7"), "2008-09-15": ("Lehman", "#e8584f")}

norms = pd.read_csv("data/landscape_norms.csv", index_col=0, parse_dates=True)
s = norms["L1"].rolling(15, min_periods=1).mean()                 # trailing (causal) smoothing

fig, ax = plt.subplots(figsize=(11, 5.4), dpi=240)
for dstr, (lbl, col) in EPISODES.items():
    dc = norms.index.get_indexer([pd.Timestamp(dstr)], method="nearest")[0]
    seg = s.iloc[dc - BEFORE:dc + AFTER].values
    x = np.arange(-BEFORE, AFTER)
    y = (seg - np.nanmin(seg))
    ax.plot(x, y / np.nanmax(y), color=col, lw=1.2, label=lbl)

ax.axvspan(-LEAD, 0, color=FG, alpha=0.06)
ax.axvline(0, color=FG, lw=1.0, ls=(0, (4, 3)), alpha=0.85)
ax.text(-LEAD / 2, 1.02, f"{LEAD} trading-day rising-trend window", color=FG, fontsize=8.5,
        ha="center", va="bottom", alpha=0.75)
ax.set_xlim(-BEFORE, AFTER)
ax.set_ylim(0, 1.08)
ax.set_xlabel("trading days relative to crash      (0 = crash)")
ax.set_ylabel(r"$\|\lambda\|_1$  (normalized)")
ax.tick_params(direction="in", top=True, right=True, length=4)
ax.legend(loc="upper left", frameon=False, fontsize=12, labelcolor=FG)
fig.subplots_adjust(top=0.92, bottom=0.14, left=0.085, right=0.97)
fig.savefig("figures/lead_time.png")
print("wrote lead_time.png")
