"""Early-warning the RIGHT way: variability of the topological norm, not its level.
Detrend the norm by a 63-day trailing median (the norm scales with vol^2, so raw
variance is confounded by level), then take the rolling std of the relative
fluctuations, the 'topological volatility'. Does IT rise before crashes?
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kendalltau

L1 = pd.read_csv("data/norms_full.csv", index_col=0, parse_dates=True)["L1"]
idx = L1.index
trend = L1.rolling(63, min_periods=20).median()      # slow, causal trend
r = L1 / trend                                        # scale-free fluctuations around 1
varb = r.rolling(21, min_periods=10).std()           # ~1-month variability ("topo vol")
vb = varb / varb.median()                            # in units of its calm median
CR = {"dot-com": "2000-03-10", "Lehman": "2008-09-15", "COVID": "2020-03-23"}
FG = "#c9ced8"


def pos(d):
    return idx.get_indexer([pd.Timestamp(d)], method="nearest")[0]


def v(dc, o):
    j = dc + o
    return vb.iloc[j] if 0 <= j < len(vb) else np.nan


print("VARIABILITY of the norm (rolling std of detrended norm, x its calm median):")
for name, d in CR.items():
    dc = pos(d)
    pts = " ".join(f"{o:+d}d:{v(dc, o):.1f}" for o in (-120, -90, -60, -30, -10, 0, 20))
    s120 = vb.iloc[dc - 120:dc].dropna()
    s250 = vb.iloc[dc - 250:dc].dropna()
    t1, p1 = kendalltau(np.arange(len(s120)), s120.values)
    t2, p2 = kendalltau(np.arange(len(s250)), s250.values)
    print(f"  {name:8s} {pts}")
    print(f"           Mann-Kendall rising trend:  120d before tau={t1:+.2f} (p={p1:.3f})   250d before tau={t2:+.2f} (p={p2:.3f})")

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.9,
                     "figure.facecolor": "#0e0e12", "axes.facecolor": "#0e0e12", "savefig.facecolor": "#0e0e12",
                     "text.color": FG, "axes.edgecolor": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG})
fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), dpi=200, sharey=True)
fig.subplots_adjust(top=0.85, bottom=0.16, left=0.07, right=0.985, wspace=0.06)
xx = np.arange(-250, 30)
for ax, (name, d) in zip(axes, CR.items()):
    dc = pos(d)
    ax.plot(xx, [v(dc, o) for o in xx], color="#4f86f7", lw=0.9)
    ax.axvline(0, color=FG, lw=0.9, ls=(0, (4, 3)), alpha=0.7)
    ax.axhline(1, color=FG, lw=0.7, ls=(0, (1, 3)), alpha=0.5)
    ax.set_title(f"{name} · {d}", fontsize=10.5, pad=5)
    ax.set_xlabel("trading days to crash")
    ax.tick_params(direction="in", top=True, right=True, length=4)
    for s in ax.spines.values():
        s.set_color(FG)
axes[0].set_ylabel("variability of the norm\n(rolling std, " + r"$\times$" + " calm)")
fig.savefig("figures/ews_variability.png")
print("\nwrote ews_variability.png")
