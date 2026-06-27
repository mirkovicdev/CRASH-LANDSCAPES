"""What does the topological norm actually measure: crash size, or decoupling?
Three panels 1992-2026: the H1 norm, S&P realized volatility, and the mean pairwise
correlation among the four indices. The norm tracks DECOUPLING (low correlation),
not volatility: dot-com (dispersed) towers; COVID (synchronized) barely registers.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

fg = "#c9ced8"
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.9,
    "figure.facecolor": "#0e0e12", "axes.facecolor": "#0e0e12", "savefig.facecolor": "#0e0e12",
    "text.color": fg, "axes.edgecolor": fg, "axes.labelcolor": fg, "xtick.color": fg, "ytick.color": fg,
})
EVENTS = {"1998-10-08": "LTCM", "2000-03-10": "dot-com", "2008-09-15": "Lehman",
          "2020-03-23": "COVID", "2022-06-16": "2022"}

norms = pd.read_csv("data/norms_full.csv", index_col=0, parse_dates=True)
px = pd.read_csv("data/prices_full.csv", index_col=0, parse_dates=True)
rets = np.log(px).diff().dropna()
L1 = norms["L1"]
base = L1.median()

vol = rets["S&P 500"].rolling(20).std() * np.sqrt(252)

R = rets.values
n, win = len(R), 60
iu = np.triu_indices(4, 1)
mc = np.full(n, np.nan)
for i in range(win, n):
    mc[i] = np.corrcoef(R[i - win:i].T)[iu].mean()
mc = pd.Series(mc, index=rets.index)

fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(11.5, 8.6), dpi=220, sharex=True)
fig.subplots_adjust(top=0.95, bottom=0.08, left=0.1, right=0.965, hspace=0.12)

a1.plot(mdates.date2num(L1.index), L1.values / base, color="#4f86f7", lw=0.6)
a1.set_ylabel(r"$\|\lambda\|_1$ / median" + "\n(topology)")
a2.plot(mdates.date2num(vol.index), 100 * vol.values, color="#c9ced8", lw=0.7)
a2.set_ylabel("S&P realized\nvol (%, ann.)")
a3.plot(mdates.date2num(mc.index), mc.values, color="#c9ced8", lw=0.7)
a3.set_ylabel("mean index\ncorrelation")
a3.set_ylim(0, 1)

for ax in (a1, a2, a3):
    for dstr in EVENTS:
        ax.axvline(mdates.date2num(pd.Timestamp(dstr)), color=fg, lw=0.7, ls=(0, (4, 3)), alpha=0.4)
    ax.tick_params(direction="in", top=True, right=True, length=4)
    for s in ax.spines.values():
        s.set_color(fg)
for dstr, lbl in EVENTS.items():
    a1.text(mdates.date2num(pd.Timestamp(dstr)), (L1 / base).max() * 1.02, lbl,
            color=fg, fontsize=8.5, ha="center", va="bottom", rotation=90)

a3.set_xlim(mdates.date2num(L1.index[0]), mdates.date2num(L1.index[-1]))
a3.xaxis.set_major_locator(mdates.YearLocator(4))
a3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
a3.set_xlabel("year")
fig.savefig("figures/decompose.png")
print("wrote decompose.png")
print(f"corr(norm, vol)={L1.corr(vol):.2f}  corr(norm, index-correlation)={L1.reindex(mc.index).corr(mc):.2f}")
