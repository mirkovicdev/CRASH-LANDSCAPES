"""Three diagnostics on the 1992-2026 topological norm:
  (1) lead_multiples: the norm aligned on 'days to crash' for the three crises,
      showing the early-warning lead shrinking 2000 -> 2008 -> 2020.
  (2) decoupling_map: conditional median norm over (volatility x index-correlation),
      the norm lives in the low-correlation (decoupled) region.
  (3) adaptive_z: norm z-scored vs a trailing 1y baseline, it still fires after
      2020, but threshold crossings are mostly false alarms.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap, LogNorm

FG = "#c9ced8"
BLUE = "#4f86f7"
RED = "#e8584f"
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.9,
    "figure.facecolor": "#0e0e12", "axes.facecolor": "#0e0e12", "savefig.facecolor": "#0e0e12",
    "text.color": FG, "axes.edgecolor": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG,
})
CRASHES = {"2000-03-10": "dot-com", "2008-09-15": "Lehman", "2020-03-23": "COVID"}

norms = pd.read_csv("data/norms_full.csv", index_col=0, parse_dates=True)
px = pd.read_csv("data/prices_full.csv", index_col=0, parse_dates=True)
rets = np.log(px).diff().dropna()
L1 = norms["L1"]
idx = L1.index
base = L1.median()

vol = rets["S&P 500"].rolling(20).std() * np.sqrt(252)
R, win, iu = rets.values, 60, np.triu_indices(4, 1)
mc = np.full(len(R), np.nan)
for i in range(win, len(R)):
    mc[i] = np.corrcoef(R[i - win:i].T)[iu].mean()
mc = pd.Series(mc, index=rets.index)
z = (L1 - L1.rolling(252).median()) / L1.rolling(252).std()


def _box(ax):
    ax.tick_params(direction="in", top=True, right=True, length=4)
    for s in ax.spines.values():
        s.set_color(FG)


def lead_multiples(out="figures/lead_multiples.png"):
    sm = L1.rolling(10, min_periods=1).mean() / base
    lo, hi = -260, 60
    x = np.arange(lo, hi)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), dpi=240, sharey=True)
    fig.subplots_adjust(top=0.85, bottom=0.16, left=0.07, right=0.985, wspace=0.06)
    for ax, (dstr, lbl) in zip(axes, CRASHES.items()):
        dc = idx.get_indexer([pd.Timestamp(dstr)], method="nearest")[0]
        y = [sm.iloc[dc + o] if 0 <= dc + o < len(sm) else np.nan for o in x]
        ax.plot(x, y, color=BLUE, lw=0.9)
        ax.axvline(0, color=FG, lw=0.9, ls=(0, (4, 3)), alpha=0.7)
        ax.axhline(1, color=FG, lw=0.7, ls=(0, (1, 3)), alpha=0.5)
        ax.set_title(f"{lbl}  ·  {dstr}", fontsize=11, pad=5)
        ax.set_xlim(lo, hi)
        ax.set_xlabel("trading days to crash")
        _box(ax)
    axes[0].set_ylabel(r"$\|\lambda\|_1$ / median")
    fig.savefig(out)
    print("wrote", out)


def decoupling_map(out="figures/decoupling_map.png"):
    df = pd.DataFrame({"vol": 100 * vol, "corr": mc, "norm": L1 / base}).dropna()
    cmap = LinearSegmentedColormap.from_list("nb", ["#26395c", "#3f6fa5", "#7aa9e8", "#ffffff"])
    fig, ax = plt.subplots(figsize=(8.4, 6.3), dpi=240)
    fig.subplots_adjust(top=0.965, bottom=0.105, left=0.1, right=1.0)
    hb = ax.hexbin(df["vol"], df["corr"], C=df["norm"], reduce_C_function=np.median,
                   gridsize=24, mincnt=4, cmap=cmap, norm=LogNorm(vmin=0.3, vmax=6))
    for dstr, lbl in CRASHES.items():
        d = pd.Timestamp(dstr)
        vv, cc = 100 * vol.asof(d), mc.asof(d)
        ax.scatter([vv], [cc], s=70, facecolors="none", edgecolors=RED, lw=1.4, zorder=5)
        ax.annotate(lbl, (vv, cc), textcoords="offset points", xytext=(7, 5), color=FG, fontsize=9.5)
    cb = fig.colorbar(hb, ax=ax, pad=0.015)
    cb.set_label(r"$\|\lambda\|_1$ / median   (per-cell median)", color=FG)
    cb.ax.tick_params(colors=FG)
    cb.outline.set_edgecolor(FG)
    ax.set_xlabel("S&P 500 realized volatility (%, annualized)")
    ax.set_ylabel("mean pairwise index correlation")
    ax.set_ylim(0.25, 1.0)
    _box(ax)
    fig.savefig(out)
    print("wrote", out)


def adaptive_z(out="figures/adaptive_z.png", thr=3.0):
    zz = z.dropna()
    x = mdates.date2num(zz.index)
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=240)
    fig.subplots_adjust(top=0.9, bottom=0.14, left=0.08, right=0.97)
    ax.plot(x, zz.values, color=BLUE, lw=0.5)
    ax.axhline(thr, color=RED, lw=0.9, ls=(0, (5, 3)), alpha=0.85)
    ax.text(x[15], thr, f"  alarm threshold  z = {thr:.0f}", color=RED, fontsize=8.5, va="bottom")
    for dstr, lbl in CRASHES.items():
        d = mdates.date2num(pd.Timestamp(dstr))
        ax.axvline(d, color=FG, lw=0.7, ls=(0, (4, 3)), alpha=0.5)
        ax.text(d, zz.max() * 1.0, lbl, color=FG, fontsize=8, ha="center", va="top", rotation=90)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(zz.min() * 1.05, zz.max() * 1.08)
    ax.set_ylabel("adaptive z-score\n(norm vs trailing 1-year)")
    ax.set_xlabel("year")
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _box(ax)
    fig.savefig(out)
    print("wrote", out)
    crossings = int(((zz.shift() < thr) & (zz >= thr)).sum())
    print(f"  z>{thr:.0f} upcrossings: {crossings}   (actual major crashes: 3)")


lead_multiples()
decoupling_map()
adaptive_z()
