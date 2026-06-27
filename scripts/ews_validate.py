"""Validate the variability ('topological volatility') as an early-warning signal:
  (1) predictive AUC for forward drawdowns vs the level and vs realized vol (paired);
  (2) Mann-Kendall trend ending 20 td BEFORE each crash (strip the onset bleed);
  (3) false-alarm rate of a variability alarm;
  (4) a figure: variability rising (top) vs the S&P peak-and-crash (bottom), per crash.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score

RNG = np.random.default_rng(0); B, BLK = 2000, 21
FG = "#c9ced8"

L1 = pd.read_csv("data/norms_full.csv", index_col=0, parse_dates=True)["L1"]
px = pd.read_csv("data/prices_full.csv", index_col=0, parse_dates=True)
spx = px["S&P 500"]
rets = np.log(px).diff().dropna()
vol = rets["S&P 500"].rolling(20).std() * np.sqrt(252)

trend = L1.rolling(63, min_periods=20).median()
r = L1 / trend
varb = r.rolling(21, min_periods=10).std()
vb = varb / varb.median()
CR = {"dot-com": "2000-03-10", "Lehman": "2008-09-15", "COVID": "2020-03-23"}


def blk(n):
    s = RNG.integers(0, n - BLK + 1, size=int(np.ceil(n / BLK)))
    return np.concatenate([np.arange(i, i + BLK) for i in s])[:n]


def auc_ci(score, target):
    out = []
    for _ in range(B):
        ix = blk(len(target)); t = target[ix]
        if 0 < t.sum() < len(t):
            out.append(roc_auc_score(t, score[ix]))
    return np.percentile(out, [2.5, 97.5])

# (1) predictive AUC: variability vs level vs vol
D = pd.DataFrame({"varb": vb, "level": L1, "vol": vol}).dropna()
D = D[D["level"] > 0]
fwd = (spx.shift(-20) / spx - 1).reindex(D.index)
m = fwd.notna().values
target = (fwd.values[m] <= np.nanquantile(fwd.values[m], 0.10)).astype(float)
print("(1) PREDICTIVE AUC for a worst-decile forward 20-day drawdown (chance = 0.50)")
A = {}
for nm_, col in [("norm variability", "varb"), ("norm level", "level"), ("realized vol", "vol")]:
    sc = D[col].values[m]; A[col] = roc_auc_score(target, sc)
    print(f"    {nm_:16s} AUC {A[col]:.3f}   95% CI {np.round(auc_ci(sc, target), 3)}")

def paired(c1, c2):
    s1, s2 = D[c1].values[m], D[c2].values[m]; d = []
    for _ in range(B):
        ix = blk(len(target)); t = target[ix]
        if 0 < t.sum() < len(t):
            d.append(roc_auc_score(t, s1[ix]) - roc_auc_score(t, s2[ix]))
    return A[c1] - A[c2], np.percentile(d, [2.5, 97.5])
dv, civ = paired("vol", "varb"); dl, cil = paired("varb", "level")
print(f"    paired AUC(vol) - AUC(variability) = {dv:+.3f}  95% CI {np.round(civ,3)}")
print(f"    paired AUC(variability) - AUC(level) = {dl:+.3f}  95% CI {np.round(cil,3)}")

# (2) genuine pre-crash trend: MK ending 20 td before the crash
print("\n(2) MANN-KENDALL rising trend of variability, ending 20 td BEFORE the crash")
for name, d in CR.items():
    dc = vb.index.get_indexer([pd.Timestamp(d)], method="nearest")[0]
    for w in (250, 120):
        seg = vb.iloc[dc - w:dc - 20].dropna()
        t, p = kendalltau(np.arange(len(seg)), seg.values)
        print(f"    {name:8s} {w:3d}d window  tau={t:+.2f} (nominal p={p:.3f})", end="")
    print()

# (3) false alarms
z = vb.reindex(D.index)
fwd60 = pd.concat([(spx.shift(-h) / spx - 1).reindex(D.index) for h in range(1, 61)], axis=1).min(axis=1)
ok = z.notna().values & fwd60.notna().values
alarm = (z.values[ok] > 2.0); crash = (fwd60.values[ok] <= -0.10)
tp, fp = (alarm & crash).sum(), (alarm & ~crash).sum()
print(f"\n(3) ALARM (variability > 2x calm): alarms={alarm.sum()}  precision(->crash in 60d)={tp/(tp+fp):.2f}"
      f"  base rate={crash.mean():.2f}  lift={(tp/(tp+fp))/crash.mean():.2f}x")

# (4) figure: variability vs price peak/crash
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.9,
                     "figure.facecolor": "#0e0e12", "axes.facecolor": "#0e0e12", "savefig.facecolor": "#0e0e12",
                     "text.color": FG, "axes.edgecolor": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG})
WIN = {"dot-com": ("1998-06", "2001-06"), "Lehman": ("2006-06", "2009-03"), "COVID": ("2019-06", "2020-09")}
fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), dpi=160, sharex="col", gridspec_kw={"height_ratios": [1, 1]})
fig.subplots_adjust(top=0.9, bottom=0.08, left=0.07, right=0.985, hspace=0.12, wspace=0.18)
for j, (name, (a, b)) in enumerate(WIN.items()):
    peak = spx.loc[a:pd.Timestamp(CR[name])].idxmax()        # PRE-crash high, not the recovery
    top, bot = axes[0, j], axes[1, j]
    sv = vb.loc[a:b]; xv = mdates.date2num(sv.index)
    top.plot(xv, sv.values, color="#4f86f7", lw=0.8)
    top.axhline(1.5, color=FG, lw=0.7, ls=(0, (1, 3)), alpha=0.5)
    top.fill_between(xv, 1.5, sv.values, where=(sv.values > 1.5), color="#4f86f7", alpha=0.18)
    sp = spx.loc[a:b]
    bot.plot(mdates.date2num(sp.index), sp.values, color="#c9ced8", lw=0.9); bot.set_yscale("log")
    for ax in (top, bot):
        ax.axvline(mdates.date2num(peak), color="#e8584f", lw=1.2, ls=(0, (4, 3)), alpha=0.9)
        ax.tick_params(direction="in", top=True, right=True, length=3, labelsize=7)
        for s in ax.spines.values(): s.set_color(FG)
    top.set_title(name, fontsize=11, pad=4)
    bot.xaxis.set_major_locator(mdates.YearLocator()); bot.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    print(f"    {name}: S&P pre-crash peak {peak.date()}")
axes[0, 0].set_ylabel("norm variability\n(× calm)")
axes[1, 0].set_ylabel("S&P 500 (log)")
fig.text(0.5, 0.955, "blue = topological-norm variability  (shaded > 1.5× calm)      red dashed = market peak / start of crash",
         color=FG, fontsize=9, ha="center")
fig.savefig("figures/ews_peak.png")
print("\nwrote ews_peak.png")
