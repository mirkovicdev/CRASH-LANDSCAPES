"""Rigorous diagnostic: did the topological early-warning decay, and does the post-2020
regime break it? Tests on cached 1992-2026 norms. Confirms/refutes specific claims:
  (A) is the pre-crash lead time shorter for 2008/2020 than for 2000?
  (B) has the norm stayed elevated since 2020 (regime shift)?
  (C) does an adaptive (local-baseline) norm still flag events post-2020?
  (D) is the norm just volatility, or does decoupling add signal?
"""
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

norms = pd.read_csv("data/norms_full.csv", index_col=0, parse_dates=True)
px = pd.read_csv("data/prices_full.csv", index_col=0, parse_dates=True)
L1 = norms["L1"]
idx = L1.index
base = L1.median()
crashes = {"dot-com 2000": "2000-03-10", "Lehman 2008": "2008-09-15", "COVID 2020": "2020-03-23"}


def pos(dstr):
    return idx.get_indexer([pd.Timestamp(dstr)], method="nearest")[0]


def ac1(x):
    x = x - x.mean()
    s = (x * x).sum()
    return (x[:-1] * x[1:]).sum() / s if s > 0 else 0.0


print("=== (B) REGIME: norm level by period (x global median) ===")
for name, (a, b) in {"1992-97": ("1992", "1997"), "1998-99": ("1998", "1999"),
                     "2000-02 dotcom": ("2000", "2002"), "2003-07 calm bull": ("2003", "2007"),
                     "2008-09 GFC": ("2008", "2009"), "2010-19": ("2010", "2019"),
                     "2020 covid": ("2020", "2020"), "2021-26 post-covid": ("2021", "2026")}.items():
    seg = L1.loc[a:b]
    print(f"  {name:18s} median {seg.median()/base:4.2f}x   p90 {seg.quantile(.9)/base:4.2f}x   "
          f"share of days >3x: {100*(seg>3*base).mean():3.0f}%")

print("\n=== (A) PRE-CRASH RAMP: smoothed norm (x median) at trading-day offsets ===")
sm = L1.rolling(10, min_periods=1).mean() / base
offs = [-250, -180, -120, -90, -60, -40, -20, -10, 0, 15]
print("              " + " ".join(f"{o:>5d}" for o in offs))
for name, dstr in crashes.items():
    dc = pos(dstr)
    print(f"  {name:12s} " + " ".join(f"{sm.iloc[dc+o]:5.1f}" if 0 <= dc+o < len(sm) else "  nan" for o in offs))

print("\n=== (A) EARLY-WARNING TREND: Kendall tau over the year BEFORE, ending 20d pre-crash ===")
print("    (genuine lead: excludes the crash itself; tau>0 = rising)")
rv = L1.rolling(120).var()
ra = L1.rolling(120).apply(ac1, raw=True)
for name, dstr in crashes.items():
    dc = pos(dstr)
    out = []
    for lbl, s in [("norm", L1), ("variance", rv), ("autocorr", ra)]:
        seg = s.iloc[dc-260:dc-20].dropna()
        tau = kendalltau(np.arange(len(seg)), seg.values)[0] if len(seg) > 20 else np.nan
        out.append(f"{lbl} tau={tau:+.2f}")
    print(f"  {name:12s} " + "   ".join(out))

print("\n=== (C) ADAPTIVE z-score (vs trailing 1y median/std): max z by year ===")
z = (L1 - L1.rolling(252).median()) / L1.rolling(252).std()
for y, g in z.dropna().groupby(z.dropna().index.year):
    print(f"  {y}: max z {g.max():4.1f}")

print("\n=== (D) IS IT JUST VOLATILITY? norm vs 20d realized vol of S&P 500 ===")
vol = (np.log(px["S&P 500"]).diff().rolling(20).std() * np.sqrt(252)).reindex(idx)
print(f"  corr(norm, realized vol) over full history = {L1.corr(vol):.2f}")
for name, dstr in crashes.items():
    dc = pos(dstr)
    w = slice(dc-25, dc+10)
    print(f"  {name:12s} peak norm {L1.iloc[w].max()/base:4.1f}x   peak 20d vol {100*vol.iloc[w].max():3.0f}%")

print("\n=== (D) DECOUPLING: mean pairwise index correlation, 50d window before crash ===")
print("    low = indices decoupled (more loops); high = synchronized crash")
rets = np.log(px).diff().dropna()
for name, dstr in crashes.items():
    dc = rets.index.get_indexer([pd.Timestamp(dstr)], method="nearest")[0]
    c = np.corrcoef(rets.iloc[dc-50:dc].values.T)
    print(f"  {name:12s} mean corr {c[np.triu_indices(4, 1)].mean():.2f}")
