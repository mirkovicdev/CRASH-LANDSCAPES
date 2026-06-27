"""Per-crash lead/lag of the topological norm, with explicit definitions.
  peak_offset  = argmax of the 10-day-smoothed norm in [-150,+60] td around the crash
                 (negative = peaked BEFORE the crash, positive = peaked AFTER)
  onset        = first day in [-250,+60] td the smoothed norm crosses 3x the global median
All offsets in TRADING days (x1.4 ~ calendar days). The 50-day window biases peaks late.
"""
import numpy as np
import pandas as pd

L1 = pd.read_csv("data/norms_full.csv", index_col=0, parse_dates=True)["L1"]
idx, base = L1.index, L1.median()
sm = L1.rolling(10, min_periods=1).mean()
CRASHES = {"dot-com": "2000-03-10", "Lehman": "2008-09-15", "COVID": "2020-03-23"}


def pos(d):
    return idx.get_indexer([pd.Timestamp(d)], method="nearest")[0]


def at(dc, o):
    j = dc + o
    return sm.iloc[j] / base if 0 <= j < len(sm) else np.nan


for name, d in CRASHES.items():
    dc = pos(d)
    w0 = dc - 150
    seg = (sm.iloc[w0:dc + 60] / base).values
    pk = int(seg.argmax())
    peak_off = (w0 + pk) - dc
    offs = np.arange(-250, 60)
    s = np.array([at(dc, o) for o in offs])
    cross = np.where(s >= 3.0)[0]
    onset = int(offs[cross[0]]) if len(cross) else None
    print(f"\n{name}  (crash {d})")
    print(f"   PEAK offset      {peak_off:+d} trading days  (~{round(peak_off*1.4):+d} cal. days),  height {seg[pk]:.1f}x median")
    print(f"   first >=3x median {('%+d td' % onset) if onset is not None else 'never'}"
          f"   {'(already elevated at window start)' if onset == -250 else ''}")
    print(f"   norm/median at -90/-60/-30/-10/0/+20/+40 td: "
          + " / ".join(f"{at(dc, o):.1f}" for o in (-90, -60, -30, -10, 0, 20, 40)))
