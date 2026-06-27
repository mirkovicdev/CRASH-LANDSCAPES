"""Persistent homology of US equity returns, reproducing Gidea & Katz (2017),
'Topological Data Analysis of Financial Time Series: Landscapes of Crashes'.

Slide a window over the daily 4-d log-return series of four US indices, take the
H1 persistence diagram of each window's point cloud (Vietoris-Rips), turn it into a
Bubenik persistence landscape, and track the L1 and L2 norms through time. The norms
climb in the run-up to the dot-com and Lehman crashes (cf. their Fig. 9).
"""
import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from ripser import ripser

INDICES = {"^GSPC": "S&P 500", "^DJI": "Dow Jones", "^IXIC": "NASDAQ", "^RUT": "Russell 2000"}
START, END = "1998-01-01", "2010-12-31"
W = 50                      # sliding window in trading days (Gidea-Katz)
CRASHES = {"2000-03-10": "dotcom crash\n03/10/2000", "2008-09-15": "Lehman\n09/15/2008"}


def _epoch(d):
    return int(datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def fetch(symbol):
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}"
           f"?period1={_epoch(START)}&period2={_epoch(END)}&interval=1d")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    r = json.load(urllib.request.urlopen(req, timeout=60))["chart"]["result"][0]
    idx = pd.to_datetime(r["timestamp"], unit="s").normalize()
    return pd.Series(r["indicators"]["quote"][0]["close"], index=idx, name=symbol)


def load_prices(cache="data/prices.csv"):
    if Path(cache).exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    px = pd.concat([fetch(s) for s in INDICES], axis=1).dropna()
    px.columns = list(INDICES.values())
    px.to_csv(cache)
    return px


def landscape_norms(dgm, grid=500):
    """L1 and L2 norms of the Bubenik landscape of a persistence diagram."""
    dgm = dgm[np.isfinite(dgm).all(1)]
    if len(dgm) == 0:
        return 0.0, 0.0
    b, d = dgm[:, :1], dgm[:, 1:]
    t = np.linspace(float(b.min()), float(d.max()), grid)
    tents = np.maximum(0.0, np.minimum(t - b, d - t))      # tent per (b,d): (m, grid)
    lam = np.sort(tents, axis=0)[::-1]                     # landscape layers lambda_k
    dt = t[1] - t[0]
    return lam.sum() * dt, np.sqrt((lam ** 2).sum() * dt)


def topological_norms(returns):
    X = returns.values
    rows = []
    for i in range(W, len(X) + 1):
        dgm1 = ripser(X[i - W:i], maxdim=1)["dgms"][1]
        rows.append(landscape_norms(dgm1))
        if i % 500 == 0:
            print(f"  window {i - W + 1}/{len(X) - W + 1}")
    return pd.DataFrame(rows, index=returns.index[W - 1:], columns=["L1", "L2"])


def plot(norms, out="figures/crash_landscape.png"):
    fg = "#c9ced8"
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.9,
        "figure.facecolor": "#0e0e12", "axes.facecolor": "#0e0e12",
        "savefig.facecolor": "#0e0e12", "text.color": fg, "axes.edgecolor": fg,
        "axes.labelcolor": fg, "xtick.color": fg, "ytick.color": fg,
    })
    l1 = norms["L1"] / norms["L1"].max()
    l2 = norms["L2"] / norms["L2"].max()
    x = mdates.date2num(norms.index)

    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=240)
    ax.plot(x, l2.values, color="#e8584f", lw=0.7, label=r"$\|\lambda\|_2$")
    ax.plot(x, l1.values, color="#4f86f7", lw=0.7, label=r"$\|\lambda\|_1$")

    for dstr, lbl in CRASHES.items():
        d = mdates.date2num(pd.Timestamp(dstr))
        ax.axvline(d, color=fg, lw=0.8, ls=(0, (4, 3)), alpha=0.5)
        ax.text(d, 1.03, lbl, color=fg, fontsize=8, ha="center", va="bottom", clip_on=False)

    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(0, 1)
    ax.set_xlabel("date")
    ax.set_ylabel(r"$\|\lambda\|_p$ of $H_1$ persistence landscape (normalized)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(direction="in", top=True, right=True, length=4)
    ax.legend(loc="upper left", frameon=False, fontsize=12, labelcolor=fg)

    fig.subplots_adjust(top=0.88, bottom=0.12, left=0.09, right=0.97)
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    if Path("data/landscape_norms.csv").exists():
        norms = pd.read_csv("data/landscape_norms.csv", index_col=0, parse_dates=True)
    else:
        returns = np.log(load_prices()).diff().dropna()
        print(f"{len(returns)} trading days, {returns.shape[1]} indices")
        norms = topological_norms(returns)
        norms.to_csv("data/landscape_norms.csv")
    plot(norms)
