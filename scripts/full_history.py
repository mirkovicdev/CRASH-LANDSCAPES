"""Full history 1990 -> present: the H1 landscape norm over every major crash on one
consistent scale, with the S&P 500 price below so spikes map to real drawdowns.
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

from crash_landscape import topological_norms, INDICES

START, END = "1990-01-01", "2026-06-18"
EVENTS = {"1998-10-08": "LTCM", "2000-03-10": "dot-com", "2008-09-15": "Lehman",
          "2020-03-23": "COVID", "2022-06-16": "2022"}


def _epoch(d):
    return int(datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def fetch(symbol):
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}"
           f"?period1={_epoch(START)}&period2={_epoch(END)}&interval=1d")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    r = json.load(urllib.request.urlopen(req, timeout=60))["chart"]["result"][0]
    idx = pd.to_datetime(r["timestamp"], unit="s").normalize()
    return pd.Series(r["indicators"]["quote"][0]["close"], index=idx, name=symbol)


def load_prices(cache="data/prices_full.csv"):
    if Path(cache).exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    px = pd.concat([fetch(s) for s in INDICES], axis=1).dropna()
    px.columns = list(INDICES.values())
    px.to_csv(cache)
    return px


def plot(norms, px, price_col="S&P 500", out="figures/full_history.png"):
    fg = "#c9ced8"
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.9,
        "figure.facecolor": "#0e0e12", "axes.facecolor": "#0e0e12", "savefig.facecolor": "#0e0e12",
        "text.color": fg, "axes.edgecolor": fg, "axes.labelcolor": fg, "xtick.color": fg, "ytick.color": fg,
    })
    base = norms["L1"].median()
    y = norms["L1"].values / base
    xn = mdates.date2num(norms.index)
    fig, (axn, axp) = plt.subplots(2, 1, figsize=(11.5, 7.4), dpi=240, sharex=True,
                                   gridspec_kw={"height_ratios": [1.45, 1]})
    fig.subplots_adjust(top=0.9, bottom=0.09, left=0.09, right=0.965, hspace=0.07)

    axn.plot(xn, y, color="#4f86f7", lw=0.6)
    axn.set_ylim(0, y.max() * 1.06)
    axn.set_ylabel(r"$\|\lambda\|_1$ / median   (H$_1$ landscape)")

    axp.plot(mdates.date2num(px.index), px[price_col].values, color="#c9ced8", lw=0.8)
    axp.set_yscale("log")
    axp.set_ylabel(f"{price_col}\n(log scale)")

    for dstr, lbl in EVENTS.items():
        d = mdates.date2num(pd.Timestamp(dstr))
        for ax in (axn, axp):
            ax.axvline(d, color=fg, lw=0.7, ls=(0, (4, 3)), alpha=0.45)
        axn.text(d, y.max() * 1.04, lbl, color=fg, fontsize=8.5, ha="center", va="bottom", rotation=90)

    axp.set_xlim(xn.min(), xn.max())
    axp.xaxis.set_major_locator(mdates.YearLocator(4))
    axp.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axp.set_xlabel("year")
    for ax in (axn, axp):
        ax.tick_params(direction="in", top=True, right=True, length=4)
        for s in ax.spines.values():
            s.set_color(fg)
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    px = load_prices()
    if Path("data/norms_full.csv").exists():
        norms = pd.read_csv("data/norms_full.csv", index_col=0, parse_dates=True)
    else:
        R = np.log(px).diff().dropna()
        print(f"{len(R)} trading days  {R.index.min().date()} -> {R.index.max().date()}")
        norms = topological_norms(R)
        norms.to_csv("data/norms_full.csv")
    base = norms["L1"].median()
    print("\npeak L1 (x median) by event:")
    for dstr, lbl in EVENTS.items():
        d = pd.Timestamp(dstr)
        m = (norms.index >= d - pd.Timedelta(days=60)) & (norms.index <= d + pd.Timedelta(days=120))
        print(f"  {lbl:8s} {(norms['L1'][m] / base).max():5.1f}x")
    plot(norms, px)
