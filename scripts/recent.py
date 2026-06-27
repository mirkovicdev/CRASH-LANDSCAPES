"""Out-of-sample: run the Gidea-Katz pipeline on 2017 -> present (post-paper)."""
import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from crash_landscape import landscape_norms, topological_norms, W, INDICES

START, END = "2017-01-01", "2026-06-18"
EVENTS = {"2018-12-20": "2018\nselloff", "2020-03-23": "COVID-19", "2022-06-16": "2022\nbear",
          "2024-08-05": "2024\ncarry", "2025-12-15": "2025 ?", "2026-05-27": "2026 ?"}


def _epoch(d):
    return int(datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def fetch(symbol):
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}"
           f"?period1={_epoch(START)}&period2={_epoch(END)}&interval=1d")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    r = json.load(urllib.request.urlopen(req, timeout=60))["chart"]["result"][0]
    idx = pd.to_datetime(r["timestamp"], unit="s").normalize()
    return pd.Series(r["indicators"]["quote"][0]["close"], index=idx, name=symbol)


def load_prices(cache="data/prices_2017.csv"):
    if Path(cache).exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    px = pd.concat([fetch(s) for s in INDICES], axis=1).dropna()
    px.columns = list(INDICES.values())
    px.to_csv(cache)
    return px


def plot(norms, out="figures/recent_landscape.png"):
    fg = "#c9ced8"
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.9,
        "figure.facecolor": "#0e0e12", "axes.facecolor": "#0e0e12", "savefig.facecolor": "#0e0e12",
        "text.color": fg, "axes.edgecolor": fg, "axes.labelcolor": fg, "xtick.color": fg, "ytick.color": fg,
    })
    l1 = norms["L1"] / norms["L1"].max()
    l2 = norms["L2"] / norms["L2"].max()
    x = mdates.date2num(norms.index)
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=240)
    ax.plot(x, l2.values, color="#e8584f", lw=0.7, label=r"$\|\lambda\|_2$")
    ax.plot(x, l1.values, color="#4f86f7", lw=0.7, label=r"$\|\lambda\|_1$")
    for dstr, lbl in EVENTS.items():
        d = mdates.date2num(pd.Timestamp(dstr))
        ax.axvline(d, color=fg, lw=0.8, ls=(0, (4, 3)), alpha=0.5)
        ax.text(d, 1.02, lbl, color=fg, fontsize=8, ha="center", va="bottom", linespacing=1.05)
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(0, 1)
    ax.set_xlabel("date")
    ax.set_ylabel(r"$\|\lambda\|_p$ of $H_1$ persistence landscape (normalized)")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(direction="in", top=True, right=True, length=4)
    ax.legend(loc="upper right", frameon=False, fontsize=12, labelcolor=fg)
    fig.subplots_adjust(top=0.88, bottom=0.13, left=0.085, right=0.97)
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    if Path("data/norms_2017.csv").exists():
        norms = pd.read_csv("data/norms_2017.csv", index_col=0, parse_dates=True)
    else:
        R = np.log(load_prices()).diff().dropna()
        print(f"{len(R)} trading days  {R.index.min().date()} -> {R.index.max().date()}")
        norms = topological_norms(R)
        norms.to_csv("data/norms_2017.csv")
    plot(norms)
