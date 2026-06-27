"""Is the norm's AUC really worse than volatility's? Paired moving-block bootstrap
of the difference (same resampled days for both), 20-day worst-decile drawdown."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RNG = np.random.default_rng(0)
B, BLK = 5000, 21

norms = pd.read_csv("data/norms_full.csv", index_col=0, parse_dates=True)
px = pd.read_csv("data/prices_full.csv", index_col=0, parse_dates=True)
rets = np.log(px).diff().dropna()
L1 = norms["L1"]
vol = rets["S&P 500"].rolling(20).std() * np.sqrt(252)
spx = px["S&P 500"]

D = pd.DataFrame({"norm": L1, "vol": vol}).dropna()
D = D[D["norm"] > 0]
fwd = (spx.shift(-20) / spx - 1).reindex(D.index)
m = fwd.notna().values
nrm, vv, fr = D["norm"].values[m], D["vol"].values[m], fwd.values[m]
target = (fr <= np.nanquantile(fr, 0.10)).astype(int)

an, av = roc_auc_score(target, nrm), roc_auc_score(target, vv)


def blk(n):
    k = int(np.ceil(n / BLK))
    s = RNG.integers(0, n - BLK + 1, size=k)
    return np.concatenate([np.arange(i, i + BLK) for i in s])[:n]


an_bs, av_bs, diffs = [], [], []
for _ in range(B):
    ix = blk(len(target))
    t = target[ix]
    if 0 < t.sum() < len(t):
        a_n, a_v = roc_auc_score(t, nrm[ix]), roc_auc_score(t, vv[ix])
        an_bs.append(a_n); av_bs.append(a_v); diffs.append(a_v - a_n)
diffs = np.array(diffs)

print(f"point estimates:  AUC norm = {an:.3f}   AUC vol = {av:.3f}")
print(f"marginal 95% CI:  norm [{np.percentile(an_bs,2.5):.3f}, {np.percentile(an_bs,97.5):.3f}]"
      f"   vol [{np.percentile(av_bs,2.5):.3f}, {np.percentile(av_bs,97.5):.3f}]")
print(f"PAIRED  AUC_vol - AUC_norm = {av-an:+.3f}   95% CI [{np.percentile(diffs,2.5):+.3f}, {np.percentile(diffs,97.5):+.3f}]")
print(f"bootstrap P(vol beats norm) = {(diffs > 0).mean():.2f}")
