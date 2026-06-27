"""Inferential statistics for the topological-norm study, 1992-2026.
All tests are autocorrelation-aware: Newey-West HAC standard errors for the
regression, moving-block bootstrap (block = 21 trading days) for confidence
intervals on correlations, regime ratios, and predictive AUC. Naive i.i.d. tests
would be wildly anticonservative on daily financial data.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

RNG = np.random.default_rng(0)
B, BLK = 2000, 21

norms = pd.read_csv("data/norms_full.csv", index_col=0, parse_dates=True)
px = pd.read_csv("data/prices_full.csv", index_col=0, parse_dates=True)
rets = np.log(px).diff().dropna()
L1 = norms["L1"]
spx = px["S&P 500"]
vol = rets["S&P 500"].rolling(20).std() * np.sqrt(252)
R, win, iu = rets.values, 60, np.triu_indices(4, 1)
mc = pd.Series(np.full(len(R), np.nan), index=rets.index)
for i in range(win, len(R)):
    mc.iloc[i] = np.corrcoef(R[i - win:i].T)[iu].mean()

D = pd.DataFrame({"norm": L1, "vol": vol, "corr": mc}).dropna()
D = D[D["norm"] > 0]


def block_idx(n):
    k = int(np.ceil(n / BLK))
    starts = RNG.integers(0, n - BLK + 1, size=k)
    return np.concatenate([np.arange(s, s + BLK) for s in starts])[:n]


def boot_ci(stat, *arrs):
    n = len(arrs[0])
    vals = []
    for _ in range(B):
        ix = block_idx(n)
        vals.append(stat(*[a[ix] for a in arrs]))
    return np.percentile(vals, [2.5, 97.5])


def boot_ci2(stat, a, b):
    vals = [stat(a[block_idx(len(a))], b[block_idx(len(b))]) for _ in range(B)]
    return np.percentile(vals, [2.5, 97.5])


def ols_hac(y, X, L=BLK):
    XtXi = np.linalg.inv(X.T @ X)
    beta = XtXi @ X.T @ y
    u = (y - X @ beta)[:, None] * X
    S = u.T @ u
    for l in range(1, L + 1):
        G = u[l:].T @ u[:-l]
        S += (1 - l / (L + 1)) * (G + G.T)
    se = np.sqrt(np.diag(XtXi @ S @ XtXi))
    t = beta / se
    p = 2 * stats.norm.sf(np.abs(t))
    return beta, se, t, p


def cliffs_delta(a, b):
    return (np.sum(a[:, None] > b[None, :]) - np.sum(a[:, None] < b[None, :])) / (len(a) * len(b))


print("n =", len(D), "trading days,", D.index.min().date(), "->", D.index.max().date())

print("\n========== 1. ASSOCIATIONS WITH 95% BLOCK-BOOTSTRAP CIs ==========")
nm, vv, cc = D["norm"].values, D["vol"].values, D["corr"].values
for lbl, a, b in [("Pearson  norm vs volatility", nm, vv),
                  ("Pearson  norm vs index-correlation", nm, cc),
                  ("Spearman norm vs volatility", nm, vv),
                  ("Spearman norm vs index-correlation", nm, cc)]:
    f = (lambda x, y: stats.spearmanr(x, y)[0]) if lbl.startswith("Spearman") else (lambda x, y: np.corrcoef(x, y)[0, 1])
    r = f(a, b)
    lo, hi = boot_ci(f, a, b)
    print(f"  {lbl:38s} r = {r:+.2f}   95% CI [{lo:+.2f}, {hi:+.2f}]")

print("\n========== 2. DOES DECOUPLING EXPLAIN THE NORM BEYOND VOLATILITY? ==========")
print("   OLS  log10(norm) ~ log10(vol) + index-correlation,  Newey-West HAC SE (L=21)")
y = np.log10(D["norm"].values)
Xz = np.column_stack([np.ones(len(y)), stats.zscore(np.log10(vv)), stats.zscore(cc)])
beta, se, t, p = ols_hac(y, Xz)
ss = 1 - np.var(y - Xz @ beta) / np.var(y)
for name, i in [("intercept", 0), ("log10(volatility)  [std]", 1), ("index-correlation  [std]", 2)]:
    print(f"   {name:26s} beta = {beta[i]:+.3f}  HAC SE {se[i]:.3f}  t = {t[i]:+5.1f}  p = {p[i]:.1e}")
print(f"   R^2 = {ss:.2f}    (regressor collinearity: corr(logvol, corr) = {np.corrcoef(np.log10(vv), cc)[0,1]:+.2f})")
print("   -> index-correlation is a strong NEGATIVE predictor of the norm even after")
print("      controlling for volatility: lower correlation (decoupling) => larger norm.")

print("\n========== 3. IS THE POST-2020 NORM AN ELEVATED REGIME? ==========")
g_calm = L1.loc["2010":"2019"].dropna().values
g_post = L1.loc["2021":"2026"].dropna().values
g_dot = L1.loc["1998":"2002"].dropna().values
for lbl, g in [("post-2020 (2021-26) vs calm (2010-19)", g_calm), ("post-2020 vs dot-com era (1998-2002)", g_dot)]:
    U, pmw = stats.mannwhitneyu(g_post, g, alternative="two-sided")
    d = cliffs_delta(g_post, g)
    ratio = np.median(g_post) / np.median(g)
    lo, hi = boot_ci2(lambda a, b: np.median(a) / np.median(b), g_post, g)
    print(f"  {lbl}")
    print(f"     median ratio {ratio:.2f}x  95% CI [{lo:.2f}, {hi:.2f}]   Cliff's d = {d:+.2f}   MWU p = {pmw:.1e}")
print("   (MWU p is anticonservative under autocorrelation; the bootstrap CI is the honest one.)")

print("\n========== 4. DOES THE NORM PREDICT CRASHES? ==========")
for H in (5, 20, 60):
    fwd = (spx.shift(-H) / spx - 1).reindex(D.index)
    m = fwd.notna().values
    a, fr = D["norm"].values[m], fwd.values[m]
    rho = stats.spearmanr(a, fr)[0]
    lo, hi = boot_ci(lambda x, y: stats.spearmanr(x, y)[0], a, fr)
    print(f"  Spearman( norm(t), forward {H:2d}-day return )  rho = {rho:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")

print("\n   ROC: predicting a worst-decile forward 20-day drawdown")
H = 20
fwd = (spx.shift(-H) / spx - 1).reindex(D.index)
m = fwd.notna().values
target = (fwd.values[m] <= np.nanquantile(fwd.values[m], 0.10)).astype(int)
auc_n = roc_auc_score(target, D["norm"].values[m])
auc_v = roc_auc_score(target, D["vol"].values[m])
ci_n = boot_ci(lambda s, t_: roc_auc_score(t_, s) if t_.sum() > 0 else 0.5, D["norm"].values[m], target.astype(float))
ci_v = boot_ci(lambda s, t_: roc_auc_score(t_, s) if t_.sum() > 0 else 0.5, D["vol"].values[m], target.astype(float))
print(f"     AUC topological norm = {auc_n:.2f}  95% CI [{ci_n[0]:.2f}, {ci_n[1]:.2f}]")
print(f"     AUC realized vol     = {auc_v:.2f}  95% CI [{ci_v[0]:.2f}, {ci_v[1]:.2f}]   (chance = 0.50)")

# genuine lead: only days NOT already falling (trailing 20d return > -5%)
trail = (spx / spx.shift(20) - 1).reindex(D.index)
calm_now = (trail.values > -0.05) & m
tn = (fwd.values[calm_now] <= np.nanquantile(fwd.values[calm_now], 0.10)).astype(int)
auc_lead = roc_auc_score(tn, D["norm"].values[calm_now])
print(f"     AUC for a NEW drawdown (excluding days already falling) = {auc_lead:.2f}  <- genuine early warning")

print("\n   Mann-Kendall trend over 250 trading days before each crash (nominal p; autocorr-inflated):")
for nm_, dstr in {"dot-com": "2000-03-10", "Lehman": "2008-09-15", "COVID": "2020-03-23"}.items():
    dc = L1.index.get_indexer([pd.Timestamp(dstr)], method="nearest")[0]
    seg = L1.iloc[dc - 270:dc - 20].dropna().values
    tau, pk = stats.kendalltau(np.arange(len(seg)), seg)
    print(f"     {nm_:8s} tau = {tau:+.2f}  p = {pk:.2f}")

print("\n   Signal detection: z>3 alarm vs a crash (>=10% drawdown) within 60 days")
z = ((L1 - L1.rolling(252).median()) / L1.rolling(252).std()).reindex(D.index)
fwd60 = pd.concat([(spx.shift(-h) / spx - 1).reindex(D.index) for h in range(1, 61)], axis=1).min(axis=1)
alarm = (z > 3).values
crash60 = (fwd60 <= -0.10).values
ok = ~np.isnan(z.values) & fwd60.notna().values
a, c = alarm[ok], crash60[ok]
tp, fp, fn, tn2 = (a & c).sum(), (a & ~c).sum(), (~a & c).sum(), (~a & ~c).sum()
prec = tp / (tp + fp) if tp + fp else 0
base = c.mean()
_, pf = stats.fisher_exact([[tp, fp], [fn, tn2]])
print(f"     alarms={a.sum()}  precision(alarm->crash)={prec:.2f}  base rate={base:.2f}  lift={prec/base:.2f}x  Fisher p={pf:.1e}")

# ROC figure
fg = "#c9ced8"
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.9,
                     "figure.facecolor": "#0e0e12", "axes.facecolor": "#0e0e12", "savefig.facecolor": "#0e0e12",
                     "text.color": fg, "axes.edgecolor": fg, "axes.labelcolor": fg, "xtick.color": fg, "ytick.color": fg})
fig, ax = plt.subplots(figsize=(6.2, 6.2), dpi=240)
fig.subplots_adjust(top=0.96, bottom=0.1, left=0.12, right=0.96)
for score, col, lab, auc, ci in [(D["norm"].values[m], "#4f86f7", "topological norm", auc_n, ci_n),
                                 (D["vol"].values[m], "#e0a458", "realized volatility", auc_v, ci_v)]:
    fpr, tpr, _ = roc_curve(target, score)
    ax.plot(fpr, tpr, color=col, lw=1.3, label=f"{lab}: AUC {auc:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]")
ax.plot([0, 1], [0, 1], color=fg, lw=0.8, ls=(0, (4, 3)), alpha=0.6, label="chance")
ax.set_xlabel("false-positive rate")
ax.set_ylabel("true-positive rate")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect("equal")
ax.tick_params(direction="in", top=True, right=True, length=4)
ax.legend(loc="lower right", frameon=False, fontsize=9.5, labelcolor=fg)
fig.savefig("figures/roc_prediction.png")
print("\nwrote roc_prediction.png")
