"""867 chart: sector excess over SPY by growth/inflation regime, 1999-2018 (hypothesis) vs 2019-2026 (test), same scale."""
import numpy as np, pandas as pd, statsmodels.api as sm, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
R = pd.read_pickle('/home/claude/data867/regimes_sectors.pkl'); R = R[R.index >= '1999-01-01']
SEC = {'XLK': 'Tech', 'XLC': 'Comm Svcs', 'XLY': 'Cons Disc', 'XLF': 'Financials', 'XLI': 'Industrials', 'XLB': 'Materials', 'XLE': 'Energy', 'XLV': 'Health Care', 'XLP': 'Cons Staples', 'XLU': 'Utilities', 'XLRE': 'Real Estate'}
Q = ['GOLDILOCKS', 'REFLATION', 'STAGFLATION', 'SLOWDOWN']; QL = ['Goldilocks\ngrowth up, inflation down', 'Reflation\nboth up', 'Stagflation\ngrowth down, inflation up', 'Slowdown\nboth down']
def grid(P):
    M, T = np.full((len(SEC), 4), np.nan), np.full((len(SEC), 4), np.nan)
    for a, e in enumerate(SEC):
        for b, q in enumerate(Q):
            x = ((P[e] - P.SPY)[P.QUAD == q]).dropna() * 100
            if len(x) >= 6: M[a, b] = x.mean(); T[a, b] = sm.OLS(x.values, np.ones(len(x))).fit(cov_type='HAC', cov_kwds={'maxlags': 3}).tvalues[0]
    return M, T
A, TA = grid(R[R.index.year <= 2018]); B, TB = grid(R[R.index.year >= 2019])
cmap = LinearSegmentedColormap.from_list('div', ['#ec4647', '#efefef', '#257de0']); norm = TwoSlopeNorm(vmin=-1.5, vcenter=0, vmax=1.5)
INK, INK2 = '#191919', '#666666'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK})
fig, axs = plt.subplots(1, 2, figsize=(13.5, 6.6), facecolor='white')
for ax, M, T, ttl, nm in ((axs[0], A, TA, '1999–2018: where the pattern was found', R[R.index.year <= 2018]), (axs[1], B, TB, '2019–2026: the test years', R[R.index.year >= 2019])):
    ax.set_facecolor('white')
    for a in range(len(SEC)):
        for b in range(4):
            v = M[a, b]
            ax.add_patch(plt.Rectangle((b + .02, a + .04), .96, .92, color='#f6f6f6' if np.isnan(v) else cmap(norm(np.clip(v, -1.5, 1.5))), lw=0))
            if not np.isnan(v) and abs(T[a, b]) >= 1.5:
                ax.text(b + .5, a + .5, f"{v:+.1f}%", ha='center', va='center', fontsize=10, color=INK, fontweight='bold' if abs(T[a, b]) >= 2 else 'normal')
    n = [int((nm.QUAD == q).sum()) for q in Q]
    ax.set_xlim(0, 4); ax.set_ylim(len(SEC), 0); ax.set_xticks(np.arange(4) + .5); ax.set_xticklabels([f"{l}\n{k} months" for l, k in zip(QL, n)], fontsize=8.5)
    ax.set_yticks(np.arange(len(SEC)) + .5); ax.set_yticklabels(list(SEC.values()) if ax is axs[0] else [''] * len(SEC)); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(ttl, loc='left', fontsize=11.5, color=INK, pad=10)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs, orientation='vertical', fraction=.025, pad=.02, ticks=[-1.5, -.75, 0, .75, 1.5])
cb.set_label('average monthly return vs SPY (%)', color=INK2); cb.outline.set_visible(False); cb.ax.tick_params(length=0, colors=INK2)
fig.suptitle('Sector returns vs SPY by growth / inflation regime: the 1999–2018 pattern does not carry into 2019–2026', x=.06, ha='left', fontsize=13.5, fontweight='bold', color=INK, y=.99)
fig.text(.06, .925, 'Blue = beat SPY, red = lagged. Numbers shown where |t| ≥ 1.5 (bold: |t| ≥ 2, Newey-West). Regimes use only data published by the start of each month (CFNAI and CPI, FRED).', fontsize=9, color=INK2)
fig.text(.06, .015, 'Sector SPDR ETFs, monthly total returns. Comm Svcs from 2018, Real Estate from 2015 (blank where < 6 months).', fontsize=8.5, color=INK2)
plt.subplots_adjust(left=.1, right=.86, top=.85, bottom=.17, wspace=.05)
fig.savefig('xs/charts/sector_regime_heatmap.png', dpi=150, facecolor='white')
