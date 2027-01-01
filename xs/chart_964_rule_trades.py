"""Winning and losing trades of the 964c tree rule (5m long flip + 4h bull with > 0.34 ATR room + daily flipped 28-87 days ago), X1 exit. Drawn on 1h candles."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import report_954_htf_rej_ltf as M, report_957_stock_5m as S
E = pd.read_pickle('/home/claude/data938/m963.pkl'); R = E[(E.src == 'real')].copy()
R = R[(R.dl_4h > .34) & (R.since_D > 3.38) & (R.since_D <= 4.48) & (R.t >= '2025-01-01')].copy(); R['hold_d'] = R.hold_X1 / 78
print(len(R), 'rule trades since 2025; win', (R.ret_X1 > 0).mean().round(3), 'mean', R.ret_X1.mean().round(4), 'median', R.ret_X1.median().round(4))
used = set(); picks = []
def take(df, lab):
    for _, r in df.iterrows():
        if r.tk not in used and r.hold_d <= 45: used.add(r.tk); picks.append((lab, r)); return
W = R[R.ret_X1 > 0].sort_values('ret_X1'); Lz = R[R.ret_X1 <= 0].sort_values('ret_X1')
take(W.iloc[::-1], 'Big winner'); take(W.iloc[(W.ret_X1 - W.ret_X1.quantile(.75)).abs().argsort()], 'Good winner (75th pct)'); take(W.iloc[(W.ret_X1 - W.ret_X1.median()).abs().argsort()], 'Typical winner (median)')
take(Lz.iloc[(Lz.ret_X1 - Lz.ret_X1.median()).abs().argsort()], 'Typical loser (median)'); take(Lz.iloc[(Lz.ret_X1 - Lz.ret_X1.quantile(.1)).abs().argsort()], 'Bad loser (10th pct)')
take(Lz[Lz.hold_d < 1].iloc[(Lz[Lz.hold_d < 1].ret_X1 - Lz[Lz.hold_d < 1].ret_X1.median()).abs().argsort()], 'Quick loss (the 4h flipped back within a day)')
fig, axes = plt.subplots(3, 2, figsize=(16, 14), facecolor='white'); axes = axes.T.ravel()
for ax, (lab, r) in zip(axes, picks):
    L = S.load(glob.glob(f"{S.LSE}{r.tk}_5m_2018-01-01_2026-09-*.parquet")[0]); j = L.index.get_loc(r.t); e = min(j + int(r.hold_X1), len(L) - 1)
    rgL, lvL, atL, _ = M.vec(L); stop = lvL[j] - .35 * atL[j]
    HT = M.htf_frames(L, ('1h', '4h', 'D')); H1 = HT['1h']
    def mapped(tf):
        X = HT[tf]; rg, lv, at, _ = M.vec(X); p = np.searchsorted(X.index.values, H1.index.values, side='right') - 1; pp = np.clip(p - 1, 0, None); return np.where(p >= 1, lv[pp], np.nan), np.where(p >= 1, rg[pp], np.nan)
    lv4, rg4 = mapped('4h'); lvD, rgD = mapped('D')
    a = H1.index.searchsorted(L.index[j]) - 35; b = H1.index.searchsorted(L.index[e]) + 14; a = max(a, 0); b = min(b, len(H1) - 1); sub = H1.iloc[a:b + 1]; x = np.arange(len(sub))
    up = (sub.close >= sub.open).values
    ax.vlines(x, sub.low, sub.high, color='#8a8a8a', lw=.7, zorder=1)
    ax.bar(x[up], (sub.close - sub.open)[up], bottom=sub.open[up], width=.7, color='#2E9E6A', zorder=2); ax.bar(x[~up], (sub.close - sub.open)[~up], bottom=sub.open[~up], width=.7, color='#D0463C', zorder=2)
    ax.step(x, np.where(rg4[a:b + 1] == 1, lv4[a:b + 1], np.nan), where='post', color='#7A4FC9', lw=1.5, label='4h vector (bull)', zorder=3)
    ax.step(x, np.where(rg4[a:b + 1] == -1, lv4[a:b + 1], np.nan), where='post', color='#7A4FC9', lw=1.0, ls=':', label='4h vector (bear)', zorder=3)
    ax.step(x, lvD[a:b + 1], where='post', color='#4C6FD6', lw=1.5, ls='--', label='daily vector', zorder=3)
    xe = H1.index.searchsorted(L.index[j], side='right') - 1 - a; xx = H1.index.searchsorted(L.index[e], side='right') - 1 - a
    ax.hlines(stop, xe, len(sub) - 1, color='#D0463C', lw=.9, ls=(0, (2, 2)), label='initial 5m stop', zorder=3)
    bb = dict(boxstyle='round,pad=0.25', fc='white', ec='#bbbbbb', alpha=.92)
    ax.scatter([xe], [L.close.iat[j]], marker='^', s=150, color='#111111', zorder=5); ax.annotate(f"BUY {L.close.iat[j]:.2f}\n{L.index[j]:%b %d %H:%M} 5m flip", (xe, L.close.iat[j]), xytext=(10, -40) if r.ret_X1 > 0 else (-175, -50), textcoords='offset points', fontsize=9, bbox=bb, zorder=6)
    why = '4h vector flipped down' if (e - j) > 0 and abs(L.close.iat[e] - L.close.iat[j]) >= 0 and r.hold_d >= 1 else '5m flipped back before the 4h hold'
    exit_px = L.close.iat[j] * (1 + r.ret_X1)
    ax.scatter([xx], [exit_px], marker='X', s=130, color='#111111', zorder=5); ax.annotate(f"EXIT {exit_px:.2f}\n{L.index[e]:%b %d}", (xx, exit_px), xytext=(-95, -48) if r.ret_X1 > 0 else (14, -46), textcoords='offset points', fontsize=9, bbox=bb, arrowprops=dict(arrowstyle='-', color='#888888', lw=.8), zorder=6)
    ticks = np.linspace(0, len(sub) - 1, 6).astype(int); ax.set_xticks(ticks); ax.set_xticklabels([sub.index[t].strftime('%b %d') for t in ticks], fontsize=8); ax.tick_params(axis='y', labelsize=8)
    ax.set_title(f"{lab}: {r.tk}  {r.ret_X1:+.1%}  held {r.hold_d:.1f} days", fontsize=11, loc='left'); ax.grid(alpha=.15)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
axes[0].legend(loc='upper left', fontsize=8, frameon=False)
fig.suptitle('Tree rule trades (2025-26): 5m long flip, 4h bull with room above its line, daily flipped 1.5-4 months ago. Exit = 4h vector (1h candles shown)', fontsize=12.5, x=.01, ha='left')
fig.text(.01, .005, f"Left: winners, right: losers. {len(R):,} rule entries since 2025 on the 57 stocks: win {(R.ret_X1 > 0).mean():.0%}, mean {R.ret_X1.mean():+.2%}, median {R.ret_X1.median():+.2%} per trade. Many entries overlap in the same move.", fontsize=9.5)
plt.tight_layout(rect=(0, .02, 1, .965)); plt.savefig('/home/claude/data938/tree_rule_trades.png', dpi=125)
for lab, r in picks: print(lab, r.tk, r.t, round(r.ret_X1, 4), round(r.hold_d, 1))
