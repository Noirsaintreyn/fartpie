"""Example charts for 961: 5m long flips above the 4h EMA100, held with the ladder-to-4h exit (real trades, 2026)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import report_954_htf_rej_ltf as M, report_957_stock_5m as S
def trades(tk):
    import glob as _g; L = S.load(_g.glob(f"{S.LSE}{tk}_5m_2018-01-01_2026-09-*.parquet")[0]); L = L[L.index >= '2026-03-01']
    o, h, l, c = (L[k].values.astype(float) for k in ('open', 'high', 'low', 'close')); n = len(L)
    HT = M.htf_frames(L, ('4h',)); rgL, lvL, atL, flL = M.vec(L); fi = [i for i, _ in flL]; nxt = {fi[k]: fi[k + 1] for k in range(len(fi) - 1)}
    X = HT['4h']; rg4, lv4, at4, _ = M.vec(X); pos = np.searchsorted(X.index.values, L.index.values, side='right') - 1; K = len(X); last = np.searchsorted(pos, np.arange(K), side='right') - 1
    ema = X.close.ewm(span=100, adjust=False).mean().values; out = []
    for j, s in flL:
        if s != 1 or j < 300 or j >= n - 1: continue
        m = pos[j]
        if m < 1 or c[j] <= ema[m - 1]: continue                          # above the 4h EMA100 (last completed 4h bar)
        d = c[j] - lvL[j] + .35 * atL[j]; j2 = nxt.get(j, n - 1)
        if m >= 1 and rg4[m - 1] == 1: qa = m - 1; a_end = j
        else:
            qa = next((q for q in range(m, K) if rg4[q] == 1), None); a_end = last[qa] if qa is not None else n
        if j < j2 <= a_end: e, px, why = j2, c[j2], '5m flipped back before the 4h turned up'
        else:
            q2 = next((q for q in range(qa + 1, K) if rg4[q] != 1), None) if qa is not None else None
            e, px, why = (n - 1, c[n - 1], 'still open') if q2 is None else (max(last[q2], j), X.close.values[q2], '4h vector flipped down')
        out.append(dict(tk=tk, j=j, e=e, entry=c[j], exit=px, R=(px - c[j]) / d, ret=px / c[j] - 1, stop=lvL[j] - .35 * atL[j], why=why))
    return L, lvL, atL, ema[np.clip(pos - 1, 0, None)], lv4[np.clip(pos - 1, 0, None)], rg4[np.clip(pos - 1, 0, None)], pd.DataFrame(out)
picks = []
for tk in ('NVDA', 'AMD', 'META', 'GOOGL', 'JPM', 'WMT', 'CAT', 'LLY'):
    L, lvL, atL, ema_m, lv4_m, rg4_m, T = trades(tk)
    if len(T): picks.append((tk, L, lvL, atL, ema_m, lv4_m, rg4_m, T))
allT = pd.concat([p[7].assign(k=i) for i, p in enumerate(picks)], ignore_index=True)
allT = allT[allT.why != 'still open']
allT['hold_d'] = (allT.e - allT.j) / 78; allT['Rc'] = allT.R.clip(-10, 10)
short = allT[allT.hold_d <= 5].sort_values('ret')                       # keep the windows readable
w1 = short.iloc[-1]; w2 = short[short.tk != w1.tk].iloc[-1]
l4 = allT[(allT.why == '4h vector flipped down') & (allT.ret < 0) & (allT.hold_d <= 5)]; lt = l4.iloc[(l4.ret - l4.ret.median()).abs().argsort().iloc[0]]
so = allT[allT.why.str.startswith('5m')]; st = so.iloc[(so.ret - so.ret.median()).abs().argsort().iloc[0]]
sel = [w1, w2, lt, st]; titles = ['Winner', 'Winner', 'Typical loser (4h turned down)', 'Typical stop-out (5m flipped back first)']
fig, axes = plt.subplots(2, 2, figsize=(16, 10), facecolor='white'); axes = axes.ravel()
for ax, r, ttl in zip(axes, sel, titles):
    tk, L, lvL, atL, ema_m, lv4_m, rg4_m, T = picks[int(r.k)]; j, e = int(r.j), int(r.e)
    a = max(0, j - 60); b = min(len(L) - 1, e + 25); idx = np.arange(a, b + 1); sub = L.iloc[a:b + 1]
    up = sub.close >= sub.open; x = idx - a
    ax.vlines(x, sub.low, sub.high, color='#888888', lw=.6, zorder=1)
    ax.bar(x[up.values], (sub.close - sub.open)[up.values], bottom=sub.open[up.values], width=.7, color='#2E9E6A', zorder=2)
    ax.bar(x[~up.values], (sub.close - sub.open)[~up.values], bottom=sub.open[~up.values], width=.7, color='#D0463C', zorder=2)
    ax.step(x, lvL[a:b + 1], where='post', color='#4C6FD6', lw=1.4, label='5m vector', zorder=3)
    ax.plot(x, ema_m[a:b + 1], color='#E08A1E', lw=1.6, label='4h EMA100', zorder=3)
    ax.step(x, lv4_m[a:b + 1], where='post', color='#7A4FC9', lw=1.2, ls='--', label='4h vector', zorder=3)
    ax.axhline(r.stop, xmin=(j - a) / (b - a + 1), color='#D0463C', lw=.9, ls=':', label='initial stop (5m line)')
    ax.scatter([j - a], [r.entry], marker='^', s=140, color='#111111', zorder=5); ax.annotate(f'BUY {r.entry:.2f}\n5m flip, above 4h EMA100', (j - a, r.entry), xytext=(8, -34), textcoords='offset points', fontsize=9, bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#bbbbbb', alpha=.9), zorder=6)
    ax.scatter([e - a], [r.exit], marker='X', s=120, color='#111111', zorder=5); ax.annotate(f'EXIT {r.exit:.2f}\n{r.why}', (e - a, r.exit), xytext=(-230, -46 if r.ret > 0 else 30), textcoords='offset points', fontsize=9, bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#bbbbbb', alpha=.9), arrowprops=dict(arrowstyle='-', color='#888888', lw=.8), zorder=6)
    dates = sub.index; ticks = np.linspace(0, len(x) - 1, 6).astype(int); ax.set_xticks(ticks); ax.set_xticklabels([dates[t].strftime('%b %d %H:%M') for t in ticks], fontsize=8)
    ax.set_title(f"{ttl}: {tk}  {r.ret:+.1%}  ({r.Rc:+.1f}R)  held {(e - j) / 78:.1f} days", fontsize=11, loc='left'); ax.grid(alpha=.15); ax.tick_params(axis='y', labelsize=8)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
axes[0].legend(loc='upper left', fontsize=8, frameon=False)
fig.suptitle('5m long flips above the 4h EMA100, held until the 4h vector turns down (real LSE 5m bars, 2026)', fontsize=13, x=.01, ha='left')
fig.text(.01, .005, "Illustrations picked from Mar-Sep 2026 trades on 8 names (holds of 5 days or less so the 5m candles stay readable). The statistics come from test 961 (57 stocks, 2018-2026), not from these four.", fontsize=9)
plt.tight_layout(rect=(0, .02, 1, .96)); plt.savefig('/home/claude/data938/ema_flip_examples.png', dpi=130)
print(allT[['tk', 'ret', 'R', 'why']].describe()); print(pd.DataFrame(sel)[['tk', 'ret', 'R', 'why']])
