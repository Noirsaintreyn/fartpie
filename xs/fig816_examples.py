import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
b = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet').sort_values('dt').drop_duplicates('dt').set_index('dt')
sc = (b.sym != b.sym.shift()).to_numpy(copy=True); sc[0] = False; gap = np.where(sc, b.open.values - b.close.shift().values, 0.0); adj = np.cumsum(gap[::-1])[::-1] - gap
raw = b[['open', 'high', 'low', 'close']].copy()                                   # unadjusted prices for display (Jan 2026 = front month)
h, l, c = b.high.values + adj, b.low.values + adj, b.close.values + adj
pc = np.r_[np.nan, c[:-1]]; tr = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1); tr[0] = h[0] - l[0]
atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().values
X = pd.DataFrame(dict(atr=atr, rth=b.rth.values, day=pd.to_datetime(b.day.values)), index=b.index); X['slot'] = X.index.hour * 60 + X.index.minute
g = X.groupby('slot').atr; X['ATRZ'] = (X.atr - g.transform(lambda s: s.shift(1).rolling(20, min_periods=15).mean())) / g.transform(lambda s: s.shift(1).rolling(20, min_periods=15).std())
R = pd.read_pickle('/home/claude/data808/r816.pkl')['5m']; trn = R[R.split == 'train']; q = trn.ATRZ.quantile([.2, .4, .6, .8]).values
R['slot'] = R.index.hour * 60 + R.index.minute
R['NORM'] = R.groupby('slot').RANGE.transform(lambda s: s.shift(1).rolling(20, min_periods=15).median()); R['REL'] = R.RANGE / R.NORM     # next hour vs a normal hour at that time (last 20 sessions)
te = R[R.split == 'test'].dropna(subset=['ATRZ', 'REL']); k = np.searchsorted(q, te.ATRZ.values) + 1
EXPR = {i: float(te.REL[k == i].median()) for i in range(1, 6)}
hit_hi = (te.REL[k == 5] > 1).mean(); hit_lo = (te.REL[k == 1] > 1).mean(); small_hi = (te.REL[k == 5] < .8).mean()
print(f"test years: next hour vs normal, median by fifth {EXPR}; top fifth bigger than normal {hit_hi:.0%}, bottom fifth {hit_lo:.0%}; top fifth < 0.8x normal {small_hi:.0%}")
J = R[(R.index >= '2025-11-01')].dropna(subset=['ATRZ', 'REL']); m = (J.index.hour * 60 + J.index.minute).isin(range(600, 871)) & (J.ATRZ >= q[3])
good = J[m & (J.REL >= 1.5)]; bad = J[m & (J.REL <= .75)]
print('worked candidates', len(good), sorted(set(good.index.normalize().strftime('%m-%d')))[-6:]); print('missed candidates', len(bad), sorted(set(bad.index.normalize().strftime('%m-%d')))[-6:])
def pick(Z):   # most recent day, the bar with the highest z that day
    d = Z.index[-1].normalize(); Zd = Z[Z.index.normalize() == d]; return Zd.ATRZ.idxmax()
picks = [('WORKED', pick(good)), ("DIDN'T WORK", pick(bad))]
BG, INK, MUT, GRID, UP, DN, ACC = '#ffffff', '#1f2430', '#6b7280', '#e5e7eb', '#16a34a', '#dc2626', '#2563eb'
fig = plt.figure(figsize=(9, 12.5), dpi=150, facecolor=BG); gs = fig.add_gridspec(5, 1, height_ratios=[3, 1.1, .45, 3, 1.1], hspace=.08, bottom=.07, top=.97)
for n, (lab, t) in enumerate(picks):
    d = t.normalize(); S = raw[(raw.index.normalize() == d) & b.rth.values[np.isin(raw.index, raw.index)] ] if False else raw[(raw.index.normalize() == d) & (b.rth.values)]
    Zs = X.loc[S.index, 'ATRZ']; i0 = S.index.get_loc(t); nxt = S.iloc[i0 + 1:i0 + 13]; rng = nxt.high.max() - nxt.low.min()
    zt = X.loc[t, 'ATRZ']; fifth = int(np.searchsorted(q, zt) + 1)
    ax = fig.add_subplot(gs[0 if n == 0 else 3]); az = fig.add_subplot(gs[1 if n == 0 else 4], sharex=ax)
    for j, (ts, r) in enumerate(S.iterrows()):
        col = UP if r.close >= r.open else DN
        ax.vlines(j, r.low, r.high, color=col, lw=.8); ax.add_patch(Rectangle((j - .32, min(r.open, r.close)), .64, max(abs(r.close - r.open), .25), color=col, lw=0))
    ax.axvspan(i0 + .5, i0 + 12.5, color=ACC, alpha=.07, lw=0)
    ax.add_patch(Rectangle((i0 + .5, nxt.low.min()), 12, rng, fill=False, ec=ACC, lw=1.4, ls='-'))
    ax.axvline(i0, color=INK, lw=.8, ls=':')
    good_ = lab == 'WORKED'
    ax.set_title(f"{lab} · NQ 5m · {d:%a %b %-d, %Y}", loc='left', fontsize=13, color=INK, fontweight='bold', pad=8)
    ax.text(.01, .97, f"{t:%H:%M} ET: ATR z = {zt:+.2f} (top fifth{'' if good_ else ', but falling fast from +2.5'}) → expect a bigger-than-normal hour (~{EXPR[5]:.1f}x)\nA normal hour at this time lately: {R.loc[t, 'NORM']:.0f} pt. Next hour actually moved {rng:.0f} pt ({rng / R.loc[t, 'NORM']:.1f}x, blue box)",
            transform=ax.transAxes, va='top', fontsize=9.5, color=INK, bbox=dict(fc='white', ec=GRID, boxstyle='round,pad=.4'))
    ax.set_ylabel('NQ', color=MUT, fontsize=9); ax.grid(axis='y', color=GRID, lw=.6); ax.tick_params(labelbottom=False, colors=MUT, labelsize=8)
    for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
    zz = Zs.values; az.plot(range(len(zz)), zz, color=INK, lw=1.6); az.axhline(q[3], color=ACC, lw=.9, ls='--'); az.axhline(q[0], color=MUT, lw=.9, ls='--')
    az.text(len(zz) - .5, q[3], 'top fifth', color=ACC, fontsize=8, ha='right', va='bottom'); az.text(len(zz) - .5, q[0], 'bottom fifth', color=MUT, fontsize=8, ha='right', va='bottom')
    az.scatter([i0], [zt], s=36, color=ACC, zorder=3); az.axvline(i0, color=INK, lw=.8, ls=':')
    az.set_ylabel('ATR z', color=MUT, fontsize=9); az.grid(axis='y', color=GRID, lw=.6); az.tick_params(colors=MUT, labelsize=8)
    for s_ in ('top', 'right'): az.spines[s_].set_visible(False)
    tk = [j for j, ts in enumerate(S.index) if ts.minute == 0 or (ts.hour == 9 and ts.minute == 30)]
    az.set_xticks(tk); az.set_xticklabels([f"{S.index[j]:%H:%M}" for j in tk]); az.set_xlim(-1, len(S))
    print(lab, t, f"z {zt:.2f} next-hour {rng:.1f}")
fig.text(.01, .015, f"ATR(14) z-score vs the same 5m bar over the last 20 sessions. In 2018 + 2022–Jan 2026, a top-fifth reading was followed by a bigger-than-normal hour {hit_hi:.0%} of the time\n"
         f"(bottom fifth {hit_lo:.0%}); {small_hi:.0%} of top-fifth readings were followed by an hour under 0.8x normal, like the second example. Data ends Jan 30 2026.", fontsize=8, color=MUT)
fig.savefig('xs/fig816/atrz_examples.png', bbox_inches='tight', facecolor=BG); print('saved')
