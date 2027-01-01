"""983c: reach probabilities for ATR-scaled levels before the weekly bull flip (current QQQ state) + chart. python -I."""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M
RAW = '/home/claude/data983/raw/'; LAST = pd.Timestamp('2026-12-28'); N_EL = 6
def load(f):
    r = json.load(open(f'{RAW}{f}_1d.json'))['chart']['result'][0]; q = r['indicators']['quote'][0]
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize())
    d = d.dropna(subset=['open', 'high', 'low', 'close']); d = d[(d[['open', 'high', 'low', 'close']] > 0).all(axis=1)]; d['volume'] = d.volume.fillna(0); return d[~d.index.duplicated(keep='last')]
def weekly(d): return d.groupby(d.index - pd.to_timedelta(d.index.weekday, unit='D')).agg(M.AGG)
def watr(W):
    c, h, l = W.close.values, W.high.values, W.low.values; pc = np.r_[np.nan, c[:-1]]
    return pd.Series(np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)).ewm(alpha=1 / 14, adjust=False).mean().values
LEV_ATR = [0.5, 1, 1.5, 2, 3, 4]
rows = []; state = {}
for sym in ('IDX_NDX', 'IDX_GSPC', 'IDX_DJI', 'IDX_RUT', 'QQQ'):
    d = load(sym); W = weekly(d); W = W[W.index <= LAST]; rg, lv, at, fl = M.vec(W); a = watr(W)
    drg, *_ = M.vec(d); dreg = pd.Series(drg, index=d.index); c, h, l = W.close.values, W.high.values, W.low.values
    state[sym] = (W, rg, lv, at, a, dreg)
    if sym == 'QQQ': continue
    for k, s in fl:
        if s != -1 or k < 30: continue
        nx = np.where(rg[k + 1:] != -1)[0]
        if not len(nx): continue
        e = k + 1 + nx[0]; j = k + N_EL
        if e <= j: continue                                          # leg ended before week 6
        fut = l[j + 1:e + 1].min(); ref = c[j]; A = a[j]; sofar = l[k + 1:j + 1].min()
        dstate = dreg.asof(W.index[j] + pd.Timedelta(days=4))
        rows.append(dict(sym=sym, t=W.index[k], dbear=dstate == -1, dd26=1 - c[k] / h[max(0, k - 25):k + 1].max(), drop_atr=(ref - fut) / A, dpct=1 - fut / ref,
                         newlow=fut < sofar, sofar_atr=(ref - sofar) / A, wk_left=e - j, ret=c[e] / ref - 1))
R = pd.DataFrame(rows); S = R[R.dbear]
def probs(X):
    o = {f'{x:g} ATR': (X.drop_atr >= x).mean() for x in LEV_ATR}; o['new low'] = X.newlow.mean(); o['-10%'] = (X.dpct >= .10).mean(); o['-20%'] = (X.dpct >= .20).mean(); o['n'] = len(X); return o
T = pd.DataFrame({'pooled, daily bear (main)': probs(S), 'pooled, all': probs(R), 'NDX, daily bear': probs(S[S.sym == 'IDX_NDX']), 'pooled, daily bear, >=15% off high': probs(S[S.dd26 >= .15])})
print("983c reach probabilities before the weekly flips back bull (legs still bear after 6 weeks), from that week's close"); print(T.to_string(float_format=lambda v: f'{v:.0%}' if v <= 1 else f'{v:.0f}'))
print(f"\n  main sample: weeks left median {S.wk_left.median():.0f}; return from that close to the bull-flip close median {S.ret.median():+.1%}, share ending below it {(S.ret < 0).mean():.0%}")
W, rg, lv, at, a, dreg = state['QQQ']; ref = W.close.iloc[-1]; A = a[-1]; trig = lv[-1] + .35 * at[-1]
print(f"\n  QQQ now: close {ref:.2f}, weekly ATR {A:.2f}, weekly vector {'bear' if rg[-1] == -1 else 'bull'} line {lv[-1]:.2f}, bull trigger {trig:.2f}; daily vector {'bear' if dreg.iloc[-1] == -1 else 'bull'}")
for x in LEV_ATR: print(f"    {x:g} ATR below = {ref - x * A:.2f}: {(S.drop_atr >= x).mean():.0%}")
print(f"    new low below 607.74: {S.newlow.mean():.0%}; -10% = {ref * .9:.2f}: {(S.dpct >= .10).mean():.0%}; -20% = {ref * .8:.2f}: {(S.dpct >= .20).mean():.0%}")
pd.to_pickle(dict(T=T, S=S, R=R), '/home/claude/fartpie/xs/s983c.pkl')

# ---------------- chart (for Rey only: contains the vector) ----------------
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'; UP, DN, VEC = '#2E9E6A', '#D0463C', '#6a4ce2'
RAMP = ['#84b9f3', '#6aabf1', '#519ced', '#338ced', '#257de0', '#2370cd', '#1b64be', '#1757ac']
lowsofar = W.low.values[np.where(W.index >= pd.Timestamp('2026-11-23'))[0]].min(); ll_atr = (ref - lowsofar) / A
LV = [(0.5, '0.5 ATR'), (1, '1 ATR'), (ll_atr, f'leg low ({ll_atr:.2f} ATR)'), (2, '2 ATR'), (3, '3 ATR'), (4, '4 ATR')]
P = [(S.drop_atr >= x).mean() for x, _ in LV]
print(f"    leg low {lowsofar:.2f} = {ll_atr:.2f} ATR below: {P[2]:.0%}")
st = np.searchsorted(W.index, pd.Timestamp('2025-12-29')); Wv = W.iloc[st:]; n = len(Wv); x = np.arange(n); FUT = 16
fig = plt.figure(figsize=(15.5, 8.6), facecolor='white'); gs = GridSpec(1, 2, width_ratios=[5.2, 1.15], wspace=.03)
ax = fig.add_subplot(gs[0]); bx = fig.add_subplot(gs[1], sharey=ax)
up = (Wv.close >= Wv.open).values
ax.vlines(x, Wv.low, Wv.high, color='#8a8a8a', lw=.8, zorder=2)
ax.bar(x[up], (Wv.close - Wv.open)[up], bottom=Wv.open[up], width=.62, color=UP, zorder=3)
ax.bar(x[~up], (Wv.close - Wv.open)[~up], bottom=Wv.open[~up], width=.62, color=DN, zorder=3)
rgv, lvv, atv = rg[st:], lv[st:], at[st:]
trg = np.where(rgv == 1, lvv - .35 * atv, lvv + .35 * atv)
xs_ = np.r_[x, n]                                                 # step lines run to the right edge of the last bar
for sgn, ls, lab in ((1, '-', 'weekly vector line (bull)'), (-1, (0, (5, 3)), 'weekly vector line (bear)')):
    yv = np.where(rgv == sgn, lvv, np.nan); ax.step(xs_ - .5, np.r_[yv, yv[-1]], where='post', color=VEC, lw=2, ls=ls, label=lab, zorder=4)
ax.step(xs_ - .5, np.r_[trg, trg[-1]], where='post', color=VEC, lw=.9, ls=':', alpha=.9, label='flip trigger (line ± 0.35 ATR)', zorder=4)
# flips in view
for i in range(1, n):
    if rgv[i] != rgv[i - 1]:
        bear = rgv[i] == -1; yy = Wv.close.iloc[i]
        ax.scatter([i], [yy], marker='v' if bear else '^', s=90, color=INK, zorder=6)
        ax.annotate(f"weekly {'bear' if bear else 'bull'} flip\n{Wv.index[i]:%b %d} wk, {yy:.2f}", (i, yy), xytext=(-8, -40) if bear else (-60, 22), textcoords='offset points', fontsize=9, color=INK,
                    bbox=dict(boxstyle='round,pad=.3', fc='white', ec=AXIS, lw=.6), zorder=7)
# future zone + levels
ax.axvspan(n - .5, n - .5 + FUT, color='#f4f6fa', zorder=0)
ax.text(n + FUT / 2 - .5, Wv.high.max() + 6, f"projection zone\n(median {S.wk_left.median():.0f} more weeks until the weekly flips bull)", ha='center', va='bottom', fontsize=8.5, color=INK2)
def col(p): return RAMP[min(len(RAMP) - 1, int(round((p - .15) / (.70 - .15) * (len(RAMP) - 1))))]
ax.hlines(ref, n - 1, n - .5 + FUT, color=INK, lw=1, zorder=5); ax.text(n - .5 + FUT - .2, ref + 2.5, f"Dec 31 close {ref:.2f}", ha='right', va='bottom', fontsize=9, color=INK, fontweight='bold')
ax.hlines(trig, n - 1, n - .5 + FUT, color=UP, lw=1.4, ls=(0, (6, 3)), zorder=5)
ax.text(n - .5 + FUT - .2, trig + 2.5, f"weekly flips BULL on a close above ~{trig:.1f}  (+{trig / ref - 1:.1%})", ha='right', va='bottom', fontsize=9, color='#1f6e4a')
for (xa, nm), p in zip(LV, P):
    y = ref - xa * A; c_ = col(p)
    ax.hlines(y, n - .5, n - .5 + FUT, color=c_, lw=2, zorder=5)
    ax.text(n - .5 + FUT - .2, y - 2.2, f"{nm}  {y:.1f}  ({y / ref - 1:+.1%})", ha='right', va='top', fontsize=9, color=INK)
    bx.barh(y, p, height=5.5, color=c_, zorder=3); bx.text(p + .02, y, f"{p:.0%}", va='center', fontsize=10, color=INK, fontweight='bold')
ticks = [i for i in range(n) if i % 4 == 0]; ax.set_xticks(ticks); ax.set_xticklabels([f"{Wv.index[i]:%b %d\n%Y}" if (i == 0 or Wv.index[i].month == 1 and Wv.index[i].day <= 7) else f"{Wv.index[i]:%b %d}" for i in ticks], fontsize=8.5, color=INK2)
ax.set_xlim(-1, n - .5 + FUT); lo_y = ref - 4 * A - 15; ax.set_ylim(lo_y, Wv.high.max() + 30)
for a_ in (ax, bx):
    a_.grid(axis='y', color=GRID, lw=.7, zorder=0); a_.tick_params(colors=INK2, labelsize=9)
    for s_ in a_.spines.values(): s_.set_color(AXIS)
    a_.spines['top'].set_visible(False); a_.spines['right'].set_visible(False)
ax.set_ylabel('QQQ', color=INK2); ax.legend(loc='upper left', fontsize=8.5, frameon=False, labelcolor=INK2)
bx.set_xlim(0, 1); bx.set_xticks([0, .25, .5, .75]); bx.set_xticklabels(['0', '25%', '50%', '75%']); plt.setp(bx.get_yticklabels(), visible=False); bx.tick_params(axis='y', length=0)
bx.set_title("chance it trades there\nbefore the weekly flips bull", fontsize=9.5, color=INK, loc='left')
fig.text(.012, .965, "QQQ weekly: downside levels and the chance each is hit before the weekly vector flips back bull", fontsize=14, color=INK, fontweight='bold', ha='left')
fig.text(.012, .935, f"Weekly bear since the week of Nov 16 (608.45); 6 weeks in, no lower low; daily vector also bear. Levels = weekly ATR ({A:.1f}) below the Dec 31 close.", fontsize=10, color=INK2, ha='left')
fig.text(.012, .012, f"Chances from {len(S)} index legs (Nasdaq-100, S&P 500, Dow, Russell 2000; since 1970) still weekly bear after 6 weeks with the daily vector bear, like now; measured in each leg's own weekly ATR.\n"
         f"By the bull flip, price was a median {S.ret.median():+.1%} above the week-6 close (below it in {(S.ret < 0).mean():.0%}). Small sample; history, not a forecast. Yahoo daily bars built into weeks. Report 983c.", fontsize=8.5, color=INK2, ha='left')
plt.subplots_adjust(left=.05, right=.985, top=.9, bottom=.115); plt.savefig('/home/claude/data983/qqq_weekly_bear_projection.png', dpi=130); plt.close(fig); print('chart saved')
