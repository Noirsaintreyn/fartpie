"""Last N bull vector flips on 15m and 1h in high-ATRP S&P 500 names, drawn on 5m candles (Rey, Dec 9 2026).
Universe: current sp500_tickers.json, daily ATR14/close in the top fifth of the S&P 500 at the latest daily close (yfinance).
Bars: yfinance 15m RTH (60 days); 1h = 15m resampled from 09:30 like live_screener.resample_1h; vector = xs/vector_pine.run_state_machine.
One flip per ticker (its most recent 15m or 1h bull flip). Entry = next bar open on that timeframe; exit = next open after that timeframe's bear flip.
Ungated: no options-ratio gate (no options data after Oct 2026). Usage: python3 xs/recent_flips_hv_largecap.py [N] [out.png]"""
import sys, json, numpy as np, pandas as pd, warnings, yfinance as yf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
from vector_core import BREAK_ATR
N = int(sys.argv[1]) if len(sys.argv) > 1 else 15; OUT = sys.argv[2] if len(sys.argv) > 2 else 'recent_flips.png'
SETTLED = len(sys.argv) > 3 and sys.argv[3] == 'settled'
SINGLE = sys.argv[4] if len(sys.argv) > 4 else None   # output folder: one PNG per flip   # only flips known before the latest session's open (>= 1 full session of follow-through)
ET = 'America/New_York'
SP = json.load(open('sp500_tickers.json')); SP = [t.replace('.', '-') for t in (SP if isinstance(SP, list) else list(SP))]

def dl(tks, interval, period):
    D = yf.download(tks, period=period, interval=interval, prepost=False, group_by='ticker', threads=True, progress=False, auto_adjust=False)
    out = {}
    for t in tks:
        try: q = D[t] if isinstance(D.columns, pd.MultiIndex) else D
        except KeyError: continue
        q = q.dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]
        if not len(q): continue
        if q.index.tz is not None: q.index = q.index.tz_convert(ET).tz_localize(None)
        out[t] = q[~q.index.duplicated()]
    return out

# 1) high-ATRP large caps from daily bars
Dd = dl(SP, '1d', '6mo'); atrp = {}
for t, q in Dd.items():
    if len(q) < 30: continue
    tr = np.maximum(q.high - q.low, np.maximum((q.high - q.close.shift()).abs(), (q.low - q.close.shift()).abs()))
    atrp[t] = (tr.ewm(alpha=1 / 14, adjust=False).mean() / q.close).iloc[-1]
A = pd.Series(atrp).dropna(); cut = A.quantile(0.8); HV = A[A >= cut].sort_values(ascending=False)
print(f'S&P names with daily data {len(A)}; top-fifth ATRP cut {cut:.2%}; {len(HV)} names (median ATRP {HV.median():.2%})', flush=True)

def vec(H):
    H = H.reset_index().rename(columns={H.index.name or 'index': 'dt'})
    reg, lv, atr, _ = run_state_machine(H[['open', 'high', 'low', 'close']].assign(datetime=H.dt))
    H['reg'], H['stop'] = np.asarray(reg), np.asarray(lv) - BREAK_ATR * np.asarray(atr)
    H['lv'], H['trig'] = np.asarray(lv), np.asarray(lv) + BREAK_ATR * np.asarray(atr); return H
def to_1h(q):
    g = q.groupby([q.index.normalize(), pd.Grouper(freq='1h', origin='start_day', offset='9h30min')])
    r = g.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum')).dropna()
    r.index = r.index.get_level_values(1); r.index.name = 'dt'; return r

# 2) flips on 15m and 1h
B15 = dl(list(HV.index), '15m', '60d'); FL = []; VEC = {}
for t, q in B15.items():
    q = q[(q.index.hour * 60 + q.index.minute >= 570) & (q.index.hour * 60 + q.index.minute < 960)]
    if len(q) < 300: continue
    for tf, bars, step in (('15m', q, pd.Timedelta('15min')), ('1h', to_1h(q), pd.Timedelta('1h'))):
        V = vec(bars); VEC[(t, tf)] = V; r = V.reg.values
        for i in np.where((r[1:] == 1) & (r[:-1] != 1))[0] + 1:
            if i < 60: continue
            # Rey Dec 9: buy AT the flip (the flip bar's close), sell at the close of the bar that closes below the stop (the bear-flip bar's close). No next-open fills.
            cap = lambda ts: min(ts + step, ts.normalize() + pd.Timedelta('16h'))
            x = next((j for j in range(i + 1, len(V)) if r[j] != 1), None)
            FL.append(dict(tk=t, tf=tf, flip=V.dt.iat[i], known=V.dt.iat[i] + step, i=i, entry_t=cap(V.dt.iat[i]), entry=V.close.iat[i],
                           exit_t=cap(V.dt.iat[x]) if x is not None else None, exit=V.close.iat[x] if x is not None else np.nan, last=V.close.iat[-1], atrp=HV[t],
                           stop=V.stop.iat[i], fatr=None))
F = pd.DataFrame(FL); F['known'] = [min(k, f.normalize() + pd.Timedelta('16h')) for k, f in zip(F.known, F.flip)]   # last 1h bar of the day is 15:30-16:00
F = F.sort_values('known', ascending=False)
LAST = max(q.index.max() for q in B15.values()).normalize()
if SETTLED: F = F[F.known <= LAST + pd.Timedelta('9h30min')]
F1 = F.drop_duplicates('tk').head(N).reset_index(drop=True)                 # one signal per asset, its most recent flip
both = {t for t in F1.tk if F[(F.tk == t)].groupby('tf').known.max().reindex(['15m', '1h']).notna().all() and abs(F[(F.tk == t) & (F.tf == '15m')].known.max() - F[(F.tk == t) & (F.tf == '1h')].known.max()) <= pd.Timedelta('1d')}
print(F1[['tk', 'tf', 'flip', 'entry_t', 'entry', 'exit_t', 'exit', 'last', 'atrp']].to_string(), flush=True)

# 3) 5m candles
B5 = dl(list(F1.tk), '5m', '15d')
BG, PANEL, GRID, T1, T2, MUT = '#080c16', '#0f1626', '#1b2438', '#f1f5f9', '#94a3b8', '#56627a'
BULL, BEAR, LVL = '#3b82f6', '#fb7185', '#a3e635'; SMAC = ['#e2e8f0', '#fcd34d', '#fb923c', '#c084fc']
cols = 3; rows = int(np.ceil(len(F1) / cols))
fig, axs = plt.subplots(rows, cols, figsize=(7.2 * cols, 4.3 * rows), facecolor=BG, dpi=110); axs = np.atleast_1d(axs).ravel()
fig.suptitle(f'Last {len(F1)} bull vector flips (15m / 1h) in high-ATRP S&P 500 names (top fifth, ATRP >= {cut:.1%}) {" with at least one full session since" if SETTLED else ""} - 5m candles, RTH - through the {LAST:%a %b %d} close',
             color=T1, fontsize=14, y=.995)
rows_out = []
for k, r in F1.iterrows():
    ax = axs[k]; ax.set_facecolor(PANEL); [s.set_color(GRID) for s in ax.spines.values()]; ax.tick_params(colors=MUT, labelsize=7); ax.grid(color=GRID, lw=.5, alpha=.7)
    b = B5.get(r.tk)
    if b is None: ax.set_title(f'{r.tk}: no 5m data', color=T2); continue
    b = b[(b.index.hour * 60 + b.index.minute >= 570) & (b.index.hour * 60 + b.index.minute < 960)]
    sma = {n: b.close.rolling(n).mean() for n in (20, 50, 100, 200)}
    days = sorted(set(b.index.normalize())); fd = r.flip.normalize(); prev = [d for d in days if d < fd]
    start = prev[-1] if prev else days[0]; X = b[b.index.normalize() >= start]
    if len(X) > 78 * 5: X = X[X.index.normalize() >= sorted(set(X.index.normalize()))[-5]]
    V = VEC[(r.tk, r.tf)].set_index('dt'); step = pd.Timedelta('15min') if r.tf == '15m' else pd.Timedelta('1h')
    known = pd.Series(V.reg.values, index=V.index + step); stopk = pd.Series(V.stop.values, index=V.index + step)
    rg = known.reindex(X.index + pd.Timedelta('5min'), method='ffill').values; st = stopk.reindex(X.index + pd.Timedelta('5min'), method='ffill').values
    n = len(X); x = np.arange(n); up = X.close.values >= X.open.values
    for i in range(n):
        c = BULL if rg[i] == 1 else BEAR
        ax.plot([i, i], [X.low.iat[i], X.high.iat[i]], color=c, lw=.7, zorder=3)
        ax.add_patch(plt.Rectangle((i - .35, min(X.open.iat[i], X.close.iat[i])), .7, max(abs(X.close.iat[i] - X.open.iat[i]), 1e-6), facecolor=c if up[i] else PANEL, edgecolor=c, lw=.5, zorder=4))
    ax.plot(x, np.where(rg == 1, st, np.nan), color=LVL, lw=1.3, zorder=5, drawstyle='steps-post', label=f'{r.tf} vector stop')
    for (nn, s), c in zip(sma.items(), SMAC): ax.plot(x, s.reindex(X.index).values, color=c, lw=.7, alpha=.75, zorder=2, label=f'SMA {nn}')
    def pos(ts):
        if ts is None or pd.isna(ts): return None
        j = X.index.searchsorted(ts); return j if j < n else None
    pe = pos(r.entry_t); px_ = pos(r.exit_t) if r.exit_t is not None else None
    if pe is not None: ax.scatter([pe], [r.entry], marker='^', s=70, color='#22c55e', zorder=7, edgecolor='white', lw=.6); ax.axvline(pe, color='#22c55e', lw=.6, ls=':', zorder=1)
    if px_ is not None and r.exit == r.exit: ax.scatter([px_], [r.exit], marker='v', s=70, color=BEAR, zorder=7, edgecolor='white', lw=.6)
    for d in sorted(set(X.index.normalize()))[1:]: ax.axvline(X.index.searchsorted(d) - .5, color=MUT, lw=.5, alpha=.5)
    tl = [X.index.searchsorted(d) for d in sorted(set(X.index.normalize()))]; ax.set_xticks(tl); ax.set_xticklabels([f'{d:%a %b %d}' for d in sorted(set(X.index.normalize()))], fontsize=7)
    ax.set_xlim(-1, n + 1)
    lo, hi = X.low.min(), X.high.max(); ax.set_ylim(lo - (hi - lo) * .05, hi + (hi - lo) * .12)
    closed = r.exit == r.exit; pxe = r.exit if closed else r.last; ret = pxe / r.entry - 1 if r.entry == r.entry else np.nan
    ratr = ret / r.atrp if ret == ret else np.nan
    status = f'exited {r.exit_t:%b %d %H:%M}' if closed else 'still bull'
    tag = ' (15m + 1h)' if r.tk in both else ''
    ax.set_title(f'{r.tk} {r.tf} flip {r.known:%a %b %d %H:%M}{tag}  |  ATRP {r.atrp:.1%}  |  {ret:+.1%} ({ratr:+.1f} ATR)  |  {status}', color=T1, fontsize=9.5, loc='left')
    rows_out.append(dict(tk=r.tk, tf=r.tf, flip_close=f'{r.known:%a %b %d %H:%M}', both=bool(tag), atrp=r.atrp, entry=r.entry, result=ret, atr=ratr, status=status))
    if k == 0: ax.legend(loc='upper left', fontsize=6.5, facecolor=PANEL, edgecolor=GRID, labelcolor=T2, ncol=5)
for j in range(len(F1), len(axs)): axs[j].set_visible(False)
fig.text(.5, .003, 'Blue candles = that timeframe\'s vector bull in force, red = not bull. Green triangle = entry (next bar open after the flip bar), red triangle = exit (next open after the bear flip on the same timeframe). Ungated (no options-ratio filter). Lime = vector stop.',
         color=T2, fontsize=9, ha='center')
plt.tight_layout(rect=(0, .012, 1, .985)); plt.savefig(OUT, facecolor=BG); print('saved', OUT)
pd.DataFrame(rows_out).to_csv(OUT.replace('.png', '.csv'), index=False)



def x5_trades(V, step, X):
    """15m/1h vector levels acted on with 5m closes (report 673): buy at the first 5m close above the last completed TF bar's bull trigger while that bar is not bull;
    if the TF bar then closes without flipping, sell at its close (failed break); once flipped, sell at the first 5m close below the last completed TF bar's stop."""
    starts = pd.DatetimeIndex(V.dt); ends = pd.DatetimeIndex(np.minimum((starts + step).values, (starts.normalize() + pd.Timedelta('16h')).values))
    r, trg, stp = V.reg.values, V.trig.values, V.stop.values; t5 = X.index; e5 = t5 + pd.Timedelta('5min'); c5 = X.close.values
    K = np.searchsorted(ends.values, t5.values, side='right') - 1; Cb = np.searchsorted(starts.values, t5.values, side='right') - 1
    out, pos = [], None
    for j in range(len(t5)):
        k, cb = K[j], Cb[j]
        if k < 1 or cb < 0: continue
        if pos is None and r[k] != 1 and c5[j] > trg[k]: pos = dict(t_in=e5[j], p_in=c5[j], bar=cb, conf=False)
        if pos is not None:
            if not pos['conf']:
                if e5[j] >= ends[pos['bar']]:
                    if r[pos['bar']] == 1: pos['conf'] = True
                    else: out.append(dict(pos, t_out=e5[j], p_out=c5[j], kind='failed')); pos = None
            elif r[k] == 1 and c5[j] < stp[k] and e5[j] > pos['t_in']: out.append(dict(pos, t_out=e5[j], p_out=c5[j], kind='stop')); pos = None
    if pos is not None: out.append(dict(pos, t_out=None, p_out=np.nan, kind='open'))
    return out

# ---------------------------------------------------------------- one picture per flip (Rey, Dec 9): flip date + vector timeframe in the title, the vector LEVEL drawn like the indicator
if SINGLE:
    import os; os.makedirs(SINGLE, exist_ok=True); paths = []
    for k, r in F1.iterrows():
        b = B5.get(r.tk)
        if b is None: continue
        b = b[(b.index.hour * 60 + b.index.minute >= 570) & (b.index.hour * 60 + b.index.minute < 960)]
        sma = {n: b.close.rolling(n).mean() for n in (20, 50, 100, 200)}
        days = sorted(set(b.index.normalize())); fd = r.flip.normalize(); prev = [d for d in days if d < fd]
        X = b[b.index.normalize() >= (prev[-1] if prev else days[0])]
        V = VEC[(r.tk, r.tf)].reset_index(drop=True); vt = V.dt.values
        ci = np.searchsorted(vt, X.index.values, side='right') - 1                 # the timeframe bar each 5m candle belongs to (as TradingView colours it)
        ok = ci >= 0; rg = np.where(ok, V.reg.values[np.clip(ci, 0, None)], 0); lvv = np.where(ok, V.lv.values[np.clip(ci, 0, None)], np.nan); trg = np.where(ok, V.trig.values[np.clip(ci, 0, None)], np.nan)
        n = len(X); x = np.arange(n); up = X.close.values >= X.open.values
        fig, (ax, av) = plt.subplots(2, 1, figsize=(13, 7.4), dpi=140, facecolor=BG, gridspec_kw=dict(height_ratios=[5, 1.1], hspace=.04))
        for a in (ax, av): a.set_facecolor(PANEL); [s_.set_color(GRID) for s_ in a.spines.values()]; a.tick_params(colors=MUT, labelsize=8); a.grid(color=GRID, lw=.5, alpha=.7)
        fb = (X.index >= r.flip) & (X.index < r.known)
        if fb.any(): ax.axvspan(np.where(fb)[0][0] - .5, np.where(fb)[0][-1] + .5, color='#22c55e', alpha=.13, zorder=1, lw=0)
        for i in range(n):
            c = BULL if rg[i] == 1 else BEAR
            ax.plot([i, i], [X.low.iat[i], X.high.iat[i]], color=c, lw=.8, zorder=3)
            ax.add_patch(plt.Rectangle((i - .36, min(X.open.iat[i], X.close.iat[i])), .72, max(abs(X.close.iat[i] - X.open.iat[i]), 1e-6), facecolor=c if up[i] else PANEL, edgecolor=c, lw=.6, zorder=4))
        ax.plot(x, np.where(rg == 1, lvv, np.nan), color=LVL, lw=2.0, drawstyle='steps-post', zorder=6, label=f'{r.tf} vector level (bull: floor)')
        ax.plot(x, np.where(rg != 1, lvv, np.nan), color=BEAR, lw=2.0, drawstyle='steps-post', zorder=6, label=f'{r.tf} vector level (bear: ceiling)')
        ax.plot(x, np.where(rg != 1, trg, np.nan), color=BEAR, lw=.9, ls='--', drawstyle='steps-post', zorder=6, label='bull-flip trigger (level + 0.35 ATR)')
        for (nn, s_), c in zip(sma.items(), SMAC): ax.plot(x, s_.reindex(X.index).values, color=c, lw=.7, alpha=.7, zorder=2, label=f'5m SMA {nn}')
        step_ = pd.Timedelta('15min') if r.tf == '15m' else pd.Timedelta('1h')
        tf_ = 'bar-close'
        pe_ = X.index.searchsorted(r.entry_t) - 1 if r.entry_t is not None and not pd.isna(r.entry_t) else None
        if pe_ is not None and 0 <= pe_ < n: ax.scatter([pe_], [r.entry], marker='^', s=120, facecolor='none', edgecolor='#86efac', lw=1.4, zorder=8, label=f'{r.tf}-close buy / sell (hollow)')
        closed = r.exit == r.exit
        if closed and r.exit_t is not None:
            px_ = X.index.searchsorted(r.exit_t) - 1
            if 0 <= px_ < n: ax.scatter([px_], [r.exit], marker='v', s=120, facecolor='none', edgecolor='#fda4af', lw=1.4, zorder=8)
        XT = x5_trades(V, step_, X); main5 = None
        for tr_ in XT:
            bi = X.index.searchsorted(tr_['t_in']) - 1
            if 0 <= bi < n: ax.scatter([bi], [tr_['p_in']], marker='^', s=95, color='#22c55e', edgecolor='white', lw=.7, zorder=9)
            if tr_['t_out'] is not None:
                so = X.index.searchsorted(tr_['t_out']) - 1
                if 0 <= so < n: ax.scatter([so], [tr_['p_out']], marker='v', s=95, color='#f43f5e' if tr_['kind'] == 'stop' else '#f59e0b', edgecolor='white', lw=.7, zorder=9)
            if tr_['t_in'] <= r.known and (main5 is None or tr_['t_in'] > main5['t_in']): main5 = tr_
        ax.scatter([], [], marker='^', s=60, color='#22c55e', edgecolor='white', label='5m-close buy'); ax.scatter([], [], marker='v', s=60, color='#f43f5e', edgecolor='white', label='5m-close sell (below stop)')
        ax.scatter([], [], marker='v', s=60, color='#f59e0b', edgecolor='white', label=f'{r.tf} closed without flipping (failed break)')
        av.bar(x, X.volume.values, color=np.where(rg == 1, BULL, BEAR), width=.8, alpha=.75)
        ds = sorted(set(X.index.normalize()))
        for d in ds[1:]:
            j = X.index.searchsorted(d) - .5; ax.axvline(j, color=MUT, lw=.6, alpha=.6); av.axvline(j, color=MUT, lw=.6, alpha=.6)
        tk_ = [i for i, t in enumerate(X.index) if t.minute == 30 and t.hour in (9, 11, 13)]
        av.set_xticks(tk_); av.set_xticklabels([f"{X.index[i]:%a %b %d}" if X.index[i].hour == 9 else f"{X.index[i]:%H:%M}" for i in tk_], fontsize=8, color=T2); ax.set_xticks(tk_); ax.set_xticklabels([])
        for a in (ax, av): a.set_xlim(-1, n + 1)
        lo, hi = X.low.min(), X.high.max(); ax.set_ylim(lo - (hi - lo) * .05, hi + (hi - lo) * .16)
        ret = (r.exit if closed else r.last) / r.entry - 1 if r.entry == r.entry else np.nan
        tfw = '15-minute' if r.tf == '15m' else '1-hour'
        both_ = ' (1h and 15m both flipped that day)' if r.tk in both else ''
        fig.suptitle(f'{r.tk}  |  {tfw} vector BULL FLIP  |  flip bar {r.flip:%a %b %d %Y %H:%M} ET (closed {r.known:%H:%M}){both_}', color=T1, fontsize=13.5, x=.06, ha='left', y=.975)
        if main5 is not None:
            r5 = ((main5['p_out'] if main5['t_out'] is not None else r.last) / main5['p_in'] - 1)
            s5 = f"5m close: bought {main5['t_in']:%a %H:%M} @ {main5['p_in']:.2f}, " + (f"sold {main5['t_out']:%a %b %d %H:%M} @ {main5['p_out']:.2f} ({r5:+.1%})" if main5['t_out'] is not None else f"still in ({r5:+.1%})")
        else: s5 = '5m close: no early entry'
        sb = f"{r.tf} close: bought {r.entry_t:%a %H:%M} @ {r.entry:.2f}, " + (f"sold {r.exit_t:%a %b %d %H:%M} @ {r.exit:.2f} ({ret:+.1%})" if closed else f"still in ({ret:+.1%})")
        ax.set_title(f"ATRP {r.atrp:.1%}  |  {s5}  |  {sb}", color=T2, fontsize=9.2, loc='left')
        ax.legend(loc='upper left', fontsize=7.5, facecolor=PANEL, edgecolor=GRID, labelcolor=T2, ncol=4)
        fig.text(.06, .012, f"Solid markers = acting on 5m closes through the {r.tf} trigger / stop; hollow = waiting for the {r.tf} close. Green band = {r.tf} flip bar. Stop = level - 0.35 ATR. No options-ratio gate.", color=MUT, fontsize=8)
        fig.subplots_adjust(left=.06, right=.985, top=.9, bottom=.07)
        pth = os.path.join(SINGLE, f"{k + 1:02d}_{r.tk}_{r.tf}_{r.flip:%Y%m%d_%H%M}.png"); fig.savefig(pth, facecolor=BG); plt.close(fig); paths.append(pth)
    print('\n'.join(paths))
