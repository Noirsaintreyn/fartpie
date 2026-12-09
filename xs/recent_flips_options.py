"""15m / 1h bull vector flips labelled with options + vol state, drawn on 5m candles (Rey, Dec 9 2026: "negative gamma and pcv or whatever worked
and maybe vanna or vex with har, high vol / high atrp, show the charts w 5m candles").
Window: the only stretch where 5m candles (Yahoo, ~60 days) and options data overlap: Sep 15 -> each name's last greeks day (Oct 9-21 2026).
Names: the 18 with live_data/greeks_daily.parquet through Oct 2026. PCV (put/call volume) and real net GEX end 2025-12-30, so they cannot label these flips.
Labels (prior session, point in time): GAMMA = chain-proxy gamma_net own-252d percentile (NEG <= .33, report 431 proxy; the neg-gamma model of 426-442),
VANNA = vanna_net own-252d percentile (LO <= .33, report 422 lead), HAR = frozen 669 HAR forecast of tomorrow's daily vol vs the 22-day mean (relief = forecast below,
report 429/432), daily ATRP. Vector on premarket + RTH 15m bars (like #large-cap and fast_watch); fills Rey's way: buy at the flip-bar close, sell at the close below the stop;
solid markers = acting on 5m closes (report 673). Usage: python3 xs/recent_flips_options.py OUTDIR [N]"""
import sys, json, os, numpy as np, pandas as pd, warnings, yfinance as yf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
from vector_core import BREAK_ATR
OUT = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 15; os.makedirs(OUT, exist_ok=True)
ET = 'America/New_York'; MAIN = '/home/claude/wt_main/'
HC = json.load(open('xs/HOLDOUT_669_frozen.json'))['har_coef']
G = pd.read_parquet(MAIN + 'live_data/greeks_daily.parquet'); G['d'] = pd.to_datetime(G.d)
last = G.groupby('tk').d.max(); NAMES = [t for t in last.index if last[t] >= pd.Timestamp('2026-10-01') and t not in ('QQQ', 'SPY', 'IWM')]
def pct(s):
    return s.rolling(252, min_periods=60).apply(lambda w: (w[:-1] < w[-1]).mean() + 0.5 * (w[:-1] == w[-1]).mean(), raw=True)
FEAT = {}
for tk in NAMES:
    g = G[G.tk == tk].set_index('d').sort_index(); FEAT[tk] = pd.DataFrame(dict(gp=pct(g.gamma_net), vp=pct(g.vanna_net)))

def dl(tks, interval, period, prepost):
    D = yf.download(tks, period=period, interval=interval, prepost=prepost, group_by='ticker', threads=True, progress=False, auto_adjust=False); out = {}
    for t in tks:
        try:
            q = (D[t] if isinstance(D.columns, pd.MultiIndex) else D).dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]
            if q.index.tz is not None: q.index = q.index.tz_convert(ET).tz_localize(None)
            out[t] = q[~q.index.duplicated()]
        except Exception: pass
    return out
Dd = dl(NAMES, '1d', '2y', False); B15 = dl(NAMES, '15m', '60d', True); B5 = dl(NAMES, '5m', '60d', False)
DAILY = {}
for tk, q in Dd.items():
    tr = np.maximum(q.high - q.low, np.maximum((q.high - q.close.shift()).abs(), (q.low - q.close.shift()).abs())); atrp = tr.ewm(alpha=1 / 14, adjust=False).mean() / q.close
    gk = (0.5 * np.log(q.high / q.low) ** 2 - (2 * np.log(2) - 1) * np.log(q.close / q.open) ** 2).clip(lower=1e-8); gv = np.sqrt(gk)
    harf = np.exp(HC['const'] + HC['d1'] * np.log(gv) + HC['w5'] * np.log(np.sqrt(gk.rolling(5).mean())) + HC['m22'] * np.log(np.sqrt(gk.rolling(22).mean())))
    DAILY[tk] = pd.DataFrame(dict(atrp=atrp, harf=harf, gk22=np.sqrt(gk.rolling(22).mean())))
def lab(tk, day):
    """prior-session labels for a flip on `day`"""
    f = FEAT[tk][FEAT[tk].index < day]; d = DAILY[tk][DAILY[tk].index < day]
    if not len(f) or not len(d) or (day - f.index[-1]).days > 6: return None
    gp, vp = f.gp.iat[-1], f.vp.iat[-1]; harf, g22, atrp = d.harf.iat[-1], d.gk22.iat[-1], d.atrp.iat[-1]
    return dict(gp=gp, vp=vp, NEG=gp <= 1 / 3, VLO=vp <= 1 / 3, RELIEF=harf < g22, har=harf / g22, atrp=atrp)

def sess(q):
    m = q.index.hour * 60 + q.index.minute; return q[(m >= 240) & (m < 960) & (q.index.dayofweek < 5)]
def to_1h(q):
    return q.resample('1h', origin='start_day', offset='9h30min', label='left', closed='left').agg(dict(open='first', high='max', low='min', close='last', volume='sum')).dropna(subset=['close'])
def vec(b):
    reg, lv, atr, _ = run_state_machine(b[['open', 'high', 'low', 'close']].assign(datetime=b.index))
    V = pd.DataFrame(dict(dt=b.index, open=b.open.values, close=b.close.values, reg=np.asarray(reg), lv=np.asarray(lv))); V['trig'] = V.lv + BREAK_ATR * np.asarray(atr); V['stop'] = V.lv - BREAK_ATR * np.asarray(atr); return V
STEP = {'15m': pd.Timedelta('15min'), '1h': pd.Timedelta('1h')}
def ends(V, tf): return pd.DatetimeIndex(np.minimum((pd.DatetimeIndex(V.dt) + STEP[tf]).values, (pd.DatetimeIndex(V.dt).normalize() + pd.Timedelta('16h')).values))
FL, VEC = [], {}
for tk, q in B15.items():
    q = sess(q)
    if len(q) < 400 or tk not in FEAT or tk not in DAILY: continue
    for tf, bars in (('15m', q), ('1h', to_1h(q))):
        V = vec(bars); VEC[(tk, tf)] = V; r = V.reg.values; E = ends(V, tf)
        for i in np.where((r[1:] == 1) & (r[:-1] != 1))[0] + 1:
            t = V.dt.iat[i]; mm = t.hour * 60 + t.minute
            if i < 100 or t < pd.Timestamp('2026-09-16') or not (570 <= mm < 960) or (E[i].hour * 60 + E[i].minute) > 960: continue   # RTH flip bars only (alerts fire 09:35-16:00)
            L = lab(tk, t.normalize())
            if L is None: continue
            x = next((j for j in range(i + 1, len(V)) if r[j] != 1), None)
            FL.append(dict(tk=tk, tf=tf, flip=t, known=E[i], entry=V.close.iat[i], exit_t=E[x] if x is not None else None, exit=V.close.iat[x] if x is not None else np.nan, last=V.close.iat[-1], **L))
F = pd.DataFrame(FL); F['ret'] = np.where(F.exit.notna(), F.exit, F['last']) / F.entry - 1; F['pm'] = (F.known.dt.hour * 60 + F.known.dt.minute) > 840
print(f'flips with labels: {len(F)} ({F.tk.nunique()} names, {F.flip.min():%b %d} -> {F.flip.max():%b %d}); median daily ATRP {F.atrp.median():.1%}')
def row(z, lab_):
    return f"  {lab_:34s} n {len(z):4d}  win {np.mean(z.ret > 0):4.0%}  mean {z.ret.mean() * 100:+.2f}%  median {z.ret.median() * 100:+.2f}%"
print('Bar-close fills (flip close -> close below the stop; open trades marked at the last close), Sep 16 - Oct 2026, descriptive only:')
hv = F.atrp >= F.atrp.median()
for lab_, m in (('all', F.index == F.index), ('NEG gamma (proxy)', F.NEG), ('not NEG', ~F.NEG), ('vanna LO', F.VLO), ('HAR relief', F.RELIEF), ('HAR expansion', ~F.RELIEF),
                ('NEG & vanna LO', F.NEG & F.VLO), ('NEG & HAR relief', F.NEG & F.RELIEF), ('high ATRP (top half)', hv), ('high ATRP & NEG', hv & F.NEG), ('before 14:00', ~F.pm), ('before 14:00 & NEG', ~F.pm & F.NEG)):
    print(row(F[m], lab_))
F.to_pickle(os.path.join(OUT, 'flips_options.pkl'))

# charts: NEG-gamma flips first (the model that held up through 2022), most recent first, one per name per day, before 14:00 (live rule)
S = F[~F.pm].copy(); S['score'] = S.NEG.astype(int) * 4 + S.VLO.astype(int) * 2 + S.RELIEF.astype(int) + (S.atrp >= F.atrp.median()).astype(int)
S = S.sort_values(['NEG', 'known'], ascending=[False, False]); S['day'] = S.flip.dt.normalize(); S = S.drop_duplicates(['tk', 'day']).head(N).reset_index(drop=True)
BG, PANEL, GRID, T1, T2, MUT = '#080c16', '#0f1626', '#1b2438', '#f1f5f9', '#94a3b8', '#56627a'; BULL, BEAR, LVL = '#3b82f6', '#fb7185', '#a3e635'
def x5(V, tf, X):
    st_ = pd.DatetimeIndex(V.dt); en = ends(V, tf); r, trg, stp = V.reg.values, V.trig.values, V.stop.values; t5 = X.index; e5 = t5 + pd.Timedelta('5min'); c5 = X.close.values
    K = np.searchsorted(en.values, t5.values, side='right') - 1; Cb = np.searchsorted(st_.values, t5.values, side='right') - 1; out, pos = [], None
    for j in range(len(t5)):
        k, cb = K[j], Cb[j]
        if k < 1 or cb < 0: continue
        if pos is None and r[k] != 1 and c5[j] > trg[k] and en[cb] > e5[j] and (e5[j].hour * 60 + e5[j].minute) < 840: pos = dict(t_in=e5[j], p_in=c5[j], bar=cb, conf=False)
        elif pos is None and r[k] != 1 and c5[j] > trg[k] and en[cb] <= e5[j] and r[cb] == 1 and (e5[j].hour * 60 + e5[j].minute) < 840: pos = dict(t_in=e5[j], p_in=c5[j], bar=cb, conf=True)
        if pos is not None:
            if not pos['conf']:
                if e5[j] >= en[pos['bar']]:
                    if r[pos['bar']] == 1: pos['conf'] = True
                    else: out.append(dict(pos, t_out=e5[j], p_out=c5[j], kind='failed')); pos = None
            elif r[k] == 1 and c5[j] < stp[k] and e5[j] > pos['t_in']: out.append(dict(pos, t_out=e5[j], p_out=c5[j], kind='stop')); pos = None
    if pos is not None: out.append(dict(pos, t_out=None, p_out=np.nan, kind='open'))
    return out
paths = []
for k, r in S.iterrows():
    b = B5.get(r.tk)
    if b is None: continue
    b = b[(b.index.hour * 60 + b.index.minute >= 570) & (b.index.hour * 60 + b.index.minute < 960)]
    days = sorted(set(b.index.normalize())); fd = r.flip.normalize(); i0 = max(0, days.index(fd) - 1) if fd in days else 0
    X = b[b.index.normalize().isin(days[i0:i0 + 4])]; n = len(X)
    if n < 20: continue
    V = VEC[(r.tk, r.tf)]; ci = np.searchsorted(V.dt.values, X.index.values, side='right') - 1; ok = ci >= 0
    rg = np.where(ok, V.reg.values[np.clip(ci, 0, None)], 0); lv = np.where(ok, V.lv.values[np.clip(ci, 0, None)], np.nan); tg = np.where(ok, V.trig.values[np.clip(ci, 0, None)], np.nan)
    fig, ax = plt.subplots(figsize=(13, 6.6), dpi=140, facecolor=BG); ax.set_facecolor(PANEL); [s.set_color(GRID) for s in ax.spines.values()]; ax.tick_params(colors=MUT, labelsize=8); ax.grid(color=GRID, lw=.5, alpha=.7)
    fb = (X.index >= r.flip) & (X.index < r.known)
    if fb.any(): ax.axvspan(np.where(fb)[0][0] - .5, np.where(fb)[0][-1] + .5, color='#22c55e', alpha=.13, lw=0)
    up = X.close.values >= X.open.values
    for i in range(n):
        c = BULL if rg[i] == 1 else BEAR
        ax.plot([i, i], [X.low.iat[i], X.high.iat[i]], color=c, lw=.8, zorder=3); ax.add_patch(plt.Rectangle((i - .36, min(X.open.iat[i], X.close.iat[i])), .72, max(abs(X.close.iat[i] - X.open.iat[i]), 1e-6), facecolor=c if up[i] else PANEL, edgecolor=c, lw=.6, zorder=4))
    x = np.arange(n)
    ax.plot(x, np.where(rg == 1, lv, np.nan), color=LVL, lw=2, drawstyle='steps-post', zorder=6, label=f'{r.tf} vector level (floor)')
    ax.plot(x, np.where(rg != 1, lv, np.nan), color=BEAR, lw=2, drawstyle='steps-post', zorder=6, label=f'{r.tf} vector level (ceiling)')
    ax.plot(x, np.where(rg != 1, tg, np.nan), color=BEAR, lw=.9, ls='--', drawstyle='steps-post', zorder=6, label='bull trigger')
    pi = X.index.searchsorted(r.known) - 1
    if 0 <= pi < n: ax.scatter([pi], [r.entry], marker='^', s=120, facecolor='none', edgecolor='#86efac', lw=1.4, zorder=8, label=f'{r.tf}-close buy / sell (hollow)')
    if r.exit_t is not None and r.exit == r.exit and r.exit_t <= X.index[-1] + pd.Timedelta('5min'):      # only if the sell is inside the drawn window (the title says when it happened)
        po = X.index.searchsorted(r.exit_t) - 1
        if 0 <= po < n: ax.scatter([po], [r.exit], marker='v', s=120, facecolor='none', edgecolor='#fda4af', lw=1.4, zorder=8)
    for t_ in x5(V, r.tf, X):
        bi = X.index.searchsorted(t_['t_in']) - 1
        if 0 <= bi < n: ax.scatter([bi], [t_['p_in']], marker='^', s=95, color='#22c55e', edgecolor='white', lw=.7, zorder=9)
        if t_['t_out'] is not None:
            so = X.index.searchsorted(t_['t_out']) - 1
            if 0 <= so < n: ax.scatter([so], [t_['p_out']], marker='v', s=95, color='#f43f5e' if t_['kind'] == 'stop' else '#f59e0b', edgecolor='white', lw=.7, zorder=9)
    ax.scatter([], [], marker='^', color='#22c55e', edgecolor='white', label='5m-close buy'); ax.scatter([], [], marker='v', color='#f43f5e', edgecolor='white', label='5m-close sell'); ax.scatter([], [], marker='v', color='#f59e0b', edgecolor='white', label='failed break')
    ds = sorted(set(X.index.normalize()))
    for d in ds[1:]: ax.axvline(X.index.searchsorted(d) - .5, color=MUT, lw=.6, alpha=.6)
    tl = [i for i, t in enumerate(X.index) if t.minute == 30 and t.hour in (9, 11, 13)]; ax.set_xticks(tl); ax.set_xticklabels([f"{X.index[i]:%a %b %d}" if X.index[i].hour == 9 else f"{X.index[i]:%H:%M}" for i in tl], fontsize=8, color=T2)
    lo, hi = X.low.min(), X.high.max(); ax.set_ylim(lo - (hi - lo) * .05, hi + (hi - lo) * .16); ax.set_xlim(-1, n + 1)
    tags = ' · '.join([f"gamma {'NEG' if r.NEG else 'not neg'} ({r.gp:.2f})", f"vanna {'LO' if r.VLO else 'not low'} ({r.vp:.2f})", f"HAR {'relief' if r.RELIEF else 'expansion'} ({r.har:.2f})", f'daily ATRP {r.atrp:.1%}'])
    res = f"{r.tf} close: bought {r.entry:.2f}, " + (f"sold {r.exit_t:%a %b %d %H:%M} @ {r.exit:.2f} ({r.ret:+.1%})" if r.exit_t is not None else f"still in ({r.ret:+.1%})")
    fig.suptitle(f"{r.tk}  |  {'15-minute' if r.tf == '15m' else '1-hour'} vector BULL FLIP  |  flip bar {r.flip:%a %b %d %Y %H:%M} ET (closed {r.known:%H:%M})", color=T1, fontsize=13.5, x=.06, ha='left', y=.975)
    ax.set_title(f'{tags}\n{res}', color=T2, fontsize=9.3, loc='left')
    ax.legend(loc='upper left', fontsize=7.2, facecolor=PANEL, edgecolor=GRID, labelcolor=T2, ncol=4)
    fig.text(.06, .012, 'Options labels from the prior session (chain-proxy gamma / vanna, own 252-day percentile; NEG / LO = bottom third). Vector on premarket + regular 15m bars. 5m candles, regular hours.', color=MUT, fontsize=8)
    fig.subplots_adjust(left=.06, right=.985, top=.86, bottom=.08)
    p = os.path.join(OUT, f"{k + 1:02d}_{r.tk}_{r.tf}_{r.flip:%Y%m%d_%H%M}.png"); fig.savefig(p, facecolor=BG); plt.close(fig); paths.append(p)
print('\n'.join(paths))
