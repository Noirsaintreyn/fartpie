"""Report 676 (declared in IDEOLOGY.md 676): 5m CHoCH as confirmation / earlier entry for 15m and 1h vector flips. Descriptive, 9-week window."""
import sys, json, numpy as np, pandas as pd, warnings, yfinance as yf, statsmodels.api as sm
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
from vector_core import BREAK_ATR
ET = 'America/New_York'; C = 0.0003; START = pd.Timestamp('2026-10-07'); K = 3
SP = [t.replace('.', '-') for t in json.load(open('sp500_tickers.json'))]
def dl(tks, interval, period):
    D = yf.download(tks, period=period, interval=interval, prepost=False, group_by='ticker', threads=True, progress=False, auto_adjust=False); out = {}
    for t in tks:
        try:
            q = (D[t] if isinstance(D.columns, pd.MultiIndex) else D).dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]
            if q.index.tz is not None: q.index = q.index.tz_convert(ET).tz_localize(None)
            out[t] = q[~q.index.duplicated()]
        except Exception: pass
    return out
Dd = dl(SP, '1d', '6mo'); A = {}
for t, q in Dd.items():
    q = q[q.index < pd.Timestamp('2026-12-09')]
    if len(q) < 30: continue
    tr = np.maximum(q.high - q.low, np.maximum((q.high - q.close.shift()).abs(), (q.low - q.close.shift()).abs())); A[t] = (tr.ewm(alpha=1 / 14, adjust=False).mean() / q.close).iat[-1]
A = pd.Series(A).dropna(); HV = list(A[A >= A.quantile(.8)].index)
B5 = dl(HV, '5m', '60d'); print(f'universe {len(HV)}, 5m data {len(B5)}', flush=True)
def agg(q, rule, offset):
    g = q.groupby([q.index.normalize(), pd.Grouper(freq=rule, origin='start_day', offset=offset)])
    r = g.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum')).dropna(); r.index = r.index.get_level_values(1); return r
def vec(b):
    reg, lv, atr, _ = run_state_machine(b[['open', 'high', 'low', 'close']].assign(datetime=b.index))
    return pd.DataFrame(dict(reg=np.asarray(reg), lv=np.asarray(lv), atr=np.asarray(atr), close=b.close.values), index=b.index)
def ends(idx, step): return pd.DatetimeIndex(np.minimum((idx + step).values, (idx.normalize() + pd.Timedelta('16h')).values))
def choch(b):
    """bullish CHoCH flags on 5m bars: close above the last CONFIRMED swing high, when that swing high was lower than the one before it."""
    h = b.high.values; c = b.close.values; n = len(b); out = np.zeros(n, bool); sh = []; last_used = None
    for i in range(n):
        j = i - K                                                                  # fractal at j is confirmed at bar i
        if j >= K and h[j] == h[j - K:j + K + 1].max() and (h[j] > h[j - K:j].max()): sh.append((j, h[j]))
        if len(sh) >= 2 and sh[-1][1] < sh[-2][1] and c[i] > sh[-1][1] and last_used != sh[-1][0] and i > sh[-1][0]:
            out[i] = True; last_used = sh[-1][0]                                   # one signal per broken swing high
    return out
rows, p2 = [], []
for tk, b in B5.items():
    b = b[(b.index.hour * 60 + b.index.minute >= 570) & (b.index.hour * 60 + b.index.minute < 960)]
    if len(b) < 2000: continue
    ch = choch(b); cht = b.index[ch] + pd.Timedelta('5min')                        # signal = that 5m bar's close
    for tf, bars, step in (('15m', agg(b, '15min', '0min'), pd.Timedelta('15min')), ('1h', agg(b, '1h', '9h30min'), pd.Timedelta('1h'))):
        V = vec(bars); r = V.reg.values; E = ends(V.index, step); last_c = V.close.iat[-1]
        # P1: bar-close flips with / without a 5m CHoCH inside the flip bar or the bar before it
        for i in np.where((r[1:] == 1) & (r[:-1] != 1))[0] + 1:
            if i < 100 or E[i] < START: continue
            x = next((j for j in range(i + 1, len(V)) if r[j] != 1), None)
            px = V.close.iat[x] if x is not None else last_c; lo = V.index[i - 1]
            has = bool(((cht > lo) & (cht <= E[i])).any())
            rows.append(dict(tk=tk, tf=tf, t=E[i], net=px / V.close.iat[i] - 1 - 2 * C, CH=has))
        # P2: entries at 5m closes while the tf vector is bear: trigger = CHoCH (CH) or vector trigger (VX, the fast_watch / 673 rule)
        t5 = b.index; e5 = t5 + pd.Timedelta('5min'); c5 = b.close.values
        Kx = np.searchsorted(E.values, t5.values, side='right') - 1; Cb = np.searchsorted(V.index.values, t5.values, side='right') - 1
        trg = V.lv.values + BREAK_ATR * V.atr.values; stp = V.lv.values - BREAK_ATR * V.atr.values
        for rule in ('CH', 'VX'):
            pos = None
            for j in range(len(t5)):
                k, cb = Kx[j], Cb[j]
                if k < 100 or cb < 0: continue
                late = e5[j].hour * 60 + e5[j].minute >= 840
                if pos is None and r[k] != 1 and E[cb] > e5[j] and not late and e5[j] >= START and ((rule == 'CH' and ch[j]) or (rule == 'VX' and c5[j] > trg[k])):
                    pos = dict(t_in=e5[j], p_in=c5[j], bar=cb, conf=False)
                if pos is not None:
                    if not pos['conf']:
                        if e5[j] >= E[pos['bar']]:
                            if r[pos['bar']] == 1: pos['conf'] = True
                            else: p2.append(dict(tk=tk, tf=tf, rule=rule, t=pos['t_in'], net=c5[j] / pos['p_in'] - 1 - 2 * C, kind='failed')); pos = None
                    elif r[k] == 1 and c5[j] < stp[k] and e5[j] > pos['t_in']:
                        p2.append(dict(tk=tk, tf=tf, rule=rule, t=pos['t_in'], net=c5[j] / pos['p_in'] - 1 - 2 * C, kind='stop')); pos = None
            if pos is not None: p2.append(dict(tk=tk, tf=tf, rule=rule, t=pos['t_in'], net=c5[-1] / pos['p_in'] - 1 - 2 * C, kind='open'))
F = pd.DataFrame(rows); P = pd.DataFrame(p2); mid = START + (F.t.max() - START) / 2
for D in (F, P): D['half'] = np.where(D.t < mid, 'H1', 'H2'); D['day'] = D.t.dt.normalize()
def tdiff(z, g):
    m = sm.OLS(z.net.values, sm.add_constant(g.astype(float).values)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z.day)[0]}); return m.params[1] * 100, m.tvalues[1]
print(f'window {START:%b %d} -> {F.t.max():%b %d}; CHoCH rule: 5m fractals k={K}, close above the last swing high after a lower high')
print('\n=== P1 confirmation: bar-close vector flips with a 5m CHoCH in the flip bar or the bar before vs without (net % per trade, open marked at last close)')
for tf in ('15m', '1h'):
    z = F[F.tf == tf]; a, b_ = z[z.CH], z[~z.CH]; d, t = tdiff(z, z.CH)
    print(f"  {tf}: with CHoCH n {len(a)} ({len(a) / len(z):.0%}) win {np.mean(a.net > 0):.0%} mean {a.net.mean() * 100:+.2f}% median {a.net.median() * 100:+.2f}% | without n {len(b_)} win {np.mean(b_.net > 0):.0%} mean {b_.net.mean() * 100:+.2f}% | diff {d:+.2f}pp [t {t:+.1f}] | halves " +
          ' '.join(f"{h} {z[(z.half == h) & z.CH].net.mean() * 100 - z[(z.half == h) & ~z.CH].net.mean() * 100:+.2f}pp" for h in ('H1', 'H2')))
print('\n=== P2 earlier entry: 5m CHoCH close (CH) vs 5m close above the vector trigger (VX = fast_watch rule), both keep only if the tf bar flips, sell on a 5m close below the stop')
for tf in ('15m', '1h'):
    z = P[P.tf == tf]; tot = z.groupby(['rule', 'tk']).net.sum().unstack(0)
    for rule in ('CH', 'VX'):
        y = z[z.rule == rule]
        print(f"  {tf} {rule}: trades {len(y)} win {np.mean(y.net > 0):.0%} mean {y.net.mean() * 100:+.2f}% median {y.net.median() * 100:+.2f}% failed breaks {np.mean(y.kind == 'failed'):.0%} | total per name {tot[rule].mean() * 100:+.1f}% | halves " +
              ' '.join(f"{h} {y[y.half == h].net.mean() * 100:+.2f}%" for h in ('H1', 'H2')))
    d = (tot['CH'] - tot['VX']).dropna(); print(f"  {tf} CH minus VX total per name {d.mean() * 100:+.1f}% [t {d.mean() / (d.std() / np.sqrt(len(d))):+.1f}], names ahead {np.mean(d > 0):.0%}")
F.to_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/e676f.pkl'); P.to_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/e676p.pkl')
