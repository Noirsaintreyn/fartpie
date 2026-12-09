"""Report 673 (declared in IDEOLOGY.md 673): 5m close vs 15m vs 1h vector, fills at bar closes (Rey Dec 9: buy at the flip, sell at the close below). Descriptive, ~60-day window."""
import sys, json, numpy as np, pandas as pd, warnings, yfinance as yf, statsmodels.api as sm
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
from vector_core import BREAK_ATR
ET = 'America/New_York'; C = 0.0003
SP = json.load(open('sp500_tickers.json')); SP = [t.replace('.', '-') for t in SP]

def dl(tks, interval, period):
    D = yf.download(tks, period=period, interval=interval, prepost=False, group_by='ticker', threads=True, progress=False, auto_adjust=False); out = {}
    for t in tks:
        try: q = D[t] if isinstance(D.columns, pd.MultiIndex) else D
        except KeyError: continue
        q = q.dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]
        if not len(q): continue
        if q.index.tz is not None: q.index = q.index.tz_convert(ET).tz_localize(None)
        out[t] = q[~q.index.duplicated()]
    return out
Dd = dl(SP, '1d', '6mo'); atrp = {}
for t, q in Dd.items():
    if len(q) < 30: continue
    tr = np.maximum(q.high - q.low, np.maximum((q.high - q.close.shift()).abs(), (q.low - q.close.shift()).abs())); atrp[t] = (tr.ewm(alpha=1 / 14, adjust=False).mean() / q.close).iloc[-1]
A = pd.Series(atrp).dropna(); HV = A[A >= A.quantile(.8)]
B5 = dl(list(HV.index), '5m', '60d'); print(f'universe {len(HV)} names, 5m data for {len(B5)}', flush=True)

def agg(q, rule, offset):
    g = q.groupby([q.index.normalize(), pd.Grouper(freq=rule, origin='start_day', offset=offset)])
    r = g.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum')).dropna()
    r.index = r.index.get_level_values(1); return r
def vec(b):
    reg, lv, atr, _ = run_state_machine(b[['open', 'high', 'low', 'close']].assign(datetime=b.index))
    return pd.DataFrame(dict(reg=np.asarray(reg), lv=np.asarray(lv), atr=np.asarray(atr), close=b.close.values, start=b.index), index=b.index)
def bar_end(starts, step):
    e = starts + step; cap = starts.normalize() + pd.Timedelta('16h'); return pd.DatetimeIndex(np.minimum(e.values, cap.values))

def tf_close_trades(V, step):
    """buy at the flip-bar close, sell at the close of the bar that closes below the stop (= the bear flip bar)"""
    r = V.reg.values; ends = bar_end(V.index, step); out = []; nopen = 0
    for i in np.where((r[1:] == 1) & (r[:-1] != 1))[0] + 1:
        if i < 100: continue
        x = next((j for j in range(i + 1, len(V)) if r[j] != 1), None)
        if x is None: nopen += 1; out.append(dict(t_in=ends[i], p_in=V.close.iat[i], t_out=ends[-1], p_out=V.close.iat[-1], kind='open')); continue
        out.append(dict(t_in=ends[i], p_in=V.close.iat[i], t_out=ends[x], p_out=V.close.iat[x], kind='flip'))
    return out, nopen

def x5_trades(V, step, b5):
    """TF vector levels acted on with 5m closes (see declaration)."""
    ends = bar_end(V.index, step); r, lv, at = V.reg.values, V.lv.values, V.atr.values
    t5 = b5.index; e5 = t5 + pd.Timedelta('5min'); c5 = b5.close.values
    K = np.searchsorted(ends.values, t5.values, side='right') - 1           # last TF bar completed by the START of this 5m bar
    Cb = np.searchsorted(V.index.values, t5.values, side='right') - 1        # TF bar containing this 5m bar
    out = []; pos = None; nopen = 0
    for j in range(len(t5)):
        k, cbar = K[j], Cb[j]
        if k < 100 or cbar < 0: continue
        if pos is None:
            if r[k] != 1 and c5[j] > lv[k] + BREAK_ATR * at[k]:
                pos = dict(t_in=e5[j], p_in=c5[j], bar=cbar, conf=False)
        if pos is not None:
            if not pos['conf']:
                if e5[j] >= ends[pos['bar']]:                                 # the TF bar we entered in has just closed
                    if r[pos['bar']] == 1: pos['conf'] = True
                    else: out.append(dict(t_in=pos['t_in'], p_in=pos['p_in'], t_out=e5[j], p_out=c5[j], kind='failed')); pos = None
            elif r[k] == 1 and c5[j] < lv[k] - BREAK_ATR * at[k] and e5[j] > pos['t_in']:
                out.append(dict(t_in=pos['t_in'], p_in=pos['p_in'], t_out=e5[j], p_out=c5[j], kind='flip')); pos = None
    if pos is not None: nopen += 1; out.append(dict(t_in=pos['t_in'], p_in=pos['p_in'], t_out=e5[-1], p_out=c5[-1], kind='open'))
    return out, nopen

rows = []; opens = {}
for tk, b in B5.items():
    b = b[(b.index.hour * 60 + b.index.minute >= 570) & (b.index.hour * 60 + b.index.minute < 960)]
    if len(b) < 2000: continue
    V5, V15, V60 = vec(b), vec(agg(b, '15min', '0min')), vec(agg(b, '1h', '9h30min'))
    for name, (tr, no) in (('V5', tf_close_trades(V5, pd.Timedelta('5min'))), ('V15', tf_close_trades(V15, pd.Timedelta('15min'))), ('V60', tf_close_trades(V60, pd.Timedelta('1h'))),
                           ('V15x5', x5_trades(V15, pd.Timedelta('15min'), b)), ('V60x5', x5_trades(V60, pd.Timedelta('1h'), b))):
        opens[name] = opens.get(name, 0) + no
        for d in tr: d.update(tk=tk, rule=name, atrp=HV[tk]); rows.append(d)
T = pd.DataFrame(rows); START = pd.Timestamp('2026-10-07'); T = T[T.t_in >= START].copy(); T['net'] = T.p_out / T.p_in - 1 - 2 * C; T['hold_h'] = (T.t_out - T.t_in).dt.total_seconds() / 3600; T['day'] = T.t_in.dt.normalize()
first, last = T.t_in.min(), T.t_in.max(); mid = first + (last - first) / 2; T['half'] = np.where(T.t_in < mid, 'H1', 'H2')
weeks = (last - first).days / 7; names = T.tk.nunique()
T.to_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/e673.pkl')
print(f'window {first:%Y-%m-%d} .. {last:%Y-%m-%d} ({weeks:.1f} weeks), {names} names; open trades marked at the last close: ' + str(T[T.kind == 'open'].groupby('rule').size().to_dict()) + '; 3bp/side')
bh = []
for tk, b in B5.items():
    b = b[(b.index >= START) & (b.index.hour * 60 + b.index.minute >= 570) & (b.index.hour * 60 + b.index.minute < 960)]
    if len(b): bh.append(b.close.iat[-1] / b.open.iat[0] - 1)
print(f'reference: equal-weight buy-and-hold of the {len(bh)} names {START:%b %d} -> last close: mean {np.mean(bh) * 100:+.1f}% median {np.median(bh) * 100:+.1f}%; share of names up {np.mean(np.array(bh) > 0):.0%}')
print('\n=== per rule (completed trades)')
tot = T.groupby(['rule', 'tk']).net.sum().unstack(0)
for rule in ('V5', 'V15', 'V60', 'V15x5', 'V60x5'):
    z = T[T.rule == rule]
    fail = f" | failed-break exits {np.mean(z.kind == 'failed'):.0%}" if rule.endswith('x5') else ''
    zo = z[z.kind == 'open']; zc = z[z.kind != 'open']
    print(f"  {rule:6s} [still open {len(zo)}: mean {zo.net.mean() * 100:+.2f}%; completed {len(zc)}: mean {zc.net.mean() * 100:+.3f}%]")
    print(f"  {rule:6s} trades {len(z):5d} ({len(z) / names / weeks:.1f}/name/wk) win {np.mean(z.net > 0):.0%} mean {z.net.mean() * 100:+.3f}% median {z.net.median() * 100:+.3f}% hold {z.hold_h.median():.1f}h (mean {z.hold_h.mean():.1f}h) worst {z.net.min() * 100:+.1f}% best {z.net.max() * 100:+.1f}% | total per name {tot[rule].mean() * 100:+.1f}% (median {tot[rule].median() * 100:+.1f}%) | halves mean/trade " + ' '.join(f"{h} {z[z.half == h].net.mean() * 100:+.3f}%" for h in ('H1', 'H2')) + fail)
print('\n=== paired comparisons: total net % per name over the window (t across names; names are correlated, so t is optimistic) and per-trade means (day-clustered t)')
def pt(a, b):
    d = (tot[a] - tot[b]).dropna(); return d.mean() * 100, d.mean() / (d.std() / np.sqrt(len(d)))
def tt(a, b):
    z = T[T.rule.isin([a, b])]; g = (z.rule == a).astype(float); m = sm.OLS(z.net.values, sm.add_constant(g.values)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z.day)[0]}); return m.params[1] * 100, m.tvalues[1]
for a, b in (('V15x5', 'V15'), ('V60x5', 'V60'), ('V5', 'V15'), ('V5', 'V60'), ('V15', 'V60'), ('V15x5', 'V60x5')):
    d, t = pt(a, b); d2, t2 = tt(a, b)
    h = ' '.join(f"{hh} {(T[(T.half == hh) & (T.rule == a)].groupby('tk').net.sum() - T[(T.half == hh) & (T.rule == b)].groupby('tk').net.sum()).mean() * 100:+.1f}%" for hh in ('H1', 'H2'))
    print(f"  {a:6s} - {b:6s}: total/name {d:+.1f}% [t {t:+.1f}] | per trade {d2:+.3f}% [t {t2:+.1f}] | halves total/name {h} | names ahead {np.mean((tot[a] - tot[b]).dropna() > 0):.0%}")
spy = Dd.get('SPY')
