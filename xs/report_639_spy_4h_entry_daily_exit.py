"""Report 639 (Dec 5 2026, Rey: 'try daily exits, 4h entry on SPY alone'). DECLARED BEFORE RESULTS.
SPY only, RTH bars from the 15m cache (4h = 9:30-13:30 and 13:30-16:00; 1D). Vector = vector_pine.run_state_machine on each timeframe. One long position at a time (no pyramiding), entry at the open of the bar after a 4h bull flip close, cost 3bp round trip, vector exits only (no stops, no time exits). Open trade at data end dropped.
Variants: A) 4h entry / 4h vector exit (reg4h != 1 at a 4h close, exit next 4h open). B) 4h entry, DAILY exit (exit next open after first daily close with reg1d != 1; if the daily is already non-bull at entry that exit fires at that day's close, so those trades last one session). C) 4h entry only when the daily is bull at the flip (last completed daily bar reg==1) and DAILY exit (trend-aligned entry, daily exit). D) daily entry / daily exit (daily bull flip close, next open; reference). E) buy and hold SPY from the first signal date (reference).
Hypothesis: the 4h flip gives a timelier entry than the daily and the daily vector gives a more patient exit, so C should keep most of D's trend capture with earlier entries and A's whipsaw removed; B shows the cost of entering against a bear daily. Report per variant: n trades, mean per trade %, win %, mean hold (sessions), time in market %, total simple return, CAGR-style annualized, max drawdown of the sequential equity (mark-to-market at each bar close), by era (18 | 19-21 | 22-23 | 24-26) with train 2019-21 vs test 2018+2022+ shown, month-clustered t of the mean per trade. Honest comparisons: return per unit of time in market and max DD vs buy and hold."""
import os, sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
UP = '/mnt/user-data/uploads/fartpie/'; ET = 'America/New_York'; COST = 0.0003
f = glob.glob(UP + 'lse_ohlcv_cache/SPY_15m_2018-01-01_*.parquet')[0]; d = pd.read_parquet(f); d['dt'] = pd.to_datetime(d.datetime, utc=True).dt.tz_convert(ET).dt.tz_localize(None); m = d.dt.dt.hour * 60 + d.dt.dt.minute
d = d[(m >= 570) & (m < 960)].sort_values('dt').drop_duplicates('dt').set_index('dt')[['open', 'high', 'low', 'close']]; print('SPY 15m RTH', d.index[0], d.index[-1], len(d))
AG = dict(open='first', high='max', low='min', close='last')
def vec(b, end_fn):
    b = b.copy(); regs, lv, a, _ = run_state_machine(b[['high', 'low', 'close']]); b['reg'] = np.asarray(regs); b['end'] = end_fn(b.index); return b
b4 = d.resample('4h', origin='start_day', offset='9h30min', label='left', closed='left').agg(AG).dropna(subset=['close']); b4 = vec(b4, lambda ix: np.minimum(ix + pd.Timedelta(hours=4), ix.normalize() + pd.Timedelta(hours=16)))
bd = d.groupby(d.index.normalize()).agg(AG); bd = vec(bd, lambda ix: ix + pd.Timedelta(hours=16))
r4 = b4.reg.values; rd = bd.reg.values; e4 = b4.end.values; ed = bd.end.values; t4 = b4.index.values; o4 = b4.open.values; c4 = b4.close.values; n4 = len(b4)
bd_next_open = pd.Series(d.open.groupby(d.index.normalize()).first().shift(-1).values, index=bd.index)
def simulate(variant):
    trades = []; i = 30; inpos = False; eq = np.ones(n4); pos = np.zeros(n4)
    if variant == 'D':
        # daily bars: flip close, next day open entry, exit next open after first non-bull close
        rr = bd.reg.values; op = d.open.groupby(d.index.normalize()).first().reindex(bd.index).values; cl = bd.close.values; k = 30; n = len(bd)
        while k < n - 2:
            if rr[k] == 1 and rr[k - 1] != 1:
                j = k + 1
                while j < n and rr[j] == 1: j += 1
                if j + 1 >= n: break
                trades.append((bd.index[k + 1], bd.index[j + 1], op[j + 1] / op[k + 1] - 1 - COST, j + 1 - (k + 1))); k = j + 1
            else: k += 1
        return trades, None
    while i < n4 - 2:
        flip = r4[i] == 1 and r4[i - 1] != 1
        if variant == 'C' and flip:
            j = np.searchsorted(ed, e4[i], side='right') - 1; flip = j >= 30 and rd[j] == 1
        if not flip: i += 1; continue
        ent = i + 1; T_in = t4[ent]
        if variant == 'A':
            k = i + 1
            while k < n4 and r4[k] == 1: k += 1
            ex = k + 1
            if ex >= n4: break
            trades.append((pd.Timestamp(t4[ent]), pd.Timestamp(t4[ex]), o4[ex] / o4[ent] - 1 - COST, None)); i = ex
        else:
            j = np.searchsorted(bd.index.values, np.datetime64(pd.Timestamp(T_in).normalize()), side='left')  # daily bar containing entry
            while j < len(bd) and (rd[j] == 1 and not (j == np.searchsorted(bd.index.values, np.datetime64(pd.Timestamp(T_in).normalize()), side='left') and False)): j += 1
            # first daily close at/after the entry day whose reg != 1; if the entry day's own daily close is non-bull, exit after it
            jd = np.searchsorted(bd.index.values, np.datetime64(pd.Timestamp(T_in).normalize()), side='left'); k = jd
            while k < len(bd) and rd[k] == 1: k += 1
            if k + 1 >= len(bd): break
            ex_day = bd.index[k + 1]; ex_i = np.searchsorted(t4, np.datetime64(ex_day), side='left')
            if ex_i >= n4: break
            trades.append((pd.Timestamp(t4[ent]), pd.Timestamp(t4[ex_i]), o4[ex_i] / o4[ent] - 1 - COST, None)); i = ex_i
    return trades, None
def era(t): y = t.year; return '18' if y <= 2018 else '19-21' if y <= 2021 else '22-23' if y <= 2023 else '24-26'
spy_o = d.open.groupby(d.index.normalize()).first(); spy_c = d.close.groupby(d.index.normalize()).last()
def mtm_equity(tr):
    pos = pd.Series(0.0, index=spy_c.index); eq = pd.Series(1.0, index=spy_c.index); ret = spy_c.pct_change().fillna(0.0)
    held = pd.Series(False, index=spy_c.index)
    for en, ex, r, _ in tr:
        s = en.normalize(); e = ex.normalize(); held[(held.index >= s) & (held.index < e)] = True
    dr = ret.where(held.shift(0).fillna(False), 0.0)  # approx: held sessions (entry day close-to-close counted from prev close; conservative simplification)
    eqs = (1 + dr).cumprod(); dd = (eqs / eqs.cummax() - 1).min(); return held.mean(), dd, eqs
def mon_t(x):
    if len(x) < 8: return np.nan
    g = x.groupby(x.index.to_period('M')); return np.nan
V = {v: simulate(v)[0] for v in ('A', 'B', 'C', 'D')}
print(f'{"var":3s} {"n":>5s} {"mean%":>7s} {"win%":>5s} {"hold(d)":>7s} {"inmkt%":>6s} {"tot%":>8s} {"ann%":>6s} {"maxDD%":>7s} | per-era mean% (n): 18 | 19-21 | 22-23 | 24-26')
yrs = (d.index[-1] - pd.Timestamp(d.index[0])).days / 365.25
for v, tr in V.items():
    if not tr: print(v, 'no trades'); continue
    R = pd.DataFrame(tr, columns=['en', 'ex', 'r', 'x']); R['era'] = R.en.map(era); hold = ((R.ex - R.en).dt.total_seconds() / 86400 * 5 / 7).mean(); inm, dd, eqs = mtm_equity(tr); tot = (1 + R.r).prod() - 1
    print(f'{v:3s} {len(R):5d} {R.r.mean()*100:+7.3f} {(R.r>0).mean()*100:5.1f} {hold:7.1f} {inm*100:6.1f} {tot*100:+8.0f} {((1+tot)**(1/yrs)-1)*100:+6.1f} {dd*100:+7.1f} | ' + ' | '.join(f'{R[R.era==e].r.mean()*100:+.2f} ({int((R.era==e).sum())})' for e in ('18', '19-21', '22-23', '24-26')))
    R['m'] = R.en.dt.to_period('M'); g = R.groupby('m').r.agg(['sum', 'count']); mu = R.r.mean(); se = np.sqrt((((g['sum'] - g['count'] * mu) / len(R)) ** 2).sum()); print(f'    month-clustered t of mean per trade {mu/se:+.1f}; test (2018+2022+) mean {R[R.era!="19-21"].r.mean()*100:+.3f}% n {int((R.era!="19-21").sum())} | train {R[R.era=="19-21"].r.mean()*100:+.3f}% n {int((R.era=="19-21").sum())}')
bh = spy_c.iloc[-1] / spy_c.iloc[0] - 1; ddbh = (spy_c / spy_c.cummax() - 1).min(); print(f'E   buy&hold SPY {d.index[0].date()}->{d.index[-1].date()}: total {bh*100:+.0f}%, ann {((1+bh)**(1/yrs)-1)*100:+.1f}%, maxDD {ddbh*100:.1f}%')
