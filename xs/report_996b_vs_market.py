"""996b: tier A book vs SPY / QQQ by year; beta-adjusted alpha; original 57 vs the 29 names added in 981. Run with python -I."""
import json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
COST, N = .0002, 4; LO, HI = pd.Timestamp('2019-01-02'), pd.Timestamp('2026-09-14 23:59')
NEW = set('ABNB APP AVGO BKNG CMG COIN CRWD CVNA C DLTR ENPH FDX GEV GS HOOD LMT LRCX LULU MU NFLX OXY PANW PENN PLTR PYPL QCOM SMCI UBER WYNN'.split())
def yd(p):
    r = json.load(open(p))['chart']['result'][0]; q = r['indicators']['quote'][0]
    return pd.Series(q['close'], index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna()
PX = {tk: yd(f'/home/claude/data980/raw/{tk}_1d.json') for tk in open('/home/claude/data980/names.txt').read().split()}
QQQ = yd('/home/claude/data986/raw/QQQ_1d.json'); SPY = PX['SPY']
T = pd.read_pickle('/home/claude/data938/t981.pkl'); A = T[T.TIER == 'A'].copy()
days = SPY[(SPY.index >= LO.normalize()) & (SPY.index <= HI)].index
def book(A):
    B = pd.DataFrame(dict(tk=A.tk, t_in=A.t, px_in=A.c, t_out=A.exit_new, px_out=A.c * (1 + A.r_new))).sort_values('t_in').reset_index(drop=True)
    B = B[(B.t_in >= LO) & (B.t_in <= HI)].reset_index(drop=True); B['t_out'] = B.t_out.clip(upper=HI)
    cash, opn, eq, last, bi, done = 1.0, {}, [], {}, 0, []
    for d in days:
        de = d + pd.Timedelta('16h'); evs = []
        while bi < len(B) and B.t_in.iat[bi] <= de: evs.append(('in', B.t_in.iat[bi], bi)); bi += 1
        for tk, p in list(opn.items()):
            if p['t_out'] <= de: evs.append(('out', p['t_out'], tk))
        evs.sort(key=lambda e: (e[1], 0 if e[0] == 'out' else 1))
        for kind, t, x in evs:
            if kind == 'out':
                if x in opn: p = opn.pop(x); cash += p['sh'] * p['px_out'] * (1 - COST); done.append((x, p['t_in'], p['px_out'] / p['px_in'] - 1 - COST))
            else:
                r = B.iloc[x]
                if r.tk in opn or len(opn) >= N or not (r.t_out > r.t_in): continue
                mtm = cash + sum(p['sh'] * last.get(tk, p['px_in']) for tk, p in opn.items()); al = min(mtm / N, cash)
                if al <= 0: continue
                cash -= al; opn[r.tk] = dict(sh=al / r.px_in, px_in=r.px_in, px_out=r.px_out, t_in=r.t_in, t_out=r.t_out)
        val = cash
        for tk, p in opn.items():
            c = PX[tk].get(d) if tk in PX else None
            if c is None or not np.isfinite(c): c = last.get(tk, p['px_in'])
            last[tk] = c; val += p['sh'] * c
        eq.append((d, val, len(opn)))
    E = pd.DataFrame(eq, columns=['d', 'equity', 'n']).set_index('d'); return E, pd.DataFrame(done, columns=['tk', 't', 'ret'])
def st(e):
    e = e / e.iat[0]; yrs = (e.index[-1] - e.index[0]).days / 365.25; dr = e.pct_change().dropna()
    return e.iat[-1] ** (1 / yrs) - 1, (e / e.cummax() - 1).min(), dr.mean() / dr.std() * np.sqrt(252)
def beta(e, m):
    x = m.pct_change(); y = e.pct_change(); k = x.notna() & y.notna(); b, a = np.polyfit(x[k], y[k], 1); return b, a * 252
E, R = book(A); q = QQQ.reindex(E.index).ffill(); s = SPY.reindex(E.index).ffill()
print("996b  tier A 4 slots vs the market (calendar years; 2026 to Sep 14)")
print(f"  {'year':6s} {'book':>7s} {'SPY':>7s} {'QQQ':>7s} {'book-QQQ':>9s} {'bookDD':>7s} {'QQQDD':>7s} {'beta':>5s} {'alpha/yr':>8s} {'invested':>8s}")
for y in range(2019, 2027):
    k = E.index.year == y; e, qq, ss = E.equity[k], q[k], s[k]
    if y > 2019: p = E.index[E.index.year == y - 1][-1]; e, qq, ss = pd.concat([E.equity[[p]], e]), pd.concat([q[[p]], qq]), pd.concat([s[[p]], ss])
    rb, rq, rs = e.iat[-1] / e.iat[0] - 1, qq.iat[-1] / qq.iat[0] - 1, ss.iat[-1] / ss.iat[0] - 1; b, a = beta(e, qq)
    print(f"  {y:<6d} {rb:+7.1%} {rs:+7.1%} {rq:+7.1%} {rb - rq:+9.1%} {st(e)[1]:7.1%} {st(qq)[1]:7.1%} {b:5.2f} {a:+8.1%} {E.n[k].gt(0).mean():8.0%}")
for lab, a0, b0 in (('2019-24', '2019-01-01', '2024-12-31'), ('2022-24', '2022-01-01', '2024-12-31'), ('2025-26', '2025-01-01', '2026-12-31'), ('2019-26', '2019-01-01', '2026-12-31')):
    e, qq, ss = E.equity.loc[a0:b0], q.loc[a0:b0], s.loc[a0:b0]; b, al = beta(e, qq)
    f = lambda z: "CAGR %+6.1f%% DD %6.1f%% Sh %.2f" % (st(z)[0] * 100, st(z)[1] * 100, st(z)[2])
    print(f"  {lab}: book {f(e)} | QQQ {f(qq)} | SPY {f(ss)} | beta {b:.2f} alpha {al:+.1%}/yr | x{e.iat[-1] / e.iat[0]:.2f} vs QQQ x{qq.iat[-1] / qq.iat[0]:.2f}")
# QQQ levered to the book's drawdown: what the book's risk buys in plain QQQ
for lab, a0, b0 in (('2019-24', '2019-01-01', '2024-12-31'), ('2019-26', '2019-01-01', '2026-12-31')):
    e, qq = E.equity.loc[a0:b0], q.loc[a0:b0]; dd = st(e)[1]; w = 1.0
    for _ in range(40):
        z = (1 + w * qq.pct_change().fillna(0)).cumprod(); w *= (dd / st(z)[1]) ** .5
    z = (1 + w * qq.pct_change().fillna(0)).cumprod(); print(f"  {lab}: QQQ scaled to the book's max DD ({dd:.1%}) = {w:.2f}x QQQ -> CAGR {st(z)[0]:+.1%} vs book {st(e)[0]:+.1%}")
print("\n  universe: 4-slot book on the original 57 only vs the 29 added in 981 only (same rules)")
for lab, G in (('original 57', A[~A.tk.isin(NEW)]), ('new 29', A[A.tk.isin(NEW)]), ('all 86', A)):
    e, r = book(G); e = e.equity
    row = ' '.join(f"{y}:{e[e.index.year == y].iat[-1] / (e[e.index.year == y - 1].iat[-1] if y > 2019 else 1) - 1:+.0%}" for y in range(2019, 2027))
    print(f"  {lab:12s} 2019-24 {st(e.loc[:'2024'])[0]:+6.1%}/{st(e.loc[:'2024'])[1]:6.1%}  2025-26 {st(e.loc['2025':])[0]:+6.1%}/{st(e.loc['2025':])[1]:6.1%}  full {st(e)[0]:+6.1%}/{st(e)[1]:6.1%}/{st(e)[2]:.2f} | {row}")
R['new'] = R.tk.isin(NEW); R['yr'] = pd.to_datetime(R.t).dt.year
print("\n  all-86 book trades: share of trades / summed return from the 29 new names, by year:")
print('  ' + ' ; '.join(f"{y}: {g.new.mean():.0%} of trades, {g[g.new].ret.sum() / g.ret.sum() if g.ret.sum() else float('nan'):.0%} of summed ret" for y, g in R.groupby('yr')))
top = R.sort_values('ret', ascending=False).head(12); print('  biggest trades: ' + ', '.join(f"{r.tk} {pd.Timestamp(r.t):%Y-%m} {r.ret:+.0%}" for r in top.itertuples()))
