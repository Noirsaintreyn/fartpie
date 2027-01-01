"""980 (declared): book comparison, tree (new exit) vs the big-move channel. Run with python -I (reads downloaded Yahoo files)."""
import sys, json, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M, report_957_stock_5m as SM
LO, HI, COST, N = pd.Timestamp('2019-01-02'), pd.Timestamp('2026-09-14 23:59'), .0002, 6
def yd(tk):
    try:
        r = json.load(open(f'/home/claude/data980/raw/{tk}_1d.json'))['chart']['result'][0]; q = r['indicators']['quote'][0]
        return pd.Series(q['close'], index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna()
    except Exception: return None
PX = {tk: yd(tk) for tk in open('/home/claude/data980/names.txt').read().split()}
# ---- tree trades with the new exit's exit time
T = pd.read_pickle('/home/claude/data938/t979.pkl'); T['TIER'] = np.where(T.tier.astype(str).str.startswith('A'), 'A', 'B')
src = open('xs/report_975_market_exit.py').read(); i0 = src.index('def rth15'); i1 = src.index('VAR = {')
NS = {'np': np, 'pd': pd, 'glob': glob, 'M': M, 'SM': SM, 'json': json}; exec("SEC = {}; ETF = {}\n" + src[i0:i1].replace("for etf in set(ETF.values()):", "for etf in []:"), NS)
spy_exit = [NS['exit_for'](NS['BM'][('SPY', 'D')], r.t, r.exit_X1) for r in T.itertuples()]
T['exit_new'] = [pd.Timestamp(s) if (s is not None and h == 1) else e for s, h, e in zip(spy_exit, T.h2_hit, T.exit_X1)]
T['CLEAN'] = (T.WEAK != 1) & (T.F_ovh != 1) & (T.F_avwap4h != 1)
def tree_book(df, rcol, ecol):
    return pd.DataFrame(dict(tk=df.tk, t_in=df.t, px_in=df.c, t_out=df[ecol], px_out=df.c * (1 + df[rcol]), prio=np.where(df.TIER == 'A', 0, 1), cost=COST))
BOOKS = {'T1 tree A+B, new exit': tree_book(T, 'r_new', 'exit_new'), 'T2 tree tier A, new exit': tree_book(T[T.TIER == 'A'], 'r_new', 'exit_new'),
         'T3 tree clean, new exit': tree_book(T[T.CLEAN], 'r_new', 'exit_new'), 'T4 tree A+B, old X1': tree_book(T, 'ret_X1', 'exit_X1')}
BMv = {}
for tf in ('15m', '1h'):
    Z = pickle.load(open(f'/home/claude/data833/r857_lc_{tf}.pkl', 'rb')); Z = Z[Z.top & Z.net.notna()].copy(); Z['t'] = pd.to_datetime(Z.t); Z['exit'] = pd.to_datetime(Z.exit)
    BMv[tf] = pd.DataFrame(dict(tk=Z.tk, t_in=Z.t, px_in=Z.px, t_out=Z.exit, px_out=Z.px * (1 + Z.net), prio=-Z.BASE, cost=0.0))
BOOKS['B1 big-move 15m TOP'] = BMv['15m']; BOOKS['B2 big-move 1h TOP'] = BMv['1h']; BOOKS['B3 big-move 15m + 1h'] = pd.concat([BMv['15m'], BMv['1h']])
days = PX['AAPL'][(PX['AAPL'].index >= LO.normalize()) & (PX['AAPL'].index <= HI)].index
def run(B):
    B = B[(B.t_in >= LO) & (B.t_in <= HI)].sort_values(['t_in', 'prio']).reset_index(drop=True); B['t_out'] = B.t_out.clip(upper=HI)
    cash, opn, eq, done = 1.0, {}, [], []; last_close = {}; bi = 0; nB = len(B)
    for d in days:
        de = d + pd.Timedelta('16h')
        evs = []
        while bi < nB and B.t_in.iat[bi] <= de: evs.append(('in', B.t_in.iat[bi], bi)); bi += 1
        for tk, p in list(opn.items()):
            if p['t_out'] <= de: evs.append(('out', p['t_out'], tk))
        evs.sort(key=lambda e: (e[1], 0 if e[0] == 'out' else 1))
        for kind, t, x in evs:
            if kind == 'out':
                if x in opn: p = opn.pop(x); cash += p['sh'] * p['px_out'] * (1 - p['cost']); done.append((p['px_out'] / p['px_in'] - 1 - p['cost'], (p['t_out'] - p['t_in']).days))
            else:
                r = B.iloc[x]
                if r.tk in opn or len(opn) >= N or not (r.t_out > r.t_in): continue
                mtm = cash + sum(p['sh'] * last_close.get(tk, p['px_in']) for tk, p in opn.items()); alloc = mtm / N
                if alloc > cash + 1e-12: alloc = cash
                if alloc <= 0: continue
                cash -= alloc; opn[r.tk] = dict(sh=alloc / r.px_in, px_in=r.px_in, px_out=r.px_out, t_in=r.t_in, t_out=r.t_out, cost=r.cost)
                if r.t_out <= de: p = opn.pop(r.tk); cash += p['sh'] * p['px_out'] * (1 - p['cost']); done.append((p['px_out'] / p['px_in'] - 1 - p['cost'], 0))
        val = cash
        for tk, p in opn.items():
            s = PX.get(tk); c = s.get(d) if s is not None else None
            if c is None or not np.isfinite(c): c = last_close.get(tk, p['px_in'])
            last_close[tk] = c; val += p['sh'] * c
        eq.append((d, val, len(opn)))
    E = pd.DataFrame(eq, columns=['d', 'equity', 'n']).set_index('d'); R = np.array([x[0] for x in done]); H = np.array([x[1] for x in done])
    yrs = (E.index[-1] - E.index[0]).days / 365.25; cagr = E.equity.iat[-1] ** (1 / yrs) - 1; dd = (E.equity / E.equity.cummax() - 1).min(); dr = E.equity.pct_change().dropna()
    yr = E.equity.resample('YE').last().pct_change(); yr.iloc[0] = E.equity.resample('YE').last().iat[0] - 1
    return dict(cagr=cagr, dd=dd, sharpe=dr.mean() / dr.std() * np.sqrt(252), calmar=cagr / abs(dd), tpy=len(R) / yrs, win=(R > 0).mean(), payoff=R[R > 0].mean() / -R[R <= 0].mean(), avg=R.mean(),
                hold=np.median(H), inv=(E.n > 0).mean(), slots=E.n.mean(), yr=yr)
print(f"980 BOOKS: 6 slots x equity/6, one per stock, compounding, marked to each day's close, {LO:%Y-%m-%d} .. {HI:%Y-%m-%d}. 0.02% per round trip.")
res = {k: run(v) for k, v in BOOKS.items()}
print(f"  {'book':28s} {'CAGR':>7s} {'maxDD':>7s} {'Sharpe':>6s} {'Calmar':>6s} {'trades/yr':>9s} {'win':>5s} {'payoff':>6s} {'avg':>7s} {'hold d':>6s} {'slots used':>10s}")
for k, r in res.items():
    print(f"  {k:28s} {r['cagr']:+7.1%} {r['dd']:+7.1%} {r['sharpe']:6.2f} {r['calmar']:6.2f} {r['tpy']:9.0f} {r['win']:5.0%} {r['payoff']:6.2f} {r['avg']:+7.2%} {r['hold']:6.0f} {r['slots']:10.1f}")
print("\n  by year:")
yrs = sorted(res[list(res)[0]]['yr'].index.year)
print(f"  {'book':28s} " + ' '.join(f"{y:>7d}" for y in yrs))
for k, r in res.items(): print(f"  {k:28s} " + ' '.join(f"{r['yr'].get(pd.Timestamp(f'{y}-12-31'), np.nan):+7.1%}" for y in yrs))
spy = PX.get('SPY') if PX.get('SPY') is not None else yd('SPY')
