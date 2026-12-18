"""784: stretch at the flip (15m close - EMA20, in ATR) as a flip-grade part or as the slot rank. Declared in IDEOLOGY.md before results."""
import sys, json, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, UP, bars15, clean
from report_713_dealer_learner import naive
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
from vector_pine import run_state_machine
C = pd.read_pickle('/home/claude/data772/f782.pkl'); yr = C.entry.dt.year
ERAS = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
# ---- frozen 779 flip grade
RAW = pd.read_pickle(SP + 'daily660.pkl'); HC = json.load(open('xs/HOLDOUT_669_frozen.json'))['har_coef']
def har_x(z):
    gk = (0.5 * np.log(z.high / z.low) ** 2 - (2 * np.log(2) - 1) * np.log(z.close / z.open) ** 2).clip(lower=1e-8)
    f = np.exp(HC['const'] + HC['d1'] * np.log(np.sqrt(gk)) + HC['w5'] * np.log(np.sqrt(gk.rolling(5).mean())) + HC['m22'] * np.log(np.sqrt(gk.rolling(22).mean())))
    return f / np.sqrt(gk.rolling(22).mean())
def yang_zhang(z, n=22):
    o = np.log(z.open / z.close.shift(1)); c = np.log(z.close / z.open); rs = np.log(z.high / z.close) * np.log(z.high / z.open) + np.log(z.low / z.close) * np.log(z.low / z.open)
    k = 0.34 / (1.34 + (n + 1) / (n - 1)); return np.sqrt((o.rolling(n).var() + k * c.rolling(n).var() + (1 - k) * rs.rolling(n).mean()) * 252)
def prior(s, ts):
    ix = s.index.values; k = np.searchsorted(ix, pd.DatetimeIndex(ts).normalize().values, side='left') - 1
    return np.where(k >= 0, s.values[np.clip(k, 0, None)], np.nan)
C['HARX'] = np.nan; C['YZ'] = np.nan
for tk, g in C.groupby('tk'):
    if tk not in RAW: continue
    z = clean(RAW[tk]); z.index = naive(z.index).normalize(); z = z[~z.index.duplicated()]
    C.loc[g.index, 'HARX'] = prior(har_x(z), g.entry.values); C.loc[g.index, 'YZ'] = prior(yang_zhang(z), g.entry.values)
SIDE = {'ATRP15': (0.004240, 'high'), 'RVOL15': (2.69, 'high'), 'HARX': (1.054, 'low'), 'YZ': (0.288, 'high')}
tr = C[yr <= 2021]
for f in SIDE:                                                           # recompute the 779 medians from 2019-21 (frozen rule, same data)
    md = float(tr[f].median()); fav = SIDE[f][1]; SIDE[f] = (md, fav)
    C['P_' + f] = np.where(C[f].isna(), np.nan, ((C[f] > md) if fav == 'high' else (C[f] <= md)).astype(float))
C['FG'] = C[['P_' + f for f in SIDE]].sum(axis=1, min_count=4)
C['S'] = C.D20; cut = float(C[yr <= 2021].S.median()); t3 = float(C[yr <= 2021].S.quantile(2 / 3))
C['NS'] = (C.S <= cut).astype(float); C['FG5'] = C.FG + C.NS
print(f"784: {len(C)} candidates. STRETCH cut (2019-21 median) {cut:.2f} ATR above EMA20; top-tercile cut {t3:.2f}. FG medians: " + ', '.join(f"{k} {v[0]:.4g} {v[1]}" for k, v in SIDE.items()))
order = C.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = pd.Series(False, index=C.index)
for j in order:
    e = C.at[j, 'entry']; op = [o for o in op if o > e]
    if len(op) >= N: continue
    op.append(C.at[j, 'exit']); took[j] = True
C['TOOK'] = took
def st(x): return f"{x.ret.mean()*100:+.2f}% w{(x.ret > 0).mean():.0%} n{len(x)}" if len(x) else 'n0'
print('\n  NOT STRETCHED minus STRETCHED (mean per trade):')
for lab, X in (('cand', C), ('taken', C[C.TOOK])):
    xy = X.entry.dt.year
    print(f"   {lab:5s} " + ' | '.join(f"{en} {(X[(X.NS == 1) & xy.between(a, b)].ret.mean() - X[(X.NS == 0) & xy.between(a, b)].ret.mean())*100:+.2f}pp ({st(X[(X.NS == 1) & xy.between(a, b)])} vs {st(X[(X.NS == 0) & xy.between(a, b)])})" for en, a, b in ERAS))
    print(f"   {lab:5s} by stretch tercile (2019-21 cuts): " + ' | '.join(f"{en} " + ', '.join(f"{q} {X[m & xy.between(a, b)].ret.mean()*100:+.2f}" for q, m in (('low', X.S <= float(C[yr <= 2021].S.quantile(1 / 3))), ('mid', X.S.between(float(C[yr <= 2021].S.quantile(1 / 3)), t3, inclusive='right')), ('high', X.S > t3))) for en, a, b in ERAS))
print('\n  GRADE: spread top minus bottom (taken / candidates)')
for lab, X in (('taken', C[C.TOOK]), ('cand', C)):
    xy = X.entry.dt.year
    for nm, col, hi, lo in (('FG  (3-4 minus 0-1)', 'FG', 3, 1), ('FG5 (4-5 minus 0-1)', 'FG5', 4, 1)):
        print(f"   {lab:5s} {nm}: " + ' | '.join(f"{en} {(X[(X[col] >= hi) & xy.between(a, b)].ret.mean() - X[(X[col] <= lo) & xy.between(a, b)].ret.mean())*100:+.2f}pp" for en, a, b in ERAS))
    print(f"   {lab:5s} by FG5: " + ' | '.join(f"{g}: " + ', '.join(f"{en} {X[(X.FG5 == g) & xy.between(a, b)].ret.mean()*100:+.2f} ({int(((X.FG5 == g) & xy.between(a, b)).sum())})" for en, a, b in ERAS) for g in range(6)))
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(keys, asc, skip=None):
    Y = C if skip is None else C[~skip]
    Y = Y.sort_values(['entry'] + keys, ascending=[True] + asc, kind='stable'); op = []; pnl = {}; n = 0
    for e, x, r in zip(Y.entry.values, Y.exit.values, Y.ret.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); n += 1; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:30s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
base, nb = book(['RATIO', 'h1', 'tk'], [False, True, True]); print('\n  BOOKS (6 slots)'); print(fmt('LIVE (ratio order)', base, nb)); BK = {}
for nm, keys, asc, sk in (('RANK-S (not stretched first)', ['NS', 'RATIO', 'h1', 'tk'], [False, False, True, True], None),
                          ('RANK-X (least stretched first)', ['S', 'RATIO', 'h1', 'tk'], [True, False, True, True], None),
                          ('(info) SKIP-S top-tercile stretch', ['RATIO', 'h1', 'tk'], [False, True, True], (C.S > t3).values)):
    r, n = book(keys, asc, sk); ok, ne, p = verdict(r, base, bd); BK[nm] = ok; print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
sim = (C.groupby(C.entry.dt.floor('15min')).size() > 1).mean(); print(f"  share of entry bars with more than one flip: {sim:.0%}")
# ---- own-rule simulation (same rule as the fresh sample) on cached bars 2018-2026 + mechanism: VR(4), 1h autocorrelation
def sim_flips(H, tk, since=None):
    idx = H.index; o, h, l, c = (H[k].values.astype(float) for k in ('open', 'high', 'low', 'close'))
    reg, lv, atr, _ = run_state_machine(H[['open', 'high', 'low', 'close']].assign(datetime=idx)); reg, lv, atr = np.asarray(reg), np.asarray(lv, float), np.asarray(atr, float)
    stop = lv - 0.35 * atr; e20 = pd.Series(c).ewm(span=20, adjust=False).mean().values; out = []
    fl = np.where((reg[1:] == 1) & (reg[:-1] == -1))[0] + 1
    for k in fl:
        if k < 60 or not atr[k] > 0 or (since is not None and idx[k] < since): continue
        j = k + 1
        while j < len(c) and not (c[j] < stop[j - 1] or reg[j] == -1): j += 1
        done = j < len(c); j = min(j, len(c) - 1)
        out.append(dict(tk=tk, t=idx[k], S=(c[k] - e20[k]) / atr[k], ret=c[j] / c[k] - 1, done=done))
    return out
OWN, MECH = [], []
for f in sorted(glob.glob(f'{UP}lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]; H = bars15(f); OWN += sim_flips(H, tk)
    r = np.log(H.close).diff(); r = r[H.index.normalize().to_series().diff().dt.days.fillna(0).values == 0]   # within-day 15m returns
    for y, g in r.groupby(r.index.year):
        if len(g) < 500: continue
        r4 = g.rolling(4).sum().iloc[3::4]; MECH.append(dict(tk=tk, y=y, VR4=r4.var() / (4 * g.var()), AC1h=r4.autocorr(1)))
O = pd.DataFrame(OWN); O['y'] = O.t.dt.year; O['NS'] = O.S <= cut
print(f"\n  OWN-RULE SIM on cached bars ({len(O)} flips, 54 names, ungated) - not stretched minus stretched, by year:")
print('   ' + ' | '.join(f"{y} {(O[(O.y == y) & O.NS].ret.mean() - O[(O.y == y) & ~O.NS].ret.mean())*100:+.2f}pp (n{int((O.y == y).sum())})" for y in sorted(O.y.unique())))
M = pd.DataFrame(MECH).groupby('y')[['VR4', 'AC1h']].median()
print('  MECHANISM (median across the 54 names, within-day 15m returns): ' + ' | '.join(f"{y} VR4 {r.VR4:.3f} AC1h {r.AC1h:+.3f}" for y, r in M.iterrows()))
# ---- fresh sample (Yahoo, last 60 days)
import yfinance as yf
OTHER = ['AAPL', 'MSFT', 'NVDA', 'AMZN', 'GOOGL', 'META', 'AVGO', 'TSLA', 'BRK-B', 'JPM', 'LLY', 'V', 'UNH', 'XOM', 'MA', 'COST', 'HD', 'PG', 'JNJ', 'NFLX', 'ABBV', 'BAC', 'CRM', 'ORCL', 'CVX',
         'KO', 'MRK', 'AMD', 'PEP', 'ADBE', 'TMO', 'ACN', 'LIN', 'MCD', 'CSCO', 'ABT', 'WFC', 'DIS', 'PM', 'GE', 'IBM', 'TXN', 'QCOM', 'INTU', 'CAT', 'AMGN', 'VZ', 'NOW', 'GS', 'ISRG', 'SPGI',
         'UBER', 'PFE', 'AXP', 'MS', 'RTX', 'T', 'BKNG', 'LOW', 'HON', 'UNP', 'NEE', 'BLK', 'SYK', 'C', 'PGR', 'ETN', 'TJX', 'SCHW', 'BSX', 'COP', 'DE', 'ADP', 'MU', 'PANW', 'LMT', 'BA', 'ANET',
         'MDT', 'GILD', 'PLTR', 'SBUX', 'BMY', 'MMC', 'ADI', 'LRCX', 'KLAC', 'INTC', 'SO', 'CB', 'APP', 'CVNA', 'SHOP', 'CRWD', 'MRVL', 'COIN', 'HOOD', 'SNOW', 'DELL', 'SMCI']
OLD = {f.split('/')[-1].split('_')[0] for f in glob.glob(f'{UP}lse_ohlcv_cache/*_15m_*.parquet')}
FR = []
for tk in sorted(set(OTHER) | OLD):
    try:
        y = yf.Ticker(tk).history(period='60d', interval='15m', prepost=False, auto_adjust=False)
        if y is None or len(y) < 300: continue
        y.index = y.index.tz_convert('America/New_York').tz_localize(None); H = y.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]
        H = H[(H.index.hour * 60 + H.index.minute >= 570) & (H.index.hour * 60 + H.index.minute < 960)]
        FR += [dict(z, old=tk.replace('-', '.') in OLD or tk in OLD) for z in sim_flips(H, tk, since=pd.Timestamp('2026-10-21') if tk in OLD else None)]
    except Exception as ex: print('  fresh', tk, str(ex)[:60])
Fz = pd.DataFrame(FR); Fz['NS'] = Fz.S <= cut
def frs(X, nm): print(f"   {nm:34s} not stretched {st(X[X.NS])} vs stretched {st(X[~X.NS])} -> {(X[X.NS].ret.mean() - X[~X.NS].ret.mean())*100:+.2f}pp | closed only: {(X[X.NS & X.done].ret.mean() - X[~X.NS & X.done].ret.mean())*100:+.2f}pp")
print(f"\n  FRESH SAMPLE (Yahoo 15m RTH, {Fz.tk.nunique()} names, {Fz.t.min():%Y-%m-%d} to {Fz.t.max():%Y-%m-%d}):"); frs(Fz, 'all'); frs(Fz[Fz.old], "the 54 names after Oct 21"); frs(Fz[~Fz.old], 'other S&P names (never used)')
print('   by stretch tercile (2019-21 cuts): ' + ', '.join(f"{q} {Fz[m].ret.mean()*100:+.2f} (n{int(m.sum())})" for q, m in (('low', Fz.S <= float(C[yr <= 2021].S.quantile(1 / 3))), ('mid', Fz.S.between(float(C[yr <= 2021].S.quantile(1 / 3)), t3, inclusive='right')), ('high', Fz.S > t3))))
g = np.random.default_rng(7); a, b = Fz[Fz.NS].ret.values, Fz[~Fz.NS].ret.values
bs = [g.choice(a, len(a)).mean() - g.choice(b, len(b)).mean() for _ in range(2000)]; print(f"   bootstrap P(not stretched > stretched) {np.mean(np.array(bs) > 0):.0%}")
json.dump(dict(cut=cut, t3=t3, books={k: bool(v) for k, v in BK.items()}), open('/home/claude/data772/s784.json', 'w'))
