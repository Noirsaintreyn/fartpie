"""990 (declared): volatility-target scale-out exits on the tree. Run with python -I (book marks use downloaded Yahoo closes)."""
import sys, json, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M, report_957_stock_5m as SM
COST, N, BIG = .0002, 6, -.0644
def yd(tk):
    try:
        r = json.load(open(f'/home/claude/data980/raw/{tk}_1d.json'))['chart']['result'][0]; q = r['indicators']['quote'][0]
        return pd.Series(q['close'], index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna()
    except Exception: return None
PX = {tk: yd(tk) for tk in open('/home/claude/data980/names.txt').read().split()}
T = pd.read_pickle('/home/claude/data938/t979.pkl'); T['TIER'] = np.where(T.tier.astype(str).str.startswith('A'), 'A', 'B')
src = open('/home/claude/fartpie/xs/report_975_market_exit.py').read(); i0 = src.index('def rth15'); i1 = src.index('VAR = {')
NS = {'np': np, 'pd': pd, 'glob': glob, 'M': M, 'SM': SM, 'json': json}; exec("SEC = {}; ETF = {}\n" + src[i0:i1].replace("for etf in set(ETF.values()):", "for etf in []:"), NS)
spy_exit = [NS['exit_for'](NS['BM'][('SPY', 'D')], r.t, r.exit_X1) for r in T.itertuples()]
T['exit_new'] = [pd.Timestamp(s) if (s is not None and h == 1) else e for s, h, e in zip(spy_exit, T.h2_hit, T.exit_X1)]
VARS = [(s, st, ru) for s in (1.0, 2.0) for st in ('BE', 'RATCHET') for ru in (False, True)]
def vname(v): return f"s{v[0]:g} {v[1]}{' RUNNER' if v[2] else ' 3TP'}"
def first(cond, start):
    if start >= len(cond): return None
    ix = np.flatnonzero(cond[start:]); return start + int(ix[0]) if len(ix) else None
def sim(o, h, l, entry, A, px_std, s, mode, runner):
    n = len(h); z = [entry + s * A * k for k in (1, 2, 3)]; legs = []
    t1 = first(h >= z[0], 0)
    if t1 is None: return [(n - 1, 1.0, px_std)]
    legs.append((t1, 1 / 3, o[t1] if o[t1] >= z[0] else z[0])); rem = 2 / 3; stop = entry; cur = t1
    for k in ((1,) if runner else (1, 2)):
        tz = first(h >= z[k], cur); ts = first(l <= stop, cur + 1)
        if ts is not None and (tz is None or ts <= tz):
            legs.append((ts, rem, o[ts] if o[ts] <= stop else stop)); return legs
        if tz is None: legs.append((n - 1, rem, px_std)); return legs
        legs.append((tz, 1 / 3, o[tz] if o[tz] >= z[k] else z[k])); rem -= 1 / 3; cur = tz
        if mode == 'RATCHET' and k == 1: stop = z[0]
    if rem > 1e-9:
        ts = first(l <= stop, cur + 1)
        legs.append((ts, rem, o[ts] if o[ts] <= stop else stop) if ts is not None else (n - 1, rem, px_std))
    return legs
OUT = {v: [None] * len(T) for v in VARS}; RET = {v: np.full(len(T), np.nan) for v in VARS}; ATRD = np.full(len(T), np.nan)
T = T.reset_index(drop=True)
for tk, g in T.groupby('tk'):
    fs = glob.glob(f'{SM.LSE}{tk}_5m_2018-01-01_2026-09-*.parquet')
    if not fs: continue
    L = SM.load(fs[0]); o, h, l, c = (L[k].values.astype(float) for k in ('open', 'high', 'low', 'close')); idx = L.index
    D = L.groupby(idx.normalize()).agg(M.AGG); pc = D.close.shift(); tr = np.maximum(D.high - D.low, np.maximum((D.high - pc).abs(), (D.low - pc).abs()))
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean().shift(1)
    for i, r in g.iterrows():
        j = idx.searchsorted(r.t); e = min(idx.searchsorted(r.exit_new), len(idx) - 1)
        A = atr.get(r.t.normalize(), np.nan); ATRD[i] = A
        px_std = r.c * (1 + r.r_new)
        for v in VARS:
            if not (np.isfinite(A) and A > 0 and e > j):
                legs = [(0, 1.0, px_std)]; tlegs = [(r.exit_new, 1.0, px_std)]
            else:
                legs = sim(o[j + 1:e + 1], h[j + 1:e + 1], l[j + 1:e + 1], r.c, A, px_std, *v)
                tlegs = [(idx[j + 1 + b] if b < e - j - 1 else r.exit_new, f, p) for b, f, p in legs]
            OUT[v][i] = tlegs; RET[v][i] = sum(f * (p / r.c - 1) for _, f, p in legs) - COST
    print(tk, end=' ', flush=True)
print()
T['base'] = T.r_new - COST
for v in VARS: T[vname(v)] = RET[v]
T['per'] = np.where(T.t.dt.year <= 2021, '2018-21', '2022+'); T['atrd_pct'] = ATRD / T.c
lr = lambda x: np.log1p(np.clip(x, -.95, None))
def st(x): x = x.dropna(); return f"win {(x > 0).mean():4.0%} log {lr(x).mean():+6.2%} median {x.median():+6.2%} big {(x <= BIG).mean():5.1%}"
print(f"990 VOLATILITY-TARGET SCALE-OUTS on the tree. Daily ATR at entry median {T.atrd_pct.median():.2%} of price (zones at s=1: +{T.atrd_pct.median():.1%} / +{2 * T.atrd_pct.median():.1%} / +{3 * T.atrd_pct.median():.1%})")
cols = ['base'] + [vname(v) for v in VARS]
for tier in ('A', 'B'):
    for per in ('2018-21', '2022+'):
        G = T[(T.TIER == tier) & (T.per == per)]; print(f"\n  tier {tier} {per} (n {len(G)}):")
        for cname in cols: print(f"    {cname:20s} {st(G[cname])}")
# ---------------- books with partial exits ----------------
def run(B, LO, HI):
    B = B[(B.t_in >= LO) & (B.t_in <= HI)].sort_values(['t_in', 'prio']).reset_index(drop=True)
    days = PX['AAPL'][(PX['AAPL'].index >= LO.normalize()) & (PX['AAPL'].index <= HI)].index
    cash, opn, eq = 1.0, {}, []; last = {}; bi = 0; nB = len(B); R = []
    for d in days:
        de = d + pd.Timedelta('16h'); evs = []
        while bi < nB and B.t_in.iat[bi] <= de: evs.append((B.t_in.iat[bi], 1, 'in', bi)); bi += 1
        for tk, p in opn.items():
            for k_, (t_, f_, px_) in enumerate(p['legs']):
                if k_ >= p['done'] and min(t_, HI) <= de: evs.append((min(t_, HI), 0, 'leg', tk))
        evs.sort(key=lambda e: (e[0], e[1]))
        for t_, _, kind, x in evs:
            if kind == 'leg':
                if x not in opn: continue
                p = opn[x]; tl, f_, px_ = p['legs'][p['done']]; p['done'] += 1
                if tl > HI: px_ = last.get(x, p['px_in'])
                cash += p['sh0'] * f_ * px_ * (1 - p['cost']); p['rem'] -= f_; p['ret'] += f_ * (px_ / p['px_in'] - 1)
                if p['done'] >= len(p['legs']) or p['rem'] <= 1e-9: R.append(p['ret'] - p['cost']); opn.pop(x)
            else:
                r = B.iloc[x]
                if r.tk in opn or len(opn) >= N: continue
                mtm = cash + sum(p['sh0'] * p['rem'] * last.get(tk, p['px_in']) for tk, p in opn.items()); alloc = min(mtm / N, cash)
                if alloc <= 0: continue
                cash -= alloc; opn[r.tk] = dict(sh0=alloc / r.px_in, px_in=r.px_in, legs=sorted(r.legs, key=lambda z: z[0]), done=0, rem=1.0, ret=0.0, cost=r.cost)
                p = opn[r.tk]
                while r.tk in opn and p['done'] < len(p['legs']) and p['legs'][p['done']][0] <= de:
                    tl, f_, px_ = p['legs'][p['done']]; p['done'] += 1; cash += p['sh0'] * f_ * px_ * (1 - p['cost']); p['rem'] -= f_; p['ret'] += f_ * (px_ / p['px_in'] - 1)
                    if p['done'] >= len(p['legs']) or p['rem'] <= 1e-9: R.append(p['ret'] - p['cost']); opn.pop(r.tk)
        val = cash
        for tk, p in opn.items():
            s_ = PX.get(tk); cl = s_.get(d) if s_ is not None else None
            if cl is None or not np.isfinite(cl): cl = last.get(tk, p['px_in'])
            last[tk] = cl; val += p['sh0'] * p['rem'] * cl
        eq.append((d, val))
    E = pd.Series(dict(eq)); yrs = (E.index[-1] - E.index[0]).days / 365.25; dr = E.pct_change().dropna(); dd = (E / E.cummax() - 1).min()
    return dict(cagr=E.iat[-1] ** (1 / yrs) - 1, dd=dd, sharpe=dr.mean() / dr.std() * np.sqrt(252), n=len(R) / yrs)
def book(df, legs_col):
    return pd.DataFrame(dict(tk=df.tk.values, t_in=df.t.values, px_in=df.c.values, legs=legs_col, prio=np.where(df.TIER == 'A', 0, 1), cost=COST))
base_legs = [[(r.exit_new, 1.0, r.c * (1 + r.r_new))] for r in T.itertuples()]
WIN = {'2019-21': (pd.Timestamp('2019-01-02'), pd.Timestamp('2021-12-31 23:59')), '2022+': (pd.Timestamp('2022-01-01'), pd.Timestamp('2026-09-14 23:59'))}
res = {}
print("\n  BOOKS (6 slots, daily mark-to-market): CAGR / max DD / Sharpe / trades a year")
for sel, lab in ((T.TIER == 'A', 'tier A'), (T.TIER.isin(['A', 'B']), 'A+B')):
    idxs = np.flatnonzero(sel.values)
    for cname, legs in [('base', base_legs)] + [(vname(v), OUT[v]) for v in VARS]:
        line = []
        for w, (lo, hi) in WIN.items():
            r_ = run(book(T.iloc[idxs], [legs[i] for i in idxs]), lo, hi); res[(lab, cname, w)] = r_
            line.append(f"{w} {r_['cagr']:+6.1%} / {r_['dd']:+6.1%} / {r_['sharpe']:4.2f} / {r_['n']:3.0f}")
        print(f"    {lab:6s} {cname:20s} " + ' | '.join(line))
print()
for v in VARS:
    nm = vname(v); okA = all(res[('tier A', nm, w)]['sharpe'] > res[('tier A', 'base', w)]['sharpe'] and res[('tier A', nm, w)]['dd'] > res[('tier A', 'base', w)]['dd'] for w in WIN)
    okAB = all(res[('A+B', nm, w)]['sharpe'] >= res[('A+B', 'base', w)]['sharpe'] for w in WIN)
    print(f"  {nm:20s} PASS: {'YES' if okA and okAB else 'NO'} (tier A Sharpe+DD both windows {okA}; A+B Sharpe not worse {okAB})")
T[['tk', 't', 'TIER', 'per', 'base'] + [vname(v) for v in VARS]].to_pickle('/home/claude/data938/t990.pkl')
