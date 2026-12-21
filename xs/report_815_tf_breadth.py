"""815: daily vs 4h vs 1h breadth on the same 57 large caps (IDEOLOGY 815)."""
import sys, glob, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from report_707_learner_largecap import bars15
import lib808 as L
S = json.load(open('/home/claude/wt_main/sp500_sectors.json')); BD = pd.read_pickle('/home/claude/data772/r777.pkl')['B']
fs = sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')); ST = {'1D': {}, '4h': {}, '1h': {}}
def lastday(reg, idx): s = pd.Series(np.asarray(reg, float), index=idx); return s.groupby(s.index.normalize()).last()
for f in fs:
    tk = f.split('/')[-1].split('_15m')[0]; H = bars15(f)
    if len(H) < 2000: continue
    H1 = H.resample('1h', origin='start_day', offset='9h30min', label='left', closed='left').agg(dict(open='first', high='max', low='min', close='last')).dropna(subset=['close'])
    r1 = run_state_machine(H1[['open', 'high', 'low', 'close']].assign(datetime=H1.index))[0]; ST['1h'][tk] = (lastday(r1, H1.index) == 1).astype(float)
    key = H.index.normalize() + pd.to_timedelta(np.where(H.index.time < pd.Timestamp('13:30').time(), 13.5, 16.0), unit='h')     # 15m cache is UTC; bars15 converts to ET
    H4 = H.groupby(key).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'))
    r4 = run_state_machine(H4[['open', 'high', 'low', 'close']].assign(datetime=H4.index))[0]; ST['4h'][tk] = (lastday(r4, H4.index) == 1).astype(float)
    if tk in BD.columns: ST['1D'][tk] = BD[tk]
names = sorted(set(ST['1h']) & set(ST['4h']) & set(ST['1D'])); print(f'names with all three: {len(names)}; in S&P sector map: {sum(t in S for t in names)}')
spy = pd.read_pickle('/home/claude/data805/px805.pkl')['SPY']; c = (spy['close'] if 'close' in spy else spy['Close']).astype(float); c = c[c.index >= '2017-06-01']
DD = (pd.concat([c.shift(-k) for k in range(1, 21)], axis=1).min(axis=1) / c - 1 <= -0.05).astype(float); DD[c.shift(-20).isna()] = np.nan; f20 = c.shift(-20) / c - 1
secs = {}
for t in names:
    if t in S: secs.setdefault(S[t], []).append(t)
secs = {k: v for k, v in secs.items() if len(v) >= 3}; print('sectors used:', {k: len(v) for k, v in secs.items()})
res = {}
for tf in ('1D', '4h', '1h'):
    M = pd.DataFrame({t: ST[tf][t] for t in names}); M = M[(M.index >= '2018-01-01') & (M.index <= '2026-09-14')]; M = M[M.notna().sum(axis=1) >= 40]
    br = M.mean(axis=1); sp = pd.DataFrame({k: M[v].mean(axis=1) for k, v in secs.items()}).std(axis=1, ddof=1)
    res[tf] = pd.DataFrame(dict(BREADTH=br, SPREAD=sp)).join(pd.DataFrame(dict(DD=DD, f20=f20)), how='inner').dropna()
print('\ncorrelation with the daily read (same days): ' + ', '.join(f"{tf} breadth {res[tf].BREADTH.corr(res['1D'].BREADTH):.2f} / spread {res[tf].SPREAD.corr(res['1D'].SPREAD):.2f}" for tf in ('4h', '1h')))
ERAS = ['2018', '19-21', '22-23', '24-26']
def era(ix): y = ix.year; return np.select([y == 2018, y <= 2021, y <= 2023], ['2018', '19-21', '22-23'], '24-26')
MET = {'mean': lambda s: s.f20.mean(), 'worst10': lambda s: s.f20.quantile(.1), 'P(drop)': lambda s: -s.DD.mean()}     # all oriented: higher = better market
OUT = {}
for read in ('BREADTH', 'SPREAD'):
    print(f"\n==== {read} (terciles on 2019-21; low / mid / high) ====")
    for tf in ('1D', '4h', '1h'):
        X = res[tf].copy(); X['era'] = era(X.index); X['split'] = np.where(X.era == '19-21', 'train', 'test')
        q = X[X.split == 'train'][read].quantile([1 / 3, 2 / 3]).values; X['t'] = np.where(X[read] <= q[0], 'low', np.where(X[read] >= q[1], 'high', 'mid'))
        print(f"  {tf}: cuts {q[0]:.3f} / {q[1]:.3f}, days {len(X)}")
        for g, m in [('ALL', X.index == X.index), ('train', X.split == 'train'), ('test', X.split == 'test')] + [(e, X.era == e) for e in ERAS]:
            print(f"    {g:6s} " + ' | '.join(f"{k} {X[m & (X.t == k)].f20.mean():+.2%} w10 {X[m & (X.t == k)].f20.quantile(.1):+.1%} drop {X[m & (X.t == k)].DD.mean():4.0%} n{(m & (X.t == k)).sum()}" for k in ('low', 'mid', 'high')))
        for mt, fn in MET.items():
            gap = {g: fn(X[m & (X.t == 'low')]) - fn(X[m & (X.t == 'high')]) for g, m in [('ALL', X.index == X.index), ('train', X.split == 'train'), ('test', X.split == 'test')] + [(e, X.era == e) for e in ('2018', '22-23', '24-26')]}
            ref = np.sign(gap['ALL']); te = [e for e in ('2018', '22-23', '24-26') if np.sign(gap[e]) == ref]
            ok = bool(ref and np.sign(gap['train']) == ref and np.sign(gap['test']) == ref and len(te) >= 2)
            OUT[(read, tf, mt)] = (ok, ref, {e: gap[e] for e in ('2018', '22-23', '24-26')})
            print(f"    rule {mt:8s}: low-minus-high ALL {gap['ALL']:+.4f} train {gap['train']:+.4f} test {gap['test']:+.4f} | 2018 {gap['2018']:+.4f} 22-23 {gap['22-23']:+.4f} 24-26 {gap['24-26']:+.4f} -> {'PASS' if ok else 'fail'}")
print('\n==== VERDICT: is 4h / 1h better than daily (same names)? ====')
for read in ('BREADTH', 'SPREAD'):
    for tf in ('4h', '1h'):
        for mt in MET:
            d_ok, d_ref, d_g = OUT[(read, '1D', mt)]; t_ok, t_ref, t_g = OUT[(read, tf, mt)]
            if t_ok and not d_ok: v = 'BETTER (passes, daily fails)'
            elif t_ok and d_ok and t_ref == d_ref: w = sum(abs(t_g[e]) > abs(d_g[e]) and np.sign(t_g[e]) == t_ref for e in t_g); v = f"both pass; wider in {w} of 3 test eras -> {'BETTER' if w >= 2 else 'not better'}"
            elif d_ok and not t_ok: v = 'WORSE (daily passes, it fails)'
            else: v = 'neither passes' if not t_ok else 'passes with the opposite sign to daily'
            print(f"  {read:7s} {tf} {mt:8s}: daily {'PASS' if d_ok else 'fail'} | {tf} {'PASS' if t_ok else 'fail'} -> {v}")
