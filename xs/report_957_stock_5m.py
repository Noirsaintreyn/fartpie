"""957 (declared in IDEOLOGY before results): HTF rejection setups on real 5m (57 stocks, 2018-2026) and 1m (6 stocks, 2023-11 to 2026-09) bars from the LSE cache.
Run from the repo root:  python xs/report_957_stock_5m.py build5|build1|report"""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from multiprocessing import Pool
import report_954_htf_rej_ltf as M, report_954d_ladder as LD, report_956_1h4h_5m as T
SEEDS = 4; LSE = M.R9.LSE; COLS = ['ltf'] + M.COLS
_vec = M.vec; _cache = {}
def vec_cached(X):
    k = (X.index[0], X.index[-1], len(X), float(X.close.iloc[-1]), float(X.close.values[::97].sum()))
    if k not in _cache: _cache[k] = _vec(X)
    return _cache[k]
M.vec = vec_cached                       # LD.ladder and T.ladders call M.vec at run time
def load(f):
    b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b['volume'] = b.volume.fillna(0)
    mm = b.index.hour * 60 + b.index.minute; b = b[(mm >= 570) & (mm < 960)]; return b[(b[['open', 'high', 'low', 'close']] > 0).all(axis=1)]
def agg(L, minutes):
    mm = L.index.hour * 60 + L.index.minute; return L.groupby(L.index.normalize() + pd.to_timedelta(mm // minutes * minutes, unit='m')).agg(M.AGG)
def all_arms(L, tk, src, seed, ltf):
    HT = M.htf_frames(L, ('1h', '4h', 'D', 'W')); HT['15m'] = agg(L, 15) if ltf != '15m' else L
    rows = [(ltf,) + r for r in M.arms(L, {k: HT[k] for k in ('1h', '4h', 'D', 'W')}, tk, src, seed)]
    rows += [(ltf,) + r for r in LD.ladder(L, HT, tk, src, seed)]
    if ltf != '15m': rows += [(ltf,) + r for r in T.ladders(L, HT, tk, src, seed)]
    return rows
def job(args):
    f, ltfs = args; tk = f.split('/')[-1].split('_')[0]; rng = np.random.default_rng(sum(ord(ch) * 61 ** k for k, ch in enumerate(tk)) % 2**32); rows = []
    try:
        base = load(f)
        for sd in range(SEEDS + 1):
            Z = base if sd == 0 else M.MC.mirror(base, rng); src = 'real' if sd == 0 else 'null'
            for lt in ltfs:
                _cache.clear(); rows += all_arms(Z if lt in ('5m', '1m') else agg(Z, 15), tk, src, sd, lt)
    except Exception as e:
        import traceback; print(tk, traceback.format_exc()[-400:], flush=True)
    # memory: each job writes its own compact file instead of returning millions of tuples to the parent
    D = pd.DataFrame(rows, columns=COLS)
    for c in ('ltf', 'tk', 'src', 'htf', 'arm'): D[c] = D[c].astype('category')
    for c in ('R', 'peak', 'ret'): D[c] = D[c].astype('float32')
    D['seed'] = D.seed.astype('int8'); D['side'] = D.side.astype('int8'); D['bars'] = D.bars.astype('int32')
    out = f"/home/claude/data938/s957parts/{ltfs[0]}_{tk}.pkl"; D.to_pickle(out); return out
def build(kind):
    if kind == '5':
        files = [f for f in sorted(glob.glob(LSE + '*_5m_2018-01-01_2026-09-*.parquet')) if not f.split('/')[-1].startswith('HON')]; jobs = [(f, ('5m', '15m')) for f in files]; out = '/home/claude/data938/s957_5m.pkl'
    else:
        files = sorted(glob.glob(LSE + '*_1m_2023-11-01_2026-09-24.parquet')); jobs = [(f, ('1m',)) for f in files]; out = '/home/claude/data938/s957_1m.pkl'
    import os; os.makedirs('/home/claude/data938/s957parts', exist_ok=True)
    with Pool(2, maxtasksperchild=1) as p: res = p.map(job, jobs, chunksize=1)
    E = pd.concat([pd.read_pickle(x) for x in res], ignore_index=True)
    for c in ('ltf', 'tk', 'src', 'htf', 'arm'): E[c] = E[c].astype('category')
    E.to_pickle(out); print(len(E), E.tk.nunique(), 'names', E[E.src == 'real'].groupby('ltf', observed=True).size().to_dict())
ARMS = {'1h': ['B0', 'E1L', 'E2L', 'B1', 'E1H', 'E2H', 'B0-15m', 'E1-15m', 'E2-15m'],
        '4h': ['B0', 'E1L', 'E2L', 'B1', 'E1H', 'E2H', 'B0-15m', 'E1-15m', 'E2-15m', 'B0-1h', 'E1-1h', 'E2-1h'],
        'D': ['B0', 'E1L', 'E2L', 'B1', 'E1H', 'E2H', 'B0-1h', 'E1-1h', 'E2-1h', 'B0-4h', 'E1-4h', 'E2-4h'],
        'W': ['B0', 'E1L', 'E2L', 'B1', 'E1H', 'E2H', 'B0-1h', 'E1-1h', 'E2-1h', 'B0-4h', 'E1-4h', 'E2-4h']}
def report():
    def wt(a, b): a, b = a.dropna(), b.dropna(); return (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b)) if len(a) > 2 and len(b) > 2 else np.nan
    E = pd.read_pickle('/home/claude/data938/s957_5m.pkl'); E['R'] = E.R.clip(-10, 10); E['WIN'] = (E.R > 0).astype(float); E['yr'] = E.t.dt.year
    E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test'); E['era'] = pd.cut(E.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
    names = E.tk.nunique(); perday = {'5m': 78, '15m': 26, '1m': 390}
    print(f"957 STOCKS on real 5m bars: {names} names, 2018-01 to 2026-09, regular hours. Real vs mirror noise ({SEEDS} seeds). R vs the arm's stop, clipped +-10; open trades marked to the last close.")
    print('cells: n | WIN real/noise | R real/noise (diff, t) | diff train / test | eras > 0 | mean return train / test | median hold days')
    S = {}
    for sd, lab in ((1, 'LONGS'), (-1, 'SHORTS')):
        print(f'\n  =================== {lab}')
        for hn in ('1h', '4h', 'D', 'W'):
            print(f'  == HTF {hn}')
            for arm in ARMS[hn]:
                for lt in ('5m', '15m'):
                    g = E[(E.ltf == lt) & (E.htf == hn) & (E.arm == arm) & (E.side == sd)]; a, b = g[g.src == 'real'], g[g.src == 'null']
                    if len(a) < 20: continue
                    hv = {h: a[a.half == h].R.mean() - b[b.half == h].R.mean() for h in ('train', 'test')}; rt = {h: a[a.half == h].ret.mean() for h in ('train', 'test')}
                    es = [q[q.src == 'real'].R.mean() - q[q.src == 'null'].R.mean() for _, q in g.groupby('era') if (q.src == 'real').sum() >= 15]; ne = sum(x > 0 for x in es)
                    d = a.R.mean() - b.R.mean(); t = wt(a.R, b.R); S[(sd, hn, arm, lt)] = dict(d=d, t=t, hv=hv, rt=rt, ne=ne, nera=len(es))
                    print(f"     {arm:7s} {lt:3s} n {len(a):6d} | WIN {a.WIN.mean():.0%}/{b.WIN.mean():.0%} | R {a.R.mean():+.2f}/{b.R.mean():+.2f} ({d:+.2f}, t {t:+.1f}) | {hv['train']:+.2f} / {hv['test']:+.2f} | "
                          f"eras {ne}/{len(es)} | ret {rt['train']:+.2%} / {rt['test']:+.2%} | hold {(a.bars / perday[lt]).median():.1f}d")
    print('\n  VERDICTS, LONGS, 5m entries: real edge | beats B1 (H / ladders) or B0 (L) | 5m beats 15m')
    for hn in ('1h', '4h', 'D', 'W'):
        for arm in ARMS[hn]:
            if arm in ('B1',) or arm.startswith('B0'): continue
            v = S.get((1, hn, arm, '5m')); v15 = S.get((1, hn, arm, '15m'))
            if v is None: continue
            edge = v['d'] > 0 and v['t'] >= 3 and v['hv']['train'] > 0 and v['hv']['test'] > 0 and v['ne'] >= min(4, v['nera'])
            ref = S.get((1, hn, 'B0' if arm.endswith('L') else 'B1', '5m'))
            better = ref is not None and all(v['hv'][h] > ref['hv'][h] and v['rt'][h] > ref['rt'][h] for h in ('train', 'test'))
            f5 = v15 is not None and all(v['hv'][h] > v15['hv'][h] and v['rt'][h] > v15['rt'][h] for h in ('train', 'test'))
            flag = 'PASS' if edge and better else ('edge' if edge else '')
            print(f"   {hn:2s} {arm:7s} edge {'Y' if edge else 'n'} (diff {v['d']:+.2f}, t {v['t']:+.1f}, {v['hv']['train']:+.2f} / {v['hv']['test']:+.2f}, eras {v['ne']}/{v['nera']}) | beats {'B0' if arm.endswith('L') else 'B1'} {'Y' if better else 'n'} | 5m > 15m {'Y' if f5 else ('n' if v15 else '-')}  {flag}")
    try: O = pd.read_pickle('/home/claude/data938/s957_1m.pkl')
    except Exception: return
    O['R'] = O.R.clip(-10, 10); O['WIN'] = (O.R > 0).astype(float); O['yr'] = O.t.dt.year
    print(f"\n  1m CHECK: {O.tk.nunique()} names ({', '.join(sorted(O.tk.unique()))}), 2023-11 to 2026-09. cells: n | WIN real/noise | R real/noise (diff, t) | diff by year 2024 / 2025 / 2026 | mean return | hold days")
    for sd, lab in ((1, 'LONGS'), (-1, 'SHORTS')):
        print(f'  ===== 1m {lab}')
        for hn in ('1h', '4h', 'D', 'W'):
            for arm in ARMS[hn]:
                g = O[(O.htf == hn) & (O.arm == arm) & (O.side == sd)]; a, b = g[g.src == 'real'], g[g.src == 'null']
                if len(a) < 20: continue
                ys = [a[a.yr == y].R.mean() - b[b.yr == y].R.mean() for y in (2024, 2025, 2026)]; d = a.R.mean() - b.R.mean(); t = wt(a.R, b.R)
                ok = sd == 1 and d > 0 and t >= 2 and all(np.isfinite(x) and x > 0 for x in ys) and not arm.startswith('B')
                print(f"     {hn:2s} {arm:7s} n {len(a):5d} | WIN {a.WIN.mean():.0%}/{b.WIN.mean():.0%} | R {a.R.mean():+.2f}/{b.R.mean():+.2f} ({d:+.2f}, t {t:+.1f}) | " + ' / '.join(f"{x:+.2f}" for x in ys)
                      + f" | ret {a.ret.mean():+.2%} | hold {(a.bars / 390).median():.1f}d" + ('  PASS' if ok else ''))
if __name__ == '__main__':
    {'build5': lambda: build('5'), 'build1': lambda: build('1'), 'report': report}[sys.argv[1]]()
