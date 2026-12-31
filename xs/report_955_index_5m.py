"""955 (declared in IDEOLOGY before results): 954 / 954d setups on real 5m bars for QQQ and SPY, 5m vs 15m entries, 20-seed mirror noise twin.
Run from the repo root:  python xs/report_955_index_5m.py build|report"""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from multiprocessing import Pool
import report_954_htf_rej_ltf as M, report_954d_ladder as LD
LSE = M.R9.LSE; SEEDS = 20; OUT = '/home/claude/data938/idx955.pkl'
FILES = {'QQQ': 'QQQ_5m_2018-01-01_2026-10-09.parquet', 'SPY': 'SPY_5m_2021-01-01_2026-08-15.parquet'}
def load(sym):
    b = pd.read_parquet(LSE + FILES[sym]); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b['volume'] = b.volume.fillna(0)
    mm = b.index.hour * 60 + b.index.minute; b = b[(mm >= 570) & (mm < 960)]; return b[(b[['open', 'high', 'low', 'close']] > 0).all(axis=1)]
def to15(L):
    mm = L.index.hour * 60 + L.index.minute; return L.groupby(L.index.normalize() + pd.to_timedelta(mm // 15 * 15, unit='m')).agg(M.AGG)
def job(args):
    sym, seed = args; L5 = load(sym); src = 'real'
    if seed > 0: L5 = M.MC.mirror(L5, np.random.default_rng(1000 * seed + (7 if sym == 'QQQ' else 11))); src = 'null'
    rows = []
    for lt, L in (('5m', L5), ('15m', to15(L5))):
        HT = M.htf_frames(L, ('1h', '4h', 'D', 'W'))
        rows += [(sym, lt) + r for r in M.arms(L, HT, sym, src, seed)]
        rows += [(sym, lt) + r for r in LD.ladder(L, HT, sym, src, seed)]
    return rows
def build():
    jobs = [(s, k) for s in FILES for k in range(SEEDS + 1)]
    with Pool(2) as p: res = p.map(job, jobs)
    E = pd.DataFrame([r for x in res for r in x], columns=['sym', 'ltf'] + M.COLS); E.to_pickle(OUT)
    print(len(E), E[E.src == 'real'].groupby(['sym', 'ltf']).size().to_dict())
def report():
    E = pd.read_pickle(OUT); E['R'] = E.R.clip(-10, 10); E['WIN'] = (E.R > 0).astype(float); E['yr'] = E.t.dt.year
    E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test')
    def wt(a, b): a, b = a.dropna(), b.dropna(); return (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b)) if len(a) > 2 and len(b) > 2 else np.nan
    print(f'955 QQQ / SPY 5m (LSE), regular hours. Real vs mirror noise ({SEEDS} seeds). R vs each arm\'s stop, clipped +-10. Open trades marked to the last close.')
    print('cells: n | WIN real/noise | R real/noise (diff, t) | real-minus-noise R train / test | mean return real train / test | median hold days')
    ARMS = [('1h', 'B0'), ('1h', 'E2L'), ('1h', 'B1'), ('1h', 'E2H'), ('4h', 'B0'), ('4h', 'E2L'), ('4h', 'B1'), ('4h', 'E2H'),
            ('D', 'B0'), ('D', 'B1'), ('D', 'E1H'), ('D', 'E2H'), ('D', 'E2-1h'), ('D', 'E2-4h'), ('D', 'B0-4h'), ('W', 'B1'), ('W', 'E1H'), ('W', 'E2H'), ('W', 'E1-1h'), ('W', 'E2-1h'), ('W', 'B0-1h')]
    perbar = {'5m': 78, '15m': 26}; S = {}
    for sym in ('QQQ', 'SPY'):
        for sd, lab in ((1, 'LONGS'), (-1, 'SHORTS')):
            print(f'\n  ===== {sym} {lab}')
            for hn, arm in ARMS:
                for lt in ('5m', '15m'):
                    g = E[(E.sym == sym) & (E.ltf == lt) & (E.htf == hn) & (E.arm == arm) & (E.side == sd)]; a, b = g[g.src == 'real'], g[g.src == 'null']
                    if len(a) < 10: print(f"     {hn:2s} {arm:6s} {lt:3s} n {len(a)} too few"); continue
                    hv = {h: a[a.half == h].R.mean() - b[b.half == h].R.mean() for h in ('train', 'test')}; rt = {h: a[a.half == h].ret.mean() for h in ('train', 'test')}
                    d = a.R.mean() - b.R.mean(); t = wt(a.R, b.R); S[(sym, sd, hn, arm, lt)] = dict(d=d, t=t, hv=hv, rt=rt, n=len(a))
                    print(f"     {hn:2s} {arm:6s} {lt:3s} n {len(a):4d} | WIN {a.WIN.mean():.0%}/{b.WIN.mean():.0%} | R {a.R.mean():+.2f}/{b.R.mean():+.2f} ({d:+.2f}, t {t:+.1f}) | "
                          f"{hv['train']:+.2f} / {hv['test']:+.2f} | ret {rt['train']:+.2%} / {rt['test']:+.2%} | hold {(a.bars / perbar[lt]).median():.1f}d")
    print('\n  VERDICTS (longs)')
    for sym in ('QQQ', 'SPY'):
        halves = ('train', 'test') if sym == 'QQQ' else ('test',)
        for hn, arm in (('D', 'E2-4h'), ('W', 'E1-1h'), ('D', 'E2H')):
            v5 = S.get((sym, 1, hn, arm, '5m')); v15 = S.get((sym, 1, hn, arm, '15m'))
            if v5 is None: print(f"   {sym} {hn} {arm}: too few"); continue
            p1 = v5['d'] > 0 and v5['t'] >= 2 and all(v5['hv'][h] > 0 for h in halves)
            p2 = v15 is not None and all(v5['hv'][h] > v15['hv'][h] and v5['rt'][h] > v15['rt'][h] for h in halves)
            print(f"   {sym} {hn} {arm}: (1) holds on 5m {'YES' if p1 else 'no'} (diff {v5['d']:+.2f}, t {v5['t']:+.1f}, n {v5['n']}) | (2) 5m beats 15m {'YES' if p2 else 'no'}"
                  + (f" (5m {v5['hv'][halves[-1]]:+.2f}R / {v5['rt'][halves[-1]]:+.2%} vs 15m {v15['hv'][halves[-1]]:+.2f}R / {v15['rt'][halves[-1]]:+.2%} in {halves[-1]})" if v15 else ''))
if __name__ == '__main__':
    {'build': build, 'report': report}[sys.argv[1]]()
