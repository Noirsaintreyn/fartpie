"""974d H6 build: tree features / exits from EXTENDED-HOURS (04:00-20:00) vectors. Run: python xs/build_974d_eth.py a|b"""
import sys, glob, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
from multiprocessing import Pool
import report_954_htf_rej_ltf as M, report_957_stock_5m as SM, build_966_967 as BD
VAR = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ('a', 'b') else 'a'; P = f'/home/claude/data938/b974{VAR}parts'; OUT = f'/home/claude/data938/b974{VAR}.pkl'
def load_eth(f):
    b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b['volume'] = b.volume.fillna(0)
    mm = b.index.hour * 60 + b.index.minute; b = b[(mm >= 240) & (mm < 1200) & (b.index.dayofweek < 5)]; return b[(b[['open', 'high', 'low', 'close']] > 0).all(axis=1)]
def eth_frames(E):
    mm = E.index.hour * 60 + E.index.minute; day = E.index.normalize(); A = M.AGG
    H = {'15m': E.groupby(day + pd.to_timedelta(mm // 15 * 15, unit='m')).agg(A), '1h': E.groupby(day + pd.to_timedelta((mm - 30) // 60 * 60 + 30, unit='m')).agg(A),
         '4h': E.groupby(day + pd.to_timedelta((mm - 570) // 240 * 240 + 570, unit='m')).agg(A)}
    D = E.groupby(day).agg(A); H['D'] = D; H['W'] = D.groupby(D.index - pd.to_timedelta(D.index.weekday, unit='D')).agg(A); return H
def job(f):
    tk = f.split('/')[-1].split('_')[0]
    try:
        E = load_eth(f); R = SM.load(f); HT = eth_frames(E); SM._cache.clear()
        LX = R if VAR == 'a' else E
        rows = BD.run_ltf(E, LX, tk, '5m', False, HT=HT); D = pd.DataFrame(rows)
        if VAR == 'b' and len(D): m = D.t.dt.hour * 60 + D.t.dt.minute; D = D[(m >= 570) & (m < 960)]
    except Exception:
        import traceback; print(tk, traceback.format_exc()[-500:], flush=True); D = pd.DataFrame()
    out = f'{P}/{tk}.pkl'; BD.shrink(D).to_pickle(out); return out
if __name__ == '__main__':
    os.makedirs(P, exist_ok=True); files = [f for f in sorted(glob.glob(SM.LSE + '*_5m_2018-01-01_2026-09-*.parquet')) if not f.split('/')[-1].startswith('HON')]
    with Pool(2, maxtasksperchild=1) as p: res = p.map(job, files, chunksize=1)
    X = pd.concat([pd.read_pickle(x) for x in res], ignore_index=True); X.to_pickle(OUT); print(VAR, X.shape)
