"""981 build: 15m-entry tree trades on the 57 (5m -> 15m) and the 29 new names (15m files)."""
import sys, glob, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
from multiprocessing import Pool
import report_954_htf_rej_ltf as M, report_957_stock_5m as SM, build_966_967 as BD
P = '/home/claude/data938/b981parts'; OUT = '/home/claude/data938/b981.pkl'
NEW = 'ABNB APP AVGO BKNG CMG COIN CRWD CVNA C DLTR ENPH FDX GEV GS HOOD LMT LRCX LULU MU NFLX OXY PANW PENN PLTR PYPL QCOM SMCI UBER WYNN'.split()
OLD = sorted(set(pd.read_pickle('/home/claude/data938/b967.pkl').tk))
def job(tk):
    try:
        if tk in NEW: L = SM.load(glob.glob(f'{SM.LSE}{tk}_15m_*.parquet')[0])
        else: L = SM.agg(SM.load(glob.glob(f'{SM.LSE}{tk}_5m_2018-01-01_2026-09-*.parquet')[0]), 15)
        HT = M.htf_frames(L, ('1h', '4h', 'D', 'W')); HT['15m'] = L; SM._cache.clear()
        D = pd.DataFrame(BD.run_ltf(L, L, tk, '15m', False, HT=HT)); D['set'] = 'new' if tk in NEW else 'old'
    except Exception:
        import traceback; print(tk, traceback.format_exc()[-400:], flush=True); D = pd.DataFrame()
    out = f'{P}/{tk}.pkl'; BD.shrink(D).to_pickle(out); return out
if __name__ == '__main__':
    os.makedirs(P, exist_ok=True)
    with Pool(2, maxtasksperchild=1) as p: res = p.map(job, OLD + NEW, chunksize=1)
    X = pd.concat([pd.read_pickle(x) for x in res], ignore_index=True); X.to_pickle(OUT); print(X.shape, X.groupby('set').tk.nunique().to_dict())
