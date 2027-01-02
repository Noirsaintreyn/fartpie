"""996c: live tier A engine (tree_live.py) vs the research signals, with the live bot's truncated data. Run with python -I."""
import sys, glob, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/fartpie/xs'); sys.path.insert(0, '/home/claude/wt_main')
import report_957_stock_5m as SM, report_954_htf_rej_ltf as M
import tree_live as TL
from multiprocessing import Pool
NEW = set('ABNB APP AVGO BKNG CMG COIN CRWD CVNA C DLTR ENPH FDX GEV GS HOOD LMT LRCX LULU MU NFLX OXY PANW PENN PLTR PYPL QCOM SMCI UBER WYNN'.split())
W0, W1 = pd.Timestamp('2026-03-02'), pd.Timestamp('2026-09-12')
def yday(tk):
    r = json.load(open(f'/home/claude/data980/raw/{tk}_1d.json'))['chart']['result'][0]; q = r['indicators']['quote'][0]
    X = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna()
    return X[(X[['open', 'high', 'low', 'close']] > 0).all(axis=1)]
def l15(tk):
    if tk in NEW: return SM.load(glob.glob(f'{SM.LSE}{tk}_15m_*.parquet')[0])
    fs = glob.glob(f'{SM.LSE}{tk}_5m_2018-01-01_2026-09-*.parquet')
    if fs: return SM.agg(SM.load(fs[0]), 15)
    fs = sorted(glob.glob(f'{SM.LSE}{tk}_15m_*.parquet')); return SM.load(fs[0])
SPYL = None
def job(tk):
    L = l15(tk); S = l15('SPY'); Dy, Ds = yday(tk), yday('SPY'); H1 = M.htf_frames(L, ('1h',))['1h']; H1s = M.htf_frames(S, ('1h',))['1h']; out = []
    for wk in pd.date_range(W0, W1, freq='W-MON'):
        we = wk + pd.Timedelta(days=5); lo = we - pd.Timedelta(days=60)
        Lw = L[(L.index >= lo) & (L.index < we)]; Sw = S[(S.index >= lo) & (S.index < we)]
        if len(Lw) < 700: continue
        F = TL.frames(Lw, H1[H1.index >= lo - pd.Timedelta(days=730)], Dy[Dy.index < we.normalize()]); FS = TL.frames(Sw, H1s[H1s.index >= lo - pd.Timedelta(days=730)], Ds[Ds.index < we.normalize()])
        for s in TL.signals(F, wk, we):
            x4 = TL.exit_4h(F, s['t'], we + pd.Timedelta(days=400))
            if x4 is not None and x4[0] <= s['t'] + pd.Timedelta('15min'): continue
            out.append(dict(tk=tk, t=s['t'], c=s['close'], armed=TL.spy_armed(FS, s['t'])))
    return out
if __name__ == '__main__':
    names = open('/home/claude/wt_main/live_data/tree_universe.txt').read().split()
    with Pool(2) as p: R = pd.DataFrame([r for rr in p.map(job, names, chunksize=4) for r in rr])
    T = pd.read_pickle('/home/claude/data938/t981.pkl'); A = T[(T.TIER == 'A') & (T.t >= W0) & (T.t < W1)][['tk', 't', 'c', 'exit_X1', 'exit_new']]
    k = set(zip(A.tk, A.t)); s = set(zip(R.tk, R.t)) if len(R) else set()
    hit = k & s; near = {(tk, t) for tk, t in k - s if any(tk == a and abs((t - b).total_seconds()) <= 3600 for a, b in s)}
    print(f"996c  research tier A signals {len(k)} | live engine {len(s)} | same bar {len(hit)} ({len(hit) / max(len(k), 1):.0%}) | within 1h {len(near)} | live extras {len(s - k)}")
    print('  missed:', sorted(f"{tk} {t:%m-%d %H:%M}" for tk, t in k - s)[:30]); print('  extra :', sorted(f"{tk} {t:%m-%d %H:%M}" for tk, t in s - k)[:30])
    R.to_pickle('/home/claude/data996/c996_live_signals.pkl')
