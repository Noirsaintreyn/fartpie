"""784b: stretch gap split by the SPY daily vector (prior close). Reuses 784's own-rule flips (cached bars) and fresh sample."""
import sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
import importlib.util
from report_689_reversal_regime import SP
from report_707_learner_largecap import UP, bars15, clean
from report_713_dealer_learner import naive
from vector_pine import run_state_machine
spec = importlib.util.spec_from_file_location('r784', 'xs/report_784_stretch.py')
src = open('xs/report_784_stretch.py').read(); fn = src[src.index('def sim_flips'):src.index('OWN, MECH = [], []')]
exec(fn)                                                                       # same own-rule flips as 784
cut = 1.25
RAW = pd.read_pickle(SP + 'daily660.pkl'); q = clean(RAW['SPY']); q.index = naive(q.index).normalize(); q = q[~q.index.duplicated()]
import yfinance as yf
y = yf.Ticker('SPY').history(period='6mo', interval='1d', auto_adjust=False); y.index = y.index.tz_localize(None).normalize(); y = y.rename(columns=str.lower)[['open', 'high', 'low', 'close']]
q = pd.concat([q[['open', 'high', 'low', 'close']], y[y.index > q.index.max()]])
spyb = pd.Series(np.asarray(run_state_machine(q.assign(datetime=q.index))[0]) == 1, index=q.index)
def prior(ts): k = spyb.index.searchsorted(pd.DatetimeIndex(ts).normalize(), side='left') - 1; return np.where(k >= 0, spyb.values[np.clip(k, 0, None)], np.nan)
OWN = []
for f in sorted(glob.glob(f'{UP}lse_ohlcv_cache/*_15m_*.parquet')): tk = f.split('/')[-1].split('_')[0]; OWN += sim_flips(bars15(f), tk)
O = pd.DataFrame(OWN); O['P'] = np.select([O.t.dt.year <= 2021, O.t.dt.year <= 2023], ['2018-21', '22-23'], '24-26')
OLD = {f.split('/')[-1].split('_')[0] for f in glob.glob(f'{UP}lse_ohlcv_cache/*_15m_*.parquet')}
OTHER = sorted(set(open('xs/report_784_stretch.py').read().split("OTHER = [")[1].split(']')[0].replace("'", '').replace('\n', '').replace(' ', '').split(',')))
FR = []
for tk in sorted(set(OTHER) | OLD):
    try:
        z = yf.Ticker(tk).history(period='60d', interval='15m', prepost=False, auto_adjust=False)
        if z is None or len(z) < 300: continue
        z.index = z.index.tz_convert('America/New_York').tz_localize(None); H = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]
        H = H[(H.index.hour * 60 + H.index.minute >= 570) & (H.index.hour * 60 + H.index.minute < 960)]
        FR += sim_flips(H, tk, since=pd.Timestamp('2026-10-21') if tk in OLD else None)
    except Exception: pass
F = pd.DataFrame(FR); F['P'] = 'fresh'
A = pd.concat([O, F], ignore_index=True); A['NS'] = A.S <= cut; A['SPY'] = np.where(prior(A.t) == 1, 'bull', 'bear')
print(f"784b: {len(O)} own-rule flips 2018-2026 + {len(F)} fresh. Not stretched minus stretched (mean per trade), by SPY daily vector at the prior close:")
for p in ('2018-21', '22-23', '24-26', 'fresh'):
    s = A[A.P == p]
    print(f"  {p:8s} " + ' | '.join(f"SPY {b}: {(s[(s.SPY == b) & s.NS].ret.mean() - s[(s.SPY == b) & ~s.NS].ret.mean())*100:+.2f}pp ({s[(s.SPY == b) & s.NS].ret.mean()*100:+.2f} n{int(((s.SPY == b) & s.NS).sum())} vs {s[(s.SPY == b) & ~s.NS].ret.mean()*100:+.2f} n{int(((s.SPY == b) & ~s.NS).sum())})" for b in ('bear', 'bull')))
print('  share of days SPY bear: ' + ', '.join(f"{p} {(A[A.P == p].SPY == 'bear').mean():.0%}" for p in ('2018-21', '22-23', '24-26', 'fresh')))
