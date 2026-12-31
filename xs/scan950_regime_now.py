"""950 scan (not a test): today's regime reads from 948a / 949 on Yahoo daily bars through the Dec 30 2026 close."""
import sys, json, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
import report_943_remodel as R9
RAW = '/home/claude/data938/raw/'; AGG = R9.AGG
L54 = sorted({f.split('/')[-1].split('_')[0] for f in glob.glob(R9.LSE + '*_15m_*.parquet')} - {'SPY'})
def yd(tk):
    r = json.load(open(f'{RAW}{tk}_1d.json'))['chart']['result'][0]; q = r['indicators']['quote'][0]
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize())
    d = d.dropna(subset=['open', 'high', 'low', 'close']); d['volume'] = d.volume.fillna(0); return d[~d.index.duplicated(keep='last')].sort_index()
regs = {}; moms = {}; last = {}
for tk in L54:
    try: d = yd(tk)
    except Exception: continue
    regs[tk] = pd.Series(np.asarray(run_state_machine(d)[0]), index=d.index); lp = np.log(d.close); moms[tk] = (lp.shift(21) - lp.shift(252)).iloc[-1]; last[tk] = d.index[-1]
R = pd.DataFrame(regs).sort_index(); bs = (R == -1).sum(axis=1) / R.notna().sum(axis=1)
print(f"BEARSHARE (share of {R.shape[1]} names with a bear daily vector), last 10 closes: " + ', '.join(f"{d:%m-%d} {v:.0%}" for d, v in bs.tail(10).items()))
print(f"last bar dates: {pd.Series(last).value_counts().to_dict()}")
g = yd('IDX_GSPC'); W = g.resample('W-FRI').agg(AGG).dropna(subset=['close']); wr = pd.Series(np.asarray(run_state_machine(W)[0]), index=W.index)
print(f"S&P 500 weekly vector, last 6 weeks: " + ', '.join(f"{d:%m-%d} {'bull' if v == 1 else 'bear'}" for d, v in wr.tail(6).items()))
for tk in ('ORCL', 'MSFT', 'AAPL', 'ANT', 'QQQ', 'RKT', 'W', 'AFRM', 'SNOW', 'DDOG', 'WDC', 'WMT', 'RIVN', 'LULU'):
    try: d = yd(tk)
    except Exception: print(tk, 'no data'); continue
    lp = np.log(d.close); m = (lp.shift(21) - lp.shift(252)).iloc[-1]; rg = np.asarray(run_state_machine(d)[0])[-1]
    print(f"  {tk:5s} 12-1 month return {m:+.0%} | daily vector {'bull' if rg == 1 else 'bear'} | close {d.close.iloc[-1]:.2f} ({d.index[-1]:%m-%d})")
