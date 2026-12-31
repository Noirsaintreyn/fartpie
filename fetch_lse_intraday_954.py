"""Fetch 5m (and optionally 1m) LSE candles for the 54 research names, for test 954 (HTF rejection -> lower-timeframe entries).
Uses fetch_lse_ohlcv.fetch_ohlcv and the LSE_API_KEY in your own .env; files land in lse_ohlcv_cache/ like the 15m ones.
    python fetch_lse_intraday_954.py            # 5m, 2018-01-01 -> 2026-12-31
    python fetch_lse_intraday_954.py 1m test    # checks whether 1m exists (one name, one week)
    python fetch_lse_intraday_954.py 1m         # 1m for all names (large: roughly 5x the 5m size)"""
import sys, time
import pandas as pd
from fetch_lse_ohlcv import fetch_ohlcv
NAMES = ('AAPL ABNB ADBE AMD AMZN APP AVGO BA BKNG C CAT CMG COIN COST CRM CRWD CVNA DIS DLTR ENPH FDX GEV GOOGL GS HD HOOD IBM JPM LLY LMT LRCX LULU MCD META '
         'MSFT MU NFLX NVDA ORCL OXY PANW PENN PLTR PYPL QCOM SBUX SMCI TGT TSLA UBER UNH UPS WMT WYNN').split()
tf = sys.argv[1] if len(sys.argv) > 1 else '5m'
if len(sys.argv) > 2 and sys.argv[2] == 'test':
    d = fetch_ohlcv('AAPL', tf, pd.Timestamp('2026-12-01'), pd.Timestamp('2026-12-08'), use_cache=False); print(tf, len(d), 'rows'); print(d.head(3)); sys.exit()
for k, s in enumerate(NAMES):
    t0 = time.time()
    try: d = fetch_ohlcv(s, tf, pd.Timestamp('2018-01-01'), pd.Timestamp('2026-12-31')); print(f"{k + 1}/{len(NAMES)} {s} {tf}: {len(d):,} rows ({time.time() - t0:.0f}s)", flush=True)
    except Exception as e: print(f"{s} failed: {e}", flush=True)
