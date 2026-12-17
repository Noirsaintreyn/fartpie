"""772 data: Yahoo daily OHLCV + split actions for midsmall_universe.txt, SEC former names per CIK."""
import json, time, sys, requests, pandas as pd, yfinance as yf
OUT = '/home/claude/data772/'; H = {'User-Agent': 'research rey@example.com'}
U = [l.strip().upper() for l in open('/home/claude/wt_main/midsmall_universe.txt') if l.strip() and not l.startswith('#')]
D = {}
for i in range(0, len(U), 80):
    ch = U[i:i + 80]
    for att in range(3):
        try:
            X = yf.download(ch, start='2017-06-01', interval='1d', group_by='ticker', progress=False, auto_adjust=False, actions=True, threads=True); break
        except Exception as e: print('retry', e); time.sleep(5)
    for tk in ch:
        try:
            q = X[tk].dropna(subset=['Close']).rename(columns=str.lower)
            if len(q) > 150: D[tk] = q[['open', 'high', 'low', 'close', 'volume', 'stock splits']]
        except Exception: pass
    print(i, len(D), flush=True); time.sleep(1)
pd.to_pickle(D, OUT + 'daily.pkl')
m = requests.get('https://www.sec.gov/files/company_tickers.json', headers=H, timeout=30).json()
cik = {v['ticker'].upper().replace('-', '.'): int(v['cik_str']) for v in m.values()}
cik.update({k.replace('.', '-'): v for k, v in list(cik.items())})
FN = {}
for tk in U:
    c = cik.get(tk)
    if not c: continue
    try:
        j = requests.get(f'https://data.sec.gov/submissions/CIK{c:010d}.json', headers=H, timeout=25).json()
        FN[tk] = dict(cik=c, former=j.get('formerNames', []), name=j.get('name'))
    except Exception as e: print(tk, e)
    time.sleep(0.12)
json.dump(FN, open(OUT + 'sec_names.json', 'w')); print('sec', len(FN), 'of', len(U))
