"""822 data: Yahoo analyst actions + SEC 8-K items for the 54 live-book names."""
import time, json, requests, pandas as pd, yfinance as yf
OUT = '/home/claude/data822/'; H = {'User-Agent': 'quant-research-bot research@example.com'}
NAMES = sorted(pd.read_pickle('/home/claude/data772/f782.pkl').tk.unique()); print(len(NAMES), 'names')
A = []
for t in NAMES:
    for k in range(3):
        try:
            u = yf.Ticker(t.replace('.', '-')).upgrades_downgrades
            if u is not None and len(u): u = u.reset_index(); u['tk'] = t; A.append(u)
            break
        except Exception as e: time.sleep(3)
    time.sleep(0.4)
A = pd.concat(A); A.to_pickle(OUT + 'analyst.pkl'); print('analyst actions', len(A), A.tk.nunique(), 'names', A.GradeDate.min(), A.GradeDate.max())
tick = requests.get('https://www.sec.gov/files/company_tickers.json', headers=H, timeout=30).json(); cik = {v['ticker'].upper(): str(v['cik_str']).zfill(10) for v in tick.values()}
rows = []
def take(f):
    for i, form in enumerate(f['form']):
        if form in ('8-K', '8-K/A'): rows.append(dict(tk=t, form=form, accept=f['acceptanceDateTime'][i], items=f.get('items', [''] * len(f['form']))[i], filed=f['filingDate'][i]))
for t in NAMES:
    c = cik.get(t.replace('.', '-')) or cik.get(t)
    if not c: print('no cik', t); continue
    j = requests.get(f'https://data.sec.gov/submissions/CIK{c}.json', headers=H, timeout=30).json(); time.sleep(0.15); take(j['filings']['recent'])
    for fl in j['filings'].get('files', []):
        if fl.get('filingTo', '9999') >= '2019-01-01': take(requests.get('https://data.sec.gov/submissions/' + fl['name'], headers=H, timeout=30).json()); time.sleep(0.15)
K = pd.DataFrame(rows); K.to_pickle(OUT + 'k8.pkl'); print('8-Ks', len(K), K.tk.nunique(), 'names', K.filed.min(), K.filed.max())
