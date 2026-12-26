# 902 data: Russell add lists (FTSE Russell PDFs), S&P 500 removals (Wikipedia), Yahoo daily, FINRA short interest, Yahoo earnings + buybacks.
import re, glob, json, os, sys, time, subprocess, pickle, warnings
import pandas as pd, numpy as np
warnings.filterwarnings('ignore')
D = '/home/claude/data902'
A = pd.read_pickle('/home/claude/data833/flips837.pkl')['A']
SC = sorted(A[A.book == 'sc'].tk.unique()); LC = sorted(set(A[A.book == 'lc'].tk.unique()) - {'SPY'})
# ---- Russell adds
IND = r'(Basic Materials|Consumer Discretionary|Consumer Staples|Energy|Financials|Health Care|Industrials|Real Estate|Technology|Telecommunications|Utilities)'
rx = re.compile(r'^\s*(.+?)\s{1,}([A-Z][A-Z0-9.\-]{0,6})\s+' + IND + r'\s*$')
RECON = {'2023': ('2023-05-19', '2023-06-23'), '2024': ('2024-05-24', '2024-06-28'), '2025': ('2025-05-23', '2025-06-27'),
         '2026': ('2026-05-22', '2026-06-26'), '2026D': ('2026-11-13', '2026-12-11')}
def key_of(f):
    d = re.search(r'(\d{8})', f).group(1)
    for k, (a, b) in RECON.items():
        if pd.Timestamp(a) - pd.Timedelta(days=7) <= pd.Timestamp(d) <= pd.Timestamp(b) + pd.Timedelta(days=1): return k, pd.Timestamp(d)
rus = []
for f in glob.glob(f'{D}/rus/*.txt'):
    k, d = key_of(f)
    for line in open(f):
        m = rx.match(line)
        if m: rus.append((k, d, m.group(2), 'micro' if 'rmicro' in f else 'r3000'))
R = pd.DataFrame(rus, columns=['recon', 'list', 'tk', 'idx'])
last = R.groupby('recon').list.transform('max'); F = R[R.list == last].drop_duplicates(['recon', 'tk'])   # on the final list
first = R.groupby(['recon', 'tk']).list.min().rename('first_seen')
F = F.join(first, on=['recon', 'tk'])
F['list0'] = F.recon.map(lambda k: pd.Timestamp(RECON[k][0])); F['eff'] = F.recon.map(lambda k: pd.Timestamp(RECON[k][1]))
F['first_seen'] = F[['first_seen', 'list0']].max(axis=1)  # 2023: only the final list exists, assume listed from day 1
F.to_pickle(f'{D}/russell_adds.pkl'); print('russell adds', F.groupby('recon').size().to_dict())
# ---- S&P 500 removals
t = pd.read_csv('/home/claude/data902/wiki/sp500repo/S&P 500 Ticker Intervals.csv')  # github fja05680/sp500 (Wikipedia dropped its changes table)
S = pd.DataFrame({'date': pd.to_datetime(t.end_date), 'tk': t.ticker.str.replace('.', '-', regex=False), 'co': t.company}).dropna(subset=['date'])
S = S[S.date >= '2017-06-01']; S.to_pickle(f'{D}/sp500_removed.pkl'); print('sp500 removals since mid-2017', len(S))
# ---- Yahoo daily
import yfinance as yf
tks = sorted(set(F.tk) | set(SC) | set(LC) | set(S.tk) | {'IWM', 'SPY', 'QQQ'})
fn = f'{D}/daily.pkl'
P = pd.read_pickle(fn) if os.path.exists(fn) else {}
todo = [x for x in tks if x not in P]
for i in range(0, len(todo), 120):
    ch = todo[i:i + 120]
    try:
        d = yf.download(ch, start='2017-06-01', end='2026-12-27', auto_adjust=True, progress=False, threads=True, group_by='ticker')
    except Exception as e:
        print('err', e); time.sleep(20); continue
    for x in ch:
        try:
            z = d[x].dropna(how='all')
            if len(z): P[x] = z[['Open', 'High', 'Low', 'Close', 'Volume']]
        except Exception: pass
    pd.to_pickle(P, fn); print('yahoo', i + len(ch), '/', len(todo), 'have', len(P)); time.sleep(2)
print('daily have', len(P), 'of', len(tks))
# ---- FINRA short interest
fn = f'{D}/finra_si.pkl'
SI = pd.read_pickle(fn) if os.path.exists(fn) else {}
for x in sorted(set(SC) | set(LC)):
    if x in SI: continue
    body = json.dumps({"limit": 5000, "fields": ["settlementDate", "symbolCode", "currentShortPositionQuantity", "averageDailyVolumeQuantity", "daysToCoverQuantity"],
                       "compareFilters": [{"compareType": "EQUAL", "fieldName": "symbolCode", "fieldValue": x}]})
    r = subprocess.run(['curl', '-s', '--max-time', '60', '-X', 'POST', 'https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest',
                        '-H', 'Content-Type: application/json', '-H', 'Accept: application/json', '--data-binary', body], capture_output=True, text=True)
    try: SI[x] = pd.DataFrame(json.loads(r.stdout)) if r.stdout.strip() else pd.DataFrame()
    except Exception: SI[x] = pd.DataFrame()
    if len(SI) % 50 == 0: pd.to_pickle(SI, fn)
pd.to_pickle(SI, fn); print('finra names', len(SI), 'nonempty', sum(len(v) > 0 for v in SI.values()))
# ---- earnings dates + buybacks (lc)
fn = f'{D}/earn.pkl'
E = pd.read_pickle(fn) if os.path.exists(fn) else {}
for x in LC:
    if x in E: continue
    try:
        T = yf.Ticker(x); ed = T.get_earnings_dates(limit=48)
        cf = T.cashflow; rep = cf.loc['Repurchase Of Capital Stock'] if 'Repurchase Of Capital Stock' in cf.index else None
        mc = T.fast_info.get('marketCap', np.nan)
        E[x] = dict(ed=ed, rep=rep, mc=mc)
    except Exception as e:
        print('earn err', x, e); time.sleep(5)
    time.sleep(1)
pd.to_pickle(E, fn); print('earn names', len(E))
