"""809 data: exchange-listed symbols from FINRA short-interest lists (Jun/Dec 2018-2026) not in the 738 file -> Yahoo daily 2017-06+."""
import json, urllib.request, time, pickle, os, pandas as pd, yfinance as yf, collections
U = 'https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest'
def post(b):
    for a in range(4):
        try:
            r = urllib.request.Request(U, data=json.dumps(b).encode(), headers={'Content-Type': 'application/json', 'Accept': 'application/json'})
            t = urllib.request.urlopen(r, timeout=120).read(); return json.loads(t) if t else []
        except Exception as e: time.sleep(5 * (a + 1))
    return []
S = pd.read_pickle('/home/claude/data808/si.pkl'); dates = sorted(d for d in S.settlementDate.unique() if d[5:7] in ('06', '12') and d[8:10] in ('13', '14', '15'))
print('dates', dates, flush=True)
syms = collections.Counter(); cls = collections.Counter()
for d in dates:
    off = 0
    while True:
        p = post({'limit': 5000, 'offset': off, 'fields': ['symbolCode', 'marketClassCode'], 'compareFilters': [{'compareType': 'equal', 'fieldName': 'settlementDate', 'fieldValue': d}]})
        for x in p:
            cls[x['marketClassCode']] += 1
            if x['marketClassCode'] in ('NYSE', 'NNM', 'SC', 'AMEX'): syms[x['symbolCode']] += 1   # stocks; ARCA/BZX are mostly ETFs
        if len(p) < 5000: break
        off += 5000
    print(d, len(syms), flush=True)
print('market classes', cls.most_common(15), flush=True)
old = set(pd.read_pickle('/home/claude/data772/daily.pkl').keys()) | set(pd.read_pickle('/home/claude/data772/f782.pkl').tk.unique())
todo = sorted(s for s in syms if s not in old and s.isalpha() and len(s) <= 5)
print('fresh symbols to pull', len(todo), flush=True)
out = '/home/claude/data808/fresh809.pkl'; D = pickle.load(open(out, 'rb')) if os.path.exists(out) else {}
todo = [t for t in todo if t not in D]
for i in range(0, len(todo), 150):
    ch = todo[i:i + 150]
    for a in range(3):
        try: d = yf.download(ch, start='2017-06-01', end='2026-12-19', progress=False, auto_adjust=True, threads=True, group_by='ticker'); break
        except Exception: time.sleep(30)
    for t in ch:
        try:
            q = d[t].dropna(how='all') if len(ch) > 1 else d.dropna(how='all')
            D[t] = q[['Open', 'High', 'Low', 'Close', 'Volume']].rename(columns=str.lower) if len(q) > 250 else None
        except Exception: D[t] = None
    if (i // 150) % 5 == 0: pickle.dump(D, open(out, 'wb')); print(i + len(ch), 'pulled, with data', sum(v is not None for v in D.values()), flush=True)
    time.sleep(2)
pickle.dump(D, open(out, 'wb')); print('done', sum(v is not None for v in D.values()), flush=True)
