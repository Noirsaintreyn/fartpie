"""809 data, resumable: Yahoo daily for fresh symbols (FINRA stock lists minus the 738 file), skipping warrants/units/rights; rate-limit aware."""
import json, urllib.request, time, pickle, os, pandas as pd, yfinance as yf, collections, sys
src = open('/home/claude/data808/pull_809.log').read()
U = 'https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest'
def post(b):
    for a in range(4):
        try:
            r = urllib.request.Request(U, data=json.dumps(b).encode(), headers={'Content-Type': 'application/json', 'Accept': 'application/json'})
            t = urllib.request.urlopen(r, timeout=120).read(); return json.loads(t) if t else []
        except Exception: time.sleep(5 * (a + 1))
    return []
cache = '/home/claude/data808/fresh_syms.pkl'
if os.path.exists(cache): syms = pickle.load(open(cache, 'rb'))
else:
    S = pd.read_pickle('/home/claude/data808/si.pkl'); dates = sorted(d for d in S.settlementDate.unique() if d[5:7] in ('06', '12') and d[8:10] in ('13', '14', '15'))
    syms = set()
    for d in dates:
        off = 0
        while True:
            p = post({'limit': 5000, 'offset': off, 'fields': ['symbolCode', 'marketClassCode'], 'compareFilters': [{'compareType': 'equal', 'fieldName': 'settlementDate', 'fieldValue': d}]})
            syms |= {x['symbolCode'] for x in p if x['marketClassCode'] in ('NYSE', 'NNM', 'SC', 'AMEX')}
            if len(p) < 5000: break
            off += 5000
    pickle.dump(syms, open(cache, 'wb'))
old = set(pd.read_pickle('/home/claude/data772/daily.pkl').keys()) | set(pd.read_pickle('/home/claude/data772/f782.pkl').tk.unique())
junk = lambda s: len(s) == 5 and s[-1] in 'WURZ'
out = '/home/claude/data808/fresh809.pkl'; D = pickle.load(open(out, 'rb')) if os.path.exists(out) else {}
done = set(D) | (set(pickle.load(open('/home/claude/data808/fresh_none.pkl', 'rb'))) if os.path.exists('/home/claude/data808/fresh_none.pkl') else set())
todo = sorted(s for s in syms if s not in old and s.isalpha() and len(s) <= 5 and not junk(s) and s not in done)
print('to pull', len(todo), 'have', len(D), flush=True); none = set(done) - set(D)
i = 0
while i < len(todo):
    ch = todo[i:i + 50]
    d = yf.download(ch, start='2017-06-01', end='2026-12-19', progress=False, auto_adjust=True, threads=True, group_by='ticker')
    errs = yf.shared._ERRORS if hasattr(yf, 'shared') else {}
    rl = sum('Rate' in str(v) for v in errs.values()) if errs else 0
    if rl > 5: print('rate limited, sleeping', flush=True); time.sleep(90); continue
    for t in ch:
        try:
            q = d[t].dropna(how='all') if len(ch) > 1 else d.dropna(how='all')
            if len(q) > 250: D[t] = q[['Open', 'High', 'Low', 'Close', 'Volume']].rename(columns=str.lower)
            elif t not in errs or 'Rate' not in str(errs.get(t, '')): none.add(t)
        except Exception: none.add(t)
    i += 50
    if (i // 50) % 10 == 0:
        pickle.dump(D, open(out, 'wb')); pickle.dump(none, open('/home/claude/data808/fresh_none.pkl', 'wb')); print(i, 'pulled, with data', len(D), flush=True)
    time.sleep(3)
pickle.dump(D, open(out, 'wb')); pickle.dump(none, open('/home/claude/data808/fresh_none.pkl', 'wb')); print('done', len(D), flush=True)
