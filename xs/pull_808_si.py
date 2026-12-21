"""808 data: FINRA consolidated short interest for the LC + SC names, every settlement date 2018-06 -> 2026-12."""
import json, urllib.request, urllib.error, time, pickle, os, pandas as pd, numpy as np
U = 'https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest'; OUT = '/home/claude/data808/si.pkl'
def post(b):
    for a in range(4):
        try:
            r = urllib.request.Request(U, data=json.dumps(b).encode(), headers={'Content-Type': 'application/json', 'Accept': 'application/json'})
            t = urllib.request.urlopen(r, timeout=90).read(); return json.loads(t) if t else []
        except urllib.error.HTTPError as e:
            if e.code == 400: raise
            time.sleep(5 * (a + 1))
        except Exception: time.sleep(5 * (a + 1))
    return []
eq = lambda f, v: {'compareType': 'equal', 'fieldName': f, 'fieldValue': v}
syms = sorted(set(pd.read_pickle('/home/claude/data772/f782.pkl').tk.unique()) | set(pd.read_pickle('/home/claude/data772/daily.pkl').keys()))
# settlement dates: probe around the 15th and the month end
dates = []
for m in pd.period_range('2018-06', '2026-12', freq='M'):
    for base in (pd.Timestamp(m.year, m.month, 15), m.to_timestamp(how='end').normalize()):
        for k in range(6):
            d = base - pd.tseries.offsets.BDay(k) if k else (base if base.weekday() < 5 else base - pd.tseries.offsets.BDay(1))
            if d > pd.Timestamp('2026-12-20'): break
            if post({'limit': 1, 'compareFilters': [eq('settlementDate', f'{d:%Y-%m-%d}')]}): dates.append(f'{d:%Y-%m-%d}'); break
print('settlement dates', len(dates), dates[:2], dates[-2:], flush=True)
F = ['settlementDate', 'symbolCode', 'currentShortPositionQuantity', 'averageDailyVolumeQuantity', 'daysToCoverQuantity']
rows = []; dom_ok = True
for i, d in enumerate(dates):
    got = None
    if dom_ok:
        try: got = post({'limit': 5000, 'fields': F, 'compareFilters': [eq('settlementDate', d)], 'domainFilters': [{'fieldName': 'symbolCode', 'values': syms}]})
        except urllib.error.HTTPError: dom_ok = False; print('domain filter not allowed, paging', flush=True)
    if got is None:
        got = []; off = 0
        while True:
            p = post({'limit': 5000, 'offset': off, 'fields': F, 'compareFilters': [eq('settlementDate', d)]}); got += [x for x in p if x['symbolCode'] in set(syms)]
            if len(p) < 5000: break
            off += 5000
    rows += got
    if i % 20 == 0: print(i, d, len(got), flush=True)
S = pd.DataFrame(rows); S.to_pickle(OUT); print('rows', len(S), 'symbols', S.symbolCode.nunique())
