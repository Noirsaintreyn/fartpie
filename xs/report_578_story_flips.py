"""Nov 30 2026 (Rey: flips with a story/reason behind them should be valued differently from a pure technical move): SEC 8-K item codes as the point-in-time 'story' (news archive is not available; 8-K is the only complete, dated, free corporate-event record).
Story = an 8-K filed from 3 calendar days before the flip day through the flip day (the flip day's close is known, entry is next open). Categories by item code (declared): ANY (any 8-K with an item other than 9.01 exhibits / 5.07 vote results), EARN (2.02 results of operations), DEAL (1.01 material agreement, 2.01 acquisition/disposition, 8.01 other events), FIN (3.02 unregistered equity sale, 2.03 new financial obligation, 3.01 delisting notice, 1.03 bankruptcy - declared WORSE). Compared with flips with no 8-K in the window. Books: large 54 (b302, vector exit) and small sub-$5 (flip_history, winsorized + raw). 4 tests x 2 books = 8, |t|>=2.7 in test, same sign train/22-23/24-26 in the declared direction (FIN: negative)."""
import sys, os, pickle, time, concurrent.futures as cf, requests, numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); sys.path.insert(0, '.'); import report_561_anchored_vwap_flips as R; import catalysts as C
CF = R.S + 'k8_cache.pkl'; K = pickle.load(open(CF, 'rb')) if os.path.exists(CF) else {}
def pull(tk):
    if tk in K: return tk, K[tk]
    try:
        c = C._cik(tk); j = requests.get(f'https://data.sec.gov/submissions/CIK{c:010d}.json', headers=C.H, timeout=30).json(); fl = j['filings']; frames = [pd.DataFrame({k: fl['recent'][k] for k in ('filingDate', 'form', 'items')})]
        for f in fl.get('files', []):
            time.sleep(.12); frames.append(pd.DataFrame({k: requests.get(f"https://data.sec.gov/submissions/{f['name']}", headers=C.H, timeout=30).json()[k] for k in ('filingDate', 'form', 'items')}))
        d = pd.concat(frames); d = d[d.form.isin(['8-K', '8-K/A'])]; d['filingDate'] = pd.to_datetime(d.filingDate); return tk, d[['filingDate', 'items']].reset_index(drop=True)
    except Exception as e: return tk, None
F = pd.read_csv('flip_history.csv', parse_dates=['d']); F['y'] = F.r.clip(F.r.quantile(.05), F.r.quantile(.95)); F['raw'] = F.r; F['day'] = F.d.dt.normalize()
B = pd.read_parquet(R.S + 'b302.parquet'); B['day'] = pd.to_datetime(B.entry).dt.normalize(); B['y'] = B.ret; B['raw'] = B.ret
names = sorted(set(F.tk) | set(B.tk)); t0 = time.time()
with cf.ThreadPoolExecutor(4) as ex:
    for tk, d in ex.map(pull, names): K[tk] = d
pickle.dump(K, open(CF, 'wb')); print(f'8-K history pulled for {sum(v is not None for v in K.values())}/{len(names)} names in {time.time()-t0:.0f}s')
CATS = {'ANY': lambda it: bool(set(it.split(',')) - {'9.01', '5.07', ''}), 'EARN': lambda it: '2.02' in it.split(','), 'DEAL': lambda it: bool({'1.01', '2.01', '8.01'} & set(it.split(','))), 'FIN': lambda it: bool({'3.02', '2.03', '3.01', '1.03'} & set(it.split(',')))}
def tag(D):
    out = {c: [] for c in CATS}; cov = []
    for t, d in zip(D.tk, D.day):
        k = K.get(t)
        if k is None or not len(k): [out[c].append(np.nan) for c in CATS]; cov.append(False); continue
        w = k[(k.filingDate >= d - pd.Timedelta(days=3)) & (k.filingDate <= d)]; cov.append(True)
        for c, fn in CATS.items(): out[c].append(float(any(fn(str(i)) for i in w['items'])))
    for c in CATS: D[c] = out[c]
    D['cov'] = cov; return D
def test(D, c, y, tag_, med=False, sign=1):
    out = f'   {tag_:<10}'; rr = {}
    for per, sel in (('train', D.era == '2019-21'), ('test', D.era != '2019-21'), ('2022-23', D.era == '2022-23'), ('2024-26', D.era == '2024-26')):
        g = D[sel & D[c].notna()]; on = g[c] > 0
        if on.sum() < 20: out += f'| {per}: n_on={int(on.sum())} '; continue
        f = sm.OLS(g[y], sm.add_constant(on.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.day)[0]}); rr[per] = (f.params.iloc[1], f.tvalues.iloc[1])
        out += f'| {per}: on{int(on.sum()):5d}/{len(g):5d} {f.params.iloc[1]*100:+6.2f}pp t{f.tvalues.iloc[1]:+5.1f}' + (f' med {g[y][on].median()*100:+5.1f}/{g[y][~on].median()*100:+5.1f} ' if med else ' ')
    print(out); te = rr.get('test')
    if te and abs(te[1]) >= 2.7 and np.sign(te[0]) == sign and all(p in rr and np.sign(rr[p][0]) == sign for p in ('train', '2022-23', '2024-26')): print(f'   >> ADMIT {tag_} test t {te[1]:+.1f}')
for nm, D in (('LARGE 54', B), ('SMALL sub-$5', F)):
    D = tag(D.reset_index(drop=True)); D['era'] = R.eraof(D.day); print(f'\n===== {nm}: flips {len(D)}, with 8-K history {D["cov"].mean():.0%}; share with any 8-K in window {D.ANY.mean():.0%}, EARN {D.EARN.mean():.0%}, DEAL {D.DEAL.mean():.0%}, FIN {D.FIN.mean():.0%}')
    for c in CATS: test(D, c, 'y', c, med=(nm != 'LARGE 54'), sign=-1 if c == 'FIN' else 1)
    if nm != 'LARGE 54': print('   (raw mean)'); [test(D, c, 'raw', c + '_raw', med=True, sign=-1 if c == 'FIN' else 1) for c in CATS]
