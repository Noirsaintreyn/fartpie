# 902 T7 (Russell deletions) + T8 (S&P 400/600 adds and deletions).
import sys, re, glob, os, time; sys.path.insert(0, '/home/claude/fartpie/xs')
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from lib902 import bulls, overlay, tstat, verdict
D9 = '/home/claude/data902'
IND = r'(Basic Materials|Consumer Discretionary|Consumer Staples|Energy|Financials|Health Care|Industrials|Real Estate|Technology|Telecommunications|Utilities)'
rx = re.compile(r'^\s*(.+?)\s{1,}([A-Z][A-Z0-9.\-]{0,6})\s+' + IND + r'\s*$')
RECON = {'2023': ('2023-05-19', '2023-06-23'), '2024': ('2024-05-24', '2024-06-28'), '2025': ('2025-05-23', '2025-06-27'), '2026': ('2026-05-22', '2026-06-26'), '2026D': ('2026-11-13', '2026-12-11')}
def key_of(f):
    d = pd.Timestamp(re.search(r'(\d{8})', f).group(1))
    for k, (a, b) in RECON.items():
        if pd.Timestamp(a) - pd.Timedelta(days=7) <= d <= pd.Timestamp(b) + pd.Timedelta(days=1): return k, d
rows = []
for f in glob.glob(f'{D9}/rusdel/*.txt'):
    k, d = key_of(f)
    for line in open(f):
        m = rx.match(line)
        if m: rows.append((k, d, m.group(2)))
R = pd.DataFrame(rows, columns=['recon', 'list', 'tk']); R = R[R.list == R.groupby('recon').list.transform('max')].drop_duplicates(['recon', 'tk'])
R['first_seen'] = R.recon.map(lambda k: pd.Timestamp(RECON[k][0])); R['eff'] = R.recon.map(lambda k: pd.Timestamp(RECON[k][1]))
print('Russell deletions per recon:', R.groupby('recon').size().to_dict())
SP = []
for f, idx in [('/home/claude/data888/w_List_of_S_26P_400_companies.html', 400), ('/home/claude/data888/w_List_of_S_26P_600_companies.html', 600)]:
    t = pd.read_html(f)[1]; t.columns = ['date', 'add', 'add_co', 'rem', 'rem_co', 'why']
    t['date'] = pd.to_datetime(t.date, errors='coerce'); t = t[t.date >= '2017-06-01']
    for _, r in t.iterrows():
        if isinstance(r['add'], str) and r['add'].strip(): SP.append(dict(idx=idx, kind='add', tk=r['add'].strip().replace('.', '-'), date=r.date))
        if isinstance(r['rem'], str) and r['rem'].strip(): SP.append(dict(idx=idx, kind='del', tk=r['rem'].strip().replace('.', '-'), date=r.date))
SP = pd.DataFrame(SP); print('S&P 400/600 changes since mid-2017:', SP.groupby(['idx', 'kind']).size().to_dict())
P = pd.read_pickle(f'{D9}/daily.pkl'); fn2 = f'{D9}/daily2.pkl'; P2 = pd.read_pickle(fn2) if os.path.exists(fn2) else {}
need = sorted((set(R.tk) | set(SP.tk)) - set(P) - set(P2))
if need:
    import yfinance as yf
    for i in range(0, len(need), 120):
        ch = need[i:i + 120]
        try: d = yf.download(ch, start='2017-06-01', end='2026-12-27', auto_adjust=True, progress=False, threads=True, group_by='ticker')
        except Exception as e: print('err', e); time.sleep(20); continue
        for x in ch:
            try:
                z = d[x].dropna(how='all')
                if len(z): P2[x] = z[['Open', 'High', 'Low', 'Close', 'Volume']]
            except Exception: pass
        pd.to_pickle(P2, fn2); time.sleep(2)
P.update(P2); iwm = P['IWM']; days = iwm.index
def xr(z, a, b, fa='Close'):
    if a < 0 or b >= len(days): return np.nan
    x0 = z[fa].iloc[a]; x1 = z.Close.iloc[b]
    return (x1 / x0 - 1) - (iwm.Close.iloc[b] / iwm[fa].iloc[a] - 1) if x0 > 0 and x1 > 0 else np.nan
# ---- T7 raw
out = []
for _, r in R.iterrows():
    if r.tk not in P: continue
    z = P[r.tk].reindex(days); i0 = days.searchsorted(r.first_seen, side='right'); ie = days.searchsorted(r.eff)
    if ie >= len(days) or days[ie] != r.eff: continue
    out.append(dict(recon=r.recon, tk=r.tk, sell=xr(z, i0, ie, 'Open'), g5=xr(z, ie, ie + 5), g20=xr(z, ie, ie + 20)))
X7 = pd.DataFrame(out)
print('\nT7 raw: Russell deletions minus IWM (%) - names with Yahoo data (deletions that delisted are missing)')
for c in ['sell', 'g5', 'g20']: print(c, X7.groupby('recon')[c].agg(n='count', mean=lambda v: v.mean() * 100, med=lambda v: v.median() * 100, t=tstat).round(2).to_dict('index'))
B = bulls(); B['RUSD'] = False
for _, r in R.iterrows():
    m = B.tk == r.tk
    if not m.any(): continue
    ie = days.searchsorted(r.eff); e20 = days[ie + 20] if ie + 20 < len(days) else r.eff + pd.Timedelta(days=30)
    B.loc[m & (B.d > r.eff) & (B.d <= e20), 'RUSD'] = True
print('\nRUSD (bull flip on a Russell deletion in the 20 sessions after recon):')
R7 = overlay(B, B.RUSD, 'RUSD') if B.RUSD.any() else pd.DataFrame(); print('flagged', int(B.RUSD.sum()))
# ---- T8 raw
out = []
for _, r in SP.iterrows():
    if r.tk not in P: continue
    z = P[r.tk].reindex(days); ie = days.searchsorted(r.date)
    if ie < 6 or ie + 20 >= len(days): continue
    w = z.Close.iloc[ie - 6: ie + 21]
    if w.isna().any(): continue
    out.append(dict(idx=r.idx, kind=r.kind, tk=r.tk, yr=r.date.year, pre=xr(z, ie - 6, ie - 1), post5=xr(z, ie - 1, ie + 4), post20=xr(z, ie + 4, ie + 19)))
X8 = pd.DataFrame(out)
print('\nT8 raw: S&P 400/600 changes, minus IWM (%), events still trading 20 sessions later')
print(X8.groupby(['idx', 'kind'])[['pre', 'post5', 'post20']].agg(['count', 'mean']).mul([1, 100, 1, 100, 1, 100]).round(2).to_string())
for k in ['add', 'del']:
    g = X8[X8.kind == k]; print(k, 'by year pre/post5/post20 %:', ' '.join(f"{y}:{v.pre.mean() * 100:+.1f}/{v.post5.mean() * 100:+.1f}/{v.post20.mean() * 100:+.1f}({len(v)})" for y, v in g.groupby('yr')))
    for c in ['pre', 'post5', 'post20']: print(f'   {k} {c}: t {tstat(g[c]):.2f}')
B['SPAD'] = False; B['SPDR'] = False
for _, r in SP.iterrows():
    m = B.tk == r.tk
    if not m.any(): continue
    ie = days.searchsorted(r.date)
    if ie < 6 or ie + 20 >= len(days): continue
    if r.kind == 'add': B.loc[m & (B.d >= days[ie - 5]) & (B.d <= days[ie - 1]), 'SPAD'] = True
    else: B.loc[m & (B.d >= days[ie]) & (B.d <= days[ie + 20]), 'SPDR'] = True
for f_ in ['SPAD', 'SPDR']:
    print(f'\n{f_}: flagged', int(B[f_].sum()))
    if B[f_].any(): Rr = overlay(B, B[f_], f_); print('verdict', verdict(Rr))
pd.to_pickle(dict(X7=X7, X8=X8, R=R, SP=SP), f'{D9}/r902g.pkl')
