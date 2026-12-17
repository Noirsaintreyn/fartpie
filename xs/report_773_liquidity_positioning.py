"""Report 773 (IDEOLOGY 773): Treasury cash / Fed net liquidity and NQ futures positioning as overlays. Declared before results."""
import sys, numpy as np, pandas as pd, requests, warnings, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N
from report_757_macro_intensity import prior
from report_759_overlays import fred
READS = ['LIQ', 'TGA', 'SQZ']
q = yf.download('QQQ', start='2009-01-01', progress=False, auto_adjust=True)['Close']; q = (q.iloc[:, 0] if isinstance(q, pd.DataFrame) else q); q.index = pd.DatetimeIndex(q.index).tz_localize(None).normalize(); idx = q.index
def onto(s, lag_days):
    s = s.copy(); s.index = s.index + pd.Timedelta(days=lag_days); s = s[~s.index.duplicated(keep='last')]
    return s.reindex(idx.union(s.index)).ffill().reindex(idx)
wal, tga, rrp = fred('WALCL'), fred('WTREGEN'), fred('WLRRAL')
H = pd.concat([wal, tga, rrp], axis=1).dropna(); H.columns = ['wal', 'tga', 'rrp']; H['nl'] = H.wal - H.tga - H.rrp
R = pd.DataFrame(index=idx)
R['nl'] = onto(H.nl, 2); R['tga'] = onto(H.tga, 2)
R['LIQ'] = onto((H.nl - H.nl.shift(4) > 0).astype(float).where(H.nl.shift(4).notna()), 2)
R['TGA'] = onto((H.tga - H.tga.shift(4) < 0).astype(float).where(H.tga.shift(4).notna()), 2)
rows = []
for off in range(0, 20000, 5000):
    j = requests.get('https://publicreporting.cftc.gov/resource/gpe5-46if.json', params={'cftc_contract_market_code': '209742', '$limit': 5000, '$offset': off, '$order': 'report_date_as_yyyy_mm_dd'}, timeout=60).json()
    rows += j
    if len(j) < 5000: break
C = pd.DataFrame(rows); C['d'] = pd.to_datetime(C.report_date_as_yyyy_mm_dd)
for c in ('lev_money_positions_long', 'lev_money_positions_short', 'open_interest_all'): C[c] = pd.to_numeric(C[c])
C = C.drop_duplicates('d').set_index('d').sort_index(); C['net'] = (C.lev_money_positions_long - C.lev_money_positions_short) / C.open_interest_all
C['rk'] = C.net.rolling(156, min_periods=104).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
R['lev'] = onto(C.net, 5); R['lev_rk'] = onto(C.rk, 5); R['SQZ'] = onto((C.rk <= 0.2).astype(float).where(C.rk.notna()), 5)
print(f"773 data: H.4.1 {H.index.min().date()} -> {H.index.max().date()}; CFTC NQ TFF {C.index.min().date()} -> {C.index.max().date()} ({len(C)} weeks); QQQ -> {idx[-1].date()}")
L = R.iloc[-1]; print(f"latest: net liquidity ${L.nl / 1e6:.2f}T (4w up = {bool(L.LIQ)}), TGA ${L.tga / 1e3:.0f}bn (4w down = {bool(L.TGA)}), leveraged funds net {L.lev:+.1%} of OI, rank {L.lev_rk:.0%} of 3y (heavy short = {bool(L.SQZ)})")
y = R[R.index.year >= 2010]; print('share of days FAVOURABLE by year:')
for k in READS: print(f"  {k:4s} " + ' '.join(f"{yr % 100:02d} {g[k].mean():.0%}" for yr, g in y.groupby(y.index.year)))
T = pd.read_pickle(SP + 't713A.pkl')['T']; S = T[T.entry >= '2019-08-13'].reset_index(drop=True)
order = S.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = np.zeros(len(S), bool)
for j in order:
    e = S.entry.values[j]; op = [o for o in op if o > e]
    if len(op) >= N: continue
    op.append(S.exit.values[j]); took[j] = True
S = pd.concat([S, prior(R[READS], S.entry.values)], axis=1)[took]; ys = S.entry.dt.year
B0 = pd.read_pickle(SP + 'r755d.pkl')['B0'].reset_index(drop=True); B0 = pd.concat([B0.drop(columns=[c for c in READS if c in B0]), prior(R[READS], B0.t.values)], axis=1); yh = pd.DatetimeIndex(B0.t).year
F = pd.DataFrame({h: q.shift(-h) / q - 1 for h in (5, 21)}); D = R.join(F).loc['2010-01-01':]; yq = D.index.year
QE = (('10-17', 2010, 2017), ('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
res = {}
for k in READS:
    print(f"\n=== {k} (favourable = 1) ===")
    f, u = D[k] == 1, D[k] == 0
    print(f"  QQQ next 5d / 21d all: favourable {D[f][5].mean():+.2%} / {D[f][21].mean():+.2%} (days {int(f.sum())}) vs other {D[u][5].mean():+.2%} / {D[u][21].mean():+.2%} (days {int(u.sum())})")
    dq = []
    for en, a, b_ in QE:
        e = (yq >= a) & (yq <= b_); d5 = D[e & f][5].mean() - D[e & u][5].mean(); d21 = D[e & f][21].mean() - D[e & u][21].mean(); dq.append(d21)
        print(f"  QQQ {en}: next 5d {D[e & f][5].mean():+.2%} vs {D[e & u][5].mean():+.2%} ({d5:+.2%}) | next 21d {D[e & f][21].mean():+.2%} vs {D[e & u][21].mean():+.2%} ({d21:+.2%}) | fav days {int((e & f).sum())}")
    dl = []
    for en, a, b_ in (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)):
        e = (ys >= a) & (ys <= b_); x1, x0 = S[e & (S[k] == 1)].ret, S[e & (S[k] == 0)].ret; dl.append(x1.mean() - x0.mean())
        print(f"  LIVE taken {en}: favourable {x1.mean():+.2%} (n {len(x1)}) vs other {x0.mean():+.2%} (n {len(x0)}) -> {x1.mean() - x0.mean():+.2%}")
    dh = []
    for en, a, b_ in (('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)):
        e = (yh >= a) & (yh <= b_); x1, x0 = B0[e & (B0[k] == 1)].net, B0[e & (B0[k] == 0)].net; dh.append(x1.mean() - x0.mean())
        print(f"  HP picks  {en}: favourable {x1.mean():+.2%} (n {len(x1)}) vs other {x0.mean():+.2%} (n {len(x0)}) -> {x1.mean() - x0.mean():+.2%}")
    res[k] = tuple('YES' if all(v > 0 for v in z if v == v) else 'no' for z in (dq, dl, dh)); print(f"  USEFUL: QQQ 21d {res[k][0]} | LIVE {res[k][1]} | HP {res[k][2]}")
print('\n773 summary (QQQ 21d, LIVE, HP):', res); pd.to_pickle(R, '/home/claude/data772/r773.pkl')
