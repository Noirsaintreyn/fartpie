"""Report 759 (IDEOLOGY 759): breadth, HY credit, VIX term structure, FOMC / CPI proximity as overlays. Declared before results."""
import io, os, re, sys, numpy as np, pandas as pd, requests, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, clean
from report_713_dealer_learner import naive, yclose
from report_757_macro_intensity import prior
from vector_pine import run_state_machine

FOMC = """2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19 2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11
2020-01-29 2020-03-03 2020-03-16 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16 2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14 2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18 2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09""".split()
READS = ['BRK_SP', 'BRK_LC', 'HY_TREND', 'HY_LEVEL', 'CR_TREND', 'CR_LEVEL', 'HYIEF', 'VIXTS', 'EVENT']
FAV = {'BRK_SP': 1, 'BRK_LC': 1, 'HY_TREND': 1, 'HY_LEVEL': 1, 'CR_TREND': 1, 'CR_LEVEL': 1, 'HYIEF': 1, 'VIXTS': 1, 'EVENT': 0}       # value that is the favourable side


def fred(s):
    d = pd.read_csv(io.StringIO(requests.get(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}', timeout=60).text))
    d.columns = ['date', s]; d['date'] = pd.to_datetime(d['date']); d[s] = pd.to_numeric(d[s], errors='coerce'); return d.set_index('date')[s].dropna()


def fred_key():
    t = open('/home/claude/wt_main/backend.py').read(); return re.search(r"FRED_API_KEY[^\n]*?['\"]([0-9a-f]{32})['\"]", t).group(1)


def cpi_dates():
    j = requests.get('https://api.stlouisfed.org/fred/series/observations', params=dict(series_id='CPIAUCSL', api_key=fred_key(), file_type='json', output_type=4, observation_start='2017-06-01',
                                                                                         realtime_start='1776-07-04', realtime_end='9999-12-31'), timeout=60).json()
    return sorted({pd.Timestamp(o['realtime_start']) for o in j['observations']})


def breadth(RAW, names, idx):
    S = {}
    for tk in names:
        if tk not in RAW: continue
        q = clean(RAW[tk]); q.index = naive(q.index).normalize(); q = q[~q.index.duplicated()]
        if len(q) < 300: continue
        S[tk] = pd.Series(np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]) == 1, index=q.index).astype(float)
    B = pd.DataFrame(S).reindex(idx); return B.mean(axis=1).where(B.notna().sum(axis=1) >= 30)


if __name__ == '__main__':
    RAW = pd.read_pickle(SP + 'daily660.pkl')
    spy = clean(RAW['SPY']).close; spy.index = naive(spy.index).normalize(); spy = spy[~spy.index.duplicated()]; idx = spy.index
    E = pd.read_pickle(SP + 'e705.pkl'); sp_names = sorted(set(E.tk)); lc = sorted(set(pd.read_pickle(SP + 'a720.pkl').tk))
    R = pd.DataFrame(index=idx)
    b = breadth(RAW, sp_names, idx); R['brk_sp'] = b; R['BRK_SP'] = (b > b.rolling(252).median()).astype(float).where(b.rolling(252).median().notna())
    b2 = breadth(RAW, lc, idx); R['brk_lc'] = b2; R['BRK_LC'] = (b2 > b2.rolling(252).median()).astype(float).where(b2.rolling(252).median().notna())
    hy = fred('BAMLH0A0HYM2').reindex(idx).ffill(); R['hy'] = hy
    R['HY_TREND'] = ((hy - hy.shift(21)) < 0).astype(float).where(hy.shift(21).notna()); R['HY_LEVEL'] = (hy < hy.rolling(252).median()).astype(float).where(hy.rolling(252).median().notna())
    baa = fred('BAA10Y').reindex(idx).ffill(); R['baa'] = baa
    R['CR_TREND'] = ((baa - baa.shift(21)) < 0).astype(float).where(baa.shift(21).notna()); R['CR_LEVEL'] = (baa < baa.rolling(252).median()).astype(float).where(baa.rolling(252).median().notna())
    hg, ie = yclose('HYG'), yclose('IEF'); hg.index = naive(hg.index).normalize(); ie.index = naive(ie.index).normalize(); hr = np.log(hg / ie).reindex(idx).ffill()
    R['HYIEF'] = ((hr - hr.shift(21)) > 0).astype(float).where(hr.shift(21).notna())
    v, v3 = yclose('^VIX'), yclose('^VIX3M'); v.index = naive(v.index).normalize(); v3.index = naive(v3.index).normalize()
    ts = (v / v3).reindex(idx).ffill(); R['vixts'] = ts; R['VIXTS'] = (ts < 1).astype(float).where(ts.notna())
    ev = set(pd.to_datetime(FOMC)) | set(cpi_dates()); evd = pd.Series(idx.isin(list(ev)), index=idx)
    R['EVENT'] = (evd | evd.shift(-1, fill_value=False)).astype(float)                 # event day or the session before it
    y = R[R.index.year >= 2018]
    print('759 share of days FAVOURABLE by year:')
    for k in READS: print(f"  {k:8s} " + ' '.join(f"{yr} {((g[k] == FAV[k]).mean()):.0%}" for yr, g in y.groupby(y.index.year)))
    print(f"  latest ({R.index[-1].date()}): S&P breadth {R.brk_sp.iloc[-1]:.0%}, LC breadth {R.brk_lc.iloc[-1]:.0%}, HY OAS {R.hy.iloc[-1]:.2f}, VIX/VIX3M {R.vixts.iloc[-1]:.2f}")
    # ---- LIVE taken trades
    T = pd.read_pickle(SP + 't713A.pkl')['T']; S = T[T.entry >= '2019-08-13'].reset_index(drop=True)
    order = S.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = np.zeros(len(S), bool)
    for j in order:
        e = S.entry.values[j]; op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(S.exit.values[j]); took[j] = True
    S = pd.concat([S, prior(R[READS], S.entry.values)], axis=1); S['EVENT'] = S.entry.dt.normalize().map(R['EVENT']).values      # event: the entry day itself
    S = S[took]; ys = S.entry.dt.year
    B0 = pd.read_pickle(SP + 'r755d.pkl')['B0'].reset_index(drop=True); B0 = pd.concat([B0.drop(columns=[c for c in READS if c in B0]), prior(R[READS], B0.t.values)], axis=1)
    B0['EVENT'] = pd.DatetimeIndex(B0.t).normalize().map(R['EVENT']).values; yh = pd.DatetimeIndex(B0.t).year
    F = pd.DataFrame({h: spy.shift(-h) / spy - 1 for h in (21, 63)}); D9 = R.join(F).loc['2009-01-01':]
    res = {}
    for k in READS:
        print(f"\n=== {k} (favourable = {FAV[k]}) ===")
        f, u = D9[k] == FAV[k], D9[k] == 1 - FAV[k]
        print(f"  SPY next 21d / 63d: favourable {D9[f][21].mean():+.2%} / {D9[f][63].mean():+.2%} (days {int(f.sum())}) vs other {D9[u][21].mean():+.2%} / {D9[u][63].mean():+.2%} (days {int(u.sum())})")
        dl = []
        for en, a, b_ in (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)):
            e = (ys >= a) & (ys <= b_); x1, x0 = S[e & (S[k] == FAV[k])].ret, S[e & (S[k] == 1 - FAV[k])].ret; dl.append(x1.mean() - x0.mean())
            print(f"  LIVE taken {en}: favourable {x1.mean():+.2%} (n {len(x1)}) vs other {x0.mean():+.2%} (n {len(x0)}) -> {x1.mean() - x0.mean():+.2%}")
        dh = []
        for en, a, b_ in (('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)):
            e = (yh >= a) & (yh <= b_); x1, x0 = B0[e & (B0[k] == FAV[k])].net, B0[e & (B0[k] == 1 - FAV[k])].net; dh.append(x1.mean() - x0.mean())
            print(f"  HP picks  {en}: favourable {x1.mean():+.2%} (n {len(x1)}) vs other {x0.mean():+.2%} (n {len(x0)}) -> {x1.mean() - x0.mean():+.2%}")
        uL, uH = all(d > 0 for d in dl if d == d), all(d > 0 for d in dh if d == d)
        res[k] = (uL, uH); print(f"  USEFUL: LIVE {'YES' if uL else 'no'} | HP {'YES' if uH else 'no'}")
    print('\n759 summary (LIVE, HP):', res)
    pd.to_pickle(R, SP + 'r759.pkl')
