"""Report 760 (IDEOLOGY 760): real-time growth nowcast + macro surprise indices from ALFRED vintages. Declared before results."""
import sys, time, numpy as np, pandas as pd, requests, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, clean
from report_713_dealer_learner import naive
from report_757_macro_intensity import prior
from report_759_overlays import fred_key

SER = {'PAYEMS': ('diff', 1, 'g'), 'UNRATE': ('diff', -1, 'g'), 'ICSA': ('logdiff', -1, 'g'), 'INDPRO': ('pct', 1, 'g'), 'RSAFS': ('pct', 1, 'g'), 'HOUST': ('pct', 1, 'g'),
       'DGORDER': ('pct', 1, 'g'), 'UMCSENT': ('diff', 1, 'g'), 'CPIAUCSL': ('pct', 1, 'i'), 'CPILFESL': ('pct', 1, 'i')}
READS = ['GSI_POS', 'GSI_UP', 'ISI_COOL', 'RTAI_UP']; FAV = {k: 1 for k in READS}


def vintages(sid, key):
    for k in range(4):
        try:
            j = requests.get('https://api.stlouisfed.org/fred/series/observations', params=dict(series_id=sid, api_key=key, file_type='json', output_type=1, observation_start='2003-01-01',
                                                                                                 realtime_start='2003-01-01', realtime_end='9999-12-31', limit=100000), timeout=120).json()
            d = pd.DataFrame(j['observations']); break
        except Exception as e: print('  retry', sid, str(e)[:60]); time.sleep(3)
    d['date'] = pd.to_datetime(d['date']); d['rs'] = pd.to_datetime(d['realtime_start']); d['re'] = pd.to_datetime(d['realtime_end'].replace('9999-12-31', '2262-01-01'))
    d['value'] = pd.to_numeric(d['value'], errors='coerce'); return d.dropna(subset=['value'])


def releases(V, how):
    """one row per observation at its FIRST release: the transformed value computed inside that release's vintage"""
    first = V.groupby('date').rs.min(); out = []
    dates = sorted(first.index)
    for i in range(4, len(dates)):
        t = dates[i]; r = first[t]
        vin = V[(V.rs <= r) & (V.re > r)].set_index('date').value                       # the vintage as published on r
        need = dates[i - 4:i + 1]
        if not all(x in vin.index for x in need): continue
        v = vin.reindex(need).values
        tr = (np.diff(v) if how == 'diff' else np.diff(np.log(v)) if how == 'logdiff' else v[1:] / v[:-1] - 1)
        out.append(dict(date=t, rel=r, val=tr[-1], fc=float(np.mean(tr[:-1]))))
    R = pd.DataFrame(out); R['sur'] = R.val - R.fc; R['z'] = R.sur / R.sur.shift(1).rolling(24, min_periods=12).std()
    R['lz'] = (R.val - R.val.shift(1).rolling(60, min_periods=24).mean()) / R.val.shift(1).rolling(60, min_periods=24).std()
    return R


def index_daily(rels, idx, tau=30.0):
    """exp-decayed sum of signed surprises known at each date"""
    out = np.zeros(len(idx)); dv = idx.values.astype('datetime64[D]').astype(float)
    for R, sg in rels:
        R = R.dropna(subset=['z']); rv = R.rel.values.astype('datetime64[D]').astype(float); zz = R.z.values * sg
        for k in range(len(R)):
            m = dv >= rv[k]; out[m] += zz[k] * np.exp(-(dv[m] - rv[k]) / tau)
    return pd.Series(out, index=idx)


if __name__ == '__main__':
    key = fred_key(); RAW = pd.read_pickle(SP + 'daily660.pkl')
    spy = clean(RAW['SPY']).close; spy.index = naive(spy.index).normalize(); spy = spy[~spy.index.duplicated()]; idx = spy.index
    REL = {}
    for sid, (how, sg, kind) in SER.items():
        V = vintages(sid, key); REL[sid] = releases(V, how)
        print(f"  {sid}: {V.date.nunique()} obs, {len(V)} vintage rows, {len(REL[sid])} releases from {REL[sid].rel.min().date()}", flush=True); time.sleep(0.6)
    G = [(REL[s], SER[s][1]) for s in SER if SER[s][2] == 'g']; I = [(REL[s], SER[s][1]) for s in SER if SER[s][2] == 'i']
    gsi, isi = index_daily(G, idx), index_daily(I, idx)
    lv = {}
    for s in SER:
        if SER[s][2] != 'g': continue
        R = REL[s].dropna(subset=['lz']).sort_values('rel'); lv[s] = (R.set_index('rel').lz * SER[s][1]).groupby(level=0).last().reindex(idx, method='ffill')
    rtai = pd.DataFrame(lv).mean(axis=1, skipna=True)
    X = pd.DataFrame({'gsi': gsi, 'isi': isi, 'rtai': rtai}, index=idx)
    X['GSI_POS'] = (X.gsi > 0).astype(float); X['GSI_UP'] = (X.gsi.diff(21) > 0).astype(float); X['ISI_COOL'] = (X.isi < 0).astype(float); X['RTAI_UP'] = (X.rtai.diff(63) > 0).astype(float).where(X.rtai.shift(63).notna())
    X = X.loc['2006-01-01':]
    y = X[X.index.year >= 2018]
    print('\n760 share of days favourable by year:')
    for k in READS: print(f"  {k:8s} " + ' '.join(f"{yr} {g[k].mean():.0%}" for yr, g in y.groupby(y.index.year)))
    print(f"  latest ({X.index[-1].date()}): GSI {X.gsi.iloc[-1]:+.2f}, ISI {X.isi.iloc[-1]:+.2f}, RTAI {X.rtai.iloc[-1]:+.2f}")
    print(f"  sanity: GSI 2020-04 mean {X.gsi['2020-04'].mean():+.2f}, 2020-06 {X.gsi['2020-06'].mean():+.2f}; ISI 2022-H1 {X.isi['2022-01':'2022-06'].mean():+.2f}, 2023-H2 {X.isi['2023-07':'2023-12'].mean():+.2f}")
    # books
    T = pd.read_pickle(SP + 't713A.pkl')['T']; S = T[T.entry >= '2019-08-13'].reset_index(drop=True)
    order = S.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = np.zeros(len(S), bool)
    for j in order:
        e = S.entry.values[j]; op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(S.exit.values[j]); took[j] = True
    S = pd.concat([S, prior(X[READS], S.entry.values)], axis=1)[took]; ys = S.entry.dt.year
    B0 = pd.read_pickle(SP + 'r755d.pkl')['B0'].reset_index(drop=True); B0 = pd.concat([B0, prior(X[READS], B0.t.values)], axis=1); yh = pd.DatetimeIndex(B0.t).year
    R7 = pd.read_pickle(SP + 'r757.pkl')['R']; S['DISCOUNT'] = prior(R7[['DISCOUNT']], S.entry.values).DISCOUNT.values; B0['DISCOUNT'] = prior(R7[['DISCOUNT']], B0.t.values).DISCOUNT.values
    F = pd.DataFrame({h: spy.shift(-h) / spy - 1 for h in (21, 63)}); D9 = X.join(F).loc['2009-01-01':]
    res = {}
    for k in READS:
        print(f"\n=== {k} ===")
        f, u = D9[k] == 1, D9[k] == 0
        print(f"  SPY next 21d / 63d: favourable {D9[f][21].mean():+.2%} / {D9[f][63].mean():+.2%} (days {int(f.sum())}) vs other {D9[u][21].mean():+.2%} / {D9[u][63].mean():+.2%} (days {int(u.sum())})")
        dl, dh = [], []
        for en, a, b_ in (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)):
            e = (ys >= a) & (ys <= b_); x1, x0 = S[e & (S[k] == 1)].ret, S[e & (S[k] == 0)].ret; dl.append(x1.mean() - x0.mean())
            print(f"  LIVE taken {en}: favourable {x1.mean():+.2%} (n {len(x1)}) vs other {x0.mean():+.2%} (n {len(x0)}) -> {x1.mean() - x0.mean():+.2%}")
        for en, a, b_ in (('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)):
            e = (yh >= a) & (yh <= b_); x1, x0 = B0[e & (B0[k] == 1)].net, B0[e & (B0[k] == 0)].net; dh.append(x1.mean() - x0.mean())
            print(f"  HP picks  {en}: favourable {x1.mean():+.2%} (n {len(x1)}) vs other {x0.mean():+.2%} (n {len(x0)}) -> {x1.mean() - x0.mean():+.2%}")
        res[k] = (all(d > 0 for d in dl if d == d), all(d > 0 for d in dh if d == d)); print(f"  USEFUL: LIVE {'YES' if res[k][0] else 'no'} | HP {'YES' if res[k][1] else 'no'}")
    print('\n  ABDV split - GSI_POS minus GSI_NEG, by tape (DISCOUNT = stocks fall when yields rise):')
    for tape, v in (('discount-rate tape', 1), ('cash-flow tape', 0)):
        a1, a0 = S[(S.DISCOUNT == v) & (S.GSI_POS == 1)].ret, S[(S.DISCOUNT == v) & (S.GSI_POS == 0)].ret
        h1, h0 = B0[(B0.DISCOUNT == v) & (B0.GSI_POS == 1)].net, B0[(B0.DISCOUNT == v) & (B0.GSI_POS == 0)].net
        print(f"    {tape}: LIVE {a1.mean():+.2%} vs {a0.mean():+.2%} (n {len(a1)}/{len(a0)}) | HP {h1.mean():+.2%} vs {h0.mean():+.2%} (n {len(h1)}/{len(h0)})")
    print('\n760 summary (LIVE, HP):', res)
    X.to_pickle(SP + 'r760.pkl'); pd.to_pickle(REL, SP + 'r760_rel.pkl')
