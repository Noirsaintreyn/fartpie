"""Report 757 (IDEOLOGY 757): the live books under macro regime intensity. Declared before results."""
import io, sys, numpy as np, pandas as pd, requests, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, COST, clean
from report_713_dealer_learner import naive
from report_735_rank_iv_vol_news import stats, verdict as live_verdict, ERA
from report_697_highprob_book import book as hbook
from report_740_afml_lc import verdict, mstats, ec, E3

MEAS = ('RATEVOL', 'DISCOUNT', 'GROWTH', 'INFLRISK', 'HIGH')
HALF = {'train 19-21': lambda y: (y >= 2019) & (y <= 2021), 'test 18+22+': lambda y: (y == 2018) | (y >= 2022)}
ERAS = [('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)]


def fred(s):
    d = pd.read_csv(io.StringIO(requests.get(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}', timeout=60).text))
    d.columns = ['date', s]; d['date'] = pd.to_datetime(d['date']); d[s] = pd.to_numeric(d[s], errors='coerce'); return d.set_index('date')[s].dropna()


def regimes(RAW):
    spy = clean(RAW['SPY']).close; spy.index = naive(spy.index).normalize(); spy = spy[~spy.index.duplicated()]
    idx = spy.index
    y2, y10, be5, wti = (fred(s).reindex(idx).ffill() for s in ('DGS2', 'DGS10', 'T5YIE', 'DCOILWTICO'))
    d2 = y2.diff() * 100; rv = d2.rolling(20).std(); R = pd.DataFrame(index=idx)
    R['RATEVOL'] = (rv > rv.rolling(252).median()).astype(float).where(rv.rolling(252).median().notna())
    c = spy.pct_change().rolling(63).corr(y10.diff()); R['DISCOUNT'] = (c < 0).astype(float).where(c.notna())
    w = fred('WEI'); w13 = w - w.shift(13)
    pos = np.searchsorted(w13.index.values, (idx - pd.Timedelta(days=6)).values, side='right') - 1
    R['GROWTH'] = np.where(pos >= 13, (w13.values[np.clip(pos, 0, None)] < 0).astype(float), np.nan)
    R['INFLRISK'] = (((be5 - be5.shift(63)) > 0) & ((wti - wti.shift(63)) > 0)).astype(float).where(be5.shift(63).notna() & wti.shift(63).notna())
    R['INT'] = R[['RATEVOL', 'DISCOUNT', 'GROWTH', 'INFLRISK']].sum(axis=1, min_count=4)
    R['HIGH'] = (R.INT >= 3).astype(float).where(R.INT.notna())
    R['corr'] = c; R['rv2'] = rv
    return R


def prior(R, ts):
    k = np.searchsorted(R.index.values, pd.DatetimeIndex(ts).normalize().values, side='left') - 1
    return R.iloc[np.clip(k, 0, None)].reset_index(drop=True).where(pd.Series(k >= 0), np.nan)


def describe(T, tcol, rcol, name):
    yr = pd.DatetimeIndex(T[tcol]).year; out = {}
    print(f"\n  {name}: per-trade mean, adverse vs benign (n adverse) by era")
    for m in MEAS:
        a, b = T[m] == 1, T[m] == 0
        cells = [f"{en} {T[a & (yr >= x) & (yr <= z)][rcol].mean():+.2%} vs {T[b & (yr >= x) & (yr <= z)][rcol].mean():+.2%} ({int((a & (yr >= x) & (yr <= z)).sum())})" for en, x, z in ERAS]
        mech = all(T[a & f(yr)][rcol].mean() < T[b & f(yr)][rcol].mean() for f in HALF.values()); out[m] = mech
        print(f"    {m:8s} adverse {a.mean():.0%} | " + ' | '.join(cells) + f" | mechanism {'holds' if mech else 'fails'}")
    return out


if __name__ == '__main__':
    RAW = pd.read_pickle(SP + 'daily660.pkl'); R = regimes(RAW)
    y = R[R.index.year >= 2018]
    print('757 share of days ADVERSE by year:')
    for m in MEAS: print(f"  {m:8s} " + ' '.join(f"{yr} {g[m].mean():.0%}" for yr, g in y.groupby(y.index.year)))
    # today (fresh FRED + Yahoo SPY to today)
    import yfinance as yf
    s = yf.download('SPY', period='3y', progress=False, auto_adjust=False)['Close']; s = s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s
    RAWn = {'SPY': pd.DataFrame({'open': s, 'high': s, 'low': s, 'close': s})}; Rn = regimes(RAWn)
    last = Rn.dropna(subset=['INT']).iloc[-1]
    print(f"  TODAY ({Rn.dropna(subset=['INT']).index[-1].date()} close): " + ', '.join(f"{m} {'ADVERSE' if last[m] == 1 else 'benign'}" for m in ('RATEVOL', 'DISCOUNT', 'GROWTH', 'INFLRISK'))
          + f" | intensity {int(last.INT)}/4 | SPY-10y corr {last['corr']:+.2f}, 2y vol {last.rv2:.1f}bp/day")
    PASSES = []
    # ---- LIVE
    D = pd.read_pickle(SP + 't713A.pkl'); T, OP, CL = D['T'].copy(), D['OP'], D['CL']
    S = T[T.entry >= '2019-08-13'].copy().reset_index(drop=True); S = pd.concat([S, prior(R[list(MEAS)], S.entry.values)], axis=1)
    mechL = describe(S, 'entry', 'ret', 'LIVE large-cap candidates')
    allc = pd.DataFrame(CL).sort_index(); Dx = allc.index[allc.index >= S.entry.min()]; pos = {d: i for i, d in enumerate(Dx)}
    PATH = []
    for tk, e, x, r in zip(S.tk.values, S.entry.values, S.exit.values, S.ret.values):
        e, x = pd.Timestamp(e), pd.Timestamp(x); p0, p1 = OP[tk].get(e), OP[tk].get(x)
        if p0 is None or p1 is None or not p0 > 0: p0, p1 = 1.0, 1.0 + r
        d0, d1 = e.normalize(), x.normalize(); c = CL[tk]; mid = c[(c.index >= d0) & (c.index < d1)]
        path = pd.concat([pd.Series([p0], index=[d0 - pd.Timedelta(seconds=1)]), mid, pd.Series([p1 * (1 - COST)], index=[d1])])
        rr = path.pct_change().dropna(); rr.index = rr.index.normalize(); rr = rr.groupby(level=0).apply(lambda z: (1 + z).prod() - 1)
        ok = [d in pos for d in rr.index]; PATH.append((np.array([pos[d] for d in rr.index[ok]], int), rr.values[ok]))
    order = np.lexsort((S.tk.values, S.h1.values.astype(int), -S.RATIO.values, S.entry.values.astype('datetime64[ns]').astype(np.int64)))
    E, X = S.entry.values.astype('datetime64[ns]'), S.exit.values.astype('datetime64[ns]')

    def run(keep):
        out = np.zeros(len(Dx)); op = []
        for j in order:
            if not keep[j]: continue
            e = E[j]; op = [o for o in op if o > e]
            if len(op) >= N: continue
            op.append(X[j]); ii, v = PATH[j]; np.add.at(out, ii, v / N)
        return pd.Series(out, index=Dx)
    RL = {'LIVE': run(np.ones(len(S), bool))}
    for m in MEAS: RL[f'LIVE_no{m}'] = run((S[m] != 1).values)
    for k, s_ in RL.items():
        c_, dd, sh = stats(s_.values)
        print(f"  {k:14s} CAGR {c_:+.1%} Sharpe {sh:.2f} maxDD {dd:.1%} | " + ' '.join(f"{n} {stats(s_[str(a):str(b)].values)[0]:+.1%}" for n, (a, b) in ERA))
    live_verdict(RL, 'LIVE', [k for k in RL if k != 'LIVE'])
    # ---- HIGHPROB
    B0 = pd.read_pickle(SP + 'r755d.pkl')['B0'].reset_index(drop=True); B0 = pd.concat([B0.drop(columns=[c for c in MEAS if c in B0]), prior(R[list(MEAS)], B0.t.values)], axis=1)
    mechH = describe(B0, 't', 'net', 'HIGHPROB candidates')
    C_ = pd.concat({t: RAW[t].close for t in sorted(set(B0.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    st = B0.t.min(); idx = C_.index; bd = idx[idx >= st]; RH = {}
    eq, tk_, _ = hbook(B0, C_, 6, 'score'); RH['HP'] = eq.pct_change().fillna(0)[idx >= st]
    for m in MEAS:
        eq, tk_, _ = hbook(B0[B0[m] != 1], C_, 6, 'score'); RH[f'HP_no{m}'] = eq.pct_change().fillna(0)[idx >= st]
    for k, r in RH.items():
        c = mstats(r); s_ = f"  {k:12s} CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
        if k != 'HP':
            m = k[5:]; ok, ne, p = verdict(r, RH['HP'], bd); ps = ok and mechH[m]
            if ps: PASSES.append(('HP', m))
            s_ += f" | eras {ne}/3, P {p:.0%}, mech {'Y' if mechH[m] else 'N'} -> {'PASS' if ps else 'fail'}"
        print(s_, flush=True)
    print('\n757 LIVE mechanism:', mechL, '| HP PASSES:', PASSES or 'none', '(LIVE verdicts above: a REPLACE also needs mechanism Y)')
    pd.to_pickle({'R': R, 'RL': RL, 'RH': RH}, SP + 'r757.pkl')
