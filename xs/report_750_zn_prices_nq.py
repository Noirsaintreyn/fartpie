"""Report 750 (IDEOLOGY 750): 10y Treasury (ZN, ^TNX, real yield) as fair value / lead / gate for NQ and ES. Points per contract."""
import io, sys, numpy as np, pandas as pd, yfinance as yf, requests, warnings
warnings.filterwarnings('ignore')
import statsmodels.api as sm

def yd(t):
    d = yf.Ticker(t).history(period='max', interval='1d', auto_adjust=False); d.index = d.index.tz_localize(None).normalize(); return d.Close.rename(t)

def tstat(x):
    x = pd.Series(x).dropna(); return x.mean() / (x.std() / np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan

def sharpe(r): r = pd.Series(r).fillna(0); return r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan

if __name__ == '__main__':
    P = pd.concat([yd('NQ=F'), yd('ES=F'), yd('ZN=F'), yd('^TNX')], axis=1).dropna()
    rr = pd.read_csv(io.StringIO(requests.get('https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFII10', timeout=60).text), parse_dates=['observation_date']).set_index('observation_date').DFII10
    P['REAL'] = pd.to_numeric(rr, errors='coerce').reindex(P.index).ffill(); P = P[P.index >= '2003-01-02']
    R = P[['NQ=F', 'ES=F', 'ZN=F']].pct_change()
    print('750 A: NQ / ES daily returns vs ZN daily returns (corr | beta), by era')
    for nm, a, b in (('2003-07', 2003, 2007), ('2008-12', 2008, 2012), ('2013-19', 2013, 2019), ('2020-21', 2020, 2021), ('2022-23', 2022, 2023), ('2024-26', 2024, 2026)):
        x = R[(R.index.year >= a) & (R.index.year <= b)].dropna()
        print(f"  {nm}: " + ' | '.join(f"{m} corr {x[m].corr(x['ZN=F']):+.2f} beta {np.polyfit(x['ZN=F'], x[m], 1)[0]:+.2f}" for m in ('NQ=F', 'ES=F')))
    c63 = R['NQ=F'].rolling(63).corr(R['ZN=F']); print(f"  rolling 63d NQ-ZN corr now {c63.iloc[-1]:+.2f}; share of days positive since 2022 {(c63[c63.index >= '2022'] > 0).mean():.0%}, 2013-21 {(c63[(c63.index >= '2013') & (c63.index < '2022')] > 0).mean():.0%}")
    print('\n750 B: fair value log(index) = a + b * yield on trailing 504 sessions; long z <= -1 -> exit z >= 0 (mirror short z >= +1 -> z <= 0)')
    for m in ('NQ=F', 'ES=F'):
        for yv in ('^TNX', 'REAL'):
            y = P[yv]; lp = np.log(P[m]); z = pd.Series(np.nan, index=P.index); beta = pd.Series(np.nan, index=P.index)
            vals_lp, vals_y = lp.values, y.values
            for i in range(504, len(P)):
                Y, X = vals_lp[i - 504:i], vals_y[i - 504:i]
                if np.isnan(X).any(): continue
                b, a = np.polyfit(X, Y, 1); res = Y - (a + b * X); cur = vals_lp[i] - (a + b * vals_y[i]); z.iloc[i] = cur / res.std(); beta.iloc[i] = b
            for side in (1, -1):
                pos = 0; trades = []; inn = None; daily = pd.Series(0.0, index=P.index)
                for i in range(1, len(P)):
                    if pos: daily.iloc[i] = side * (P[m].iloc[i] / P[m].iloc[i - 1] - 1)
                    zi = z.iloc[i]
                    if np.isnan(zi): continue
                    if not pos and side * zi <= -1: pos, inn = 1, i
                    elif pos and side * zi >= 0: trades.append((P.index[inn], P.index[i], side * (P[m].iloc[i] - P[m].iloc[inn]))); pos = 0
                T = pd.DataFrame(trades, columns=['in', 'out', 'pts'])
                if not len(T): print(f"  {m} {yv} {'long' if side == 1 else 'short'}: no trades"); continue
                tr = T['in'].dt.year.between(2019, 2021); te = ~tr
                bh = P[m].pct_change().fillna(0); eras = []
                for e, a, b in (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)):
                    mm = (daily.index.year >= a) & (daily.index.year <= b); eras.append((e, sharpe(daily[mm]), sharpe(bh[mm])))
                ok = side == 1 and T[tr].pts.mean() > 0 and tstat(T[tr].pts) >= 2 and T[te].pts.mean() > 0 and tstat(T[te].pts) >= 2 and sum(s > b for _, s, b in eras) >= 2
                print(f"  {m} {yv:5s} {'long ' if side == 1 else 'short'}: trades {len(T)} (median hold {(T.out - T['in']).dt.days.median():.0f}d) pts/trade train {T[tr].pts.mean():+.0f} (t {tstat(T[tr].pts):+.1f}, n {tr.sum()}) | test {T[te].pts.mean():+.0f} (t {tstat(T[te].pts):+.1f}, n {te.sum()}); win {(T.pts > 0).mean():.0%}; "
                      + 'Sharpe vs B&H ' + ' '.join(f"{e} {s:.2f}/{b:.2f}" for e, s, b in eras) + (f" -> {'PASS' if ok else 'fail'}" if side == 1 else ' (reported)'))
            print(f"     {m} on {yv}: rolling slope now {beta.iloc[-1]:+.3f} log-pts per yield pt (2019 {beta[beta.index.year == 2019].mean():+.3f}, 2022 {beta[beta.index.year == 2022].mean():+.3f}, 2025 {beta[beta.index.year == 2025].mean():+.3f}); z now {z.iloc[-1]:+.2f}")
    print('\n750 C: 1h lead (last ~2 years, descriptive)')
    H = {}
    for t in ('NQ=F', 'ES=F', 'ZN=F'):
        h = yf.Ticker(t).history(period='730d', interval='1h', auto_adjust=False); h.index = h.index.tz_convert('America/New_York').tz_localize(None); H[t] = h.Close
    H = pd.DataFrame(H).dropna(); r = H.pct_change(); d = H.diff()
    for m in ('NQ=F', 'ES=F'):
        nxt = d[m].shift(-1); zn = r['ZN=F']; sd = zn.rolling(500, min_periods=100).std()
        up, dn = zn >= sd, zn <= -sd
        print(f"  {m}: corr(ZN 1h, next {m} 1h) {zn.corr(r[m].shift(-1)):+.3f} (same-hour corr {zn.corr(r[m]):+.3f}); next-hour pts after ZN +1sd hour {nxt[up].mean():+.1f} (n {up.sum()}, t {tstat(nxt[up]):+.1f}), after -1sd {nxt[dn].mean():+.1f} (n {dn.sum()}, t {tstat(nxt[dn]):+.1f}), all hours {nxt.mean():+.1f}")
    print('\n750 D: gate on NQ Rule A trades (points per trade)')
    T = pd.read_csv('/home/claude/fartpie/live_data/nq_rule_a_trades.csv', parse_dates=['day']); zn = P['ZN=F']; ma = zn.rolling(20).mean()
    above = (zn > ma).shift(1).reindex(T.day.values).values; zr = zn.pct_change().shift(1).reindex(T.day.values).values
    T['ZN_ABOVE'] = above.astype(float); T['ZN_AGREE'] = (np.sign(zr) == T.dir).astype(float); T['tr'] = T.day.dt.year.between(2019, 2021)
    for g in ('ZN_ABOVE', 'ZN_AGREE'):
        out = []
        for nm, mm in (('train', T.tr), ('test', ~T.tr), ('all', T.tr | ~T.tr)):
            x = T[mm]; a, b = x[x[g] == 1].net_pts, x[x[g] == 0].net_pts
            X = sm.add_constant(x[g].values); f = sm.OLS(x.net_pts.values, X).fit(cov_type='HC1'); out.append((nm, a.mean(), len(a), b.mean(), len(b), f.params[1], f.tvalues[1]))
        ok = np.sign(out[0][5]) == np.sign(out[1][5]) and abs(out[2][6]) >= 2
        print(f"  {g}: " + ' | '.join(f"{nm} yes {ya:+.1f} (n {na}) vs no {yb:+.1f} (n {nb}), diff {d_:+.1f} t {t_:+.1f}" for nm, ya, na, yb, nb, d_, t_ in out) + f" -> {'PASS' if ok else 'fail'}")
    for e, a, b in (('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)):
        x = T[T.day.dt.year.between(a, b)]; print(f"    {e}: ZN_AGREE yes {x[x.ZN_AGREE == 1].net_pts.mean():+.1f} vs no {x[x.ZN_AGREE == 0].net_pts.mean():+.1f} | ZN_ABOVE yes {x[x.ZN_ABOVE == 1].net_pts.mean():+.1f} vs no {x[x.ZN_ABOVE == 0].net_pts.mean():+.1f} (n {len(x)})")
