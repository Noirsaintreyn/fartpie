"""820: TRENDZ drift by QQQ put/call volume and the other Greeks (IDEOLOGY 820)."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
A = pd.read_csv('options_greeks_daily_QQQ.csv', parse_dates=['date']).set_index('date'); V = pd.read_csv('options_greeks_daily_v2_QQQ.csv', parse_dates=['date']).set_index('date')
g = pd.read_parquet('/home/claude/wt_main/live_data/greeks_daily.parquet'); g = g[g.tk == 'QQQ'].set_index('d')
S = pd.DataFrame(dict(PCV=A.put_volume / A.call_volume, DEX=A.call_dex + A.put_dex, VANNA=V.net_vanna, CHARM=V.net_charm, SKEW=A.skew_25d, IV=A.atm_iv)).join(g.vega_net.rename('VEGA'), how='outer').sort_index()
RK = S.apply(lambda s: s.dropna().rolling(252, min_periods=120).apply(lambda v: (v[:-1] < v[-1]).mean(), raw=True).reindex(s.index))
T3 = RK.apply(lambda r: pd.Series(np.where(r <= 1 / 3, 'LOW', np.where(r >= 2 / 3, 'HIGH', 'MID')), index=r.index).where(r.notna()))
prior = T3.shift(1)                                                           # state at the prior close
R = pd.read_pickle('/home/claude/data808/r818.pkl'); ERS = ('2018', '19-21', '22-23', '24-26'); SUM = []
for tf, X in R.items():
    X = X.dropna(subset=['TRENDZ', 'CONT']).copy(); X = X[X.index >= '2018-01-01']; X['day'] = X.index.normalize(); X = X.join(prior, on='day', how='inner')   # 2016-17 is pre-train, not 19-21
    X['era'] = np.select([X.index.year == 2018, X.index.year <= 2021, X.index.year <= 2023], ['2018', '19-21', '22-23'], '24-26'); X['split'] = np.where(X.era == '19-21', 'train', 'test')
    q = X[X.split == 'train'].TRENDZ.quantile(.8); T5 = X[X.TRENDZ >= q]
    print(f"\n================ {tf}: top-fifth TRENDZ bars {len(T5):,} ================")
    for rd in S.columns:
        res = {}; Z = T5[T5[rd].notna()]
        for gname, m in [('train', Z.split == 'train'), ('test', Z.split == 'test')] + [(e, Z.era == e) for e in ERS]:
            lo, hi = Z[m & (Z[rd] == 'LOW')], Z[m & (Z[rd] == 'HIGH')]; dl, dh = lo.groupby('day').CONT.mean(), hi.groupby('day').CONT.mean()
            diff = dl.mean() - dh.mean(); se = np.sqrt(dl.var() / max(len(dl), 1) + dh.var() / max(len(dh), 1)); res[gname] = (diff, diff / se if se > 0 else np.nan, (len(dl), len(dh)), lo.RUN.mean(), hi.RUN.mean(), lo.REL.median(), hi.REL.median())
        sg = np.sign(res['train'][0]); tc = [e for e in ('2018', '22-23', '24-26') if min(res[e][2]) >= 30]; te = [e for e in tc if np.sign(res[e][0]) == sg]
        ok = sg != 0 and np.sign(res['test'][0]) == sg and len(tc) >= 2 and len(te) >= 2 and abs(res['test'][1]) >= 2
        side = 3 if sg > 0 else 4; trade = ok and res['train'][side] > 1 / 3 and res['test'][side] > 1 / 3
        dirs = ' | '.join(f"DI {'up' if d_ > 0 else 'dn'} LOW-HIGH {Z[(Z.split == 'test') & (Z.dir == d_) & (Z[rd] == 'LOW')].CONT.mean() - Z[(Z.split == 'test') & (Z.dir == d_) & (Z[rd] == 'HIGH')].CONT.mean():+.1f}" for d_ in (1, -1))
        print(f"  {rd:5s} LOW-HIGH per-day CONT: train {res['train'][0]:+5.1f} (t {res['train'][1]:+.1f}) | test {res['test'][0]:+5.1f} (t {res['test'][1]:+.1f}) | " + ' '.join(f"{e} {res[e][0]:+.1f}" + ('' if min(res[e][2]) >= 30 else '*') for e in ERS)
              + f" | RUN LOW/HIGH train {res['train'][3]:.1%}/{res['train'][4]:.1%} test {res['test'][3]:.1%}/{res['test'][4]:.1%} | REL test {res['test'][5]:.2f}x/{res['test'][6]:.2f}x | test {dirs} -> {'PASS' if ok else 'fail'}{' TRADEABLE' if trade else ''}")
        SUM.append((tf, rd, ok, trade))
print('\nPASSES:', [s for s in SUM if s[2]] or 'none of 14')
