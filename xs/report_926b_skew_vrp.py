"""926b (declared before results): SKEW-high + VIX-low, and implied-below-realized + VIX-low, vs later spikes and drawdowns. Usage: python3 -I report_926b_skew_vrp.py <data924 raw> <data926 raw>"""
import json, sys, numpy as np, pandas as pd
R1, R2 = sys.argv[1:3]
def c(p):
    r = json.load(open(p))['chart']['result'][0]; t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
    s = pd.Series(r['indicators']['quote'][0]['close'], index=t).dropna(); return s[~s.index.duplicated()]
D = pd.DataFrame({'V': c(f'{R1}/VIX_1d.json')}).join(pd.DataFrame({'SK': c(f'{R2}/SKEW_1d.json'), 'S': c(f'{R1}/GSPC_1d.json'), 'N': c(f'{R1}/NDX_1d.json')}), how='left')
D[['S', 'N', 'SK']] = D[['S', 'N', 'SK']].ffill()
pct = lambda s: s.rolling(252, min_periods=200).apply(lambda w: (w <= w[-1]).mean(), raw=True)
D['Vp'] = pct(D.V); D['SKp'] = pct(D.SK); D['RV'] = np.log(D.S).diff().rolling(20).std() * np.sqrt(252) * 100; D['VRP'] = D.V - D.RV
SIG = {'SK SKEW top 20% & VIX bottom 30%': (D.SKp >= .80) & (D.Vp <= .30), 'NV VIX-realized <= -3 & VIX bottom 30%': (D.VRP <= -3) & (D.Vp <= .30)}
H = 60; n = len(D); v, sp, nd = D.V.values, D.S.values, D.N.values
f = lambda a, op: getattr(pd.Series(a).iloc[::-1].rolling(H, min_periods=1), op)().iloc[::-1].shift(-1).values
D['SPIKE'] = f(v, 'max') >= 1.5 * v; D['SDD'] = f(sp, 'min') / sp - 1 <= -.05; D['NDD'] = f(nd, 'min') / nd - 1 <= -.08; D['R60'] = pd.Series(sp).shift(-H).values / sp - 1
ok = np.arange(n) < n - H
def clusters(m):
    ix, last = [], -10 ** 9
    for i, x in enumerate(m.fillna(False).values):
        if x and i - last > 20 and ok[i] and np.isfinite(D.Vp.iat[i]): ix.append(i)
        if x: last = i
    return ix
def st(ix): g = D.iloc[ix]; return len(g), g.SPIKE.mean(), g.SDD.mean(), g.NDD.mean(), g.R60.mean()
per = lambda ix, a, b: [i for i in ix if a <= D.index[i].year <= b]
base = list(range(252, n - H, 20))
for a, b in ((1990, 2007), (2008, 2026)):
    k, s1, s2, s3, r = st(per(base, a, b)); print(f'BASE {a}-{b}: n {k} | SPIKE {s1:.0%} | SPX DD {s2:.0%} | NDX DD {s3:.0%} | SPX 60d {r:+.1%}')
for nm, m in SIG.items():
    ix = clusters(m); good = True; out = []
    for a, b in ((1990, 2007), (2008, 2026)):
        k, s1, s2, s3, r = st(per(ix, a, b)); _, b1, b2, _, _ = st(per(base, a, b)); good &= k >= 5 and s1 >= b1 + .15 and s2 >= b2 + .15
        out.append(f'{a}-{b}: n {k:2d} | SPIKE {s1:4.0%} | SPX DD {s2:4.0%} | NDX DD {s3:4.0%} | SPX 60d {r:+5.1%}')
    print(f'{nm:40s} ' + '  ||  '.join(out) + f"  -> {'PASS' if good else 'fail'}")
    print('   clusters: ' + ', '.join(f"{D.index[i]:%Y-%m}{'*' if D.NDD.iat[i] else ''}" for i in ix) + '   (* = NDX fell 8%+ within 60 days)')
L = D.iloc[-1]; print(f'\nNOW {D.index[-1].date()}: SKEW {L.SK:.1f} (1y pct {L.SKp:.0%}), VIX {L.V:.2f} (1y pct {L.Vp:.0%}), S&P 20d realized {L.RV:.1f}, VIX - realized {L.VRP:+.1f}; firing: ' +
      (', '.join(k.split()[0] for k, m in SIG.items() if bool(m.fillna(False).iloc[-1])) or 'none'))
print('Dec 2021 (pre-2022 top): ' + ', '.join(f"{d.date()}: SKEW {D.SK[d]:.0f} p{D.SKp[d]:.0%} VIX {D.V[d]:.1f} p{D.Vp[d]:.0%}" for d in D.loc['2021-11-01':'2022-01-07'].index[::10]))
