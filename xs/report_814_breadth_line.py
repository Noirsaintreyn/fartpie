"""814: calibrate the live market-read breadth line (see IDEOLOGY 814)."""
import json, numpy as np, pandas as pd
B = pd.read_pickle('/home/claude/data772/r777.pkl')['B']; S = json.load(open('/home/claude/wt_main/sp500_sectors.json'))
nm = [t for t in S if t in B.columns]; B = B[nm]; print(f'live names in panel: {len(nm)} of {len(S)}')
spy = pd.read_pickle('/home/claude/data805/px805.pkl')['SPY']; c = (spy['close'] if 'close' in spy else spy['Close']).astype(float)
c = c[c.index >= '2016-01-01']
BR = B.mean(1).where(B.notna().sum(1) >= 300)
SB = pd.DataFrame({s: B[[t for t in nm if S[t] == s]].mean(1) for s in sorted(set(S.values()))}); SD = SB.std(1, ddof=1)
DD = (pd.concat([c.shift(-k) for k in range(1, 21)], axis=1).min(1) / c - 1 <= -0.05).astype(float); DD[c.shift(-20).isna()] = np.nan
D = pd.DataFrame(dict(BR=BR, SD=SD, dB5=BR - BR.shift(5))).join(DD.rename('DD'), how='inner').dropna(); y = D.index.year
D['era'] = np.select([y <= 2017, y == 2018, y <= 2021, y <= 2023], ['16-17', '2018', '19-21', '22-23'], '24-26'); D['split'] = np.where(D.era == '19-21', 'train', np.where(D.era == '16-17', 'pre', 'test'))
print(f"days {len(D)} ({D.index[0]:%Y-%m-%d} -> {D.index[-1]:%Y-%m-%d}); base rate P(DD) {D.DD.mean():.1%}; episodes (0->1) {(D.DD.diff() == 1).sum()}")
def terc(col):
    q = D[D.split == 'train'][col].quantile([1 / 3, 2 / 3]).values; b = np.where(D[col] <= q[0], 'low', np.where(D[col] >= q[1], 'high', 'mid'))
    print(f"\n{col} cuts (2019-21 terciles): {q[0]:.3f} / {q[1]:.3f}")
    rows = [('ALL', D.index == D.index)] + [(s, D.split == s) for s in ('train', 'test')] + [(e, D.era == e) for e in ('16-17', '2018', '19-21', '22-23', '24-26')]
    out = {}
    for lab, m in rows:
        r = {k: D[m & (b == k)].DD for k in ('low', 'mid', 'high')}
        print(f"  {lab:6s} P(DD) low/mid/high: " + ' / '.join(f"{r[k].mean():5.1%} (n {len(r[k]):4d})" for k in ('low', 'mid', 'high')) + f"  high-low {r['high'].mean() - r['low'].mean():+.1%}")
        out[lab] = {k: (float(r[k].mean()) if len(r[k]) else None, int(len(r[k]))) for k in ('low', 'mid', 'high')}
    return q, out, b
qs, os_, bs = terc('SD'); qb, ob, bb = terc('BR')
ok = lambda o: o['high'][0] is not None and o['low'][0] is not None and o['high'][0] > o['low'][0]
te = [e for e in ('2018', '22-23', '24-26') if ok(os_[e])]
PASS = ok(os_['train']) and ok(os_['test']) and len(te) >= 2
print(f"\nVERDICT SECT_DISP: train {ok(os_['train'])}, test {ok(os_['test'])}, test eras high>low {te} -> {'WIRE' if PASS else 'do not wire'}")
# what the market did after, by SD tercile (all years): SPY next 20d return and its spread
f20 = (c.shift(-20) / c - 1).reindex(D.index)
for k in ('low', 'mid', 'high'): print(f"  SD {k:4s}: SPY next 20d avg {f20[bs == k].mean():+.2%}, up {(f20[bs == k] > 0).mean():.0%}, worst-tenth {f20[bs == k].quantile(.1):+.1%}")
for k in ('low', 'mid', 'high'): print(f"  BR {k:4s}: SPY next 20d avg {f20[bb == k].mean():+.2%}, up {(f20[bb == k] > 0).mean():.0%}")
print(f"\nNOW-ish (last panel day {B.index[-1]:%Y-%m-%d}): breadth {BR.iloc[-1]:.0%}, SD {SD.iloc[-1]:.3f}")
json.dump(dict(cuts=[float(x) for x in qs], odds={k: os_['ALL'][k][0] for k in ('low', 'mid', 'high')}, n={k: os_['ALL'][k][1] for k in ('low', 'mid', 'high')},
               base=float(D.DD.mean()), since=f"{D.index[0]:%Y-%m}", br_cuts=[float(x) for x in qb], wire=bool(PASS)), open('/home/claude/data808/s814.json', 'w'), indent=1)
