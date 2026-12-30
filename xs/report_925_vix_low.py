"""925 (declared in IDEOLOGY before results): VIX-low signals vs later VIX spikes and stock drawdowns. Usage: python3 -I report_925_vix_low.py <raw dir>"""
import json, sys, numpy as np, pandas as pd
RAW = sys.argv[1]
def c(f):
    r = json.load(open(f'{RAW}/{f}_1d.json'))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
    s = pd.Series(q['close'], index=t).dropna(); return s[~s.index.duplicated()]
V, V3, VV, SPX, NDX = c('VIX'), c('VIX3M'), c('VVIX'), c('GSPC'), c('NDX')
D = pd.DataFrame({'V': V}).join(pd.DataFrame({'V3': V3, 'VV': VV, 'S': SPX, 'N': NDX}), how='left'); D[['S', 'N']] = D[['S', 'N']].ffill()
L = np.log(D.V); m = D.V.rolling(252).mean(); s = D.V.rolling(252).std(); D['Z1'] = (D.V - m) / s
D['Z2'] = (L - L.rolling(252).mean()) / L.rolling(252).std()
med = L.rolling(252).median(); mad = (L - med).abs().rolling(252).median(); D['Z3'] = (L - med) / (1.4826 * mad)
D['P'] = D.V.rolling(252).apply(lambda w: (w <= w[-1]).mean(), raw=True)
D['TSr'] = D.V / D.V3; D['TSp'] = D.TSr.rolling(252, min_periods=200).apply(lambda w: (w <= w[-1]).mean(), raw=True)
D['VVr'] = D.VV / D.V; D['VVp'] = D.VVr.rolling(252, min_periods=200).apply(lambda w: (w <= w[-1]).mean(), raw=True)
SIG = {'Z1 z(VIX) <= -1': D.Z1 <= -1, 'Z2 z(log VIX) <= -1': D.Z2 <= -1, 'Z3 robust z(log) <= -1': D.Z3 <= -1, 'P10 bottom 10% of year': D.P <= .10,
       'TURN compressed then turning up': (D.Z2 <= -1).rolling(10).max().astype(bool) & (D.V > D.V.rolling(10).mean()),
       'TS VIX/VIX3M bottom 10%': D.TSp <= .10, 'VV VVIX/VIX top 10%': D.VVp >= .90}
H = 60; n = len(D); v = D.V.values; sp = D.S.values; nd = D.N.values
fmax = pd.Series(v).iloc[::-1].rolling(H, min_periods=1).max().iloc[::-1].shift(-1).values
smin = pd.Series(sp).iloc[::-1].rolling(H, min_periods=1).min().iloc[::-1].shift(-1).values; nmin = pd.Series(nd).iloc[::-1].rolling(H, min_periods=1).min().iloc[::-1].shift(-1).values
D['SPIKE'] = fmax >= 1.5 * v; D['SDD'] = smin / sp - 1 <= -.05; D['NDD'] = nmin / nd - 1 <= -.08; D['R60'] = pd.Series(sp).shift(-H).values / sp - 1
D['ok'] = np.arange(n) < n - H
def clusters(mask):
    idx, last = [], -10 ** 9
    for i, f in enumerate(mask.fillna(False).values):
        if f and i - last > 20 and D.ok.iat[i] and np.isfinite(D.Z2.iat[i]): idx.append(i)
        if f: last = i
    return idx
def stats(ix):
    g = D.iloc[ix]; return len(g), g.SPIKE.mean(), g.SDD.mean(), g.NDD.mean(), g.R60.mean()
base_all = list(range(252, n - H, 20))
def per(ix, lo, hi):
    return [i for i in ix if lo <= D.index[i].year <= hi]
print(f"VIX daily {D.index[0].date()} -> {D.index[-1].date()}; outcome window {H} trading days")
for a, b_ in ((1990, 2007), (2008, 2026), (2007, 2016), (2017, 2026)):
    k, sp_, sd, nd_, r = stats(per(base_all, a, b_)); print(f"BASE {a}-{b_}: n {k} | SPIKE {sp_:.0%} | SPX DD<=-5% {sd:.0%} | NDX DD<=-8% {nd_:.0%} | SPX 60d {r:+.1%}")
print('\nSIGNAL clusters: n | VIX spike 1.5x | SPX DD | NDX DD | SPX 60d return   (halves; PASS = SPIKE and SPX DD each >= base + 15 pts in both)')
for nm, mk in SIG.items():
    ix = clusters(mk); halves = ((2007, 2016), (2017, 2026)) if nm.startswith(('TS', 'VV')) else ((1990, 2007), (2008, 2026)); ok = True; out = []
    for a, b_ in halves:
        k, sp_, sd, nd_, r = stats(per(ix, a, b_)); kb, bsp, bsd, _, _ = stats(per(base_all, a, b_))
        ok &= k >= 5 and sp_ >= bsp + .15 and sd >= bsd + .15; out.append(f"{a}-{b_}: n {k:2d} | {sp_:4.0%} | {sd:4.0%} | {nd_:4.0%} | {r:+5.1%}")
    print(f"  {nm:32s} " + '  ||  '.join(out) + f"  -> {'PASS' if ok else 'fail'}")
    ev = D.iloc[ix]; ev = ev[ev.SPIKE]
    print(f"      clusters that WERE followed by a 1.5x spike: {', '.join(d.strftime('%Y-%m') for d in ev.index[-8:])}{' ...' if len(ev) > 8 else ''}")
print('\nBIG SPIKES (VIX >= 35) since 1990 and what each signal said in the 60 days before the spike started:')
peaks = []; i = 0; vv_ = D.V.values
while i < n:
    if vv_[i] >= 35:
        j = i
        while j < n and vv_[j] >= 25: j += 1
        peaks.append(i); i = j + 20
    else: i += 1
for p in peaks:
    pre = D.iloc[max(0, p - 60):p]; fired = [nm.split()[0] for nm, mk in SIG.items() if mk.iloc[max(0, p - 60):p].fillna(False).any()]
    print(f"  VIX hit 35 on {D.index[p].date()} (from {pre.V.min():.1f} low in prior 60d): fired before it -> {', '.join(fired) or 'none'}")
last = D.iloc[-1]; print(f"\nNOW {D.index[-1].date()}: VIX {last.V:.2f}, Z1 {last.Z1:+.2f}, Z2 {last.Z2:+.2f}, Z3 {last.Z3:+.2f}, 1-year percentile {last.P:.0%}, VIX/VIX3M {last.TSr:.3f} (pct {last.TSp:.0%}), VVIX/VIX {last.VVr:.2f} (pct {last.VVp:.0%})")
print('  firing now: ' + ', '.join(nm.split()[0] for nm, mk in SIG.items() if bool(mk.fillna(False).iloc[-1])) or 'none')
