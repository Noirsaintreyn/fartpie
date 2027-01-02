"""997c: aligned / 1h-pullback 15m flips by sessions since the daily bull flip. Run with python -I."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/fartpie/xs')
R = pd.read_pickle('/home/claude/data996/e997b.pkl'); R['sD'] = np.expm1(R.since_D)
src = open('/home/claude/fartpie/xs/report_997_vector_sleeves.py').read(); i0 = src.index('    PX = {tk'); i1 = src.index("    e15, e1 = R.ltf")
import json
def yd(p):
    r = json.load(open(p))['chart']['result'][0]; q = r['indicators']['quote'][0]
    return pd.Series(q['close'], index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna()
ns = {'pd': pd, 'np': np, 'yd': yd, 'json': json}; exec('\n'.join(l[4:] for l in src[i0:i1].split('\n')), ns); book, st, ERAS, QQQ = ns['book'], ns['st'], ns['ERAS'], ns['QQQ']
A = R[(R.rW == 1) & (R.rD == -1) & (R.r4 == 1) & (R.r1 == 1)]; eA, _ = book(A)
bk = [(0, 5), (6, 10), (11, 20), (21, 60), (61, 1e9)]
for lab, m in (('aligned W+ D+ 4h+ 1h+', (R.rW == 1) & (R.rD == 1) & (R.r4 == 1) & (R.r1 == 1)), ('1h pullback W+ D+ 4h+ 1h-', (R.rW == 1) & (R.rD == 1) & (R.r4 == 1) & (R.r1 == -1))):
    G = R[m]; print(f"\n  {lab}: mean log per trade by sessions since the daily bull flip (n/yr; 19-21 | 22-24 | 25-26 | all; win)")
    for a, b in bk:
        g = G[(G.sD >= a) & (G.sD <= b)]; e = g.groupby('era', observed=True).lr.mean()
        print(f"    {a:>2.0f}-{b if b < 1e8 else 'inf':>3} {len(g) / 7.7:6.0f}/yr  " + ' | '.join(f"{e.get(k, np.nan):+6.2%}" for k in ('19-21', '22-24', '25-26')) + f" | {g.lr.mean():+6.2%} | win {(g.ret > 0).mean():.0%}")
    E, Rst = G[G.sD <= 10], G[G.sD > 10]; ee, er = E.groupby('era', observed=True).lr.mean(), Rst.groupby('era', observed=True).lr.mean()
    ok = all(ee[k] > er[k] for k in ('19-21', '22-24', '25-26'))
    eq_all, _ = book(G); eq_e, _ = book(E); sa, se = st(eq_all), st(eq_e)
    print(f"    EARLY (<=10) vs rest, all eras: {ok} | book whole cell {sa[0]:+.1%}/{sa[1]:.0%}/{sa[2]:.2f} | EARLY book {se[0]:+.1%}/{se[1]:.0%}/{se[2]:.2f} | by era EARLY: "
          + ' | '.join("%s %+.1f%%/%.0f%%/%.2f" % (l, st(eq_e.loc[a:b])[0] * 100, st(eq_e.loc[a:b])[1] * 100, st(eq_e.loc[a:b])[2]) for l, a, b in ERAS[:3]) + f" | corr tier A {eq_e.pct_change().corr(eA.pct_change()):+.2f}")
    A_ = eA.pct_change().fillna(0); mix = (1 + .5 * A_ + .5 * eq_e.pct_change().fillna(0)).cumprod(); sm = st(mix)
    print(f"    50/50 tier A + EARLY: " + ' | '.join("%s %+.1f%%/%.2f (A %+.1f%%/%.2f)" % (l, st(mix.loc[a:b])[0] * 100, st(mix.loc[a:b])[2], st(eA.loc[a:b])[0] * 100, st(eA.loc[a:b])[2]) for l, a, b in ERAS[:3]) + f" | all {sm[0]:+.1%}/{sm[1]:.0%}/{sm[2]:.2f} vs A {st(eA)[0]:+.1%}/{st(eA)[1]:.0%}/{st(eA)[2]:.2f}")
