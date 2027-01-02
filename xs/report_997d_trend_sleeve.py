"""997d: trend sleeve (W+ D+ 4h+, 15m flip, daily flip <= 60 sessions) with tier A. Run with python -I."""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
R = pd.read_pickle('/home/claude/data996/e997b.pkl'); R['sD'] = np.expm1(R.since_D)
src = open('/home/claude/fartpie/xs/report_997_vector_sleeves.py').read(); i0 = src.index('    PX = {tk'); i1 = src.index("    e15, e1 = R.ltf")
def yd(p):
    r = json.load(open(p))['chart']['result'][0]; q = r['indicators']['quote'][0]
    return pd.Series(q['close'], index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna()
ns = {'pd': pd, 'np': np, 'yd': yd, 'json': json}; exec('\n'.join(l[4:] for l in src[i0:i1].split('\n')), ns); book, st, ERAS, QQQ = ns['book'], ns['st'], ns['ERAS'], ns['QQQ']
mA = (R.rW == 1) & (R.rD == -1) & (R.r4 == 1) & (R.r1 == 1); mT = (R.rW == 1) & (R.rD == 1) & (R.r4 == 1) & (R.sD <= 60)
A, T = R[mA], R[mT]; eA, dA = book(A); eT, dT = book(T)
def line(lab, e, extra=''):
    print(f"  {lab:34s} " + ' | '.join("%s %+5.1f%%/%4.0f%%/%4.2f" % (l, st(e.loc[a:b])[0] * 100, st(e.loc[a:b])[1] * 100, st(e.loc[a:b])[2]) for l, a, b in ERAS) + extra)
print(f"997d  trend sleeve: {len(T) / 7.7:.0f} flips/yr, win {(T.ret > 0).mean():.0%}, mean log {T.lr.mean():+.2%} (" + ' | '.join(f"{k} {v:+.2%}" for k, v in T.groupby('era', observed=True).lr.mean().items()) + ")")
line('tier A (4 slots)', eA); line('trend sleeve (4 slots)', eT, f" | corr {eT.pct_change().corr(eA.pct_change()):+.2f}")
mix = (1 + .5 * eA.pct_change().fillna(0) + .5 * eT.pct_change().fillna(0)).cumprod(); line('50/50 tier A + trend', mix)
# shared 8-slot book, tier A first on ties
ns['N'] = 8; G = pd.concat([A.assign(pr=0), T.assign(pr=1)]).sort_values(['t', 'pr', 'tk']).drop_duplicates(['tk', 't'])
src2 = src[src.index('    def book(G):'):src.index('    def st(e):')]
src2 = '\n'.join(l[4:] for l in src2.split('\n')).replace("sort_values(['t_in', 'tk'])", "sort_values(['t_in', 'pr', 'tk'])").replace("B = pd.DataFrame(dict(tk=G.tk,", "B = pd.DataFrame(dict(pr=G.pr, tk=G.tk,")
exec(src2, ns); e8, d8 = ns['book'](G); line('shared 8 slots (A first)', e8)
ns['N'] = 4; e4s, _ = ns['book'](G); line('shared 4 slots (A first)', e4s)
q = QQQ.reindex(eA.index).ffill(); line('QQQ', q)
pd.to_pickle(dict(A=eA, T=eT, mix=mix, s8=e8, s4=e4s), '/home/claude/data996/eq997d.pkl')
