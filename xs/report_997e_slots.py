"""997e: trend sleeve with 4 / 10 / 20 slots. Run with python -I."""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
R = pd.read_pickle('/home/claude/data996/e997b.pkl'); R['sD'] = np.expm1(R.since_D)
src = open('/home/claude/fartpie/xs/report_997_vector_sleeves.py').read(); i0 = src.index('    PX = {tk'); i1 = src.index("    e15, e1 = R.ltf")
def yd(p):
    r = json.load(open(p))['chart']['result'][0]; q = r['indicators']['quote'][0]
    return pd.Series(q['close'], index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna()
ns = {'pd': pd, 'np': np, 'yd': yd, 'json': json}; exec('\n'.join(l[4:] for l in src[i0:i1].split('\n')), ns); st, ERAS = ns['st'], ns['ERAS']
T = R[(R.rW == 1) & (R.rD == 1) & (R.r4 == 1) & (R.sD <= 60)]; eA = pd.read_pickle('/home/claude/data996/eq997d.pkl')['A']
def line(lab, e, extra=''):
    print(f"  {lab:30s} " + ' | '.join("%s %+5.1f%%/%4.0f%%/%4.2f" % (l, st(e.loc[a:b])[0] * 100, st(e.loc[a:b])[1] * 100, st(e.loc[a:b])[2]) for l, a, b in ERAS) + extra)
for n in (4, 10, 20):
    ns['N'] = n; e, d = ns['book'](T); mix = (1 + .5 * eA.pct_change().fillna(0) + .5 * e.pct_change().fillna(0)).cumprod()
    line(f'trend sleeve {n} slots', e, f" | corr A {e.pct_change().corr(eA.pct_change()):+.2f} | trades/yr {len(d) / 7.7:.0f}"); line(f'  50/50 with tier A', mix)
line('tier A (4 slots)', eA)
