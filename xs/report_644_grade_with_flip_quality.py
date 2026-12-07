"""Report 644 (Dec 7 2026, Rey: does adding the false-flip quality features (643) to the grade work or help). DECLARED BEFORE RESULTS.
Same book, split, selection rule and grade as 632 (neg-gamma 15m long flips, G20 gate, vector exit, 4bp; tercile cuts on TRAIN 2019-21, tag selected only if train best-worst month-clustered |t|>=1.5; TEST = 2018+2022+). Added candidate features EXT=(flip close - vector level)/ATR and RNG=flip bar range/ATR (643: low false-flip rate when high). VOL(rvol), BODY, TOD already candidates. Compare GRADE_OLD (632) vs GRADE_NEW (with any selected ext/rng tags) on TEST: mean bp by grade band, by era, Spearman(grade, return) and month-clustered top-minus-bottom. Helps = higher test rank corr and monotone bands, same sign by era. Note 643 showed false-rate improvement is partly mechanical, so return, not false%, is the judge."""
import sys, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
exec(open('xs/report_629_all_leads_all_books.py').read().split('ALL = {}')[0])
s = open('xs/report_440_neggamma_short_and_2025.py').read(); s = s[:s.index("L = pd.DataFrame(L)")]
s = s.replace("regs, lv, a15, fls = run_state_machine(H[['high', 'low', 'close']])", """regs, lv, a15, fls = run_state_machine(H[['high', 'low', 'close']])
    _d = H.dt.dt.normalize(); _tp = (H.high + H.low + H.close) / 3; _v = H['volume'].astype(float) if 'volume' in H else pd.Series(1.0, index=H.index)
    _vw = (_tp * _v).groupby(_d).cumsum() / _v.groupby(_d).cumsum().replace(0, np.nan); _rv = _v / _v.rolling(20, min_periods=10).median().shift(1)
    _do = H.open.groupby(_d).transform('first'); _pc = H.close.groupby(_d).last().shift(1).reindex(_d).values; _mo = (H.dt.dt.hour * 60 + H.dt.dt.minute - 570).values
    _dc = H.close.groupby(_d).last(); _r5 = (_dc / _dc.shift(5) - 1).shift(1).reindex(_d).values; _h20 = (H.high.groupby(_d).max().rolling(20, min_periods=10).max().shift(1)).reindex(_d).values
    _ng = np.zeros(n); _cnt = {}
    for _i, _dd in fls:
        pass""")
s = s.replace("bucket.append(dict(tk=tk,", "bucket.append(dict(ext=(H.close[fb-1]-lv[fb-1])/a15[fb-1], rng=(H.high[fb-1]-H.low[fb-1])/a15[fb-1], tod=_mo[fb-1], atrp=a15[fb-1]/H.close[fb-1], gap=H.open[fb-1]/_pc[fb-1]-1 if _pc[fb-1]==_pc[fb-1] else np.nan, dayret=H.close[fb-1]/_do[fb-1]-1, vwapd=(H.close[fb-1]-_vw[fb-1])/a15[fb-1], rvol=_rv[fb-1], body=abs(H.close[fb-1]-H.open[fb-1])/max(H.high[fb-1]-H.low[fb-1],1e-9), r5=_r5[fb-1], ddh=H.close[fb-1]/_h20[fb-1]-1, gx=gprev[fb-1], tk=tk,")
exec(s)
L = pd.DataFrame(L); L['t'] = L.entry; L['y'] = L.ret; L['day'] = L.t.dt.normalize(); L = L.sort_values(['tk', 't'])
L['nflip'] = L.groupby(['tk', 'day']).cumcount().clip(upper=2)
L['ratio'] = [float(Rr[tk].shift(1).reindex([d], method='ffill').iloc[0]) if tk in Rr else np.nan for tk, d in zip(L.tk, L.day)]
gr = {tk: rk(pd.read_csv(GX + tk + '.csv', parse_dates=['date']).set_index('date').sort_index().net_gex).shift(1) for tk in L.tk.unique()}
L['gxr'] = [gr[tk].reindex([d], method='ffill').iloc[0] for tk, d in zip(L.tk, L.day)]
D = build(L[['tk', 't', 'y', 'neg', 'ext', 'rng', 'tod', 'atrp', 'gap', 'dayret', 'vwapd', 'rvol', 'body', 'r5', 'ddh', 'nflip', 'ratio', 'gxr']], {}); D = D[D.neg].copy()
yr = D.t.dt.year; D['era'] = np.select([yr <= 2018, yr <= 2021, yr <= 2023], ['18', '19-21', '22-23'], '24-26'); D['mon'] = D.t.dt.to_period('M'); tr = D.era == '19-21'; te = ~tr
def tcl(A, B):
    dd = pd.concat([A.assign(s=1), B.assign(s=-1)]); g = dd.groupby('mon').apply(lambda x: pd.Series(dict(n1=(x.s == 1).sum(), n0=(x.s == -1).sum(), s1=x.y[x.s == 1].sum(), s0=x.y[x.s == -1].sum()))); m1, m0 = A.y.mean(), B.y.mean()
    se = np.sqrt((((g.s1 - g.n1 * m1) / len(A) - (g.s0 - g.n0 * m0) / len(B)) ** 2).sum()); return (m1 - m0) / se if se > 0 else np.nan
print(f'book n {len(D)} (train {int(tr.sum())}, test {int(te.sum())}); base train {D[tr].y.mean()*1e4:+.1f}bp test {D[te].y.mean()*1e4:+.1f}bp')
CONT = ['ext', 'rng', 'tod', 'atrp', 'gap', 'dayret', 'vwapd', 'rvol', 'body', 'r5', 'ddh', 'ratio', 'gxr']; SEL = {}; print('\n== tercile tables: mean bp (n), train | test; T1=low T3=high; selected if train best-worst |t|>=1.5')
for f in CONT:
    c = D[f].dropna(); q1, q2 = D.loc[tr, f].quantile([1 / 3, 2 / 3]); D[f + '_b'] = np.where(D[f].isna(), np.nan, np.where(D[f] <= q1, 1, np.where(D[f] <= q2, 2, 3)))
    cells = []; tm = {}
    for b in (1, 2, 3):
        a = D[tr & (D[f + '_b'] == b)]; z = D[te & (D[f + '_b'] == b)]; tm[b] = a; cells.append(f'T{b} {a.y.mean()*1e4:+6.0f} ({len(a):3d}) | {z.y.mean()*1e4:+6.0f} ({len(z):3d})')
    hi, lo = max((1, 3), key=lambda b: tm[b].y.mean()), None; lo = 3 if hi == 1 else 1; t = tcl(tm[hi], tm[lo]); ok = abs(t) >= 1.5
    print(f'{f:7s} ' + '  '.join(cells) + f'  | train good=T{hi} t {t:+.1f} {"SELECT" if ok else ""}')
    if ok: SEL[f] = (hi, lo)
D['nf0'] = (D.nflip == 0).astype(float); a = D[tr & (D.nflip == 0)]; b = D[tr & (D.nflip > 0)]; t = tcl(a, b) if len(a) and len(b) else np.nan
print(f'nflip   first flip of day {a.y.mean()*1e4:+.0f} ({len(a)}) vs later {b.y.mean()*1e4:+.0f} ({len(b)}) train, t {t:+.1f} | test {D[te & (D.nflip==0)].y.mean()*1e4:+.0f} vs {D[te & (D.nflip>0)].y.mean()*1e4:+.0f}')
if abs(t) >= 1.5: SEL['nflip'] = ('nf', None)
GOOD, BAD = [], []
for f, (hi, lo) in SEL.items():
    if f == 'nflip': (GOOD if a.y.mean() > b.y.mean() else BAD).append(('nflip', None)); continue
    GOOD.append((f, hi))
for f in ('HOT', 'TINV', 'XSKEWHI', 'CHMLO'): BAD.append((f, None))
def has(r, f, side):
    if f == 'nflip': return float(r.nflip == 0) if side == 'good' else float(r.nflip > 0)
    if f in ('HOT', 'TINV', 'XSKEWHI', 'CHMLO'): return r[f]
    b = r[f + '_b']; return np.nan if b != b else float(b == dict(GOOD).get(f, 0) if side == 'good' else b == SEL[f][1])
print('\nselected GOOD tags:', [(f, f'T{h}' if h else 'first flip') for f, h in GOOD], '| BAD tags:', [f for f, _ in BAD])
gs = np.zeros(len(D)); go = np.zeros(len(D))
for f, h in GOOD:
    _v = np.nan_to_num(np.array([has(r, f, 'good') for _, r in D.iterrows()])); gs += _v
    if f not in ('ext', 'rng'): go += _v
for f, h in BAD:
    _v = np.nan_to_num(np.array([has(r, f, 'bad') for _, r in D.iterrows()])); gs -= _v; go -= _v
D['G'] = gs; D['GO'] = go; print('\n== GRADE = good tags present - bad tags present; mean bp (n) win%')
for lab, m in (('TRAIN', tr), ('TEST', te)):
    print(lab + ': ' + ' | '.join(f'G{g:+.0f}: {D[m & (D.G==g)].y.mean()*1e4:+.0f} ({int((m & (D.G==g)).sum())})' for g in sorted(D[m].G.unique()) if (m & (D.G == g)).sum() >= 15))
print('TEST by era, grade bands (<=-1 | 0 | 1 | >=2):')
for e in ('18', '22-23', '24-26'):
    m = D.era == e; print(f'  {e}: ' + ' | '.join(f'{lab} {D[m & sel].y.mean()*1e4:+.0f} ({int((m & sel).sum())})' for lab, sel in (('<=-1', D.G <= -1), ('0', D.G == 0), ('1', D.G == 1), ('>=2', D.G >= 2)) if (m & sel).sum() >= 10))
print('\n== winner/loser anatomy, TEST: share of trades >=+150bp (big win) and <=-100bp (big loss), win rate, by grade band')
for lab, sel in (('G<=-1', D.G <= -1), ('G 0', D.G == 0), ('G 1', D.G == 1), ('G>=2', D.G >= 2)):
    z = D[te & sel]; print(f'  {lab:6s} n {len(z):4d}  big win {(z.y>=.015).mean()*100:4.1f}%  big loss {(z.y<=-.01).mean()*100:4.1f}%  win {(z.y>0).mean()*100:4.1f}%  mean {z.y.mean()*1e4:+.0f}bp median {z.y.median()*1e4:+.0f}bp')

from scipy.stats import spearmanr
print('\n== OLD (632 tags) vs NEW (+ext/rng if selected): TEST')
for nm in ('GO', 'G'):
    z = D[te].dropna(subset=['y']); r = spearmanr(z[nm], z.y)[0]; hi = z[z[nm] >= 2]; lo = z[z[nm] <= 0]
    print(f'{nm}: spearman {r:+.3f} | G>=2 {hi.y.mean()*1e4:+.0f}bp (n {len(hi)}) vs G<=0 {lo.y.mean()*1e4:+.0f}bp (n {len(lo)}) diff t {tcl(hi, lo):+.1f}')
    print('   by grade: ' + ' | '.join(f'{g:+.0f}: {z[z[nm]==g].y.mean()*1e4:+.0f} ({int((z[nm]==g).sum())})' for g in sorted(z[nm].unique()) if (z[nm]==g).sum() >= 15))
    for e in ('18', '22-23', '24-26'):
        m = z[z.era == e]; a = m[m[nm] >= 2]; b = m[m[nm] <= 0]
        if len(a) >= 10 and len(b) >= 10: print(f'   {e}: G>=2 {a.y.mean()*1e4:+.0f} ({len(a)}) vs G<=0 {b.y.mean()*1e4:+.0f} ({len(b)})')
