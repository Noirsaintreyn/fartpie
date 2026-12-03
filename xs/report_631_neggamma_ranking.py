"""Report 631 (Dec 3 2026, Rey: 'add anything to grades or ranking trades on neg gamma system'). DECLARED BEFORE RESULTS.
Book: the neg-gamma channel model = 15m long vector flips, G20 ratio gate (20d median opt ratio >= 2), prior-close net_gex < 0 (NEG), exit vector flip, 4bp (report 440/442 builder, 25 gex names, 2018-07..2025-12). Outcome y = net return per trade.
Question: which pre-entry features RANK trades inside this book (what a grade could use)? Tags, directions declared from the leads (no sign flipping after seeing results):
 GXDEEP  own net_gex in lowest third of its trailing 252d (deeper neg gamma = more amplification; Baltussen) -> good
 G1HI    prior-day options ratio >= 3 (report 426 G1) -> good
 TINV, HOT, XSKEWHI, CHMLO (629 bad flags, 23 theta names only) -> bad
 ATRHI   flip-bar ATR% in top third of the book -> good (volatility is the one grade input with n)
 EARLY   entry in first 90 min of RTH -> good (intraday momentum concentrates early, Gao et al.)
Per tag: mean with tag vs without (bp), by era 18-21 | 22-23 | 24-26, month-clustered t of the difference; STICKS = favorable direction in all 3 eras. Then GRADE = number of favorable tags (good tags present + bad flags absent, over the tags available), mean by grade and era (monotonicity). Whole book and NEG only reported (G20 flips all, with NEG as a tag, to see if NEG itself still ranks). In-sample, 3 eras, no tuning."""
import sys, os, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
s629 = open('xs/report_629_all_leads_all_books.py').read().split('ALL = {}')[0]; exec(s629)
s440 = open('xs/report_440_neggamma_short_and_2025.py').read(); s440 = s440[:s440.index("L = pd.DataFrame(L)")].replace("pd.Timestamp('2025-12-30')", "pd.Timestamp('2025-12-30')")
s440 = s440.replace("bucket.append(dict(tk=tk,", "bucket.append(dict(a15p=a15[fb-1]/H.close[fb-1], tod=H.dt[e].hour*60+H.dt[e].minute, gx=gprev[fb-1], tk=tk,")
exec(s440)
L = pd.DataFrame(L); L['t'] = L.entry; L['y'] = L.ret
# ratio prior day
Rd = R_ if 'R_' in globals() else None
Rr_ = Rr if 'Rr' in globals() else None
def ratio_prev(tk, d):
    try: return float(Rr_[tk].shift(1).reindex([d], method='ffill').iloc[0])
    except Exception: return np.nan
L['day'] = L.t.dt.normalize()
L['r1'] = [ratio_prev(tk, d) for tk, d in zip(L.tk, L.day)]
# own gex rank (trailing 252, prior close)
gr = {}
for tk in L.tk.unique():
    g = pd.read_csv(GX + tk + '.csv', parse_dates=['date']).set_index('date').sort_index().net_gex; gr[tk] = rk(g).shift(1)
L['gx_r'] = [gr[tk].reindex([d], method='ffill').iloc[0] if tk in gr else np.nan for tk, d in zip(L.tk, L.day)]
D = build(L[['tk', 't', 'y', 'neg', 'a15p', 'tod', 'r1', 'gx_r']], {})
o = lambda m, x: np.where(x.notna(), m.astype(float), np.nan)
D['GXDEEP'] = o(D.gx_r <= 1 / 3, D.gx_r); D['G1HI'] = o(D.r1 >= 3, D.r1); D['ATRHI'] = o(D.a15p >= D.a15p.quantile(2 / 3), D.a15p); D['EARLY'] = (D.tod < 11 * 60).astype(float); D['NEGF'] = D.neg.astype(float)
y = D.t.dt.year; D['era'] = np.select([y <= 2021, y <= 2023], ERA[:2], ERA[2]); D['mon'] = D.t.dt.to_period('M')
def tcl(A, B):
    dd = pd.concat([A.assign(s=1), B.assign(s=-1)]); g = dd.groupby('mon').apply(lambda x: pd.Series(dict(n1=(x.s == 1).sum(), n0=(x.s == -1).sum(), s1=x.y[x.s == 1].sum(), s0=x.y[x.s == -1].sum()))); m1, m0 = A.y.mean(), B.y.mean()
    se = np.sqrt((((g.s1 - g.n1 * m1) / len(A) - (g.s0 - g.n0 * m0) / len(B)) ** 2).sum()); return (m1 - m0) / se if se > 0 else np.nan
GOOD = ['GXDEEP', 'G1HI', 'ATRHI', 'EARLY']; BAD = ['TINV', 'HOT', 'XSKEWHI', 'CHMLO']
def rep(B, name):
    print(f'\n##### {name}: n {len(B)}, base {B.y.mean()*1e4:+.1f}bp, median {B.y.median()*1e4:+.1f}bp')
    print(f'{"tag":8s} {"n":>5s} {"with":>8s} {"without":>8s} {"fav diff":>9s} {"t":>5s} | by era fav diff (n tag)')
    for f in GOOD + BAD + (['NEGF'] if name.startswith('G20') else []):
        m = B[f] == 1; k = B[f] == 0
        if m.sum() < 30 or k.sum() < 30: print(f'{f:8s} n/a'); continue
        sgn = -1 if f in BAD else 1; d = (B[m].y.mean() - B[k].y.mean()) * sgn; t = tcl(B[m], B[k]) * sgn; es = []
        for e in ERA:
            mm = m & (B.era == e); kk = k & (B.era == e)
            es.append(f'{(B[mm].y.mean() - B[kk].y.mean()) * sgn * 1e4:+7.1f} ({int(mm.sum()):3d})' if mm.sum() >= 15 and kk.sum() >= 15 else '     --')
        print(f'{f:8s} {int(m.sum()):5d} {B[m].y.mean()*1e4:+8.1f} {B[k].y.mean()*1e4:+8.1f} {d*1e4:+9.1f} {t:+5.1f} | ' + ' | '.join(es))
    print('  coverage (non-NaN share): ' + ' '.join(f'{f} {B[f].notna().mean():.2f}' for f in GOOD + BAD)); tags = [f for f in GOOD + BAD if B[f].notna().mean() > .5]
    B = B[B[BAD].notna().all(axis=1)]; print(f'  grade computed on trades with all option flags available: n {len(B)}')
    sc = sum((B[f] == 1).astype(float) if f in GOOD else (B[f] == 0).astype(float) for f in tags); B = B.assign(G=sc)
    print(f'  GRADE = favorable tags present of {len(tags)} ({",".join(tags)}); mean bp (n) by grade:')
    for lo, hi in ((0, 2), (3, 3), (4, 4), (5, 9)):
        s = B[(B.G >= lo) & (B.G <= hi)]
        if len(s) >= 20: print(f'   G {lo}-{hi}: {s.y.mean()*1e4:+7.1f} (n {len(s)}) win {(s.y>0).mean()*100:.0f}% | ' + ' | '.join(f'{e} {s[s.era==e].y.mean()*1e4:+.0f} ({int((s.era==e).sum())})' for e in ERA if (s.era == e).sum() >= 15))
rep(D[D.NEGF == 1], 'NEG-gamma book (channel model)'); rep(D, 'G20 flips all (NEG as a tag)')
