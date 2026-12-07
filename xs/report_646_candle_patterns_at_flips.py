"""Report 646 (Dec 7 2026, Rey: do candle flip patterns matter / backtest candle patterns and decide which are worth testing). DECLARED BEFORE RESULTS.
Question: does the shape of the bull-flip bar (and the bar before it) say anything about what the flip does? Events = bull vector flips on 5m/15m/1h/4h/1D from the same RTH series as 636-645 (33 names). Entry next open, exit next open after first close reg!=1 (vector only), 3bp, plus FALSE flag (642: exits before +1 ATR).
Pattern set (fixed before looking, 12, all from OHLC of flip bar F and prior bar P): MARU body/range>=.85; HAMMER lower wick/range>=.5 and close in top third; DOJI body/range<=.15; ENGULF F body engulfs P body and P was a down bar; INSIDE_BRK P inside bar of the bar before it; OUTSIDE F high>P high and low<P low; UPWICK upper wick/range>=.4; GAPUP F open>P high; CLOSEHI close-location>=.9; PREVDN P was a down bar with body>=.6 of range; NR7 P range smallest of last 7; THREEUP P and P-1 both up bars.
Judge on net return (primary) and false% (secondary), pattern vs not-pattern within the same TF, train 2019-21 | test 2018+2022+, month-clustered t on TEST. Control for the mechanical size effect found in 643: also report the difference stratified by flip stretch EXT=(close-level)/ATR terciles (cuts per TF). WORTH TESTING FURTHER = same sign train and test on 15m AND 1h, |t_test|>=2 on at least one of them, and survives the EXT stratification (same sign). 12 patterns x 5 TFs = 60 cells, so |t|<3 alone is a Lead at best. Nothing fitted."""
import os, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
exec(open('xs/report_636_ladder_promotion.py').read().split("if __name__")[0])
PAT = ['MARU', 'HAMMER', 'DOJI', 'ENGULF', 'INSIDE_BRK', 'OUTSIDE', 'UPWICK', 'GAPUP', 'CLOSEHI', 'PREVDN', 'NR7', 'THREEUP']
def ev(tk):
    R = frames(tk); out = []
    for tf, B in R.items():
        reg = B.reg.values; op = B.open.values; hi = B.high.values; lo = B.low.values; cl = B.close.values; lv = B.lv.values; a = B.a.values; st = B.start.values; n = len(B)
        rg = hi - lo; body = np.abs(cl - op); loc = (cl - lo) / np.maximum(rg, 1e-9); up = cl > op
        for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
            if i < 12 or i + 2 >= n or not a[i] > 0 or rg[i] <= 0 or rg[i - 1] <= 0: continue
            e = op[i + 1]; x = None; hit = 0; tgt = cl[i] + a[i]
            for j in range(i + 1, n):
                if hi[j] >= tgt and reg[j] == 1: hit = 1
                if reg[j] != 1: x = op[j + 1] if j + 1 < n else None; break
            if x is None: continue
            p = i - 1; bf = body[i] / rg[i]; lw = (min(op[i], cl[i]) - lo[i]) / rg[i]; uw = (hi[i] - max(op[i], cl[i])) / rg[i]
            out.append(dict(tf=tf, t=pd.Timestamp(st[i]), ret=(x / e - 1) - .0003, atrr=(x - e) / a[i], false=1 - hit, EXT=(cl[i] - lv[i]) / a[i],
              MARU=bf >= .85, HAMMER=lw >= .5 and loc[i] >= 2 / 3, DOJI=bf <= .15, ENGULF=(not up[p]) and op[i] <= cl[p] and cl[i] >= op[p] and cl[i] > op[i],
              INSIDE_BRK=hi[p] <= hi[p - 1] and lo[p] >= lo[p - 1], OUTSIDE=hi[i] > hi[p] and lo[i] < lo[p], UPWICK=uw >= .4, GAPUP=op[i] > hi[p], CLOSEHI=loc[i] >= .9,
              PREVDN=(not up[p]) and body[p] / rg[p] >= .6, NR7=rg[p] <= rg[max(0, p - 6):p + 1].min() + 1e-12, THREEUP=up[p] and up[p - 1]))
    return out
if __name__ == '__main__':
    rows = []
    for tk in sorted(f[:-8] for f in os.listdir(SP + 'lse_5m') if f.endswith('.parquet')):
        try: rows += [dict(d, tk=tk) for d in ev(tk)]
        except Exception as e: print('skip', tk, e)
    E = pd.DataFrame(rows); E.to_pickle(SP + 'e646.pkl'); yr = E.t.dt.year; E['split'] = np.where((yr >= 2019) & (yr <= 2021), 'train', 'test'); E['mon'] = E.t.dt.to_period('M')
    def tcl(A, B, col='ret'):
        if len(A) < 30 or len(B) < 30: return np.nan
        m1, m0 = A[col].mean(), B[col].mean(); g = pd.concat([A.assign(s=1), B.assign(s=-1)]).groupby('mon').apply(lambda x: pd.Series(dict(a=(x.s == 1).sum(), b=(x.s == -1).sum(), sa=(x[col][x.s == 1] - m1).sum(), sb=(x[col][x.s == -1] - m0).sum())))
        se = np.sqrt(((g.sa / len(A) - g.sb / len(B)) ** 2).sum()); return (m1 - m0) / se if se > 0 else np.nan
    print('base: ' + ' | '.join(f'{tf} n {int((E.tf==tf).sum())} mean {E[E.tf==tf].ret.mean()*1e4:+.1f}bp false {E[E.tf==tf].false.mean()*100:.0f}%' for tf in ('5m', '15m', '1h', '4h', '1D')))
    print('\nlift of pattern vs not-pattern: net bp | false pp ; train | test [t test]; strat = test lift within EXT terciles (bp). prev = share of flips with pattern (test)')
    ok = {}
    for pt in PAT:
        print(f'\n== {pt}')
        for tf in ('5m', '15m', '1h', '4h', '1D'):
            S = E[E.tf == tf]; cells = []; res = {}
            for sp in ('train', 'test'):
                z = S[S.split == sp]; A = z[z[pt]]; B = z[~z[pt]]
                if len(A) < 30 or len(B) < 30: cells.append('--'); res[sp] = None; continue
                d = (A.ret.mean() - B.ret.mean()) * 1e4; f = (A.false.mean() - B.false.mean()) * 100; t = tcl(A, B); res[sp] = (d, f, t, len(A)); cells.append(f'{d:+6.1f}bp {f:+5.1f}pp' + (f' [{t:+.1f}]' if sp == 'test' else ''))
            q = S.EXT.quantile([1 / 3, 2 / 3]).values; z = S[S.split == 'test']; ds = []
            for lo_, hi_ in ((-9, q[0]), (q[0], q[1]), (q[1], 99)):
                y = z[(z.EXT > lo_) & (z.EXT <= hi_)]; A = y[y[pt]]; B = y[~y[pt]]
                if len(A) >= 20 and len(B) >= 20: ds.append((A.ret.mean() - B.ret.mean()) * 1e4)
            strat = np.mean(ds) if len(ds) == 3 else np.nan; ok[(pt, tf)] = (res, strat)
            print(f'  {tf:3s} prev {z[pt].mean()*100:4.1f}%  train {cells[0]:>20s} | test {cells[1]:>26s} | strat {strat:+6.1f}bp')
    print('\n== WORTH TESTING (same sign train & test on 15m and 1h, |t_test|>=2 on one, strat same sign)')
    for pt in PAT:
        good = True; anyt = False
        for tf in ('15m', '1h'):
            r, s = ok[(pt, tf)]
            if not r['train'] or not r['test'] or np.sign(r['train'][0]) != np.sign(r['test'][0]) or np.sign(s) != np.sign(r['test'][0]): good = False; break
            if abs(r['test'][2]) >= 2: anyt = True
        print(f'  {pt:10s} {"PASS" if good and anyt else "no"}')
