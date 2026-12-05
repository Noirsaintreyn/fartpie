"""Report 637 (Dec 5 2026, Rey: 'size or length' of the previous vector segment as a flip predictor, from the segment-extreme spread panel of the screenshot). DECLARED BEFORE RESULTS.
Flip = bull vector flip on LO (15m, 1h) from the 33-name 5m-built frames (same as 636). Previous segment = the non-bull stretch that ends at the flip. SIZE = (max high - min low over that segment)/flip-bar ATR (ATR-normalised so names/eras compare; SIZE_PCT = same range in % of close also reported), LEN = bars in the segment. Both known at the flip close. Hypothesis: a large/long prior bear segment means a more extended flush, so the flip is a larger reversal (higher mean) but may be less likely to be promoted (HI still far); small/short segments are chop inside the trend (low edge). Directions not declared per tercile: report all, judge only sign stability.
Outcomes: (a) trade net return: enter next bar open, vector exit at next open after first close with reg != 1, 3bp round trip, open trades at data end dropped; (b) promotion to the next TF per 636 (15m->1h, 1h->4h), only where HI is not already bull.
Method: terciles of SIZE and LEN from TRAIN (2019-21) flips of that LO; mean bp per tercile train | test (2018 + 2022+), by test era, month-clustered t of top minus bottom tercile (test); promotion rate per tercile. 2x2 SIZE x LEN (median splits) test means. PASS = same-sign top-minus-bottom in every test era with |t|>=2 for return, in-sample caveat as always."""
import os, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
exec(open('xs/report_636_ladder_promotion.py').read().split("if __name__")[0])
COST = 0.0003
def seg_events(tk, R):
    rows = []
    for lo, hi in (('15m', '1h'), ('1h', '4h')):
        L, H = R[lo], R[hi]; rl = L.reg.values; rh = H.reg.values; he = H.end.values; le = L.end.values; hi_ = L.high.values; lw = L.low.values; cl = L.close.values; op = L.open.values; a = L.a.values
        flips = np.where((rl == 1) & (np.r_[0, rl[:-1]] != 1))[0]; P = np.where((rh == 1) & (np.r_[0, rh[:-1]] != 1))[0]; nb = np.where(rl != 1)[0]
        for i in flips:
            if i < 30 or a[i] <= 0 or i + 1 >= len(L): continue
            s = i - 1
            while s > 0 and rl[s - 1] != 1: s -= 1
            seg_hi = hi_[s:i].max(); seg_lo = lw[s:i].min(); size = (seg_hi - seg_lo) / a[i]; size_pct = (seg_hi - seg_lo) / cl[i]; ln = i - s
            k = np.searchsorted(nb, i + 1)
            if k >= len(nb) or nb[k] + 1 >= len(L): ret = np.nan; exit_end = np.datetime64('2262-01-01')
            else: e = nb[k]; ret = op[e + 1] / op[i + 1] - 1 - COST; exit_end = le[e]
            T = le[i]; j = np.searchsorted(he, T, side='right') - 1; prom = np.nan
            if j >= 30 and rh[j] != 1 and k < len(nb) and nb[k] + 1 < len(L):
                kk = np.searchsorted(P, j + 1); prom = float(kk < len(P) and he[P[kk]] <= exit_end)
            rows.append((tk, lo, L.start[i], size, size_pct, ln, ret, prom))
    return rows
if __name__ == '__main__':
    names = sorted(f[:-8] for f in os.listdir(SP + 'lse_5m') if f.endswith('.parquet')); rows = []
    for tk in names:
        try: rows += seg_events(tk, frames(tk))
        except Exception as e: print('skip', tk, e)
    E = pd.DataFrame(rows, columns=['tk', 'lo', 't', 'size', 'size_pct', 'len', 'ret', 'prom']); E.to_pickle(SP + 'e637.pkl'); yr = E.t.dt.year; E['era'] = np.select([yr <= 2018, yr <= 2021, yr <= 2023], ['18', '19-21', '22-23'], '24-26'); E['mon'] = E.t.dt.to_period('M')
    def tcl(A, B):
        dd = pd.concat([A.assign(s=1), B.assign(s=-1)]); g = dd.groupby('mon').apply(lambda x: pd.Series(dict(n1=(x.s == 1).sum(), n0=(x.s == -1).sum(), s1=x.ret[x.s == 1].sum(), s0=x.ret[x.s == -1].sum()))); m1, m0 = A.ret.mean(), B.ret.mean()
        se = np.sqrt((((g.s1 - g.n1 * m1) / len(A) - (g.s0 - g.n0 * m0) / len(B)) ** 2).sum()); return (m1 - m0) / se if se > 0 else np.nan
    for lo in ('15m', '1h'):
        X = E[(E.lo == lo)].dropna(subset=['ret']).copy(); tr = X.era == '19-21'; te = ~tr; print(f'\n##### {lo} flips: n {len(X)} (train {int(tr.sum())}, test {int(te.sum())}); base train {X[tr].ret.mean()*1e4:+.1f}bp test {X[te].ret.mean()*1e4:+.1f}bp; test median seg size {X[te]["size"].median():.1f} ATR, len {X[te]["len"].median():.0f} bars')
        for f in ('size', 'size_pct', 'len'):
            q = X.loc[tr, f].quantile([1 / 3, 2 / 3]).values; X['T'] = np.where(X[f] <= q[0], 1, np.where(X[f] <= q[1], 2, 3)); cells = []
            for b in (1, 2, 3): cells.append(f'T{b} {X[tr & (X["T"]==b)].ret.mean()*1e4:+6.1f} | {X[te & (X["T"]==b)].ret.mean()*1e4:+6.1f} (n {int((te & (X["T"]==b)).sum())})')
            A = X[te & (X['T'] == 3)]; B = X[te & (X['T'] == 1)]; es = ' '.join(f'{e} {(X[(X.era==e)&(X["T"]==3)].ret.mean()-X[(X.era==e)&(X["T"]==1)].ret.mean())*1e4:+.0f}' for e in ('18', '22-23', '24-26'))
            pr = ' '.join(f'T{b} {X[te & (X["T"]==b)].prom.mean()*100:.0f}%' for b in (1, 2, 3))
            print(f'{f:9s} cuts<= {q[0]:.2f},{q[1]:.2f}  train|test bp: ' + '  '.join(cells) + f'  | top-bot test {(A.ret.mean()-B.ret.mean())*1e4:+.1f} [t {tcl(A, B):+.1f}] by era {es} | promote {pr}')
        ms, ml = X.loc[tr, 'size'].median(), X.loc[tr, 'len'].median(); print('  2x2 test bp (n): ' + ' | '.join(f'{a}-size/{b}-len {X[te & ((X["size"] > ms) == (a == "big")) & ((X["len"] > ml) == (b == "long"))].ret.mean()*1e4:+.1f} ({int((te & ((X["size"] > ms) == (a == "big")) & ((X["len"] > ml) == (b == "long"))).sum())})' for a in ('small', 'big') for b in ('short', 'long')))
        print('  corr(size,len) %.2f; corr with promote: size %+.2f len %+.2f' % (X[['size', 'len']].corr().iloc[0, 1], X[['size', 'prom']].corr().iloc[0, 1], X[['len', 'prom']].corr().iloc[0, 1]))
