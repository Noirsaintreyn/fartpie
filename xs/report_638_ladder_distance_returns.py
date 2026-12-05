"""Report 638 (Dec 5 2026, Rey: 'Ye sure' = test whether the 636 distance-to-HI-level predictor ranks the lower-TF flips' net returns). DECLARED BEFORE RESULTS.
Flip = bull vector flip on LO in {5m, 15m, 1h, 4h}; HI = next-higher TF last completed bar (5m->15m, 15m->1h, 1h->4h, 4h->1D); 33 names, 5m-built RTH frames as in 636/637. Trade: enter next bar open, exit at the next open after first LO close with reg != 1 (vector exit only), 3bp round trip, open trades at data end dropped.
Groups: HIBULL (HI already bull, nothing to promote), and for HI-not-bull flips the distance D=(HI level - flip close)/HI ATR in terciles cut on TRAIN (2019-21): NEAR, MID, FAR. Hypothesis: NEAR flips are about to be confirmed one rung up (636: ~70% promote vs ~20% for FAR) so should net more per trade than FAR; HIBULL should be best (trend-aligned). Counter-hypothesis from the earlier work: flips with the most room are the cheap ones, so FAR may carry the mean via the tail, NEAR may be late. Directions not fitted.
Report per LO: mean bp per group train | test, test by era (18 | 22-23 | 24-26), month-clustered t of NEAR - FAR and HIBULL - FAR (test), share of trades. PASS for use as a grade: same sign in every test era with |t|>=2. In-sample caveats as before."""
import os, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
exec(open('xs/report_636_ladder_promotion.py').read().split("if __name__")[0])
COST = 0.0003
def ev(tk, R):
    rows = []
    for lo, hi in PAIRS:
        L, H = R[lo], R[hi]; rl = L.reg.values; rh = H.reg.values; he = H.end.values; le = L.end.values; op = L.open.values; a = L.a.values; cl = L.close.values; nb = np.where(rl != 1)[0]
        for i in np.where((rl == 1) & (np.r_[0, rl[:-1]] != 1))[0]:
            if i < 30 or a[i] <= 0 or i + 1 >= len(L): continue
            k = np.searchsorted(nb, i + 1)
            if k >= len(nb) or nb[k] + 1 >= len(L): continue
            ret = op[nb[k] + 1] / op[i + 1] - 1 - COST; j = np.searchsorted(he, le[i], side='right') - 1
            if j < 30 or H.a.values[j] <= 0: continue
            rows.append((tk, lo, L.start[i], int(rh[j] == 1), np.nan if rh[j] == 1 else (H.lv.values[j] - cl[i]) / H.a.values[j], ret))
    return rows
if __name__ == '__main__':
    names = sorted(f[:-8] for f in os.listdir(SP + 'lse_5m') if f.endswith('.parquet')); rows = []
    for tk in names:
        try: rows += ev(tk, frames(tk))
        except Exception as e: print('skip', tk, e)
    E = pd.DataFrame(rows, columns=['tk', 'lo', 't', 'hibull', 'D', 'ret']); E.to_pickle(SP + 'e638.pkl'); yr = E.t.dt.year; E['era'] = np.select([yr <= 2018, yr <= 2021, yr <= 2023], ['18', '19-21', '22-23'], '24-26'); E['mon'] = E.t.dt.to_period('M')
    def tcl(A, B):
        dd = pd.concat([A.assign(s=1), B.assign(s=-1)]); g = dd.groupby('mon').apply(lambda x: pd.Series(dict(n1=(x.s == 1).sum(), n0=(x.s == -1).sum(), s1=x.ret[x.s == 1].sum(), s0=x.ret[x.s == -1].sum()))); m1, m0 = A.ret.mean(), B.ret.mean()
        se = np.sqrt((((g.s1 - g.n1 * m1) / len(A) - (g.s0 - g.n0 * m0) / len(B)) ** 2).sum()); return (m1 - m0) / se if se > 0 and len(A) > 20 and len(B) > 20 else np.nan
    for lo in ('5m', '15m', '1h', '4h'):
        X = E[E.lo == lo].copy(); tr = X.era == '19-21'; te = ~tr; q = X.loc[tr & (X.hibull == 0), 'D'].quantile([1 / 3, 2 / 3]).values
        X['G'] = np.where(X.hibull == 1, 'HIBULL', np.where(X.D <= q[0], 'NEAR', np.where(X.D <= q[1], 'MID', 'FAR'))); print(f'\n##### {lo}: n {len(X)} (train {int(tr.sum())}, test {int(te.sum())}); base train {X[tr].ret.mean()*1e4:+.1f}bp test {X[te].ret.mean()*1e4:+.1f}bp; D cuts <= {q[0]:.2f}, {q[1]:.2f}')
        print(f'{"group":7s} {"share":>5s} | {"train":>8s} {"test":>8s} (n) | test by era 18 | 22-23 | 24-26')
        for g in ('HIBULL', 'NEAR', 'MID', 'FAR'):
            m = X.G == g; print(f'{g:7s} {m[te].mean()*100:4.0f}% | {X[tr & m].ret.mean()*1e4:+8.1f} {X[te & m].ret.mean()*1e4:+8.1f} ({int((te & m).sum()):5d}) | ' + ' | '.join(f'{X[m & (X.era==e)].ret.mean()*1e4:+7.1f}' for e in ('18', '22-23', '24-26')))
        for a, b in (('NEAR', 'FAR'), ('HIBULL', 'FAR'), ('NEAR', 'MID')):
            A = X[te & (X.G == a)]; B = X[te & (X.G == b)]; print(f'  {a}-{b} test {(A.ret.mean()-B.ret.mean())*1e4:+7.1f}bp [t {tcl(A, B):+.1f}] by era ' + ' '.join(f'{(X[(X.era==e)&(X.G==a)].ret.mean()-X[(X.era==e)&(X.G==b)].ret.mean())*1e4:+.0f}' for e in ('18', '22-23', '24-26')))
