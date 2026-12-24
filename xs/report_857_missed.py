"""857: autopsy of the big runs the model misses, and a second-look model 1-3 bars after the flip (IDEOLOGY 857)."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
from scipy.stats import spearmanr
out = pickle.load(open('/home/claude/data833/r856b.pkl', 'rb'))
R = pd.read_pickle('/home/claude/data833/r856_room.pkl'); H = pd.read_pickle('/home/claude/data833/r853.pkl')[['book', 'tf', 'tk', 't', 'FORCE']]; Q = pd.read_pickle('/home/claude/data833/r857_post.pkl')
for d in (R, H, Q): d['t'] = pd.to_datetime(d.t)
BASEIN = ['ATRP', 'RVd', 'RVw', 'RVm', 'D20', 'D50', 'D200', 'R5', 'R20', 'LPX', 'LDV', 'FRNG', 'FVOL', 'HOUR', 'DIST', 'AMI', 'TSF', 'BLEN', 'BDD']
ROOM = ['NX_POS', 'NX_CONS', 'NX_AGE', 'D_POS', 'D_CONS', 'D_AGE', 'OVH', 'THIN', 'POC_D', 'VAH_D', 'HI_D', 'VA_EXT', 'DAYUSED', 'DAYOPEN']
VW = ['VW_S', 'VW_W', 'AV_NX', 'AV_D', 'SPENT_NX']
def zs(a, b):
    mu, sd = np.nanmean(a, 0), np.nanstd(a, 0); sd[~(sd > 0)] = 1; return np.clip(np.nan_to_num((a - mu) / sd), -5, 5), np.clip(np.nan_to_num((b - mu) / sd), -5, 5)
def ridge(a, y, b, lam=3.0):
    Az = np.c_[np.ones(len(a)), a]; return np.c_[np.ones(len(b)), b] @ np.linalg.solve(Az.T @ Az + lam * np.eye(Az.shape[1]), Az.T @ y)
def nb(idx): return [p for p in sorted(idx) if p not in ('2018', '2022')]
for (book, tf), Z in out.items():
    cost = .0002 if book == 'lc' else .002
    Z = Z.drop(columns=[c for c in ROOM if c in Z]).merge(R[R.book.eq(book) & R.tf.eq(tf)].drop(columns=['book', 'tf']), on=['tk', 't'], how='left')
    Z = Z.merge(H[H.book.eq(book) & H.tf.eq(tf)].drop(columns=['book', 'tf']), on=['tk', 't'], how='left').merge(Q[Q.book.eq(book) & Q.tf.eq(tf)].drop(columns=['book', 'tf']), on=['tk', 't'], how='left')
    Z['H_AL'] = (Z.NEXT == 'ALIGNED').astype(float); Z['D_BU'] = (Z.DAILY == 'ALIGNED').astype(float); Z['FORCE'] = Z.FORCE.astype(float)
    Z['BIG'] = Z.groupby('era').run.transform(lambda s: s >= s.quantile(.9)); Z['res'] = np.log1p(Z.run) - Z.BASE; Z['SUR'] = Z.groupby('era').res.transform(lambda s: s >= s.quantile(.9))
    Z['qn'] = Z.groupby('era').BASE.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
    print(f"\n{'=' * 20} {book} {tf}: {len(Z):,} flips")
    print(f"  (1) biggest 10% of runs: {Z.top[Z.BIG].mean():.0%} are in the top fifth | by forecast fifth (1 low..5 top): {' '.join(f'{Z.BIG[Z.qn == q].sum() / Z.BIG.sum():.0%}' for q in range(1, 6))}"
          f" | biggest SURPRISES (run far above forecast): by fifth {' '.join(f'{Z.SUR[Z.qn == q].sum() / Z.SUR.sum():.0%}' for q in range(1, 6))}")
    L = Z[~Z.top]; mb = L.BIG
    print(f"      missed big runs (not top fifth): {mb.sum():,} | median run {L[mb].run.median():.1%} vs caught {Z[Z.top & Z.BIG].run.median():.1%} | money at flip entry {(L[mb].pnl - cost).mean():+.2%}")
    feats = BASEIN + ROOM + VW + ['H_AL', 'D_BU', 'FORCE', 'FV0'] + [f'{p}{k}' for k in (1, 2, 3) for p in ('PR', 'PV', 'PRG', 'PCL', 'PHI', 'PLO')]
    rows = []
    for c in feats:
        if c not in L or L[c].notna().sum() < 200: continue
        x = L[c].clip(*L[c].quantile([.01, .99])); sd = x.std()
        if not sd > 0: continue
        d = (x[mb].mean() - x[~mb].mean()) / sd
        sg = [np.sign(x[mb & L.per.eq(p)].mean() - x[~mb & L.per.eq(p)].mean()) for p in nb(L.per.unique()) if (mb & L.per.eq(p)).sum() >= 15]
        rows.append((c, d, sum(s == np.sign(d) for s in sg), len(sg)))
    rows.sort(key=lambda r: -abs(r[1]))
    print("      what separates missed big runs from other low-forecast flips (std diff, same sign in non-bear periods):")
    print('        ' + ' | '.join(f'{c} {d:+.2f} ({a}/{n})' for c, d, a, n in rows[:16]))
    # (2) second look
    Xb = EM._X(Z).values.astype(float)
    for k in (1, 2, 3):
        al = Z[f'ALIVE{k}'].fillna(False).values.astype(bool)
        post = Z[[f'PR{k}', f'PV{k}', f'PRG{k}', f'PCL{k}', f'PHI{k}', f'PLO{k}', 'FV0']].values.astype(float)
        X0 = np.c_[Xb, Z.BASE.values]; X1 = np.c_[X0, post]; y = np.log1p(Z[f'REM{k}'].values.astype(float)); ok = al & np.isfinite(y) & np.isfinite(Xb).all(1)
        mon = Z.t.dt.to_period('M'); P0 = np.full(len(Z), np.nan); P1 = P0.copy()
        for mo in sorted(mon.unique()):
            ms = mo.to_timestamp(); trm = ((Z.exit < ms) & (Z.t >= ms - pd.DateOffset(months=12))).values & ok; tb = (mon == mo).values & ok
            if trm.sum() < 150 or not tb.any(): continue
            a, b = zs(X0[trm], X0[tb]); P0[tb] = ridge(a, y[trm], b); a, b = zs(X1[trm], X1[tb]); P1[tb] = ridge(a, y[trm], b)
        A = Z.assign(P0=P0, P1=P1, m=Z[f'MON{k}'] - cost)[ok & np.isfinite(P1)].copy()
        A['sl'] = A.groupby('era').P1.transform(lambda s: s.rank(ascending=False, method='first') <= len(s) // 5)
        A['s0'] = A.groupby('era').P0.transform(lambda s: s.rank(ascending=False, method='first') <= len(s) // 5)
        SL, S0, FT, NEW = A[A.sl], A[A.s0], A[A.top], A[A.sl & ~A.top]
        ftf = Z[Z.top]
        pp = nb(A.per.unique()); slp, ftp = SL.groupby('per').m.mean(), ftf.groupby('per').net.mean(); s0p = S0.groupby('per').m.mean(); nwp = NEW.groupby('per').m.mean()
        print(f"  (2) second look after {k} bar(s): alive {al.mean():.0%} | rho remaining run: no post info {spearmanr(A.P0, A[f'REM{k}'])[0]:+.3f} -> with post-flip bars {spearmanr(A.P1, A[f'REM{k}'])[0]:+.3f}")
        print(f"      per trade: second-look top fifth {SL.m.mean():+.2%} (n {len(SL):,}) | same model without post info {S0.m.mean():+.2%} | flip-time top fifth: at the flip {ftf.net.mean():+.2%}, at C2 {ftf.C2n.mean():+.2%},"
              f" entered at bar {k} {FT.m.mean():+.2%} | NEW catches {NEW.m.mean():+.2%} (n {len(NEW):,}, {len(NEW) / max(len(SL), 1):.0%} of the second-look top fifth)")
        print(f"      by period, second look vs flip-time at the flip: {sum(slp.get(p, -9) > ftp.get(p, 9) for p in pp)}/{len(pp)} | vs no-post model {sum(slp.get(p, -9) > s0p.get(p, 9) for p in pp)}/{len(pp)}"
              f" | NEW catches vs flip-time top fifth {sum(nwp.get(p, -9) > ftp.get(p, 9) for p in pp)}/{len(pp)} | {' '.join(f'{p} {slp.get(p, np.nan):+.2%}/{ftp.get(p, np.nan):+.2%}' for p in sorted(A.per.unique()))}")
    pickle.dump(Z, open(f'/home/claude/data833/r857_{book}_{tf}.pkl', 'wb'))
