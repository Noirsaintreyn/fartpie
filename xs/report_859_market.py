"""859: market context at the flip? (a) money by quintile inside the top fifth, (b) ridge base + room, (c) hypothesis gates vs a stricter cutoff (IDEOLOGY 856)."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
from scipy.stats import spearmanr
F = pickle.load(open('/home/claude/data833/flips837.pkl', 'rb'))['A']; F = F[F.side == 1]
R = pd.read_pickle('/home/claude/data833/r859_mkt.pkl'); R['t'] = pd.to_datetime(R.t)
ROOM = ['MKT_POS', 'MKT_AGE', 'COFLIP_B', 'COFLIP_S', 'RS5', 'RS20', 'RSD', 'MKT_REG', 'MKT_D']
# hypothesised BAD side (high = bad: +1, low = bad: -1)
BAD = {'MKT_POS': -1, 'MKT_AGE': +1, 'COFLIP_B': +1, 'COFLIP_S': +1, 'RS5': -1, 'RS20': -1, 'RSD': -1, 'MKT_REG': -1, 'MKT_D': -1}
LATE = {('lc', '15m'): lambda L: L.NEXT == 'ALIGNED', ('sc', '1h'): lambda L: L.NEXT == 'FAR', ('lc', '1h'): lambda L: L.DAILY != 'ALIGNED', ('sc', '4h'): lambda L: L.DAILY != 'ALIGNED'}
def zs(a, b):
    mu, sd = np.nanmean(a, 0), np.nanstd(a, 0); sd[~(sd > 0)] = 1; a = np.nan_to_num((a - mu) / sd); b = np.nan_to_num((b - mu) / sd); return np.clip(a, -5, 5), np.clip(b, -5, 5)
def ridge(a, y, b, lam=1.0):
    Az = np.c_[np.ones(len(a)), a]; return np.c_[np.ones(len(b)), b] @ np.linalg.solve(Az.T @ Az + lam * np.eye(Az.shape[1]), Az.T @ y)
out = {}
for (book, tf), Z0 in pd.read_pickle('/home/claude/data833/r853.pkl').groupby(['book', 'tf']):
    cost = .0002 if book == 'lc' else .002
    L = F[(F.book == book) & (F.tf == tf)].merge(Z0[['tk', 't', 'NEXT', 'DAILY', 'C2']], on=['tk', 't']).merge(R[R.book.eq(book) & R.tf.eq(tf)].drop(columns=['book', 'tf']), on=['tk', 't'], how='left').reset_index(drop=True)
    Xb = EM._X(L).values.astype(float); Xr = L[ROOM].values.astype(float); Xa = np.c_[Xb, Xr]; y = np.log1p(L.run.values); ok = np.isfinite(Xb).all(1) & np.isfinite(y); mon = L.t.dt.to_period('M')
    P = {k: np.full(len(L), np.nan) for k in ('BASE', 'ROOM')}
    for mo in sorted(mon.unique()):
        ms = mo.to_timestamp(); tr = ((L.exit < ms) & (L.t >= ms - pd.DateOffset(months=12))).values & ok; tb = (mon == mo).values & ok
        if tr.sum() < 150 or not tb.any(): continue
        a, b = zs(Xb[tr], Xb[tb]); P['BASE'][tb] = ridge(a, y[tr], b)
        a, b = zs(Xa[tr], Xa[tb]); P['ROOM'][tb] = ridge(a, y[tr], b, 3.0)
        # trailing quintile cut-offs of each room input among the trailing top fifth (walk-forward gates)
        tt = tr & (P['BASE'] >= np.nanquantile(P['BASE'][tr], .8)) if np.isfinite(P['BASE'][tr]).sum() > 100 else None
    Z = L.assign(**P).dropna(subset=['BASE', 'ROOM']).copy(); Z['net'] = Z.pnl - cost; Z['C2n'] = Z.C2 - cost
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['per'] = Z.t.dt.year.astype(str) if book == 'lc' else Z.era
    Z['top'] = Z.groupby('era').BASE.transform(lambda s: s.rank(ascending=False, method='first') <= len(s) // 5)
    T = Z[Z.top].copy(); nb = lambda idx: [p for p in idx if p not in ('2018', '2022')]
    print(f"\n{book} {tf}: {len(Z):,} flips, top fifth {len(T):,}; room inputs present {np.isfinite(T[ROOM].values).mean():.0%}")
    print(f"  (a) money (flip entry) by quintile of each input INSIDE the top fifth   Q1 (low) .. Q5 (high) | hypothesised bad side | good side beats bad side in non-bear periods")
    for c in ROOM:
        s = T[c]
        if s.notna().sum() < 100 or s.nunique() < 10: print(f"     {c:8s} n/a"); continue
        q = pd.qcut(s.rank(method='first'), 5, labels=False); m = T.groupby(q).net.mean()
        bad = q == (4 if BAD[c] > 0 else 0); good = q == (0 if BAD[c] > 0 else 4)
        pp = [p for p in nb(T.per.unique()) if (good & T.per.eq(p)).sum() >= 10 and (bad & T.per.eq(p)).sum() >= 10]
        wins = sum(T[good & T.per.eq(p)].net.mean() > T[bad & T.per.eq(p)].net.mean() for p in pp)
        print(f"     {c:8s} " + ' '.join(f'{v:+6.2%}' for v in m.values) + f" | bad={'high' if BAD[c] > 0 else 'low '} | {wins}/{len(pp)} | rho with run (all flips) {spearmanr(Z[c], Z.run, nan_policy='omit')[0]:+.3f}")
    print(f"  (b) ridge with room inputs: rho run BASE {spearmanr(Z.BASE, Z.run)[0]:+.3f} -> ROOM {spearmanr(Z.ROOM, Z.run)[0]:+.3f}")
    for k in ('BASE', 'ROOM'):
        tq = Z.groupby('era')[k].transform(lambda s: s.rank(ascending=False, method='first') <= len(s) // 5); S = Z[tq]; bp = S.groupby('per').net.mean()
        print(f"     {k:5s} top fifth: run {S.run.median():.1%} | flip {S.net.mean():+.2%} C2 {S.C2n.mean():+.2%} | {' '.join(f'{p} {v:+.2%}' for p, v in bp.items())}")
    # (c) equal count: FILTER (853 late rule) vs gates that skip the hypothesised bad quintile of a room input (cut-offs from the PRIOR 12 months' top fifth)
    late = LATE[(book, tf)](T)
    def trailing_cut(c, side):
        cut = pd.Series(np.nan, index=T.index)
        for mo in sorted(T.t.dt.to_period('M').unique()):
            ms = mo.to_timestamp(); ref = T[(T.t < ms) & (T.t >= ms - pd.DateOffset(months=12))][c].dropna(); idx = T.index[T.t.dt.to_period('M') == mo]
            if len(ref) >= 50: cut.loc[idx] = ref.quantile(.8 if side > 0 else .2)
        return cut
    gates = {'FILTER (late skipped)': ~late}
    for c in ROOM:
        if T[c].notna().sum() < 100: continue
        cut = trailing_cut(c, BAD[c]); bad = (T[c] > cut) if BAD[c] > 0 else (T[c] < cut); gates[f'skip worst {c}'] = ~(bad.fillna(False))
    print("  (c) gates on the top fifth vs the model just being stricter at the same count")
    for nm, keep in gates.items():
        G = T[keep]; n_by_era = G.groupby('era').size()
        strict = pd.concat([g[g.BASE.rank(ascending=False, method='first') <= n_by_era.get(era, 0)] for era, g in T.groupby('era')])
        gp, sp = G.groupby('per').net.mean(), strict.groupby('per').net.mean(); pp = [p for p in nb(gp.index) if p in sp.index]
        print(f"     {nm:24s} keeps {len(G) / len(T):4.0%} | flip {G.net.mean():+.2%} vs stricter {strict.net.mean():+.2%} | C2 {G.C2n.mean():+.2%} vs {strict.C2n.mean():+.2%} | beats stricter {sum(gp[p] > sp[p] for p in pp)}/{len(pp)}"
              f" | {' '.join(f'{p} {v:+.2%}' for p, v in gp.items())}")
    out[(book, tf)] = Z
pickle.dump(out, open('/home/claude/data833/r859.pkl', 'wb'))
print("\nTop fifth split by market regime (daily x same timeframe), flip-entry money; and gates that skip a market state vs a stricter cutoff")
for (book, tf), Z in out.items():
    T = Z[Z.top & Z.MKT_REG.notna() & Z.MKT_D.notna()].copy(); nbp = [p for p in sorted(T.per.unique()) if p not in ('2018', '2022')]
    T['st'] = np.where(T.MKT_D > 0, 'daily bull', 'daily bear') + ' / ' + np.where(T.MKT_REG > 0, f'{tf} bull', f'{tf} bear')
    print(f"  {book} {tf} ({len(T):,} with SPY data): " + ' | '.join(f"{s} {len(g) / len(T):.0%} {g.net.mean():+.2%} C2 {g.C2n.mean():+.2%}" for s, g in T.groupby('st')))
    for nm, bad in ((f'skip {tf} market bear', T.MKT_REG < 0), ('skip daily market bear', T.MKT_D < 0), ('skip both bear', (T.MKT_REG < 0) & (T.MKT_D < 0)), (f'skip {tf} market bull (fade)', T.MKT_REG > 0)):
        G = T[~bad]; n_by = G.groupby('era').size()
        strict = pd.concat([g[g.BASE.rank(ascending=False, method='first') <= n_by.get(era, 0)] for era, g in T.groupby('era')])
        gp, sp, bp, kp = G.groupby('per').net.mean(), strict.groupby('per').net.mean(), T[bad].groupby('per').net.mean(), G.groupby('per').net.mean()
        pp = [p for p in nbp if p in sp.index and p in gp.index]
        print(f"     {nm:28s} skips {bad.mean():4.0%}: skipped {T[bad].net.mean():+.2%} vs kept {G.net.mean():+.2%} (kept better {sum(kp.get(p, -9) > bp.get(p, 9) for p in pp if (bad & T.per.eq(p)).sum() >= 10)}/{sum((bad & T.per.eq(p)).sum() >= 10 for p in pp)})"
              f" | vs stricter {strict.net.mean():+.2%}, C2 {G.C2n.mean():+.2%} vs {strict.C2n.mean():+.2%}, beats stricter {sum(gp[p] > sp[p] for p in pp)}/{len(pp)}")
