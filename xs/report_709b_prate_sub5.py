"""Report 709 part B (declared in IDEOLOGY.md 709): the stock's shrunk win rate (PRATE) on the sub-$5 daily alert flips."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from vector_pine import run_state_machine
K_SH, SLOTS = 20, 8
ERA = (('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))

def naive(ix):
    ix = pd.to_datetime(ix); return ix.tz_localize(None) if getattr(ix, 'tz', None) is not None else ix

if __name__ == '__main__':
    F = pd.read_csv('/home/claude/wt_main/flip_history.csv', parse_dates=['d']); RAW = pd.read_pickle(SP + 'daily660.pkl')
    F = F[F.tk.isin(set(RAW))].copy(); ex = []
    for tk, g in F.groupby('tk'):
        q = RAW[tk].dropna(subset=['open', 'high', 'low', 'close']); q.index = naive(q.index); q = q[~q.index.duplicated()].sort_index()
        reg = np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]); di = q.index
        for ix, d in zip(g.index, g.d):
            k = di.searchsorted(d); nb = np.where(reg[k + 1:] != 1)[0] if k < len(di) else []
            ex.append((ix, di[k + 1 + nb[0]] if len(nb) else pd.NaT))
    F['exit'] = pd.Series(dict(ex)); F = F[F.exit.notna()].sort_values('d').reset_index(drop=True)
    lo, hi = F.r.quantile([.01, .99]); F['rw'] = F.r.clip(lo, hi); F['y'] = (F.r > 0).astype(float); F['h'] = F.hit.astype(float); F['y_'] = F.d.dt.year
    ev = F.sort_values('exit')[['exit', 'tk', 'y', 'h']].values; sw, sh, sn = {}, {}, {}; gw = gh = gn = 0.0; p = 0; out = {}
    for ix in F.index:
        d = F.at[ix, 'd']
        while p < len(ev) and ev[p][0] < d:
            t_ = ev[p][1]; sw[t_] = sw.get(t_, 0) + ev[p][2]; sh[t_] = sh.get(t_, 0) + ev[p][3]; sn[t_] = sn.get(t_, 0) + 1; gw += ev[p][2]; gh += ev[p][3]; gn += 1; p += 1
        tk = F.at[ix, 'tk']; bw = gw / gn if gn else .3; bh = gh / gn if gn else .6
        out[ix] = ((sw.get(tk, 0) + K_SH * bw) / (sn.get(tk, 0) + K_SH), (sh.get(tk, 0) + K_SH * bh) / (sn.get(tk, 0) + K_SH), bw, sn.get(tk, 0))
    O = pd.DataFrame(out, index=['PRATE', 'PRATE_HIT', 'POOLR', 'NPRIOR']).T; F = F.join(O)
    pn = F.groupby('tk').cumcount(); ph = F.groupby('tk').h.transform(lambda s: s.shift(1).fillna(0).cumsum()); F['REC'] = (pn >= 5) & (ph / pn.clip(lower=1) >= .6)   # the grade's REC point (prior flips by date)
    print(f"709B: {len(F)} sub-$5 flips with a rebuilt exit ({F.tk.nunique()} names), {F.d.min():%Y-%m} -> {F.d.max():%Y-%m}; median hold {(F.exit - F.d).dt.days.median():.0f} days; names with >= 5 prior exited flips at the flip: {(F.NPRIOR >= 5).mean():.0%}")
    for col in ('PRATE', 'PRATE_HIT'):
        q1, q2 = F[F.y_ < 2022][col].quantile([1 / 3, 2 / 3]); F['_g'] = np.where(F[col] <= q1, 'low', np.where(F[col] <= q2, 'mid', 'high'))
        print(f"\n{col} thirds (cuts from flips before 2022: {q1:.3f} / {q2:.3f}): mean winsorized r / win / reach +10%")
        for g in ('low', 'mid', 'high'):
            print(f"  {g:4s} " + ' | '.join(f"{n} {F[F.y_.between(*yy) & (F._g == g)].rw.mean():+.1%} {F[F.y_.between(*yy) & (F._g == g)].y.mean():.0%} {F[F.y_.between(*yy) & (F._g == g)].h.mean():.0%} (n {int((F.y_.between(*yy) & (F._g == g)).sum())})" for n, yy in ERA))
    print('\nGrade REC point (>= 5 prior flips, >= 60% hit) vs not: ' + ' | '.join(f"{n} {F[F.y_.between(*yy) & F.REC].rw.mean():+.1%} (n {int((F.y_.between(*yy) & F.REC).sum())}) vs {F[F.y_.between(*yy) & ~F.REC].rw.mean():+.1%}" for n, yy in ERA))
    def book(D, key):
        D = D.sort_values(['d', key], ascending=[True, False]); op = []; pnl = []
        for d, x, r in zip(D.d, D.exit, D.rw):
            op = [o for o in op if o > d]
            if len(op) >= SLOTS: continue
            op.append(x); pnl.append((x, np.log1p(r / SLOTS)))
        s = pd.Series([v for _, v in pnl], index=pd.DatetimeIndex([t for t, _ in pnl])).groupby(level=0).sum().sort_index()
        days = pd.bdate_range(F.d.min(), F.exit.max()); s = s.reindex(days, fill_value=0.0); eq = np.exp(s.cumsum())
        y = (days[-1] - days[0]).days / 365.25; return s, eq.iloc[-1] ** (1 / y) - 1, (eq / eq.cummax() - 1).min(), (np.expm1(s).mean() / np.expm1(s).std() * 252 ** .5), len(pnl)
    print(f'\nBook: {SLOTS} slots (1/{SLOTS} each), realized at exit, winsorized r')
    V = {'BASE': (F.assign(z=0.0), 'z'), 'SKIP': (F[F.PRATE >= F.POOLR].assign(z=0.0), 'z'), 'RANKP': (F, 'PRATE')}; B = {}
    for nm, (D, key) in V.items():
        s, cg, dd, sh, n = book(D, key); er = {e: np.expm1(s[str(a):str(b)]).add(1).prod() ** (1 / max(.5, (min(pd.Timestamp(f'{b}-12-31'), s.index[-1]) - max(pd.Timestamp(f'{a}-01-01'), s.index[0])).days / 365.25)) - 1 for e, (a, b) in ERA}
        B[nm] = (sh, dd, er); print(f"  {nm:6s} trades {n:4d} | CAGR {cg:+.1%} Sharpe {sh:.2f} maxDD {dd:.1%} | " + ' '.join(f"{e} {v:+.1%}" for e, v in er.items()))
    for nm in ('SKIP', 'RANKP'):
        g, b = B[nm], B['BASE']; ne = sum(g[2][e] >= b[2][e] for e, _ in ERA)
        print(f"  {nm} vs BASE: Sharpe {g[0]:.2f} vs {b[0]:.2f}, maxDD {g[1]:.1%} vs {b[1]:.1%}, eras >= {ne}/3 -> {'REPLACE' if g[0] > b[0] and g[1] >= b[1] and ne >= 2 else 'keep BASE'}")
