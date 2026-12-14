"""Report 733 (declared in IDEOLOGY.md 733): the 300-flip look-back learner on the sub-$5 book, with Fractal-X inputs and the reach target. Run from the repo root."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from vector_pine import run_state_machine
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

SLOTS, W = 8, 300
FEATS = ['DIST', 'BODY', 'SPD1', 'VOLR', 'ACC', 'WBULL', 'BV22', 'ATRP', 'OVH', 'BRD', 'PRATE']

def naive(ix):
    ix = pd.to_datetime(ix); return ix.tz_localize(None) if getattr(ix, 'tz', None) is not None else ix

def walk(F, lab, make):
    sc = pd.Series(np.nan, index=F.index); ex = F.sort_values('exit'); xv = ex.exit.values
    for d in np.sort(F.d.unique()):
        n = np.searchsorted(xv, d); cur = F.index[F.d == d]
        if n < W: continue
        Wn = ex.iloc[n - W:n]
        if Wn[lab].nunique() < 2: continue
        m_, s_ = Wn[FEATS].mean(), Wn[FEATS].std().replace(0, 1).fillna(1); mdl = make().fit((Wn[FEATS] - m_) / s_, Wn[lab]); sc[cur] = mdl.predict_proba((F.loc[cur, FEATS] - m_) / s_)[:, 1]
    return sc

def book(F, D, key):
    D = D.sort_values(['d', key], ascending=[True, False]); op = []; pnl = []
    for d, x, r in zip(D.d, D.exit, D.rw):
        op = [o for o in op if o > d]
        if len(op) >= SLOTS: continue
        op.append(x); pnl.append((x, np.log1p(r / SLOTS)))
    s = pd.Series([v for _, v in pnl], index=pd.DatetimeIndex([t for t, _ in pnl])).groupby(level=0).sum().sort_index()
    days = pd.bdate_range(F.d.min(), F.exit.max()); return np.expm1(s.reindex(days, fill_value=0.0)), len(pnl)

def stats(r):
    r = np.asarray(r); e = np.cumprod(1 + r); y = len(r) / 252; return r.mean() / r.std() * np.sqrt(252), e[-1] ** (1 / y) - 1, (e / np.maximum.accumulate(e) - 1).min()

if __name__ == '__main__':
    F = pd.read_csv('/home/claude/wt_main/flip_history.csv', parse_dates=['d']); RAW = pd.read_pickle(SP + 'daily660.pkl'); F = F[F.tk.isin(set(RAW))].copy(); rows = {}
    for tk, g in F.groupby('tk'):
        q = RAW[tk].dropna(subset=['open', 'high', 'low', 'close']); q.index = naive(q.index); q = q[~q.index.duplicated()].sort_index()
        reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg, lv, atr = np.asarray(reg), np.asarray(lv, float), np.asarray(atr, float)
        o, c, v = q.open.values, q.close.values, q.volume.values.astype(float); di = q.index; r = np.r_[np.nan, np.diff(np.log(c))]; bp = np.abs(r) * np.r_[np.nan, np.abs(r[:-1])]
        bv22 = np.sqrt(252 * np.pi / 2 * pd.Series(bp).rolling(22).mean().values)
        W_ = q.resample('W-FRI').agg(dict(open='first', high='max', low='min', close='last')).dropna(subset=['close']); wr = pd.Series(np.asarray(run_state_machine(W_[['open', 'high', 'low', 'close']].assign(datetime=W_.index))[0]), index=W_.index)
        for ix, d in zip(g.index, g.d):
            k = di.searchsorted(d)
            if k >= len(di) or di[k] != d or k < 25: continue
            nb = np.where(reg[k + 1:] != 1)[0]
            if not len(nb) or not atr[k] > 0: continue
            kw = wr.index.searchsorted(d) - 1
            rows[ix] = dict(exit=di[k + 1 + nb[0]], DIST=(c[k] - (lv[k] - 0.35 * atr[k])) / atr[k], BODY=(c[k] - o[k]) / atr[k], SPD1=(c[k] - c[k - 1]) / atr[k], VOLR=v[k] / max(np.median(v[k - 20:k]), 1),
                            ACC=v[k] / max(v[k - 1], 1), WBULL=float(wr.iat[kw] == 1) if kw >= 0 else np.nan, BV22=bv22[k])
    F = F.join(pd.DataFrame.from_dict(rows, orient='index')); F = F[F.exit.notna()].sort_values('d').reset_index(drop=True)
    lo, hi = F.r.quantile([.01, .99]); F['rw'] = F.r.clip(lo, hi); F['WIN'] = (F.r > 0).astype(int); F['REACH3'] = (F.PEAK >= 3 * F.ATRP).astype(int); F['y_'] = F.d.dt.year
    F['RUN'] = (F.r >= F[F.y_.between(2019, 2021)].r.quantile(.9)).astype(int)
    ev = F.sort_values('exit')[['exit', 'tk', 'WIN']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
    for ix in F.index:
        d = F.at[ix, 'd']
        while p < len(ev) and ev[p][0] < d: sw[ev[p][1]] = sw.get(ev[p][1], 0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else .3; pr[ix] = (sw.get(F.at[ix, 'tk'], 0) + 20 * b) / (sn.get(F.at[ix, 'tk'], 0) + 20)
    F['PRATE'] = pd.Series(pr); X = F[FEATS].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); F[FEATS] = X.fillna(X.median())
    print(f"733: {len(F)} sub-$5 flips with a rebuilt exit ({F.tk.nunique()} names) {F.d.min():%Y-%m} -> {F.d.max():%Y-%m}; base rates WIN {F.WIN.mean():.0%} REACH3 {F.REACH3.mean():.0%} RUN {F.RUN.mean():.0%}", flush=True)
    MK = {'LOG': lambda: LogisticRegression(C=0.1, max_iter=500), 'GBM': lambda: HistGradientBoostingClassifier(max_depth=2, max_iter=60, learning_rate=0.1, random_state=7)}; M = []
    for mn, mk in MK.items():
        for lab in ('WIN', 'REACH3', 'RUN'):
            c = f'{mn}_{lab}'; F[c] = walk(F, lab, mk); M.append(c); print('scored', c, flush=True)
    dd = F.d.values
    for c in M:
        v = F[c].values; med = np.full(len(F), np.nan)
        for x in np.unique(dd):
            a, b = np.searchsorted(dd, x - np.timedelta64(365, 'D')), np.searchsorted(dd, x); w = v[a:b]; w = w[~np.isnan(w)]
            if len(w) >= 60: med[dd == x] = np.median(w)
        F[c + '_m'] = med
    S = F[F[[x for c in M for x in (c, c + '_m')]].notna().all(axis=1)].copy(); st = S.d.min()
    eras = [(n, a, b) for n, a, b in (('2021', '2021', '2021'), ('22-23', '2022', '2023'), ('24-26', '2024', '2026')) if (S.y_.astype(str) >= a).any() and S[(S.y_ >= int(a)) & (S.y_ <= int(b))].shape[0] > 30]
    print(f"\nScored sample from {st:%Y-%m-%d}: {len(S)} flips. Kept half (score >= prior-365d median): mean winsorized r / win / reach-3ATR, kept vs dropped")
    for c in M:
        k = S[c] >= S[c + '_m']; print(f"  {c:11s} kept {S[k].rw.mean():+.1%} / {S[k].WIN.mean():.0%} / {S[k].REACH3.mean():.0%} vs dropped {S[~k].rw.mean():+.1%} / {S[~k].WIN.mean():.0%} / {S[~k].REACH3.mean():.0%}")
    R = {}; B = {}
    base, nb = book(S, S.assign(z=0.0), 'z'); R['BASE'] = base; B['BASE'] = (stats(base), {n: stats(base[a:b])[1] for n, a, b in eras}, nb)
    for c in M:
        r_, n_ = book(S, S[S[c] >= S[c + '_m']], c); R[c] = r_; B[c] = (stats(r_), {n: stats(r_[a:b])[1] for n, a, b in eras}, n_)
    print(f'\nBook: {SLOTS} slots, date order, realised at exit (winsorized r), from {st:%Y-%m-%d}')
    for k_, (s, er, n_) in B.items(): print(f"  {k_:11s} trades {n_:4d} | CAGR {s[1]:+.1%} Sharpe {s[0]:.2f} maxDD {s[2]:.1%} | " + ' '.join(f"{n} {v:+.1%}" for n, v in er.items()))
    Rm = pd.DataFrame(R); mon = Rm.index.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]; g = np.random.default_rng(7); A = Rm.values
    O = pd.DataFrame([[stats(A[ix, j])[0] for j in range(A.shape[1])] for ix in (np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]) for _ in range(5000))], columns=Rm.columns)
    b = B['BASE']
    for c in M:
        x = B[c]; ne = sum(x[1][e] >= b[1][e] for e in x[1]); pb = np.mean(O[c] > O.BASE); ok = x[0][0] > b[0][0] and x[0][2] >= b[0][2] and ne >= 2 and pb >= .8
        print(f"  {c} vs BASE: Sharpe {x[0][0]:.2f} vs {b[0][0]:.2f}, maxDD {x[0][2]:.1%} vs {b[0][2]:.1%}, eras >= {ne}/{len(x[1])}, bootstrap P(better) {pb:.0%} -> {'REPLACE' if ok else 'keep BASE'}")
