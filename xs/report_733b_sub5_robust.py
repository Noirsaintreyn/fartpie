"""Report 733b (declared in IDEOLOGY.md 733b): robustness of the sub-$5 RUNNER learner over windows / depths / trees. Built from report 733. Run from the repo root."""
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

def walk(F, lab, make, W=300):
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
    from itertools import product
    CFG = [('LOG', w, None, None) for w in (200, 300, 500)] + [('GBM', w, d, t) for w, d, t in product((200, 300, 500), (2, 3), (40, 60, 100))]
    dd = F.d.values; res = []
    for kind, w, dep, tr in CFG:
        mk = (lambda: LogisticRegression(C=0.1, max_iter=500)) if kind == 'LOG' else (lambda dep=dep, tr=tr: HistGradientBoostingClassifier(max_depth=dep, max_iter=tr, learning_rate=0.1, random_state=7))
        sc = walk(F, 'RUN', mk, W=w).values; med = np.full(len(F), np.nan)
        for x in np.unique(dd):
            a_, b_ = np.searchsorted(dd, x - np.timedelta64(365, 'D')), np.searchsorted(dd, x); v = sc[a_:b_]; v = v[~np.isnan(v)]
            if len(v) >= 60: med[dd == x] = np.median(v)
        G = F.assign(sc=sc, med=med); S = G[G.sc.notna() & G.med.notna()]
        rb, _ = book(S, S.assign(z=0.0), 'z'); rl, n_ = book(S, S[S.sc >= S.med], 'sc'); sb, sl = stats(rb.values), stats(rl.values)
        mon = rb.index.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]; g = np.random.default_rng(7)
        pb = np.mean([stats(rl.values[ix])[0] > stats(rb.values[ix])[0] for ix in (np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]) for _ in range(2000))])
        ok = sl[0] > sb[0] and sl[2] >= sb[2]; res.append((kind, w, dep, tr, ok, pb))
        print(f"  {kind} W{w} d{dep} t{tr}: from {S.d.min():%Y-%m} | learner {sl[1]:+.1%} / {sl[0]:.2f} / {sl[2]:.1%} (n {n_}) vs BASE {sb[1]:+.1%} / {sb[0]:.2f} / {sb[2]:.1%} | P {pb:.0%} -> {'better' if ok else 'not'}", flush=True)
    R = pd.DataFrame(res, columns=['kind', 'W', 'depth', 'trees', 'ok', 'p']); g_ = R[R.kind == 'GBM']; l_ = R[R.kind == 'LOG']
    robust = g_.ok.mean() >= .7 and l_.ok.sum() >= 2 and g_.p.median() >= .7
    print(f"\nGBM configs better than BASE (Sharpe up, DD no worse): {g_.ok.mean():.0%} ({int(g_.ok.sum())}/{len(g_)}), median P {g_.p.median():.0%}; LOG {int(l_.ok.sum())}/3 -> {'ROBUST' if robust else 'NOT robust'}")
