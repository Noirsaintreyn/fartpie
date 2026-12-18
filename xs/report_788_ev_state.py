"""788: expected payoff (P(win) x avg win + P(loss) x avg loss) from an empirical-Bayes state machine and a two-part GBM. Declared in IDEOLOGY.md before results."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from report_707_learner_largecap import N
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
C = pd.read_pickle('/home/claude/data772/c787.pkl').drop(columns=['STATE300', 'ALL300', 'GBM1000'], errors='ignore').sort_values('entry').reset_index(drop=True)
PE = pd.read_pickle('/home/claude/data772/r777.pkl')['PEERS']
def prior_col(s, ts):
    s = s.dropna(); k = s.index.searchsorted(pd.DatetimeIndex(ts).normalize(), side='left') - 1; return np.where(k >= 0, s.values[np.clip(k, 0, None)], np.nan)
C['PEER'] = np.nan
for tk, g in C.groupby('tk'):
    if tk in PE: C.loc[g.index, 'PEER'] = prior_col(PE[tk], g.entry.values)
RUN = 0.04; C['WIN'] = (C.ret > 0).astype(int); C['RUNR'] = (C.ret >= RUN).astype(int)
C['sG'] = np.select([C.GRADE <= 1, C.GRADE == 2], ['g01', 'g2'], 'g34'); C['sF'] = np.select([C.FG <= 1, C.FG == 2], ['f01', 'f2'], 'f34')
C['sH'] = C.HSTATE.map({0: 'calm', 1: 'mid', 2: 'stress'}).fillna('mid'); C['sP'] = np.select([C.PEER <= .625, C.PEER >= .774], ['lead', 'crowd'], 'midp')
LEVELS = [['sG'], ['sG', 'sF'], ['sG', 'sF', 'sH'], ['sG', 'sF', 'sH', 'sP']]
yr = C.entry.dt.year; ERAS = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
def st(x): return f"{x.ret.mean()*100:+.2f}% w{(x.ret > 0).mean():.0%} n{len(x)}" if len(x) else 'n0'
print(f"788: {len(C)} candidates, runner = return >= +{RUN:.0%} ({C.RUNR.mean():.1%} of flips)")
print('\n  MECHANISM (Rey): by volatility quintile - win rate / avg win / avg loss / EV per trade (candidates)')
for f in ('ATRP15', 'YZ'):
    qs = C.groupby(yr)[f].transform(lambda v: pd.qcut(v.rank(method='first'), 5, labels=False))
    for en, a, b in ERAS:
        m = yr.between(a, b); row = []
        for qq in range(5):
            x = C[m & (qs == qq)]; w, l = x[x.ret > 0].ret.mean(), x[x.ret <= 0].ret.mean(); row.append(f"Q{qq+1} w{(x.ret > 0).mean():.0%} W{w*100:+.2f} L{l*100:+.2f} EV{x.ret.mean()*100:+.2f}")
        print(f"   {f:6s} {en}: " + ' | '.join(row))
# ---- models, weekly, point in time
FEATS = ['SPYBULL', 'VIXCALM', 'GROWTHOK', 'NOINFL', 'NORATEVOL', 'NODISCOUNT', 'DISPLOW', 'HYIEF', 'BRKHI', 'VIXTS', 'CRTIGHT', 'NOEVENT', 'HARREL', 'BONDW', 'GRADE',
         'ATRP15', 'RVOL15', 'HARX', 'YZ', 'FG', 'RATIO', 'h1', 'D9', 'D20', 'AB20', 'AB200', 'VH', 'AH26', 'AH130', 'DL26', 'P0', 'P1', 'P2', 'HSPY', 'HSTK', 'PEER']
C['h1'] = C.h1.astype(float)
ex_order = C.sort_values('exit').index.values; ex_t = C.exit.values[ex_order]
weeks = pd.date_range(C.entry.min().normalize() - pd.Timedelta(days=C.entry.min().weekday()), C.entry.max(), freq='W-MON')
OUT = {k: pd.DataFrame(np.nan, index=C.index, columns=['p', 'W', 'L', 'pr']) for k in ('EB', 'EB300', 'GBM')}
def eb(D, wt, X, m=50.0):
    """hierarchical shrinkage of P(win), W, L, P(runner) down the state levels"""
    D = D.assign(_w=wt); y = D.ret.values
    def agg(G):
        w = G._w.values; r = G.ret.values; win = r > 0
        return pd.Series(dict(n=w.sum(), p=(w * win).sum(), nw=(w * win).sum(), sw=(w * np.where(win, r, 0)).sum(), nl=(w * ~win).sum(), sl=(w * np.where(~win, r, 0)).sum(), pr=(w * (r >= RUN)).sum()))
    root = agg(D); est = pd.DataFrame(index=X.index); est['p'] = root.p / root.n; est['W'] = root.sw / root.nw; est['L'] = root.sl / root.nl; est['pr'] = root.pr / root.n
    for lv in LEVELS:
        A = D.groupby(lv).apply(agg); key = pd.MultiIndex.from_frame(X[lv]) if len(lv) > 1 else pd.Index(X[lv[0]])
        S = A.reindex(key); S.index = X.index; n, nw, nl = S.n.fillna(0), S.nw.fillna(0), S.nl.fillna(0)
        est['p'] = (S.p.fillna(0) + m * est.p) / (n + m); est['pr'] = (S.pr.fillna(0) + m * est.pr) / (n + m)
        est['W'] = (S.sw.fillna(0) + m * est.W) / (nw + m); est['L'] = (S.sl.fillna(0) + m * est.L) / (nl + m)
    return est
gb = None; last_fit = None
for wi, w in enumerate(weeks):
    nxt = C.index[(C.entry >= w) & (C.entry < w + pd.Timedelta(days=7))]; done = ex_order[ex_t < np.datetime64(w)]
    if not len(nxt) or len(done) < 500: continue
    D = C.loc[done]; age = np.arange(len(D))[::-1]; X = C.loc[nxt]
    OUT['EB'].loc[nxt] = eb(D, 0.5 ** (age / 1000), X).values
    OUT['EB300'].loc[nxt] = eb(D, 0.5 ** (age / 300), X).values
    if gb is None or (w - last_fit).days >= 28:
        wt = 0.5 ** (age / 1000); A = D[FEATS].values; win = D.ret.values > 0
        kw = dict(max_depth=2, max_iter=150, min_samples_leaf=50, random_state=7)
        gb = dict(p=HistGradientBoostingClassifier(**kw).fit(A, win.astype(int), sample_weight=wt),
                  W=HistGradientBoostingRegressor(**kw).fit(A[win], D.ret.values[win], sample_weight=wt[win]),
                  L=HistGradientBoostingRegressor(**kw).fit(A[~win], D.ret.values[~win], sample_weight=wt[~win]),
                  pr=HistGradientBoostingClassifier(**kw).fit(A, (D.ret.values >= RUN).astype(int), sample_weight=wt)); last_fit = w
    A = X[FEATS].values
    OUT['GBM'].loc[nxt, 'p'] = gb['p'].predict_proba(A)[:, 1]; OUT['GBM'].loc[nxt, 'W'] = np.maximum(gb['W'].predict(A), 0)
    OUT['GBM'].loc[nxt, 'L'] = np.minimum(gb['L'].predict(A), 0); OUT['GBM'].loc[nxt, 'pr'] = gb['pr'].predict_proba(A)[:, 1]
for k, O in OUT.items():
    C[f'{k}_p'], C[f'{k}_W'], C[f'{k}_L'], C[f'{k}_pr'] = O.p, O.W, O.L, O.pr; C[f'{k}_EV'] = O.p * O.W + (1 - O.p) * O.L
order = C.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = pd.Series(False, index=C.index)
for j in order:
    e = C.at[j, 'entry']; op = [o for o in op if o > e]
    if len(op) >= N: continue
    op.append(C.at[j, 'exit']); took[j] = True
C['TOOK'] = took
for k in OUT:
    ev = f'{k}_EV'; print(f"\n  {k}  (EV = P(win) x W + P(loss) x L)")
    for lab, X in (('cand', C), ('taken', C[C.TOOK])):
        for en, a, b in ERAS:
            s = X[X.entry.dt.year.between(a, b) & X[ev].notna()]
            if len(s) < 200: print(f"   {lab:5s} {en}: n/a"); continue
            qq = pd.qcut(s[ev].rank(method='first'), 5, labels=False); rows = []
            for i in range(5):
                x = s[qq == i]; rows.append(f"Q{i+1} pred EV {x[ev].mean()*100:+.2f} real {x.ret.mean()*100:+.2f} | p {x[f'{k}_p'].mean():.0%}/{(x.ret > 0).mean():.0%} run {x[f'{k}_pr'].mean():.0%}/{x.RUNR.mean():.0%}")
            bs = lambda pcol, y: 1 - np.mean((s[pcol] - y) ** 2) / np.mean((y.mean() - y) ** 2)
            print(f"   {lab:5s} {en}: top-bottom real {(s[qq == 4].ret.mean() - s[qq == 0].ret.mean())*100:+.2f}pp | Brier skill win {bs(f'{k}_p', s.WIN):+.3f} runner {bs(f'{k}_pr', s.RUNR):+.3f}")
            print('          ' + ' || '.join(rows))
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(keys, asc, skip=None):
    Y = C if skip is None else C[~skip]
    Y = Y.sort_values(['entry'] + keys, ascending=[True] + asc, kind='stable'); op = []; pnl = {}; n = 0
    for e, x, r_ in zip(Y.entry.values, Y.exit.values, Y.ret.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); n += 1; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r_ / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r_, n):
    c = mstats(r_); return f"  {nm:24s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r_, a, b):+.1%}" for e, (a, b) in E3)
base, nb = book(['RATIO', 'h1', 'tk'], [False, True, True]); print('\n  BOOKS (6 slots)'); print(fmt('LIVE (ratio order)', base, nb))
for k in OUT:
    ev = f'{k}_EV'; C['_s'] = C[ev].fillna(C[ev].median())
    for nm, keys, asc, sk in ((f'{k} EV first', ['_s', 'RATIO', 'h1', 'tk'], [False, False, True, True], None),
                              (f'{k} skip EV<0', ['RATIO', 'h1', 'tk'], [False, True, True], (C[ev] < 0).fillna(False).values),
                              (f'{k} skip bottom 20%', ['RATIO', 'h1', 'tk'], [False, True, True], (C[ev] < C.groupby(C.entry.dt.to_period('Q'))[ev].transform(lambda v: v.shift(1).expanding().quantile(0.2))).fillna(False).values)):
        r_, n = book(keys, asc, sk); ok, ne, p = verdict(r_, base, bd); print(fmt(nm, r_, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}" + (f" | skipped {sk.mean():.0%}" if sk is not None else ''))
C.drop(columns=['_s']).to_pickle('/home/claude/data772/c788.pkl')
