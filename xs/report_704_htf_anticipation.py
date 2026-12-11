"""Report 704 (declared in IDEOLOGY.md 704): daily -> weekly promotion odds from flip type/state, and the anticipatory entry (buy the daily flip, hold to the weekly exit if the weekly flips) vs waiting for the weekly flip."""
import sys, json, numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from report_689_reversal_regime import SP
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
COST = 0.0004
SPX = set(t.replace('.', '-') for t in json.load(open('sp500_tickers.json')))
ERAS = (('2018', lambda y: y == 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))

def naive(ix):
    ix = pd.to_datetime(ix); return ix.tz_localize(None) if getattr(ix, 'tz', None) is not None else ix

def sm_(df):
    r, lv, a, _ = run_state_machine(df[['open', 'high', 'low', 'close']].assign(datetime=df.index)); return np.asarray(r), np.asarray(lv, float), np.asarray(a, float)

def events(tk, q, spy_reg):
    q = q.dropna(subset=['open', 'high', 'low', 'close']); q = q[(q.close > 0) & (q.high >= q.low)]; q.index = naive(q.index); q = q[~q.index.duplicated()].sort_index()
    if len(q) < 400: return []
    W = q.resample('W-FRI').agg(dict(open='first', high='max', low='min', close='last', volume='sum')).dropna(subset=['close'])
    wend = q.index[q.index.searchsorted(W.index, side='right') - 1]                  # actual last session of each week
    W.index = wend; W = W[~W.index.duplicated()]
    rd, ld, ad = sm_(q); rw, lw, aw = sm_(W); c = q.close.values; o = q.open.values; v = q.volume.values.astype(float); di = q.index; wi = W.index; wc = W.close.values
    wflips = np.where((rw == 1) & (np.r_[0, rw[:-1]] != 1))[0]; dnext = np.where(rd != 1)[0]; wnext = np.where(rw != 1)[0]
    out = []
    for i in np.where((rd == 1) & (np.r_[0, rd[:-1]] != 1))[0]:
        t = di[i]
        if t < pd.Timestamp('2017-06-01') or i < 260 or c[i] < 5 or not ad[i] > 0: continue
        j = wi.searchsorted(t, side='right') - 1
        if j < 30 or not aw[j] > 0 or rw[j] == 1: continue
        k = dnext[dnext > i]
        if not len(k): continue
        x = k[0]; tx = di[x]
        kk = wflips[wflips > j]; prom = len(kk) > 0 and wi[kk[0]] <= tx
        age = 0
        while j - age > 0 and rw[j - age - 1] == rw[j]: age += 1
        vm = np.median(v[max(0, i - 20):i]) if i >= 20 else np.nan
        d = dict(tk=tk, t=t, D=(lw[j] - c[i]) / aw[j], SLOPE=(lw[j] - lw[j - 3]) / aw[j], AGE=age, STR=(c[i] - o[i]) / ad[i], RVOL=v[i] / vm if vm and vm > 0 else np.nan,
                 MKT=float(spy_reg.asof(t) == 1) if len(spy_reg) else np.nan, POS=t.weekday(), y=float(prom), DAILY=c[x] / c[i] - 1 - 2 * COST, hold_d=(tx - t).days)
        if prom:
            f = kk[0]; we = wnext[wnext > f]
            if not len(we): continue                                                    # weekly trade still open: no exit yet
            e = we[0]; d.update(ANT=wc[e] / c[i] - 1 - 2 * COST, WAIT=wc[e] / wc[f] - 1 - 2 * COST, hold_ant=(wi[e] - t).days, hold_wait=(wi[e] - wi[f]).days, gap=wc[f] / c[i] - 1)
        else: d.update(ANT=d['DAILY'], WAIT=0.0, hold_ant=d['hold_d'], hold_wait=0, gap=np.nan)
        out.append(d)
    return out

def diff(S, a, b, lab):
    S = S.copy(); S['dd'] = S[a] - S[b]
    def fit(Z):
        if len(Z) < 30: return (np.nan, np.nan)
        m = sm.OLS(Z.dd.values, np.ones(len(Z))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(Z.mon)[0]}); return m.params[0], m.tvalues[0]
    tr = S.y_.between(2019, 2021); A, B, AL = fit(S[tr]), fit(S[~tr]), fit(S); er = [(n, fit(S[f(S.y_)])[0]) for n, f in ERAS]
    ok = A[0] > 0 and B[0] > 0 and B[1] >= 2 and sum(v > 0 for _, v in er if v == v) >= 3
    print(f"    {lab:22s} n {len(S):6d} | train {A[0]:+.2%} [t {A[1]:+.1f}] test {B[0]:+.2%} [t {B[1]:+.1f}] all {AL[0]:+.2%} | eras " + ' '.join(f"{n} {v:+.2%}" for n, v in er) + f" -> {'PASS' if ok else 'fail'}")
    return ok

if __name__ == '__main__':
    RAW = pd.read_pickle(SP + 'daily660.pkl'); spy = RAW['SPY'].copy(); spy.index = naive(spy.index); spy = spy[~spy.index.duplicated()].sort_index()
    spy_reg = pd.Series(sm_(spy)[0], index=spy.index); rows = []
    for tk, q in RAW.items():
        if tk in ('SPY', 'QQQ', 'IWM', 'RSP'): continue
        try: rows += events(tk, q, spy_reg)
        except Exception as e: print('skip', tk, str(e)[:60])
    E = pd.DataFrame(rows); E['y_'] = E.t.dt.year; E['mon'] = E.t.dt.strftime('%Y-%m'); E['SPX'] = E.tk.isin(SPX)
    E.to_pickle(SP + 'e704.pkl')
    print(f"704: {len(E)} daily bull flips with the weekly not bull ({E.tk.nunique()} names); promoted {E.y.mean():.0%}; by era " + ' '.join(f"{n} {E[f(E.y_)].y.mean():.0%}" for n, f in ERAS))
    F = ['D', 'SLOPE', 'AGE', 'STR', 'RVOL', 'MKT', 'POS']; X = E.dropna(subset=F + ['y']).copy(); tr = X.y_.between(2019, 2021); te = ~tr
    mu, sd = X.loc[tr, F].mean(), X.loc[tr, F].std() + 1e-9; Z = (X[F] - mu) / sd
    m = LogisticRegression(C=1.0, max_iter=500).fit(Z[tr], X.y[tr]); p = m.predict_proba(Z)[:, 1]
    md = LogisticRegression(C=1.0, max_iter=500).fit(Z.loc[tr, ['D']], X.y[tr]); pdd = md.predict_proba(Z[['D']])[:, 1]
    print(f"\nA  promotion odds: TEST AUC full {roc_auc_score(X.y[te], p[te.values]):.3f} vs distance only {roc_auc_score(X.y[te], pdd[te.values]):.3f}; by era (full/D): "
          + ' '.join(f"{n} {roc_auc_score(X.y[f(X.y_)], p[f(X.y_).values]):.3f}/{roc_auc_score(X.y[f(X.y_)], pdd[f(X.y_).values]):.3f}" for n, f in ERAS))
    print('   coef (std units): ' + ', '.join(f"{f} {c:+.2f}" for f, c in zip(F, m.coef_[0])))
    q = X.loc[tr, 'D'].quantile([1 / 3, 2 / 3]).values; X['DT'] = np.where(X.D <= q[0], 'near', np.where(X.D <= q[1], 'mid', 'far'))
    print(f"   P(weekly flips) by distance tercile (cuts {q[0]:.2f} / {q[1]:.2f} weekly ATR): " + ' | '.join(f"{b} train {X[tr & (X.DT == b)].y.mean():.0%} test {X[te & (X.DT == b)].y.mean():.0%}" for b in ('near', 'mid', 'far')))
    for f_ in ('STR', 'RVOL', 'MKT'):
        hi = X[f_] >= X.loc[tr, f_].median() if f_ != 'MKT' else X.MKT == 1
        print(f"   {f_} high vs low (test, inside each distance tercile): " + ' | '.join(f"{b} {X[te & (X.DT == b) & hi].y.mean():.0%} vs {X[te & (X.DT == b) & ~hi].y.mean():.0%}" for b in ('near', 'mid', 'far')))
    B = X.dropna(subset=['ANT'])
    print(f"\nB  better entry: ANT (buy the daily flip, weekly exit if the weekly flips) vs WAIT (buy the weekly flip) vs DAILY (daily exit)")
    for b in ('near', 'mid', 'far', 'all'):
        S = B if b == 'all' else B[B.DT == b]; P = S[S.y == 1]
        print(f"  [{b}] n {len(S)} promoted {S.y.mean():.0%} | mean ANT {S.ANT.mean():+.2%} WAIT {S.WAIT.mean():+.2%} DAILY {S.DAILY.mean():+.2%} | win ANT {np.mean(S.ANT > 0):.0%} | "
              f"days held ANT {S.hold_ant.mean():.0f} WAIT {S.hold_wait.mean():.0f} DAILY {S.hold_d.mean():.0f} | promoted: entry {P.gap.median():+.1%} cheaper (median), ANT {P.ANT.mean():+.2%} vs WAIT {P.WAIT.mean():+.2%}; not promoted ANT {S[S.y == 0].ANT.mean():+.2%}")
        r1 = diff(S, 'ANT', 'WAIT', 'ANT - WAIT'); diff(S, 'ANT', 'DAILY', 'ANT - DAILY')
        if b == 'near': PRIMARY = r1
    Ss = B[B.SPX & (B.DT == 'near')]; print('  S&P names only, near:'); diff(Ss, 'ANT', 'WAIT', 'ANT - WAIT (S&P)')
    print(f"\nVERDICT 704: primary (near tercile, ANT - WAIT) {'PASS' if PRIMARY else 'fail'}")
