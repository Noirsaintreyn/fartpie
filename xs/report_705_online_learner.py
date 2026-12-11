"""Report 705 / 705b (declared in IDEOLOGY.md): online / short look-back learners on daily S&P flips vs the frozen 695 selector,
on the selector's 9 features (705) and on a wide ~30-feature set (705b: regime, vol, sector, options, liquidity, stock history, time, weekly vector, positioning, correlation, flips)."""
import sys, json, numpy as np, pandas as pd, statsmodels.api as sm, warnings, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_697_highprob_book import book, metrics
from report_703_cta_stocks import cta
from vector_pine import run_state_machine
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
SPX = set(t.replace('.', '-') for t in json.load(open('sp500_tickers.json')))
SECT = {k.replace('.', '-'): v for k, v in json.load(open('sp500_sectors.json')).items()}
REF = json.load(open('/home/claude/wt_main/live_data/highprob_ref.json')); F9 = REF['features']
ERAS = (('2018', lambda y: y == 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))

def naive(ix):
    ix = pd.to_datetime(ix); return ix.tz_localize(None) if getattr(ix, 'tz', None) is not None else ix

def clean(q):
    q = q.dropna(subset=['open', 'high', 'low', 'close']); q = q[(q.close > 0) & (q.high >= q.low)].copy(); q.index = naive(q.index); return q[~q.index.duplicated()].sort_index()

def asof(s, t):
    k = s.index.searchsorted(t, side='right') - 1; return s.iat[k] if k >= 0 else np.nan

def build_wide(L, RAW):
    spy = clean(RAW['SPY']); sr = np.log(spy.close).diff(); spy_rv20 = sr.rolling(20).std() * np.sqrt(252); spy_pos, spy_dpos = cta(spy.close, spy.high, spy.low)
    vx = yf.download('^VIX', start='2015-01-01', end='2026-12-11', progress=False, auto_adjust=False)['Close']; vx = (vx.iloc[:, 0] if isinstance(vx, pd.DataFrame) else vx); vx.index = naive(vx.index)
    vrel = (vx <= vx.rolling(20).mean()).astype(float).shift(1); vz = ((vx - vx.rolling(252).mean()) / vx.rolling(252).std()).shift(1)
    REG, RET20, NAMEF = {}, {}, {}
    for tk in sorted(set(SECT) & set(RAW)):                                               # daily vector state of every S&P name (sector breadth, flip counts)
        q = clean(RAW[tk])
        if len(q) < 300: continue
        REG[tk] = pd.Series(np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]), index=q.index); RET20[tk] = q.close.pct_change(20)
    REG = pd.DataFrame(REG).sort_index(); RET20 = pd.DataFrame(RET20).sort_index()
    bull = (REG == 1).astype(float).where(REG.notna()); flipd = ((REG == 1) & (REG.shift(1) != 1) & REG.shift(1).notna()).sum(axis=1)
    sect_bull = {s: bull[[t for t in bull.columns if SECT.get(t) == s]].mean(axis=1) for s in set(SECT.values())}
    sect_rel = {s: RET20[[t for t in RET20.columns if SECT.get(t) == s]].mean(axis=1) - spy.close.pct_change(20).reindex(RET20.index) for s in set(SECT.values())}
    rows = []
    for tk, g in L.groupby('tk'):
        q = clean(RAW[tk]); c, v = q.close, q.volume.astype(float); lr = np.log(c).diff()
        rv10 = lr.rolling(10).std(); n1 = (rv10 <= rv10.rolling(20).mean()).astype(float); rvr = rv10 / lr.rolling(60).std(); ldv = np.log((c * v).rolling(20).median().clip(lower=1))
        own_pos = cta(c, q.high, q.low)[0]; sp_al = sr.reindex(q.index); corr = lr.rolling(60).corr(sp_al); beta = lr.rolling(60).cov(sp_al) / sp_al.rolling(60).var()
        W = q.resample('W-FRI').agg(dict(open='first', high='max', low='min', close='last')).dropna(subset=['close']); W.index = q.index[q.index.searchsorted(W.index, side='right') - 1]; W = W[~W.index.duplicated()]
        rw, lw, aw, _ = run_state_machine(W[['open', 'high', 'low', 'close']].assign(datetime=W.index)); rw, lw, aw = np.asarray(rw), np.asarray(lw, float), np.asarray(aw, float)
        rd = REG[tk] if tk in REG else pd.Series(np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]), index=q.index)
        dfl = ((rd == 1) & (rd.shift(1) != 1)).astype(float); fl60 = dfl.rolling(60).sum().shift(1); sec = SECT.get(tk)
        for ix, t in zip(g.index, g.t):
            j = W.index.searchsorted(t, side='right') - 1
            rows.append(dict(ix=ix, VIXREL=asof(vrel, t), VIXZ=asof(vz, t), SPYRV=asof(spy_rv20, t), SPYCTA=asof(spy_pos, t), SPYDCTA=asof(spy_dpos, t), N1=asof(n1, t), RVR=asof(rvr, t), LDV=asof(ldv, t),
                             WBULL=float(rw[j] == 1) if j >= 0 else np.nan, WD=(lw[j] - asof(c, t)) / aw[j] if j >= 0 and aw[j] > 0 else np.nan, OWNCTA=asof(own_pos, t), CORR=asof(corr, t), BETA=asof(beta, t),
                             NFL=asof(flipd, t), FL60=asof(fl60, t), SBULL=asof(sect_bull[sec], t) if sec else np.nan, SREL=asof(sect_rel[sec], t) if sec else np.nan))
    Wd = pd.DataFrame(rows).set_index('ix'); L = L.join(Wd)
    for k in ('NEG', 'PCZ', 'SKZ'): L[k] = L[k].astype(float) if k in L else np.nan
    L['HASOPT'] = L[['NEG', 'PCZ', 'SKZ']].notna().any(axis=1).astype(float); L[['NEG', 'PCZ', 'SKZ']] = L[['NEG', 'PCZ', 'SKZ']].fillna(0)
    L['WDAY'] = L.t.dt.weekday; L['MSIN'] = np.sin(2 * np.pi * L.t.dt.month / 12); L['MCOS'] = np.cos(2 * np.pi * L.t.dt.month / 12)
    hist_w, hist_n = [], []                                                                  # stock history: last 10 EXITED flips of the name
    for tk, g in L.groupby('tk'):
        ex = g.sort_values('exit')
        for ix, t in zip(g.index, g.t):
            m = ex[ex.exit < t].tail(10); hist_w.append((ix, m.y.mean() if len(m) else np.nan)); hist_n.append((ix, float(len(m))))
    L['HWIN'] = pd.Series(dict(hist_w)); L['HN'] = pd.Series(dict(hist_n))
    return L

FW = F9 + ['VIXREL', 'VIXZ', 'SPYRV', 'SPYCTA', 'SPYDCTA', 'N1', 'RVR', 'SBULL', 'SREL', 'NEG', 'PCZ', 'SKZ', 'HASOPT', 'LDV', 'HWIN', 'HN', 'WDAY', 'MSIN', 'MCOS', 'WBULL', 'WD', 'OWNCTA', 'CORR', 'BETA', 'NFL', 'FL60']
MODELS = [('O300', F9, 'lr', 300, .5), ('O1000', F9, 'lr', 1000, .5), ('NN', F9, 'nn', (16, 8), None),
          ('W_O300', FW, 'lr', 300, .1), ('W_O1000', FW, 'lr', 1000, .1), ('W_NN', FW, 'nn', (32, 16), None)]

if __name__ == '__main__':
    T = pd.read_pickle(SP + 'tables695.pkl')['daily']; L = T[(T.px >= 5) & T.tk.isin(SPX)].copy()
    E = pd.read_pickle(SP + 'e682.pkl')[['tk', 't', 'exit']]; L = L.merge(E, on=['tk', 't'], how='inner'); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    L = L.sort_values('t').reset_index(drop=True); L['y'] = (L.net > 0).astype(int)
    X9 = L[F9].astype(float).clip(-50, 50)
    z = REF['intercept'] + sum(((X9[f].fillna(REF['median'][f]) - REF['mean'][f]) / REF['sd'][f]) * REF['coef'][f] for f in F9); L['FROZEN'] = 1 / (1 + np.exp(-z))
    RAW = pd.read_pickle(SP + 'daily660.pkl'); L = build_wide(L, RAW); print('wide features built', flush=True)
    Xa = L[FW].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); L[FW] = Xa.fillna(Xa.median())
    print('feature coverage before fill: ' + ', '.join(f"{f} {Xa[f].notna().mean():.0%}" for f in FW if Xa[f].notna().mean() < .95))
    days = np.sort(L.t.unique()); ex_sorted = L.sort_values('exit'); NN = {}
    for nm, _, kind, arg, _c in MODELS:
        L[nm] = np.nan
        if kind == 'nn': NN[nm] = dict(m=MLPClassifier(hidden_layer_sizes=arg, learning_rate_init=0.003, alpha=1e-3, random_state=0), ready=False, seen=set(), mu=None, sd=None)
    for k, d in enumerate(days):
        mat = ex_sorted[ex_sorted.exit < d]
        if len(mat) < 300: continue
        today = L.index[L.t == d]
        for nm, feats, kind, arg, C in MODELS:
            if kind == 'lr':
                Wn = mat.iloc[-arg:]
                if Wn.y.nunique() < 2: continue
                m_, s_ = Wn[feats].mean(), Wn[feats].std().replace(0, 1).fillna(1)
                lg = LogisticRegression(C=C, max_iter=500).fit((Wn[feats] - m_) / s_, Wn.y); L.loc[today, nm] = lg.predict_proba((L.loc[today, feats] - m_) / s_)[:, 1]
            else:
                o = NN[nm]; new = mat[~mat.index.isin(o['seen'])]
                if len(new):
                    if o['mu'] is None: o['mu'], o['sd'] = mat[feats].mean(), mat[feats].std().replace(0, 1).fillna(1)
                    for _ in range(3): o['m'].partial_fit(((new[feats] - o['mu']) / o['sd']).values, new.y.values, classes=[0, 1])
                    o['ready'] = True; o['seen'].update(new.index)
                if o['ready']: L.loc[today, nm] = o['m'].predict_proba(((L.loc[today, feats] - o['mu']) / o['sd']).values)[:, 1]
        if k % 250 == 0: print(f'  {pd.Timestamp(d):%Y-%m-%d}: {len(mat)} matured flips', flush=True)
    L['y_'] = L.t.dt.year; L['mon'] = L.t.dt.strftime('%Y-%m'); names = ['FROZEN'] + [m[0] for m in MODELS]
    S = L[L[[m[0] for m in MODELS]].notna().all(axis=1)].copy().sort_values('t'); S.to_pickle(SP + 'e705.pkl')
    print(f'\n705: {len(L)} daily S&P flips; scored by every model from {S.t.min():%Y-%m-%d}: {len(S)}')
    tt = S.t.values
    for c in names:                                                                          # point-in-time cut: 80th pct of the model's scores over the prior 365 days
        v = S[c].values; cut = np.full(len(S), np.nan)
        for d in np.unique(tt):
            a, b = np.searchsorted(tt, d - np.timedelta64(365, 'D')), np.searchsorted(tt, d)
            if b - a >= 100: cut[tt == d] = np.quantile(v[a:b], .8)
        S[c + '_top'] = np.where(np.isnan(cut), np.nan, (v >= cut).astype(float))
    def fit(D, col):
        if D[col].sum() < 15 or (1 - D[col]).sum() < 15: return (np.nan, np.nan)
        m = sm.OLS(D.net.values, sm.add_constant(D[col].values)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(D.mon)[0]}); return m.params[1], m.tvalues[1]
    print('\nTop 20% (point-in-time cut) minus the rest, net mean per trade')
    res = {}; topmean = {}
    for c in names:
        Z = S[S[c + '_top'].notna()]; al = fit(Z, c + '_top'); er = {n: fit(Z[f(Z.y_)], c + '_top') for n, f in ERAS}; top = Z[Z[c + '_top'] == 1]
        topmean[c] = {n: top[f(top.y_)].net.mean() for n, f in ERAS}
        ok = al[0] > 0 and al[1] >= 2 and sum(v[0] > 0 for v in er.values() if v[0] == v[0]) >= 3; res[c] = ok
        print(f"  {c:8s} top {len(top):5d}: {top.net.mean():+.2%} win {np.mean(top.net > 0):.0%} vs rest {Z[Z[c + '_top'] == 0].net.mean():+.2%} | diff {al[0]:+.2%} [t {al[1]:+.1f}] | eras "
              + ' '.join(f"{n} {v[0]:+.2%} [{v[1]:+.1f}]" for n, v in er.items()) + f" -> {'PASS' if ok else 'fail'}" + (' (19-21 in-sample)' if c == 'FROZEN' else ''))
    print('\nTop-20% mean net by era: ' + ' | '.join(f"{c} " + '/'.join(f"{topmean[c][n]:+.1%}" for n, _ in ERAS) for c in names))
    print('Adaptivity (online top 20% beats FROZEN top 20% in 22-23 AND 24-26): ' + ', '.join(f"{c} {'yes' if topmean[c]['22-23'] > topmean['FROZEN']['22-23'] and topmean[c]['24-26'] > topmean['FROZEN']['24-26'] else 'no'}" for c in names[1:]))
    print('Wide beats narrow twin (eras out of 4): ' + ', '.join(f"{w} vs {n_}: {sum(topmean[w][e] > topmean[n_][e] for e, _ in ERAS)}" for w, n_ in (('W_O300', 'O300'), ('W_O1000', 'O1000'), ('W_NN', 'NN'))))
    C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yf.download('^VIX', start='2016-06-01', end='2026-12-11', progress=False, auto_adjust=False)['Close']; vx = vx.iloc[:, 0] if isinstance(vx, pd.DataFrame) else vx; vx.index = naive(vx.index)
    vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    idx = C_.index; st = S.t.min(); eras = {'2018': (idx >= '2018-01-01') & (idx < '2019-01-01'), '19-21': (idx >= '2019-01-01') & (idx < '2022-01-01'), '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}
    print(f'\nBook, 6 slots, VIX gate, from {st:%Y-%m-%d} (each model picks its own top 20%)')
    for c in names:
        D = S[(S[c + '_top'] == 1) & S.GATE].assign(score=lambda d: d[c]); eq, tk_, _ = book(D, C_, 6, 'score'); full = metrics(eq, idx >= st)
        print(f"  {c:8s} trades {len(tk_):4d} win {np.mean(tk_ > 0):.0%} | CAGR {full['CAGR']:+.1%} Sharpe {full['Sharpe']:.2f} maxDD {full['MDD']:.1%} | eras " + ' '.join(f"{k} {metrics(eq, m & (idx >= st))['CAGR']:+.1%}" for k, m in eras.items()))
    print('\nVERDICT 705/705b: ' + ', '.join(f"{c} {'PASS' if v else 'fail'}" for c, v in res.items()))
