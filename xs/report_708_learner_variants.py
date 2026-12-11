"""Report 708 (declared in IDEOLOGY.md 708): ENS / EXPW / ADAPT / POOL variants of the 300-flip online learner (705b W_O300), S&P daily flips."""
import sys, json, numpy as np, pandas as pd, warnings, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_697_highprob_book import book, metrics
from report_705_online_learner import build_wide, FW, F9, REF, SPX, naive
from sklearn.linear_model import LogisticRegression

WINS = (150, 300, 600, 1000)

def fit_score(Wn, Xt, feats, w=None):
    m_, s_ = Wn[feats].mean(), Wn[feats].std().replace(0, 1).fillna(1)
    lg = LogisticRegression(C=0.1, max_iter=500).fit((Wn[feats] - m_) / s_, Wn.y, sample_weight=w)
    return lg.predict_proba((Xt[feats] - m_) / s_)[:, 1]

if __name__ == '__main__':
    T = pd.read_pickle(SP + 'tables695.pkl')['daily']; L = T[(T.px >= 5) & T.tk.isin(SPX)].copy()
    E = pd.read_pickle(SP + 'e682.pkl')[['tk', 't', 'exit']]; L = L.merge(E, on=['tk', 't'], how='inner'); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    L = L.sort_values('t').reset_index(drop=True); L['y'] = (L.net > 0).astype(int)
    RAW = pd.read_pickle(SP + 'daily660.pkl'); L = build_wide(L, RAW); print('features built', flush=True)
    Xa = L[FW].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); L[FW] = Xa.fillna(Xa.median())
    pooled_rate = []                                                                          # POOL feature: shrunk stock win rate over ALL its exited flips before the flip
    ex_all = L.sort_values('exit')
    for ix, tk, t in zip(L.index, L.tk, L.t):
        pooled_rate.append(np.nan)
    L['PRATE'] = np.nan
    days = np.sort(L.t.unique()); ex_sorted = L.sort_values('exit').reset_index()
    cols = [f'W{w}' for w in WINS] + ['EXPW', 'POOL']
    for c in cols: L[c] = np.nan
    stock_hist = {}                                                                           # running (wins, n) per stock, updated as flips exit
    ptr = 0; gw, gn = 0.0, 0.0
    for k, d in enumerate(days):
        while ptr < len(ex_sorted) and ex_sorted.exit.iat[ptr] < d:                         # flips that exited before today
            r = ex_sorted.iloc[ptr]; h = stock_hist.setdefault(r.tk, [0.0, 0.0]); h[0] += r.y; h[1] += 1; gw += r.y; gn += 1; ptr += 1
        today = L.index[L.t == d]; base = gw / gn if gn else 0.3
        L.loc[today, 'PRATE'] = [(stock_hist.get(t, [0, 0])[0] + 20 * base) / (stock_hist.get(t, [0, 0])[1] + 20) for t in L.loc[today, 'tk']]
        mat = ex_sorted.iloc[:ptr]
        if len(mat) < 300: continue
        mat = L.loc[mat['index'].values]
        for w in WINS:
            Wn = mat.iloc[-w:]
            if len(Wn) >= w and Wn.y.nunique() == 2: L.loc[today, f'W{w}'] = fit_score(Wn, L.loc[today], FW)
        W2 = mat.iloc[-2000:]; age = np.arange(len(W2))[::-1]; wt = 0.5 ** (age / 300)
        if W2.y.nunique() == 2: L.loc[today, 'EXPW'] = fit_score(W2, L.loc[today], FW, wt / wt.mean())
        W3 = mat.iloc[-300:]
        if W3.y.nunique() == 2 and W3.PRATE.notna().all(): L.loc[today, 'POOL'] = fit_score(W3, L.loc[today], FW + ['PRATE'])
        if k % 250 == 0: print(f'  {pd.Timestamp(d):%Y-%m-%d}: {len(mat)} matured', flush=True)
    L['W_O300'] = L.W300; L['ENS'] = L[[f'W{w}' for w in WINS]].mean(axis=1, skipna=False)
    # ADAPT: each day, the window whose past scores had the lowest log-loss on flips exited in the prior 60 days
    L['ADAPT'] = np.nan; ex2 = L.sort_values('exit')
    for d in days:
        today = L.index[L.t == d]; R = ex2[(ex2.exit < d) & (ex2.exit >= d - pd.Timedelta(days=60))]
        best, bl = None, np.inf
        for w in WINS:
            s = R[f'W{w}'].clip(1e-4, 1 - 1e-4); m = s.notna()
            if m.sum() < 30: continue
            ll = -np.mean(R.y[m] * np.log(s[m]) + (1 - R.y[m]) * np.log(1 - s[m]))
            if ll < bl: best, bl = w, ll
        if best is not None: L.loc[today, 'ADAPT'] = L.loc[today, f'W{best}']
    L['y_'] = L.t.dt.year; names = ['W_O300', 'ENS', 'EXPW', 'ADAPT', 'POOL']
    S = L[L[names].notna().all(axis=1)].copy().sort_values('t'); tt = S.t.values
    for c in names:
        v = S[c].values; cut = np.full(len(S), np.nan)
        for d in np.unique(tt):
            a, b = np.searchsorted(tt, d - np.timedelta64(365, 'D')), np.searchsorted(tt, d)
            if b - a >= 100: cut[tt == d] = np.quantile(v[a:b], .8)
        S[c + '_top'] = np.where(np.isnan(cut), np.nan, (v >= cut).astype(float))
    ERA = (('2018', lambda y: y == 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))
    print(f'\n708: scored from {S.t.min():%Y-%m-%d}, n {len(S)}. Top-20% mean net by era (2018 / 19-21 / 22-23 / 24-26):')
    for c in names:
        tp = S[S[c + '_top'] == 1]; print(f"  {c:7s} n {len(tp):5d} " + ' / '.join(f"{tp[f(tp.y_)].net.mean():+.1%}" for _, f in ERA) + f" | all {tp.net.mean():+.2%} win {np.mean(tp.net > 0):.0%}")
    C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yf.download('^VIX', start='2016-06-01', end='2026-12-11', progress=False, auto_adjust=False)['Close']; vx = vx.iloc[:, 0] if isinstance(vx, pd.DataFrame) else vx; vx.index = naive(vx.index)
    vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    idx = C_.index; st = S.t.min(); eras = {'2018': (idx >= '2018-01-01') & (idx < '2019-01-01'), '19-21': (idx >= '2019-01-01') & (idx < '2022-01-01'), '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}
    print(f'\nBook, 6 slots, VIX gate, from {st:%Y-%m-%d}'); B = {}
    for c in names:
        D = S[(S[c + '_top'] == 1) & S.GATE].assign(score=lambda d: d[c]); eq, tk_, _ = book(D, C_, 6, 'score'); full = metrics(eq, idx >= st); ev = {k: metrics(eq, m & (idx >= st)) for k, m in eras.items()}; B[c] = (full, ev)
        print(f"  {c:7s} trades {len(tk_):4d} win {np.mean(tk_ > 0):.0%} | CAGR {full['CAGR']:+.1%} Sharpe {full['Sharpe']:.2f} maxDD {full['MDD']:.1%} | eras " + ' '.join(f"{k} {v['CAGR']:+.1%}" for k, v in ev.items()))
    b = B['W_O300']
    for c in names[1:]:
        g = B[c]; ne = sum(g[1][e]['CAGR'] >= b[1][e]['CAGR'] for e in ('19-21', '22-23', '24-26'))
        print(f"  {c} vs W_O300: Sharpe {g[0]['Sharpe']:.2f} vs {b[0]['Sharpe']:.2f}, maxDD {g[0]['MDD']:.1%} vs {b[0]['MDD']:.1%}, eras >= {ne}/3 -> {'REPLACE' if g[0]['Sharpe'] > b[0]['Sharpe'] and g[0]['MDD'] >= b[0]['MDD'] and ne >= 2 else 'keep W_O300'}")
