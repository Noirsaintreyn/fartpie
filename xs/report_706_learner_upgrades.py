"""Report 706 (declared in IDEOLOGY.md 706): BLEND / REGW / MACRO upgrades to the 300-flip online learner (705b W_O300)."""
import sys, json, numpy as np, pandas as pd, warnings, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_697_highprob_book import book, metrics
from report_705_online_learner import build_wide, FW, F9, REF, SPX, naive
from sklearn.linear_model import LogisticRegression

RV = ['VIXZ', 'VIXREL', 'SPYRV', 'SPYCTA', 'SPYDCTA', 'MKT']
MAC = ['M_TNX20', 'M_CURVE', 'M_CURVE20', 'M_CREDIT', 'M_USD', 'M_OIL']

def macro(L):
    Y = yf.download(['^TNX', '^IRX', 'HYG', 'IEF', 'UUP', 'USO'], start='2015-01-01', end='2026-12-11', auto_adjust=True, progress=False)['Close']; Y.index = naive(Y.index); Y = Y.ffill()
    M = pd.DataFrame({'M_TNX20': Y['^TNX'].diff(20), 'M_CURVE': Y['^TNX'] - Y['^IRX'], 'M_CURVE20': (Y['^TNX'] - Y['^IRX']).diff(20),
                      'M_CREDIT': (Y.HYG / Y.IEF).pct_change(20), 'M_USD': Y.UUP.pct_change(20), 'M_OIL': Y.USO.pct_change(20)})
    k = M.index.searchsorted(pd.DatetimeIndex(L.t), side='right') - 1
    for c in MAC: L[c] = np.where(k >= 0, M[c].values[np.clip(k, 0, None)], np.nan)
    return L

if __name__ == '__main__':
    T = pd.read_pickle(SP + 'tables695.pkl')['daily']; L = T[(T.px >= 5) & T.tk.isin(SPX)].copy()
    E = pd.read_pickle(SP + 'e682.pkl')[['tk', 't', 'exit']]; L = L.merge(E, on=['tk', 't'], how='inner'); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    L = L.sort_values('t').reset_index(drop=True); L['y'] = (L.net > 0).astype(int)
    X9 = L[F9].astype(float).clip(-50, 50)
    z = REF['intercept'] + sum(((X9[f].fillna(REF['median'][f]) - REF['mean'][f]) / REF['sd'][f]) * REF['coef'][f] for f in F9); L['FROZEN'] = 1 / (1 + np.exp(-z))
    RAW = pd.read_pickle(SP + 'daily660.pkl'); L = build_wide(L, RAW); L = macro(L); print('features built', flush=True)
    FM = FW + MAC; Xa = L[FM].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); L[FM] = Xa.fillna(Xa.median())
    days = np.sort(L.t.unique()); ex_sorted = L.sort_values('exit')
    for c in ('W_O300', 'MACRO', 'REGW'): L[c] = np.nan
    for k, d in enumerate(days):
        mat = ex_sorted[ex_sorted.exit < d]
        if len(mat) < 300: continue
        today = L.index[L.t == d]
        for nm, feats in (('W_O300', FW), ('MACRO', FM)):
            Wn = mat.iloc[-300:]
            if Wn.y.nunique() < 2: continue
            m_, s_ = Wn[feats].mean(), Wn[feats].std().replace(0, 1).fillna(1)
            L.loc[today, nm] = LogisticRegression(C=0.1, max_iter=500).fit((Wn[feats] - m_) / s_, Wn.y).predict_proba((L.loc[today, feats] - m_) / s_)[:, 1]
        rm, rs = mat[RV].mean(), mat[RV].std().replace(0, 1).fillna(1); x0 = ((L.loc[today, RV].iloc[0] - rm) / rs).values
        dist2 = ((((mat[RV] - rm) / rs).values - x0) ** 2).sum(axis=1); w = np.exp(-0.5 * dist2 / 6.0)
        m_, s_ = mat[FW].mean(), mat[FW].std().replace(0, 1).fillna(1)
        L.loc[today, 'REGW'] = LogisticRegression(C=0.1, max_iter=500).fit((mat[FW] - m_) / s_, mat.y, sample_weight=w / w.mean()).predict_proba((L.loc[today, FW] - m_) / s_)[:, 1]
        if k % 250 == 0: print(f'  {pd.Timestamp(d):%Y-%m-%d}: {len(mat)} matured, REGW effective n {w.sum() ** 2 / (w ** 2).sum():.0f}', flush=True)
    L['y_'] = L.t.dt.year; S = L[L[['W_O300', 'MACRO', 'REGW']].notna().all(axis=1)].copy().sort_values('t'); tt = S.t.values
    def pit_rank_and_cut(v):
        rank = np.full(len(S), np.nan); cut = np.full(len(S), np.nan)
        for d in np.unique(tt):
            a, b = np.searchsorted(tt, d - np.timedelta64(365, 'D')), np.searchsorted(tt, d); m = tt == d
            if b - a >= 100: ref = np.sort(v[a:b]); rank[m] = np.searchsorted(ref, v[m]) / len(ref); cut[m] = np.quantile(v[a:b], .8)
        return rank, cut
    rk = {}
    for c in ('FROZEN', 'W_O300', 'MACRO', 'REGW'): rk[c], cut = pit_rank_and_cut(S[c].values); S[c + '_top'] = np.where(np.isnan(cut), np.nan, (S[c].values >= cut).astype(float))
    S['BLEND'] = (rk['FROZEN'] + rk['W_O300']) / 2; _, cut = pit_rank_and_cut(S.BLEND.values); S['BLEND_top'] = np.where(np.isnan(cut), np.nan, (S.BLEND.values >= cut).astype(float))
    names = ['FROZEN', 'W_O300', 'BLEND', 'REGW', 'MACRO']; ERA = (('2018', lambda y: y == 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))
    print(f'\n706: scored from {S.t.min():%Y-%m-%d}, n {len(S)}. Top-20% mean net by era (2018 / 19-21 / 22-23 / 24-26) and win rate:')
    for c in names:
        tp = S[S[c + '_top'] == 1]; print(f"  {c:7s} n {len(tp):5d} " + ' / '.join(f"{tp[f(tp.y_)].net.mean():+.1%}" for _, f in ERA) + f" | all {tp.net.mean():+.2%} win {np.mean(tp.net > 0):.0%}")
    C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yf.download('^VIX', start='2016-06-01', end='2026-12-11', progress=False, auto_adjust=False)['Close']; vx = vx.iloc[:, 0] if isinstance(vx, pd.DataFrame) else vx; vx.index = naive(vx.index)
    vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    idx = C_.index; st = S.t.min(); eras = {'2018': (idx >= '2018-01-01') & (idx < '2019-01-01'), '19-21': (idx >= '2019-01-01') & (idx < '2022-01-01'), '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}
    print(f'\nBook, 6 slots, VIX gate, from {st:%Y-%m-%d}')
    B = {}
    for c in names:
        D = S[(S[c + '_top'] == 1) & S.GATE].assign(score=lambda d: d[c]); eq, tk_, _ = book(D, C_, 6, 'score'); full = metrics(eq, idx >= st); ev = {k: metrics(eq, m & (idx >= st)) for k, m in eras.items()}; B[c] = (full, ev)
        print(f"  {c:7s} trades {len(tk_):4d} win {np.mean(tk_ > 0):.0%} | CAGR {full['CAGR']:+.1%} Sharpe {full['Sharpe']:.2f} maxDD {full['MDD']:.1%} | eras " + ' '.join(f"{k} {v['CAGR']:+.1%}" for k, v in ev.items()))
    b = B['W_O300']
    for c in ('BLEND', 'REGW', 'MACRO'):
        g = B[c]; n_era = sum(g[1][e]['CAGR'] >= b[1][e]['CAGR'] for e in ('19-21', '22-23', '24-26'))
        ok = g[0]['Sharpe'] > b[0]['Sharpe'] and g[0]['MDD'] >= b[0]['MDD'] and n_era >= 2
        print(f"  {c} vs W_O300: Sharpe {g[0]['Sharpe']:.2f} vs {b[0]['Sharpe']:.2f}, maxDD {g[0]['MDD']:.1%} vs {b[0]['MDD']:.1%}, eras >= {n_era}/3 -> {'REPLACE' if ok else 'keep W_O300'}")
