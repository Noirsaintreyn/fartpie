"""Report 701 (declared in IDEOLOGY.md 701): vector flips that also reclaim the 200-day SMA (X200) vs the rest."""
import sys, json, numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
SPX = set(t.replace('.', '-') for t in json.load(open('sp500_tickers.json')))
ERAS = (('2018', lambda y: y == 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))

def naive(ix):
    ix = pd.to_datetime(ix); return ix.tz_localize(None) if getattr(ix, 'tz', None) is not None else ix

def sma_tables(RAW):
    out = {}
    for tk, q in RAW.items():
        c = q.close.dropna(); c.index = naive(c.index); c = c[~c.index.duplicated()].sort_index()
        if len(c) < 210: continue
        s = c.rolling(200).mean(); out[tk] = pd.DataFrame(dict(c=c, s=s, below=(c <= s).astype(float).where(s.notna())))
    return out

def tag_daily(Z, S):
    tags = []
    for tk, t in zip(Z.tk, Z.t):
        d = S.get(tk)
        if d is None: tags.append(np.nan); continue
        k = d.index.searchsorted(pd.Timestamp(t))
        if k >= len(d) or d.index[k] != pd.Timestamp(t) or k < 5 or np.isnan(d.s.iat[k]): tags.append(np.nan); continue
        now_above = d.c.iat[k] > d.s.iat[k]; prior_below = d.below.iloc[k - 5:k]
        tags.append('BELOW' if not now_above else 'X200' if (prior_below == 1).any() else 'ABOVE')
    return tags

def tag_1h(Z, S):
    tags = []
    for tk, t in zip(Z.tk, Z.t):
        d = S.get(tk)
        if d is None: tags.append(np.nan); continue
        k = d.index.searchsorted(pd.Timestamp(t).normalize()) - 1       # prior completed day
        if k < 0 or np.isnan(d.s.iat[k]): tags.append(np.nan); continue
        tags.append(None)
        tags[-1] = (k, d.c.iat[k], d.s.iat[k])
    return tags

def contrast(D, lab, col='ret', holdout=False):
    D = D[D.G.notna()].copy(); D['X'] = (D.G == 'X200').astype(float); out = {}
    def fit(S):
        if S.X.sum() < 15 or (1 - S.X).sum() < 15: return (np.nan, np.nan)
        m = sm.OLS(S[col].values, sm.add_constant(S.X.values)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(S.mon)[0]}); return m.params[1], m.tvalues[1]
    tr, te = D.y.between(2019, 2021), ~D.y.between(2019, 2021)
    a, b, al = fit(D[tr]), fit(D[te]), fit(D)
    er = [(n, fit(D[f(D.y)])[0]) for n, f in ERAS]
    shares = D.G.value_counts(normalize=True)
    print(f"\n{lab}: {len(D)} flips | X200 {shares.get('X200', 0):.1%}  ABOVE {shares.get('ABOVE', 0):.1%}  BELOW {shares.get('BELOW', 0):.1%}")
    for g in ('X200', 'ABOVE', 'BELOW'):
        S = D[D.G == g]
        if len(S): print(f"  {g:5s} n {len(S):6d} mean {S[col].mean():+.2%} median {S[col].median():+.2%} win {np.mean(S[col] > 0):.1%}" + (f" | per risk {S.RET_Rc.mean():+.2f}" if 'RET_Rc' in S and S.RET_Rc.notna().any() else ''))
    print(f"  X200 minus rest: train {a[0]:+.2%} [t {a[1]:+.1f}] | test {b[0]:+.2%} [t {b[1]:+.1f}] | all {al[0]:+.2%} [t {al[1]:+.1f}] | eras " + ' '.join(f"{n} {v:+.2%}" for n, v in er))
    if holdout:
        ok = al[0] == al[0] and al[0] > 0 and al[1] >= 1.65; print(f"  -> holdout confirm: {'YES' if ok else 'no'}"); return ok
    ok = a[0] > 0 and b[0] > 0 and b[1] >= 2 and sum(v > 0 for _, v in er if v == v) >= 3
    print(f"  -> {'PASS' if ok else 'fail'}"); return ok

if __name__ == '__main__':
    RAW = pd.read_pickle(SP + 'daily660.pkl'); HR = pd.read_pickle(SP + 'hold692_daily.pkl')
    S = sma_tables(RAW); S.update({k: v for k, v in sma_tables(HR).items() if k not in S})
    T = pd.read_pickle(SP + 'tables695.pkl'); res = {}
    D = T['daily'].copy(); D['ret'] = D.net; D['G'] = tag_daily(D, S)
    res['daily S&P px>=5'] = contrast(D[(D.px >= 5) & D.tk.isin(SPX)], 'DAILY S&P px>=5 (high-prob universe)')
    res['daily all'] = contrast(D, 'DAILY all names in the 695 table')
    Hh = T['daily_ho'].copy(); Hh['ret'] = Hh.net; Hh['G'] = tag_daily(Hh, S)
    res['holdout'] = contrast(Hh, 'DAILY fresh-name holdout (692)', holdout=True)
    F = pd.read_csv('/home/claude/wt_main/flip_history.csv', parse_dates=['d']); F = F.rename(columns={'d': 't'}); F['y'] = F.t.dt.year; F['mon'] = F.t.dt.strftime('%Y-%m')
    lo, hi = F.r.quantile([.01, .99]); F['ret'] = F.r.clip(lo, hi); F['G'] = tag_daily(F, S)
    print(f"\nsub-$5 coverage: {F.G.notna().mean():.0%} of {len(F)} flips have 200+ days of bars")
    res['sub-$5'] = contrast(F, 'SUB-$5 DAILY ALERT (winsorized 1/99)')
    H1 = T['1h'].copy(); H1['ret'] = H1.net; tg = tag_1h(H1, S)
    H1['G'] = [np.nan if not isinstance(x, tuple) else ('BELOW' if px <= x[2] else 'X200' if x[1] <= x[2] else 'ABOVE') for x, px in zip(tg, H1.px)]
    print('\n1h large caps are 2024-26 only (no train years): descriptive')
    D1 = H1[H1.G.notna()]
    for g in ('X200', 'ABOVE', 'BELOW'):
        s_ = D1[D1.G == g]; print(f"  {g:5s} n {len(s_):6d} mean {s_.ret.mean():+.2%} median {s_.ret.median():+.2%} win {np.mean(s_.ret > 0):.1%} per risk {s_.RET_Rc.mean():+.2f}")
    m = sm.OLS(D1.ret.values, sm.add_constant((D1.G == 'X200').astype(float).values)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(D1.mon)[0]})
    print(f"  X200 minus rest {m.params[1]:+.2%} [t {m.tvalues[1]:+.1f}]")
    print('\nVERDICT 701: ' + ', '.join(f"{k} {'PASS' if v else 'fail'}" if k != 'holdout' else f"holdout {'confirms' if v else 'no'}" for k, v in res.items()))
