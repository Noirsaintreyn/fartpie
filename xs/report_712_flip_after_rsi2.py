"""Report 712 (declared in IDEOLOGY.md 712): daily vector bull flips within 5 (10) sessions after an RSI(2) < 10 dip vs the rest."""
import sys, json, numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_711_rsi2_daily import rsi2, clean, naive, SPX, ERAS

def tag(D, P, K):
    out = []
    for tk, t in zip(D.tk, D.t):
        s = P.get(tk)
        if s is None: out.append(np.nan); continue
        k = s.index.searchsorted(pd.Timestamp(t))
        if k >= len(s) or s.index[k] != pd.Timestamp(t) or k < K: out.append(np.nan); continue
        out.append(float(np.nanmin(s.values[k - K:k]) < 10))
    return out

def contrast(D, col, lab, holdout=False):
    S = D[D[col].notna()].copy(); S['X'] = S[col]
    def fit(Z):
        if Z.X.sum() < 15 or (1 - Z.X).sum() < 15: return (np.nan, np.nan)
        m = sm.OLS(Z.ret.values, sm.add_constant(Z.X.values)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(Z.mon)[0]}); return m.params[1], m.tvalues[1]
    tr = S.y.between(2019, 2021); a, b, al = fit(S[tr]), fit(S[~tr]), fit(S); er = [(n, fit(S[f(S.y)])[0]) for n, f in ERAS]
    d, r = S[S.X == 1], S[S.X == 0]
    rr = (f" | per risk {d.RET_Rc.mean():+.2f} vs {r.RET_Rc.mean():+.2f}" if 'RET_Rc' in S else '')
    print(f"  {lab:34s} dip n {len(d):5d} ({len(d) / len(S):.0%}) {d.ret.mean():+.2%} win {np.mean(d.ret > 0):.0%} vs rest {r.ret.mean():+.2%} win {np.mean(r.ret > 0):.0%}{rr}")
    print(f"  {'':34s} train {a[0]:+.2%} [t {a[1]:+.1f}] test {b[0]:+.2%} [t {b[1]:+.1f}] all {al[0]:+.2%} [t {al[1]:+.1f}] | eras " + ' '.join(f"{n} {v:+.2%}" for n, v in er))
    if holdout: ok = al[0] == al[0] and abs(al[1]) >= 1.65; print(f"  {'':34s} -> holdout {'confirms' if ok else 'no confirm'}"); return ok
    ok = a[0] * b[0] > 0 and abs(b[1]) >= 2 and sum(np.sign(v) == np.sign(b[0]) for _, v in er if v == v) >= 3
    print(f"  {'':34s} -> {'PASS (dip ' + ('better' if b[0] > 0 else 'worse') + ')' if ok else 'fail'}"); return ok

if __name__ == '__main__':
    RAW = pd.read_pickle(SP + 'daily660.pkl'); HR = pd.read_pickle(SP + 'hold692_daily.pkl'); T = pd.read_pickle(SP + 'tables695.pkl'); P = {}
    for src in (RAW, HR):
        for tk, q in src.items():
            if tk not in P:
                q = clean(q)
                if len(q) > 30: P[tk] = rsi2(q.close)
    D = T['daily'].copy(); D['t'] = naive(D.t); D['ret'] = D.net; H = T['daily_ho'].copy(); H['t'] = naive(H.t); H['ret'] = H.net
    F = pd.read_csv('/home/claude/wt_main/flip_history.csv', parse_dates=['d']).rename(columns={'d': 't'}); F['y'] = F.t.dt.year; F['mon'] = F.t.dt.strftime('%Y-%m'); lo, hi = F.r.quantile([.01, .99]); F['ret'] = F.r.clip(lo, hi)
    res = {}
    for K in (5, 10):
        c = f'DIP{K}'
        for Z in (D, H, F): Z[c] = tag(Z, P, K)
        print(f"\n712 {c}: RSI(2) < 10 on at least one of the {K} sessions before the daily bull flip" + (' (PRIMARY)' if K == 5 else ' (secondary)'))
        res[f'{c} S&P'] = contrast(D[(D.px >= 5) & D.tk.isin(SPX)], c, 'daily S&P px>=5')
        res[f'{c} all'] = contrast(D, c, 'daily, all names')
        res[f'{c} holdout'] = contrast(H, c, 'fresh-name holdout', holdout=True)
        res[f'{c} sub-$5'] = contrast(F, c, 'sub-$5 alert (winsorized)')
    print('\nVERDICT 712: ' + ', '.join(f"{k} {('confirms' if v else 'no confirm') if 'holdout' in k else ('PASS' if v else 'fail')}" for k, v in res.items()))
