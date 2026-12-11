"""Report 698 (declared in IDEOLOGY.md 698): decade (anchored 2016-06-01) and annual anchored VWAP alignment on daily bull flips."""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_691_followups import contrast
from report_692_risk_residual_holdout import holdout
from sklearn.linear_model import LogisticRegression
SPX = set(t.replace('.', '-') for t in json.load(open('sp500_tickers.json')))

def vwap_feats(Z, RAW):
    rows = []
    for tk, z in Z.groupby('tk'):
        if tk not in RAW: continue
        q = RAW[tk].dropna(subset=['open', 'high', 'low', 'close']); q = q[(q.close > 0) & (q.high >= q.low)]
        q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
        tp = (q.high + q.low + q.close) / 3 * q.volume; v = q.volume.astype(float)
        dv = tp.cumsum() / v.cumsum(); yr = q.index.year; ytp = tp.groupby(yr).cumsum(); yv = v.groupby(yr).cumsum(); yn = v.groupby(yr).cumcount() + 1
        yvw = (ytp / yv).where(yn >= 10)
        for k, t in z.t.items():
            if t not in q.index: continue
            c = q.close.at[t]; d_, y_ = dv.at[t], yvw.at[t]
            rows.append(dict(k=k, px=c, D_UP=float(c > d_) if d_ == d_ else np.nan, Y_UP=float(c > y_) if y_ == y_ else np.nan, D_DIST=c / d_ - 1 if d_ == d_ else np.nan))
    return Z.join(pd.DataFrame(rows).set_index('k'), how='inner')

def run(Z, lab, ho=False):
    Z = Z.copy(); Z['WIN'] = (Z.net > 0).astype(float); res = {}
    both = pd.Series(np.where((Z.D_UP == 1) & (Z.Y_UP == 1), 1.0, np.where((Z.D_UP == 0) & (Z.Y_UP == 0), 0.0, np.nan)), index=Z.index)
    print(f"\n{lab}: {len(Z)} flips; D_UP {Z.D_UP.mean():.0%}, Y_UP {Z.Y_UP.mean():.0%}, both {np.mean((Z.D_UP == 1) & (Z.Y_UP == 1)):.0%}")
    for nm, ind in (('H1 decade VWAP', Z.D_UP), ('H2 annual VWAP', Z.Y_UP), ('H3 both vs neither', both)):
        if ho: res[nm] = holdout(Z, ind, 'R', nm + ' [holdout]', +1); holdout(Z, ind, 'WIN', '   win rate', +1); continue
        res[nm] = contrast(Z, ind, 'R', nm, +1)
        contrast(Z, ind, 'WIN', '   win rate', +1); contrast(Z, ind, 'RET_Rc', '   per unit of risk', +1)
    return res

if __name__ == '__main__':
    RAW = pd.read_pickle(SP + 'daily660.pkl'); Z = vwap_feats(pd.read_pickle(SP + 'e692.pkl'), RAW)
    Z['U'] = np.where(Z.px < 5, 'SUB5', np.where(Z.tk.isin(SPX), 'LARGE', 'MIDSMALL'))
    print(f"698: D_DIST median {Z.D_DIST.median():+.1%}; share of flips above the 2016-anchored VWAP by year: " + ' '.join(f"{y} {Z[Z.y == y].D_UP.mean():.0%}" for y in sorted(Z.y.unique())))
    allres = {'ALL': run(Z, 'ALL daily flips')}
    for u in ('LARGE', 'MIDSMALL', 'SUB5'): allres[u] = run(Z[Z.U == u], f'{u} daily flips')
    # selector top 20% (695 daily LARGE FULL LOGIT, refit as 697)
    T = pd.read_pickle(SP + 'tables695.pkl')['daily']; L = T[(T.px >= 5) & T.tk.isin(SPX)].copy(); F = ['PUSH_Z', 'GAPSHARE', 'RVOL', 'RISK', 'ATRP', 'MKT', 'E_UP', 'E_DN', 'RS5']; tr = L.y.between(2019, 2021)
    X = L[F].astype(float).clip(-50, 50); med = X[tr].median(); mu = X[tr].fillna(med).mean(); sd = X[tr].fillna(med).std().replace(0, 1); Xs = ((X.fillna(med) - mu) / sd).values
    lg = LogisticRegression(C=0.5, max_iter=3000).fit(Xs[tr.values], (L[tr].net > 0).astype(int)); L['score'] = lg.predict_proba(Xs)[:, 1]; cut = L[tr].score.quantile(0.8)
    top = set(zip(L[L.score >= cut].tk, L[L.score >= cut].t)); S = Z[[(a, b) in top for a, b in zip(Z.tk, Z.t)]]
    allres['SELECTOR'] = run(S, 'selector top 20% (high-prob bot flips)')
    H = vwap_feats(pd.read_pickle(SP + 'e692h.pkl'), pd.read_pickle(SP + 'hold692_daily.pkl')); allres['HOLDOUT'] = run(H, 'HOLDOUT 276 fresh names', ho=True)
    # book: 697 bot (selector + VIX relief) with and without D_UP
    from report_697_highprob_book import book, metrics
    import yfinance as yf
    E = pd.read_pickle(SP + 'e682.pkl')[['tk', 't', 'exit']]; L = L.merge(E, on=['tk', 't'], how='inner').merge(Z[['tk', 't', 'D_UP', 'Y_UP']], on=['tk', 't'], how='left')
    names = sorted(set(L.tk)); C = pd.concat({t: RAW[t].close for t in names}, axis=1); C.index = pd.to_datetime(C.index); C = C[C.index >= '2017-06-01'].ffill()
    vx = yf.download('^VIX', start='2016-06-01', end='2026-12-09', progress=False, auto_adjust=False)['Close']; vx = vx.iloc[:, 0] if isinstance(vx, pd.DataFrame) else vx; vx.index = pd.to_datetime(vx.index).tz_localize(None)
    vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C.index).ffill(); L['GATE_V'] = [bool(vrel.get(t, False)) for t in L.t]
    top_ = L[(L.score >= cut) & L.GATE_V]; idx = C.index
    halves = {'train 19-21': (idx >= '2019-01-01') & (idx < '2022-01-01'), 'test 18+22-26': ((idx >= '2018-01-01') & (idx < '2019-01-01')) | (idx >= '2022-01-01')}
    print('\nBOOK (6 slots, selector + VIX relief = 697 B3), with the decade / annual alignment filter:')
    for lab, D in (('B3 (697)', top_), ('B3 + decade VWAP up', top_[top_.D_UP == 1]), ('B3 + annual VWAP up', top_[top_.Y_UP == 1]), ('B3 + both up', top_[(top_.D_UP == 1) & (top_.Y_UP == 1)])):
        eq, tk_, used = book(D, C, 6, 'score'); m = metrics(eq, idx >= '2018-01-01')
        print(f"  {lab:22s} trades {len(tk_):4d} win {np.mean(tk_ > 0):.1%} slots {used:.1f} | CAGR {m['CAGR']:+.1%} Sharpe {m['Sharpe']:.2f} maxDD {m['MDD']:.1%} worst12m {m['W12']:+.1%} | "
              + ' | '.join(f"{h} CAGR {metrics(eq, mm)['CAGR']:+.1%} DD {metrics(eq, mm)['MDD']:.1%}" for h, mm in halves.items()))
    print('\nVERDICT 698: ' + '; '.join(f"{g}: " + ', '.join(f"{k} {'PASS' if v else 'fail'}" for k, v in r.items()) for g, r in allres.items()))
