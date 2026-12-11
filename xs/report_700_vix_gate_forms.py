"""Report 700 (declared in IDEOLOGY.md 700): which VIX gate - 20-day mean (current), the VIX vector state/level, or VIX vs a week/month-anchored average, or VIXY vs its VWAP.
All gates read at the prior daily close; 1 = open (take new entries)."""
import sys, json, numpy as np, pandas as pd, statsmodels.api as sm, warnings, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_697_highprob_book import book, metrics
from vector_pine import run_state_machine
from sklearn.linear_model import LogisticRegression
SPX = set(t.replace('.', '-') for t in json.load(open('sp500_tickers.json')))
MAIN = '/home/claude/wt_main/live_data/'
END = '2026-12-11'

def dl(t, start):
    d = yf.download(t, start=start, end=END, auto_adjust=True, progress=False)
    if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
    d.columns = [c.lower() for c in d.columns]; d.index = pd.to_datetime(d.index).tz_localize(None)
    return d.dropna(subset=['close'])

def anchored(tp, w, key):
    """running weighted mean of tp since the start of each period (week/month), including the current bar"""
    num = (tp * w).groupby(key).cumsum(); den = w.groupby(key).cumsum(); return num / den

def gates():
    vx = dl('^VIX', '2010-01-01'); vy = dl('VIXY', '2011-01-01')
    c = vx.close; G = {}
    G['V20'] = (c <= c.rolling(20).mean()).astype(float).where(c.rolling(20).count() == 20)
    regs, levels, _, _ = run_state_machine(vx[['high', 'low', 'close']].reset_index(drop=True))
    regs = pd.Series(regs, index=vx.index); levels = pd.Series(levels, index=vx.index)
    G['VS'] = (regs == -1).astype(float).where(regs != 0)
    G['VL'] = (c <= levels).astype(float).where(levels.notna())
    G['VAND'] = ((G['V20'] == 1) | (G['VS'] == 1)).astype(float).where(G['V20'].notna() & G['VS'].notna())
    tp = (vx.high + vx.low + vx.close) / 3; one = pd.Series(1.0, index=vx.index)
    G['AW'] = (c <= anchored(tp, one, vx.index.to_period('W'))).astype(float)
    G['AM'] = (c <= anchored(tp, one, vx.index.to_period('M'))).astype(float)
    tpy = (vy.high + vy.low + vy.close) / 3; v = vy.volume.astype(float).clip(lower=1)
    G['XW'] = (vy.close <= anchored(tpy, v, vy.index.to_period('W'))).astype(float)
    G['XM'] = (vy.close <= anchored(tpy, v, vy.index.to_period('M'))).astype(float)
    G['X20'] = (vy.close <= (tpy * v).rolling(20).sum() / v.rolling(20).sum()).astype(float).where(v.rolling(20).count() == 20)
    return G

def prior(s, days):
    """gate value at the last close strictly before each day"""
    s = s.dropna(); k = s.index.searchsorted(pd.DatetimeIndex(days)) - 1
    return np.where(k >= 0, s.values[np.clip(k, 0, None)], np.nan)

def flip_test(D, g):
    out = {}
    for h, m in (('train', D.y.between(2019, 2021)), ('test', D.y >= 2022), ('all', D.y > 0)):
        S = D[m & D[g].notna()]; k, s = S[S[g] == 1], S[S[g] == 0]
        if len(k) < 20 or len(s) < 20: out[h] = None; continue
        mm = sm.OLS(S.ret.values, sm.add_constant(S[g].values)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(S.mon)[0]})
        thr = 2 * S[S.ret < 0].ret.median()
        out[h] = dict(d=mm.params[1], t=mm.tvalues[1], tk=np.mean(k.ret <= thr), ts=np.mean(s.ret <= thr), op=len(k) / len(S))
    ok = all(out.get(h) for h in ('train', 'test', 'all')) and out['train']['d'] > 0 and out['test']['d'] > 0 and out['all']['t'] >= 2 and out['all']['tk'] <= out['all']['ts']
    return ok, out

if __name__ == '__main__':
    G = gates(); GN = list(G)
    spy = dl('SPY', '2016-06-01').close
    sd = spy.index[spy.index >= '2018-01-01']
    print('700: share of sessions open 2018-26 (prior-close read): ' + ', '.join(f"{g} {np.nanmean(prior(G[g], sd)):.0%}" for g in GN))
    # ---------------- (A) per flip
    M = pd.read_csv(MAIN + 'model_flips.csv', parse_dates=['entry']); M['day'] = M.entry.dt.normalize(); M['y'] = M.entry.dt.year; M['mon'] = M.entry.dt.strftime('%Y-%m')
    for g in GN: M[g] = prior(G[g], M.day)
    T = pd.read_pickle(SP + 'tables695.pkl')['daily']; L = T[(T.px >= 5) & T.tk.isin(SPX)].copy()
    F = ['PUSH_Z', 'GAPSHARE', 'RVOL', 'RISK', 'ATRP', 'MKT', 'E_UP', 'E_DN', 'RS5']; tr = L.y.between(2019, 2021)
    X = L[F].astype(float).clip(-50, 50); med = X[tr].median(); mu = X[tr].fillna(med).mean(); sdv = X[tr].fillna(med).std().replace(0, 1); Xs = ((X.fillna(med) - mu) / sdv).values
    lg = LogisticRegression(C=0.5, max_iter=3000).fit(Xs[tr.values], (L[tr].net > 0).astype(int)); L['score'] = lg.predict_proba(Xs)[:, 1]; cut = L[tr].score.quantile(0.8)
    for g in GN: L[g] = prior(G[g], L.t)
    L['ret'] = L.net; L['mon'] = pd.to_datetime(L.t).dt.strftime('%Y-%m')
    top = L[L.score >= cut].copy()
    sets = {m: M[M.tag == m] for m in ('CHM', 'NEG', 'PCZ', 'SKW', 'PCV')}; sets['HIGHPROB'] = top
    A = {}
    print('\n(A) PER FLIP: kept-minus-skipped mean return [pooled t]; train / test; P = passes the 699 rule')
    print(f"{'set':9s}" + ''.join(f"{g:>23s}" for g in GN))
    for nm, D in sets.items():
        row = f"{nm:9s}"
        for g in GN:
            ok, o = flip_test(D, g); A[(nm, g)] = ok
            row += f"{o['all']['d']:+.2%} [{o['all']['t']:+.1f}] {o['train']['d']:+.1%}/{o['test']['d']:+.1%} {'P' if ok else '.'}".rjust(23) if o.get('all') and o.get('train') and o.get('test') else 'too few'.rjust(23)
        print(row)
    print('  open share on the high-prob flips: ' + ', '.join(f"{g} {np.nanmean(top[g]):.0%}" for g in GN))
    # ---------------- (B) book
    E = pd.read_pickle(SP + 'e682.pkl')[['tk', 't', 'exit']]; topb = top.merge(E, on=['tk', 't'], how='inner')
    RAW = pd.read_pickle(SP + 'daily660.pkl'); names = sorted(set(topb.tk))
    C = pd.concat({t: RAW[t].close for t in names}, axis=1); C.index = pd.to_datetime(C.index).tz_localize(None) if getattr(C.index, 'tz', None) else pd.to_datetime(C.index)
    C = C[C.index >= '2017-06-01'].ffill(); idx = C.index
    halves = {'train': (idx >= '2019-01-01') & (idx < '2022-01-01'), 'test': ((idx >= '2018-01-01') & (idx < '2019-01-01')) | (idx >= '2022-01-01')}
    eras = {'2018': (idx >= '2018-01-01') & (idx < '2019-01-01'), '19-21': halves['train'], '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}
    B = {}
    for K in (6, 10):
        print(f"\n(B) BOOK, selector top 20% + gate, {K} slots, 2018-26")
        for g in ['none'] + GN:
            D = topb if g == 'none' else topb[topb[g] == 1]
            eq, tk_, used = book(D, C, K, 'score')
            full = metrics(eq, idx >= '2018-01-01'); hv = {h: metrics(eq, m) for h, m in halves.items()}; ev = {k: metrics(eq, m) for k, m in eras.items()}; B[(K, g)] = (full, hv, ev)
            print(f"  {g:5s} trades {len(tk_):5d} win {np.mean(tk_ > 0):.0%} | CAGR {full['CAGR']:+.1%} Sharpe {full['Sharpe']:.2f} maxDD {full['MDD']:.1%} Calmar {full['Calmar']:.2f} | "
                  + ' '.join(f"{h} CAGR {v['CAGR']:+.1%} Calmar {v['Calmar']:.2f}" for h, v in hv.items()) + ' | eras ' + ' '.join(f"{k} {v['CAGR']:+.1%}" for k, v in ev.items()))
    # ---------------- (C) rebounds
    bots = ['2018-02-08', '2018-12-24', '2020-03-23', '2020-09-23', '2022-10-12', '2024-08-05', '2025-04-08', '2026-03-30', '2026-11-20']
    print('\n(C) REBOUNDS: sessions after the SPY bottom until the gate opens / SPY move missed / share open over the next 60 sessions')
    print(f"{'bottom':11s}" + ''.join(f"{g:>17s}" for g in GN))
    for b in bots:
        k = spy.index.get_loc(pd.Timestamp(b)); days = spy.index[k:k + 61]; row = f"{b:11s}"
        for g in GN:
            o = prior(G[g], days); first = next((i for i, x in enumerate(o) if x == 1), None)
            miss = spy.iloc[k + first] / spy.iloc[k] - 1 if first is not None else np.nan
            row += (f"{first}d {miss:+.1%} {np.nanmean(o[1:]):.0%}" if first is not None else 'never').rjust(17)
        print(row)
    print('high-prob flips in the 30 sessions after each bottom: kept mean / skipped mean (count kept/skipped)')
    for g in GN:
        K_, S_ = [], []
        for b in bots:
            k = spy.index.get_loc(pd.Timestamp(b)); end = spy.index[min(k + 30, len(spy) - 1)]; W = top[(top.t >= pd.Timestamp(b)) & (top.t <= end)]
            K_.append(W[W[g] == 1]); S_.append(W[W[g] == 0])
        Kc, Sc = pd.concat(K_), pd.concat(S_)
        print(f"  {g:5s} kept {len(Kc):4d} mean {Kc.net.mean():+.1%} win {np.mean(Kc.net > 0):.0%} | skipped {len(Sc):4d} mean {Sc.net.mean():+.1%} win {np.mean(Sc.net > 0) if len(Sc) else np.nan:.0%}")
    # ---------------- verdict
    print('\nVERDICT 700 (vs V20):')
    base6, base10 = B[(6, 'V20')], B[(10, 'V20')]
    for g in GN:
        if g == 'V20': continue
        a = sum(A[(m, g)] for m in ('CHM', 'NEG', 'PCZ', 'SKW')) >= 3 and A[('HIGHPROB', g)]
        b6 = all(B[(6, g)][1][h]['Calmar'] >= base6[1][h]['Calmar'] for h in halves) and B[(6, g)][1]['test']['CAGR'] >= base6[1]['test']['CAGR']
        b10 = all(B[(10, g)][1][h]['Calmar'] >= base10[1][h]['Calmar'] for h in halves) and B[(10, g)][1]['test']['CAGR'] >= base10[1]['test']['CAGR']
        er = sum(B[(6, g)][2][e]['CAGR'] >= base6[2][e]['CAGR'] for e in eras)
        print(f"  {g:5s} per-flip {'ok' if a else 'no'} ({sum(A[(m, g)] for m in ('CHM', 'NEG', 'PCZ', 'SKW'))}/4 models, high-prob {'P' if A[('HIGHPROB', g)] else '.'}) | book 6 {'ok' if b6 else 'no'} | book 10 {'ok' if b10 else 'no'} | eras >= V20 {er}/4 -> "
              + ('REPLACE V20' if a and b6 and b10 and er >= 3 else 'keep V20'))
    print('  V20 itself: ' + f"{sum(A[(m, 'V20')] for m in ('CHM', 'NEG', 'PCZ', 'SKW'))}/4 models, high-prob {'P' if A[('HIGHPROB', 'V20')] else '.'}")
