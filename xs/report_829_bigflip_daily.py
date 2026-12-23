"""829: big-flip (run) forecast on daily flips - S&P vs sub-$5, and inside the high-prob book (IDEOLOGY 829)."""
import sys, json, numpy as np, pandas as pd, warnings, yfinance as yf; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
src697 = open('xs/report_697_highprob_book.py').read(); exec(src697[src697.index('def metrics'):src697.index("if __name__")])
COST = 0.0004; SPX = set(t.replace('.', '-') for t in json.load(open('sp500_tickers.json')))
def feats(bars, ents, exits):
    """bars: OHLCV daily (lowercase); ents / exits: arrays of Timestamps -> feature rows + run"""
    b = bars.dropna(subset=['close']).copy(); c, h, l, o, v = b.close, b.high, b.low, b.open, b.volume
    pc = c.shift(); tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1); atr = tr.ewm(alpha=1 / 14, adjust=False).mean(); r2 = np.log(c / pc) ** 2
    F = pd.DataFrame(dict(ATRP=atr / c, RVd=r2, RVw=r2.rolling(5).mean(), RVm=r2.rolling(22).mean(), RVOL=v / v.rolling(20).median().shift(1), D20=np.log(c / c.rolling(20).mean()),
                          D50=np.log(c / c.rolling(50).mean()), D200=np.log(c / c.rolling(200).mean()), R5=np.log(c / c.shift(5)), R20=np.log(c / c.shift(20)), FLIPR=(h - l) / atr, GAP=o / pc - 1,
                          LPX=np.log(c), LDV=np.log((c * v).rolling(20).median())))
    idx = b.index; hv = h.values; out = []
    for e, x in zip(ents, exits):
        i = idx.searchsorted(e); j = idx.searchsorted(x)
        if i >= len(idx) or idx[i] != e: out.append(None); continue
        run = hv[i + 1:j + 1].max() / c.iloc[i] - 1 if j > i else np.nan
        out.append(dict(F.iloc[i].to_dict(), RUN=run))
    return out
def build(L, getbars):
    rows = []
    for tk, g in L.groupby('tk'):
        bars = getbars(tk)
        if bars is None: rows += [None] * len(g); continue
        rows += feats(bars, g.t.values.astype('datetime64[ns]'), g.exit.values.astype('datetime64[ns]'))
    order = np.concatenate([g.index.values for _, g in L.groupby('tk')]); R = pd.DataFrame([r if r else {} for r in rows], index=order).reindex(L.index)
    return pd.concat([L, R], axis=1)
FEAT = ['ATRP', 'RVd', 'RVw', 'RVm', 'RVOL', 'D20', 'D50', 'D200', 'R5', 'R20', 'FLIPR', 'GAP', 'LPX', 'LDV']; LOGF = ['ATRP', 'RVd', 'RVw', 'RVm', 'RVOL', 'FLIPR']
def m0(L, minn):
    X = L[FEAT].copy()
    for f in LOGF: X[f] = np.log(X[f].clip(lower=1e-8))
    X = X.replace([np.inf, -np.inf], np.nan); y = np.log1p(L.RUN); ok = X.notna().all(axis=1) & y.notna(); out = pd.Series(np.nan, index=L.index); mon = L.t.dt.to_period('M')
    for m in sorted(mon.unique()):
        ms = m.to_timestamp(); tr = ok & (L.exit < ms) & (L.t >= ms - pd.DateOffset(months=12)); te = (mon == m) & X.notna().all(axis=1)
        if tr.sum() < minn or not te.any(): continue
        A = X[tr].values; mu, sd = A.mean(0), A.std(0); sd[sd == 0] = 1; A = np.c_[np.ones(len(A)), (A - mu) / sd]; beta = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ y[tr].values)
        out[te] = np.c_[np.ones(te.sum()), (X[te].values - mu) / sd] @ beta
    return out
ER = (('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
def score(nm, L):
    Z = L.dropna(subset=['P', 'RUN']).copy(); Z['big'] = Z.groupby(Z.t.dt.year).RUN.transform(lambda s: s >= s.quantile(.9))
    Z['q'] = Z.groupby(Z.t.dt.year).P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
    cells = []
    for e, a, b in ER:
        m = Z.t.dt.year.between(a, b)
        if m.sum() < 50: cells.append(f"{e} n/a"); continue
        cells.append(f"{e} rho {spearmanr(Z.P[m], Z.RUN[m])[0]:+.2f} catch {Z[m & Z.big].q.eq(5).mean():.0%}")
    print(f"  {nm:16s} n {len(Z):,} | " + ' | '.join(cells) + f" | median run top {Z[Z.q == 5].RUN.median():.1%} vs bottom {Z[Z.q == 1].RUN.median():.1%}")
    return Z
RAW = pd.read_pickle(SP + 'daily660.pkl')
T = pd.read_pickle(SP + 'tables695.pkl')['daily']; L = T[(T.px >= 5) & T.tk.isin(SPX)].copy(); E = pd.read_pickle(SP + 'e682.pkl')[['tk', 't', 'exit']]; L = L.merge(E, on=['tk', 't'], how='inner').reset_index(drop=True)
L = build(L, lambda tk: RAW.get(tk)); L['P'] = m0(L, 300)
D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); S = pd.read_pickle('/home/claude/data772/flips772.pkl').rename(columns={'d': 't', 'x': 'exit'}).reset_index(drop=True)
def sc_bars(tk):
    z = D7.get(tk)
    if z is None: return None
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]; z.index = pd.to_datetime(z.index).tz_localize(None) if getattr(z.index, 'tz', None) else pd.to_datetime(z.index); return z
S = build(S, sc_bars); S['P'] = m0(S, 150)
print('A) BIG-FLIP FORECAST ON DAILY FLIPS (rho = Spearman with run; catch = share of the year\'s top-10% runs in the top fifth, random 20%)')
ZL = score('S&P daily', L); ZS = score('sub-$5 daily', S)
print('  (reference, 828: large caps 15m/1h rho +0.33 / +0.33 / +0.38, catch 36 / 43 / 40% for 19-21 / 22-23 / 24-26)')
# ---- B) high-prob book (697 B3)
F9 = ['PUSH_Z', 'GAPSHARE', 'RVOL', 'RISK', 'ATRP', 'MKT', 'E_UP', 'E_DN', 'RS5']
T9 = T[(T.px >= 5) & T.tk.isin(SPX)].copy().merge(E, on=['tk', 't'], how='inner').reset_index(drop=True); tr9 = T9.y.between(2019, 2021)
X = T9[F9].astype(float).clip(-50, 50); med = X[tr9].median(); mu = X[tr9].fillna(med).mean(); sd = X[tr9].fillna(med).std().replace(0, 1); Xs = ((X.fillna(med) - mu) / sd).values
lg = LogisticRegression(C=0.5, max_iter=3000).fit(Xs[tr9.values], (T9[tr9].net > 0).astype(int)); T9['score'] = lg.predict_proba(Xs)[:, 1]; cut = T9[tr9].score.quantile(0.8)
T9 = T9.merge(L[['tk', 't', 'P']], on=['tk', 't'], how='left')
names = sorted(set(T9.tk)); C = pd.concat({t: RAW[t].close for t in names if t in RAW}, axis=1); C.index = pd.to_datetime(C.index); C = C[C.index >= '2017-06-01'].ffill()
vx = yf.download('^VIX', start='2016-06-01', progress=False, auto_adjust=False)['Close']; vx = vx.iloc[:, 0] if isinstance(vx, pd.DataFrame) else vx; vx.index = pd.to_datetime(vx.index).tz_localize(None)
vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C.index).ffill(); T9['GATE_V'] = [bool(vrel.get(t, False)) for t in T9.t]
top = T9[(T9.score >= cut) & T9.GATE_V].copy()
pm = pd.Series(L.P.values, index=L.t).sort_index().rolling('365D', min_periods=200).median().shift(1); pm = pm[~pm.index.duplicated(keep='last')]
top['PMED'] = top.t.map(pm)
idx = C.index; ERM = {'2018': (idx.year == 2018), '19-21': (idx.year >= 2019) & (idx.year <= 2021), '22-23': (idx.year >= 2022) & (idx.year <= 2023), '24-26': idx.year >= 2024}
print(f"\nB) HIGH-PROB BOOK (697 B3: top-20% selector + VIX relief, 6 slots): {len(top)} qualifying flips, {top.P.notna().mean():.0%} with a run forecast")
res = {}
for nm, D_, order in (('BASE (score order)', top, 'score'), ('H1 biggest predicted run first', top.assign(score=top.P.fillna(-9)), 'score'), ('H2 only top-half predicted run', top[top.P >= top.PMED], 'score')):
    eq, tk_, used = book(D_, C, 6, order); full = metrics(eq, idx >= '2018-01-01'); ev = {k: metrics(eq, m) for k, m in ERM.items()}; res[nm] = (full, ev)
    print(f"  {nm:32s} trades {len(tk_):4d} win {np.mean(tk_ > 0):.0%} | 2018-26 CAGR {full['CAGR']:+.1%} Sh {full['Sharpe']:.2f} DD {full['MDD']:.1%} | " + ' '.join(f"{k} {v['CAGR']:+.1%}" for k, v in ev.items()))
b = res['BASE (score order)']
for nm in ('H1 biggest predicted run first', 'H2 only top-half predicted run'):
    g = res[nm]; ok = g[0]['Sharpe'] > b[0]['Sharpe'] and g[0]['MDD'] >= b[0]['MDD'] and sum(g[1][e]['CAGR'] >= b[1][e]['CAGR'] for e in ('19-21', '22-23', '24-26')) >= 2
    print(f"  {nm} -> {'ADD' if ok else 'do not add'}")
