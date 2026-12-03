"""Report 621 (Dec 3 2026, Rey: model FOLLOW-THROUGH, not just 'strong first candle', e.g. ORCL 1H). DECLARED BEFORE RESULTS.
Event: a fresh strong break at bar j: close > highest high of the prior 20 bars, range >= 1.2 ATR14, close in the top 25% of the bar, no other event for that ticker in the prior 10 bars.
Outcome FT (follow-through): from j+1, price reaches +2 ATR (high >= close_j + 2*ATR_j) BEFORE any close <= the broken level (prior 20-bar high). Failure = close back inside the old range first. Same-bar ambiguity -> failure if that bar's close <= level. No time exit: scan to resolution, cap 60 bars, unresolved dropped (count reported). This is an outcome label, not a trade.
Baseline that is NOT follow-through: bar strength (range/ATR, CLV) and 'next bar also green'. Question: which features known at the break close predict FT beyond strength?
Features (all at close j): S=range/ATR, CLV, GAP=(open-prev close)/ATR, X=(close-level)/ATR, BASE=(prior 20-bar high-low)/ATR (tight base = small), VOLR=volume/20-bar median, RS=20-bar return minus benchmark (SPY large / IWM small), T50=close/EMA50-1. Hypotheses with mechanism: BASE small (compression -> energy) and VOLR high (participation = real demand, not stop run) predict FT; S/CLV/GAP/X large predict only exhaustion (extended -> mean reverts), i.e. do NOT predict FT or predict it negatively. 8 features x 1 book each = 16 looks per book family; ADMIT = tercile high-minus-low P(FT) test |t|>=2.8 (month-clustered), same sign in train 2019-21, 22-23, 24-26. Also logistic (train 2019-21) test AUC with strength-only vs all features. Books: LARGE = 54 b302 names daily; SMALL = wide daily, gated price<$5, 20d median dollar vol >= 500k, ATRP >= 6.65%.
"""
import sys, pickle, numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); import report_561_anchored_vwap_flips as R
SC = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
import yfinance as yf
def bench(t): 
    d = yf.download(t, start='2017-06-01', progress=False, auto_adjust=True); c = d['Close']; c = c.iloc[:, 0] if hasattr(c, 'columns') else c; c.index = pd.to_datetime(c.index).tz_localize(None); return c
def events(tk, d, bm, small):
    d = d.dropna(subset=['open', 'high', 'low', 'close']).copy()
    if len(d) < 120: return []
    o, h, l, c = (d[k].values.astype(float) for k in ('open', 'high', 'low', 'close')); v = d['volume'].values.astype(float) if 'volume' in d else np.full(len(d), np.nan)
    pc = np.r_[np.nan, c[:-1]]; tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc))); atr = pd.Series(tr).rolling(14).mean().values
    hh = pd.Series(h).rolling(20).max().shift(1).values; ll = pd.Series(l).rolling(20).min().shift(1).values
    vm = pd.Series(v).rolling(20).median().shift(1).values; ema = pd.Series(c).ewm(span=50, adjust=False).mean().values
    ret20 = pd.Series(c).pct_change(20).values; b = bm.reindex(d.index).ffill().pct_change(20).values
    dv = pd.Series(c * v).rolling(20).median().shift(1).values; out = []; last = -99
    for j in range(60, len(d) - 2):
        if not (c[j] > hh[j] and atr[j] > 0 and (h[j] - l[j]) >= 1.2 * atr[j] and (c[j] - l[j]) >= .75 * (h[j] - l[j])) or j - last < 10: continue
        if small and not (c[j] < 5 and dv[j] >= 5e5 and atr[j] / c[j] >= .0665): continue
        last = j; lvl = hh[j]; tgt = c[j] + 2 * atr[j]; res = np.nan
        for k in range(j + 1, min(j + 61, len(d))):
            if c[k] <= lvl: res = 0; break
            if h[k] >= tgt: res = 1; break
        out.append(dict(tk=tk, day=d.index[j], FT=res, S=(h[j] - l[j]) / atr[j], CLV=(c[j] - l[j]) / (h[j] - l[j]), GAP=(o[j] - pc[j]) / atr[j], X=(c[j] - lvl) / atr[j], BASE=(hh[j] - ll[j]) / atr[j], VOLR=v[j] / vm[j] if vm[j] > 0 else np.nan, RS=ret20[j] - b[j], T50=c[j] / ema[j] - 1, N1=float(c[j + 1] > c[j])))
    return out
def auc(y, p):
    from scipy.stats import rankdata; r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1; return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def analyze(E, name):
    n0 = len(E); E = E[E.FT.notna()].copy(); E['era'] = R.eraof(E.day); E['m'] = E.day.dt.to_period('M'); F = ['S', 'CLV', 'GAP', 'X', 'BASE', 'VOLR', 'RS', 'T50']
    print(f'\n===== {name}: {n0} events, {len(E)} resolved; P(FT) {E.FT.mean()*100:.1f}% ; by era ' + str({k: f'{v*100:.0f}% (n {int((E.era==k).sum())})' for k, v in E.groupby('era').FT.mean().items()}))
    print(f'  diagnostic: next bar green  P(FT) {E[E.N1==1].FT.mean()*100:.1f}% (n {int((E.N1==1).sum())}) vs next bar red {E[E.N1==0].FT.mean()*100:.1f}% (n {int((E.N1==0).sum())}) [uses info after the break close: not a feature]')
    for f in F:
        E['q'] = pd.qcut(E[f].rank(method='first'), 3, labels=False); H = E[E.q == 2]; Lo = E[E.q == 0]; out = f'  {f:<5} P(FT) low/mid/high {Lo.FT.mean()*100:4.1f}/{E[E.q==1].FT.mean()*100:4.1f}/{H.FT.mean()*100:4.1f}%'; rr = {}
        for per, sel in (('train', E.era == '2019-21'), ('test', E.era != '2019-21'), ('22-23', E.era == '2022-23'), ('24-26', E.era == '2024-26')):
            g = E[sel & E.q.isin([0, 2])]; 
            if len(g) < 40 or g.q.nunique() < 2: continue
            fi = sm.OLS(g.FT, sm.add_constant((g.q == 2).astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.m)[0]}); rr[per] = (fi.params.iloc[1] * 100, fi.tvalues.iloc[1]); out += f' | {per} {rr[per][0]:+5.1f}pp t{rr[per][1]:+4.1f}'
        print(out); te = rr.get('test')
        if te and abs(te[1]) >= 2.8 and all(p in rr and np.sign(rr[p][0]) == np.sign(te[0]) for p in ('train', '22-23', '24-26')): print(f'   >> ADMIT {f} high-minus-low: test t {te[1]:+.1f}')
    A = E.dropna(subset=F); tr = A[A.era == '2019-21']; te = A[A.era != '2019-21']
    if len(tr) > 100 and len(te) > 100:
        def fit(cols):
            mu = tr[cols].mean(); sd = tr[cols].std(); X = sm.add_constant((tr[cols] - mu) / sd); m = sm.Logit(tr.FT, X).fit(disp=0); return auc(te.FT.values, m.predict(sm.add_constant((te[cols] - mu) / sd, has_constant='add')).values), m
        a1, _ = fit(['S', 'CLV']); a2, m2 = fit(F); print(f'  logistic train 2019-21 -> test AUC: strength-only (S, CLV) {a1:.3f} | all 8 {a2:.3f}   (0.5 = none)'); print('  std coefs: ' + ' '.join(f'{k}:{v:+.2f}' for k, v in m2.params.items() if k != 'const'))
# LARGE
tks = sorted(pd.read_parquet(R.S + 'b302.parquet').tk.unique()); spy = bench('SPY'); L = []
for t in tks:
    try: d = R.daily_large(t); d.columns = [x.lower() for x in d.columns]; L += events(t, d, spy, False)
    except Exception as e: pass
analyze(pd.DataFrame(L), 'LARGE (54 names)')
# SMALL
W = pickle.load(open(SC + 'ext/wide_daily_ohlcv.pkl', 'rb')); iwm = bench('IWM'); S_ = []
for t, d in W.items():
    d = d.copy(); d.columns = [x.lower() for x in d.columns]; d.index = pd.to_datetime(d.index).tz_localize(None) if getattr(d.index, 'tz', None) else pd.to_datetime(d.index)
    if 'volume' not in d: continue
    S_ += events(t, d, iwm, True)
analyze(pd.DataFrame(S_), 'SMALL gated sub-$5')
