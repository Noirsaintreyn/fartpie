"""Report 621b (Dec 3 2026) DECLARED BEFORE RESULTS. Follow-through model, rerun after 621 (daily) found X (close distance above the broken level, ATR) dominant: that is partly MECHANICAL (the 621 outcome failed at the broken level, so a higher close has a farther stop). Fix: outcome FT = high >= close_j + 2 ATR before any close <= close_j - 1 ATR (fixed symmetric geometry, random-walk null ~33%). Scan to resolution, cap 60 bars, no time exit.
Event (same as 621): close > prior-20-bar high, range >= 1.2 ATR14, close in top 25% of bar, >=10 bars since last event.
Timeframes: D (2018+), 4h and 1h (small: 317 names Dec 2023-Nov 2026; large: 54 names, yfinance 730d). Small gate: price<$5 (daily also dollar vol>=500k, ATRP>=6.65%). 4h bars = 09:30-13:30, 13:30-16:00 resampled from 1h.
Features at the break close (Rey's adds): S=range/ATR, CLV, X, BASE=(prior20 hi-lo)/ATR, RVOL = volume / same-clock-time median of prior 20 sessions (D: 20-bar median) [relative volume at break], AVWAP = (close - VWAP anchored at the lowest low of the prior 20 bars)/ATR [positioning to VWAP], H1_POS / H1_T = position in the trailing 20-bar range and close/EMA20-1 of the NEXT higher timeframe's last COMPLETED bar (1h->4h, 4h->D, D->W) and H2_POS = two up (1h->D, 4h->W, D->M, 12 bars) [multi-timeframe fractal context], RS vs benchmark on D only.
Hypotheses (mechanism): RVOL high = real demand vs stop run -> FT up; AVWAP not extended (small) = buyers' average cost near price -> room, FT up; higher-TF position high AND trend up (fractal alignment: the break is the lower-TF leg of a higher-TF trend) -> FT up; S/CLV only strength, no FT beyond. ~10 looks per set. ADMIT: high-minus-low tercile test |t|>=2.8 (month-clustered), same sign in every era. Eras: D = 2019-21 train, test 2018+22+, with 22-23 and 24-26; intraday = 2024 (incl Dec 2023) train, test 2025+, with 2025 and 2026 (weaker: no 2019-21, 3 years only). Also logistic train->test AUC, strength-only (S,CLV) vs all.
"""
import sys, pickle, numpy as np, pandas as pd, statsmodels.api as sm, warnings, yfinance as yf; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); import report_561_anchored_vwap_flips as R
SC = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
def naive(ix): ix = pd.DatetimeIndex(ix); ix = ix.tz_localize(None) if ix.tz is not None else ix; return ix.astype('datetime64[ns]')
def bench(t):
    d = yf.download(t, start='2017-06-01', progress=False, auto_adjust=True); c = d['Close']; c = c.iloc[:, 0] if hasattr(c, 'columns') else c; c.index = naive(c.index); return c
def clean(d):
    d = d.copy(); d.columns = [x.lower() for x in d.columns]; d.index = naive(d.index); return d[['open', 'high', 'low', 'close', 'volume']].dropna(subset=['open', 'high', 'low', 'close'])
def rs4h(d):
    x = d.resample('4h', origin='start_day', offset='9h30min').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}).dropna(subset=['close']); return x
def htf(d, rule, win):
    if rule == '4h': x = rs4h(d); end = x.index + pd.Timedelta(hours=4)
    else:
        x = d.resample(rule).agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}).dropna(subset=['close'])
        end = x.index + (pd.Timedelta(days=1) if rule == 'D' else pd.Timedelta(days=0)); end = pd.DatetimeIndex(end)
        if rule != 'D': end = pd.DatetimeIndex(x.index)                                       # W-FRI / ME label = period end date; completed only after that day
        else: end = x.index + pd.Timedelta(days=1)
    hi = x.high.rolling(win).max(); lo = x.low.rolling(win).min(); pos = (x.close - lo) / (hi - lo); t = x.close / x.close.ewm(span=20, adjust=False).mean() - 1
    return pd.DataFrame({'end': pd.DatetimeIndex(end + (pd.Timedelta(days=1) if rule in ('W-FRI', 'ME') else pd.Timedelta(0))).astype('datetime64[ns]'), 'pos': pos.values, 't': t.values}).dropna().sort_values('end')
def events(tk, d, tf, bm, small):
    d = clean(d)
    if len(d) < 150: return []
    n = len(d); o, h, l, c, v = (d[k].values.astype(float) for k in ('open', 'high', 'low', 'close', 'volume')); ix = d.index
    pc = np.r_[np.nan, c[:-1]]; tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc))); atr = pd.Series(tr).rolling(14).mean().values
    hh = pd.Series(h).rolling(20).max().shift(1).values; ll = pd.Series(l).rolling(20).min().shift(1).values
    if tf == 'D': vm = pd.Series(v).rolling(20).median().shift(1).values
    else: vm = pd.Series(v, index=ix).groupby(ix.time).transform(lambda s: s.rolling(20, min_periods=10).median().shift(1)).values
    tp = (h + l + c) / 3; P = np.r_[0, np.cumsum(np.nan_to_num(tp * v))]; V = np.r_[0, np.cumsum(np.nan_to_num(v))]
    dv = pd.Series(c * v).rolling(20).median().shift(1).values
    ret20 = pd.Series(c).pct_change(20).values; b = bm.reindex(ix.normalize()).ffill().pct_change(20).values if bm is not None else np.full(n, np.nan)
    r1, r2 = {'1h': ('4h', 'D'), '4h': ('D', 'W-FRI'), 'D': ('W-FRI', 'ME')}[tf]; H1 = htf(d, r1, 20); H2 = htf(d, r2, 12)
    st = pd.DataFrame({'ts': pd.DatetimeIndex(ix).astype('datetime64[ns]')}).sort_values('ts'); m1 = pd.merge_asof(st, H1.rename(columns={'end': 'ts', 'pos': 'h1p', 't': 'h1t'}), on='ts'); m2 = pd.merge_asof(st, H2.rename(columns={'end': 'ts', 'pos': 'h2p'})[['ts', 'h2p']], on='ts')
    out = []; last = -99
    for j in range(60, n - 2):
        if not (c[j] > hh[j] and atr[j] > 0 and (h[j] - l[j]) >= 1.2 * atr[j] and (c[j] - l[j]) >= .75 * (h[j] - l[j])) or j - last < 10: continue
        if small and not (c[j] < 5 and (tf != 'D' or (dv[j] >= 5e5 and atr[j] / c[j] >= .0665))): continue
        last = j; tgt = c[j] + 2 * atr[j]; stp = c[j] - atr[j]; res = np.nan
        for k in range(j + 1, min(j + 61, n)):
            if c[k] <= stp: res = 0; break
            if h[k] >= tgt: res = 1; break
        a = j - 20 + int(np.argmin(l[j - 20:j])); vw = (P[j + 1] - P[a]) / max(V[j + 1] - V[a], 1e-9)
        out.append(dict(tk=tk, day=ix[j], FT=res, S=(h[j] - l[j]) / atr[j], CLV=(c[j] - l[j]) / (h[j] - l[j]), X=(c[j] - hh[j]) / atr[j], BASE=(hh[j] - ll[j]) / atr[j], RVOL=v[j] / vm[j] if vm[j] > 0 else np.nan, AVWAP=(c[j] - vw) / atr[j], H1_POS=m1.h1p.values[j], H1_T=m1.h1t.values[j], H2_POS=m2.h2p.values[j], RS=ret20[j] - b[j]))
    return out
def auc(y, p):
    from scipy.stats import rankdata; r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1; return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def analyze(E, name, tf):
    n0 = len(E)
    if n0 < 50: print(f'\n===== {name}: only {n0} events, skipped'); return
    E = E[E.FT.notna()].copy(); y = E.day.dt.year
    if tf == 'D': E['era'] = R.eraof(E.day); trn = '2019-21'; per = (('train', E.era == trn), ('test', E.era != trn), ('22-23', E.era == '2022-23'), ('24-26', E.era == '2024-26'))
    else: E['era'] = y.map(lambda z: '2024' if z <= 2024 else str(z)); trn = '2024'; per = (('train24', E.era == '2024'), ('test25+', E.era != '2024'), ('2025', E.era == '2025'), ('2026', E.era == '2026'))
    E['m'] = E.day.dt.to_period('M'); F = ['S', 'CLV', 'X', 'BASE', 'RVOL', 'AVWAP', 'H1_POS', 'H1_T', 'H2_POS'] + (['RS'] if tf == 'D' else [])
    print(f'\n===== {name}: {n0} events, {len(E)} resolved; P(FT) {E.FT.mean()*100:.1f}% (null ~33%); by era ' + str({k: f'{v*100:.0f}% n{int((E.era==k).sum())}' for k, v in E.groupby('era').FT.mean().items()}))
    for f in F:
        G = E.dropna(subset=[f]).copy()
        if len(G) < 120: print(f'  {f:<7} n/a ({len(G)})'); continue
        G['q'] = pd.qcut(G[f].rank(method='first'), 3, labels=False); out = f'  {f:<7} P(FT) lo/mid/hi {G[G.q==0].FT.mean()*100:4.1f}/{G[G.q==1].FT.mean()*100:4.1f}/{G[G.q==2].FT.mean()*100:4.1f}%'; rr = {}
        for p, sel in per:
            g = G[sel & G.q.isin([0, 2])]
            if len(g) < 40 or g.q.nunique() < 2: continue
            fi = sm.OLS(g.FT, sm.add_constant((g.q == 2).astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.m)[0]}); rr[p] = (fi.params.iloc[1] * 100, fi.tvalues.iloc[1]); out += f' | {p} {rr[p][0]:+5.1f}pp t{rr[p][1]:+4.1f}'
        print(out); te = rr.get(per[1][0])
        if te and abs(te[1]) >= 2.8 and all(p[0] in rr and np.sign(rr[p[0]][0]) == np.sign(te[0]) for p in per if p[0] != per[1][0]): print(f'   >> ADMIT {f} {"high" if te[0] > 0 else "low"} better: test t {te[1]:+.1f}')
    cols = [f for f in F if f != 'RS' or tf == 'D']; A = E.dropna(subset=cols); tr = A[A.era == trn]; te = A[A.era != trn]
    if len(tr) > 100 and len(te) > 100:
        def fit(cs):
            mu = tr[cs].mean(); sd = tr[cs].std(); m = sm.Logit(tr.FT, sm.add_constant((tr[cs] - mu) / sd)).fit(disp=0); return auc(te.FT.values, np.asarray(m.predict(sm.add_constant((te[cs] - mu) / sd, has_constant='add')))), m
        a1, _ = fit(['S', 'CLV']); a2, m2 = fit(cols); print(f'  logistic train({trn}) n{len(tr)} -> test n{len(te)} AUC: strength-only {a1:.3f} | all {a2:.3f}'); print('  std coefs: ' + ' '.join(f'{k}:{v:+.2f}' for k, v in m2.params.items() if k != 'const'))
    else: print(f'  logistic skipped (train {len(tr)}, test {len(te)})')
# daily
tks = sorted(pd.read_parquet(R.S + 'b302.parquet').tk.unique()); spy = bench('SPY'); iwm = bench('IWM'); L = []
for t in tks:
    try: L += events(t, R.daily_large(t), 'D', spy, False)
    except Exception: pass
analyze(pd.DataFrame(L), 'LARGE daily', 'D')
W = pickle.load(open(SC + 'ext/wide_daily_ohlcv.pkl', 'rb')); S_ = []
for t, d in W.items():
    try:
        if 'volume' in [x.lower() for x in d.columns]: S_ += events(t, d, 'D', iwm, True)
    except Exception: pass
analyze(pd.DataFrame(S_), 'SMALL daily', 'D')
# intraday small
H = pickle.load(open(SC + 'ext/lowpx_1h_3y.pkl', 'rb')); S1 = []; S4 = []
for t, d in H.items():
    try: S1 += events(t, d, '1h', None, True); S4 += events(t, rs4h(clean(d)), '4h', None, True)
    except Exception as e: pass
analyze(pd.DataFrame(S1), 'SMALL 1h (price<5)', '1h'); analyze(pd.DataFrame(S4), 'SMALL 4h (price<5)', '4h')
# intraday large (yfinance 730d)
try:
    X = yf.download(tks, period='730d', interval='1h', group_by='ticker', progress=False, auto_adjust=True); L1 = []; L4 = []
    for t in tks:
        try:
            d = X[t].dropna(how='all'); L1 += events(t, d, '1h', None, False); L4 += events(t, rs4h(clean(d)), '4h', None, False)
        except Exception: pass
    analyze(pd.DataFrame(L1), 'LARGE 1h (730d)', '1h'); analyze(pd.DataFrame(L4), 'LARGE 4h (730d)', '4h')
except Exception as e: print('large intraday download failed', str(e)[:150])
