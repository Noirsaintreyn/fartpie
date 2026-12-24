"""868: daily regime bits (the live overlay's six) and per-flip grades U / S / K / S-ETF / K-RET on a rolling 24-month lookback (IDEOLOGY 868)."""
import sys, json, pickle, numpy as np, pandas as pd, yfinance as yf, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
D = '/home/claude/data867/'
def fred(s):
    x = pd.read_csv(D + f'fred_{s}.csv'); x.columns = ['date', s]; x['date'] = pd.to_datetime(x.date); x[s] = pd.to_numeric(x[s], errors='coerce'); return x.set_index('date')[s].dropna()
Y = yf.download(['SPY', '^VIX', 'XLK', 'XLF', 'XLE', 'XLV', 'XLY', 'XLP', 'XLI', 'XLB', 'XLU', 'XLRE', 'XLC'], start='2014-01-01', auto_adjust=True, progress=False)
spy = Y.xs('SPY', axis=1, level=1).dropna(); idx = spy.index
reg = np.asarray(run_state_machine(spy[['Open', 'High', 'Low', 'Close']].rename(columns=str.lower).reset_index(drop=True).assign(datetime=np.arange(len(spy))))[0])
vix = Y['Close']['^VIX'].reindex(idx).ffill(); y2, y10, be5, wti = (fred(s).reindex(idx).ffill() for s in ('DGS2', 'DGS10', 'T5YIE', 'DCOILWTICO'))
rv = (y2.diff() * 100).rolling(20).std(); w = fred('WEI')
wk = pd.Series([w[w.index <= d - pd.Timedelta(days=6)].iloc[-1] - w[w.index <= d - pd.Timedelta(days=6)].iloc[-14] if (w.index <= d - pd.Timedelta(days=6)).sum() >= 14 else np.nan for d in idx], index=idx)
B = pd.DataFrame({'spybull': (reg == 1).astype(int), 'vixcalm': (vix <= vix.rolling(20).mean()).astype(int), 'ratevol': (rv > rv.rolling(252).median()).astype(int),
                  'discount': (spy.Close.pct_change().rolling(63).corr(y10.diff()) < 0).astype(int), 'growth_slow': (wk < 0).astype(int),
                  'inflrisk': ((be5 - be5.shift(63) > 0) & (wti - wti.shift(63) > 0)).astype(int)}, index=idx)
BITS = list(B.columns); B.to_pickle(D + 'bits868.pkl'); print('bits share on:', B[B.index >= '2019'].mean().round(2).to_dict())
prevday = lambda t: idx[idx.searchsorted(pd.Timestamp(t).normalize(), 'left') - 1]
GICS = {'Information Technology': 'XLK', 'Financials': 'XLF', 'Energy': 'XLE', 'Health Care': 'XLV', 'Consumer Discretionary': 'XLY', 'Consumer Staples': 'XLP', 'Industrials': 'XLI',
        'Materials': 'XLB', 'Utilities': 'XLU', 'Real Estate': 'XLRE', 'Communication Services': 'XLC'}
sec = {k: GICS.get(v) for k, v in json.load(open('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/sectors667.json')).items()}
S6 = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
DAILY = {**pd.read_pickle('/home/claude/data772/daily.pkl'), **pd.read_pickle('/home/claude/data808/fresh809.pkl'), **pd.read_pickle(S6 + 'daily660.pkl')}
spyr = spy.Close.pct_change()
def next_excess(px):                                                        # next-day excess over SPY, aligned to the day the bits are read
    r = px.reindex(idx).pct_change() - spyr; return r.shift(-1)
ETFX = {e: next_excess(Y['Close'][e]) for e in GICS.values()}
_kr = {}
def stock_x(tk):
    if tk not in _kr:
        z = DAILY.get(tk)
        if z is None: _kr[tk] = None
        else:
            z = z.rename(columns=str.lower); z.index = pd.to_datetime(z.index); c = z['close'] if 'close' in z else z.iloc[:, 3]; _kr[tk] = next_excess(c[~c.index.duplicated()])
    return _kr[tk]
def lifts(ret, bits_df, k=0, prior=None):
    """per bit: mean(ret | state) - mean(ret), shrunk toward `prior` (dict bit -> (lift0, lift1)) with weight k"""
    out = {}; n_all = len(ret); m = ret.mean() if n_all else 0.0
    for b in BITS:
        l = []
        for v in (0, 1):
            sel = bits_df[b].values == v; n = sel.sum(); raw = (ret[sel].mean() - m) if n else 0.0
            pr = prior[b][v] if prior else 0.0; l.append((n * raw + k * pr) / (n + k) if (n + k) else 0.0)
        out[b] = tuple(l)
    return out
def score(L, st): return sum(L[b][int(st[b])] for b in BITS)
def grade(F, tcol, vcol, name):
    F = F.copy().reset_index(drop=True); F['t'] = pd.to_datetime(F[tcol]); F['xt'] = pd.to_datetime(F.exit); F['sec'] = F.tk.map(sec)
    F = F.join(B.reindex([prevday(t) for t in F.t]).reset_index(drop=True))
    for g in ('U', 'S', 'K', 'S_ETF', 'K_RET'): F[g] = np.nan
    for m in pd.date_range(F.t.min().to_period('M').to_timestamp(), F.t.max(), freq='MS'):
        cur = F.index[(F.t >= m) & (F.t < m + pd.offsets.MonthBegin(1))]
        if not len(cur): continue
        tr = F[(F.xt < m) & (F.t >= m - pd.DateOffset(months=24))]
        if len(tr) < 300: continue
        LU = lifts(tr[vcol].values, tr); d0 = idx[idx < m]; win = d0[-504:]
        for i in cur:
            st = F.loc[i, BITS]; F.at[i, 'U'] = score(LU, st)
        for s_, g in F.loc[cur].groupby('sec'):
            ts = tr[tr.sec == s_]; LS = lifts(ts[vcol].values, ts, 30, LU)
            ex = ETFX[s_].reindex(win); okx = ex.notna(); LE = lifts(ex[okx].values, B.reindex(win)[okx]) if okx.sum() > 200 else None
            for i in g.index:
                st = F.loc[i, BITS]; F.at[i, 'S'] = score(LS, st)
                if LE: F.at[i, 'S_ETF'] = score(LE, st)
        for tk, g in F.loc[cur].groupby('tk'):
            s_ = g.sec.iloc[0]; ts = tr[tr.sec == s_] if isinstance(s_, str) else tr; LS = lifts(ts[vcol].values, ts, 30, LU) if isinstance(s_, str) else LU
            tk_ = tr[tr.tk == tk]; LK = lifts(tk_[vcol].values, tk_, 15, LS)
            ex = stock_x(tk); LR = None
            if ex is not None:
                ex = ex.reindex(win); okx = ex.notna()
                if okx.sum() > 200: LR = lifts(ex[okx].values, B.reindex(win)[okx])
            for i in g.index:
                st = F.loc[i, BITS]; F.at[i, 'K'] = score(LK, st)
                if LR: F.at[i, 'K_RET'] = score(LR, st)
    F['name'] = name; return F
OUT = {}
C = pd.read_pickle('/home/claude/data833/c851.pkl'); OUT['book'] = grade(C, 'entry', 'ret', 'large-cap book candidates')
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    Z = pickle.load(open(f'/home/claude/data833/r857_{book}_{tf}.pkl', 'rb')); Z = Z[Z.top]; OUT[f'{book}{tf}'] = grade(Z, 't', 'net', f'{book} {tf} top fifth')
pickle.dump(OUT, open('/home/claude/data867/grades868.pkl', 'wb'))
for k, F in OUT.items(): print(k, len(F), F[['U', 'S', 'K', 'S_ETF', 'K_RET']].notna().mean().round(2).to_dict())
