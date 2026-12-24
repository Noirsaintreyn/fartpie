"""868b: macro-sensitivity grade per stock / sector ETF (IDEOLOGY 868b)."""
import sys, json, pickle, numpy as np, pandas as pd, yfinance as yf, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from scipy.stats import spearmanr
D = '/home/claude/data867/'
def fred(s):
    x = pd.read_csv(D + f'fred_{s}.csv'); x.columns = ['date', s]; x['date'] = pd.to_datetime(x.date); x[s] = pd.to_numeric(x[s], errors='coerce'); return x.set_index('date')[s].dropna()
B = pd.read_pickle(D + 'bits868.pkl'); idx = B.index
Y = yf.download(['SPY', 'XLK', 'XLF', 'XLE', 'XLV', 'XLY', 'XLP', 'XLI', 'XLB', 'XLU', 'XLRE', 'XLC'], start='2014-01-01', auto_adjust=True, progress=False)['Close'].reindex(idx)
FX = pd.DataFrame({'rate': fred('DGS10').reindex(idx).ffill().diff(), 'oil': np.log(fred('DCOILWTICO').clip(lower=1)).reindex(idx).ffill().diff(), 'be': fred('T5YIE').reindex(idx).ffill().diff(),
                   'usd': np.log(fred('DTWEXBGS')).reindex(idx).ffill().diff()})
F21 = FX.rolling(21).sum(); spyr = Y.SPY.pct_change()
GICS = {'Information Technology': 'XLK', 'Financials': 'XLF', 'Energy': 'XLE', 'Health Care': 'XLV', 'Consumer Discretionary': 'XLY', 'Consumer Staples': 'XLP', 'Industrials': 'XLI',
        'Materials': 'XLB', 'Utilities': 'XLU', 'Real Estate': 'XLRE', 'Communication Services': 'XLC'}
sec = {k: GICS.get(v) for k, v in json.load(open('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/sectors667.json')).items()}
S6 = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
DAILY = {**pd.read_pickle('/home/claude/data772/daily.pkl'), **pd.read_pickle('/home/claude/data808/fresh809.pkl'), **pd.read_pickle(S6 + 'daily660.pkl')}
def ex_ret(c): return c.reindex(idx).pct_change() - spyr
_cache = {}
def xr(name):
    if name not in _cache:
        if name in Y: _cache[name] = ex_ret(Y[name])
        else:
            z = DAILY.get(name)
            if z is None: _cache[name] = None
            else: z = z.rename(columns=str.lower); z.index = pd.to_datetime(z.index); c = z['close']; _cache[name] = ex_ret(c[~c.index.duplicated()])
    return _cache[name]
_beta = {}
def beta(name, m):
    key = (name, m)
    if key not in _beta:
        r = xr(name); _beta[key] = None
        if r is not None:
            w = idx[idx < m][-252:]; X = FX.reindex(w); y = r.reindex(w); ok = X.notna().all(1) & y.notna()
            if ok.sum() >= 150: _beta[key] = np.linalg.lstsq(np.c_[np.ones(ok.sum()), X[ok].values], y[ok].values, rcond=None)[0][1:]
    return _beta[key]
prevday = lambda t: idx[idx.searchsorted(pd.Timestamp(t).normalize(), 'left') - 1]
OUT = pickle.load(open(D + 'grades868.pkl', 'rb'))
for k, F in OUT.items():
    if F.U.notna().sum() < 300: continue
    F = F[F.U.notna()].copy(); val = 'ret' if k == 'book' else 'net'; F['yr'] = F.t.dt.year; mb, me_ = [], []
    for t, tk, s_ in zip(F.t, F.tk, F.sec):
        m = t.to_period('M').to_timestamp(); d = prevday(t); f = F21.loc[d].values
        b = beta(tk, m); mb.append(float(b @ f) if b is not None and np.isfinite(f).all() else np.nan)
        be = beta(s_, m) if isinstance(s_, str) else None; me_.append(float(be @ f) if be is not None and np.isfinite(f).all() else np.nan)
    F['MB_STOCK'], F['MB_SECTOR'] = mb, me_; OUT[k] = F
    print(f"\n== {F.name.iloc[0]}: {len(F):,} trades")
    for g in ('U', 'MB_STOCK', 'MB_SECTOR'):
        x = F[F[g].notna()]; yrs = sorted(x.yr.unique()); rh = [spearmanr(x[x.yr == y][g], x[x.yr == y][val])[0] for y in yrs]
        x = x.assign(q=x.groupby('yr')[g].transform(lambda s: pd.qcut(s.rank(method='first'), 3, labels=False)))
        top, bot = x[x.q == 2].groupby('yr')[val].mean(), x[x.q == 0].groupby('yr')[val].mean()
        print(f"   {g:10s} rho {spearmanr(x[g], x[val])[0]:+.3f} (positive {sum(r > 0 for r in rh)}/{len(rh)} yrs) | top third {x[x.q == 2][val].mean():+.2%} vs bottom {x[x.q == 0][val].mean():+.2%}, top > bottom {sum(top.get(y, -9) > bot.get(y, 9) for y in yrs)}/{len(yrs)}")
    if k == 'book':
        src = open('xs/report_851_book.py').read(); C = F.copy(); C['entry'] = C.t
        ns = {'C': C, 'bd': pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())}
        exec("import numpy as np, pandas as pd\nfrom report_740_afml_lc import verdict, ec, E3\nfrom report_718_intraday_learner import mstats\n" + src[src.index('def book('):src.index('def fmt(')] + src[src.index('def fmt('):src.index('CONF = ')], ns)
        book, fmt, verdict = ns['book'], ns['fmt'], ns['verdict']; base, n0 = book(C); print(fmt('base', base, n0))
        exec(open('xs/report_868_grades.py').read().split('def trail_pct')[1].split('for k, F in OUT.items()')[0].join(['def trail_pct', '']), ns)
        for g in ('MB_STOCK', 'MB_SECTOR'):
            p = ns['trail_pct'](C, g); r, n = book(C[~(p < 1 / 3)]); ok, ne, pv = verdict(r, base, ns['bd']); print(fmt(f'skip bottom-third {g}', r, n) + f" | eras {ne}/3 P {pv:.0%} -> {'PASS' if ok else 'fail'}")
