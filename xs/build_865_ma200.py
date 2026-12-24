"""865: 200 MA state at each vector flip (stock books) (IDEOLOGY 865)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
D6 = pd.read_pickle(S + 'daily660.pkl'); D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl'); ALL = {**D7, **FR}
KEEP = set(map(tuple, pd.read_pickle('/home/claude/data833/r853.pkl')[['book', 'tf', 'tk', 't']].astype({'t': 'datetime64[ns]'}).values.tolist()))
def dn(z):
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].dropna(); z.index = pd.to_datetime(z.index); return z.sort_index()
def sm(q):
    reg, lv, atr, _ = EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q)))); return np.asarray(reg), np.asarray(atr, float)
def cat(c, ma, i):
    if not ma[i] == ma[i]: return None, np.nan
    if c[i] <= ma[i]: return 'BELOW', np.nan
    up = np.where((c[1:i + 1] > ma[1:i + 1]) & (c[:i] <= ma[:i]))[0]
    k = up[-1] + 1 if len(up) else -999
    return ('DOUBLE' if i - k <= 2 else 'ABOVE'), i - k
ROWS = []
def run(book, tf, tk, q, z):
    reg, atr = sm(q); c = q.close.values.astype(float); sma = pd.Series(c).rolling(200).mean().values; ema = pd.Series(c).ewm(span=200, adjust=False).mean().values.copy()
    ema[:200] = np.nan; zc = z.close; dsma = zc.rolling(200).mean(); dab = (zc > dsma); dx = dab & ~dab.shift(1, fill_value=False); dx5 = dx.astype(float).rolling(5).max().fillna(0).astype(bool)
    zi = z.index.normalize(); day = q.index.normalize()
    for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
        t = q.index[i]
        if (book, tf, tk, t) not in KEEP: continue
        nx = np.where(reg[i + 1:] != 1)[0]
        if not len(nx): continue
        j = i + 1 + nx[0]; cs, age = cat(c, sma, i); ce, _ = cat(c, ema, i)
        row = dict(book=book, tf=tf, tk=tk, t=t, MA=cs, MA_AGE=age, MAE=ce, MA_DIST=(c[i] - sma[i]) / atr[i] if atr[i] > 0 else np.nan)
        dj = zi.searchsorted(day[i], 'left') - 1
        if dj >= 200: row['D_ABOVE'] = bool(dab.iat[dj]); row['D_X5'] = bool(dx5.iat[dj])
        if cs == 'BELOW':
            m = np.where((c[i + 1:j] > sma[i + 1:j]) & (c[i:j - 1] <= sma[i:j - 1]))[0]
            row['MAENT'] = c[j] / c[i + 1 + m[0]] - 1 if len(m) else np.nan
        ROWS.append(row)
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk not in D6: continue
    x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]; z = dn(D6[tk])
    run('lc', '15m', tk, EM.resample(b, '15m', 'pre'), z); run('lc', '1h', tk, EM.resample(b, '1h', 'pre'), z)
Hh = pickle.load(open('/home/claude/data833/h1.pkl', 'rb'))
for tk, b in Hh.items():
    if b is None or len(b) < 200 or tk not in ALL: continue
    b = b.copy(); b.index = pd.to_datetime(b.index); b.index = b.index.tz_localize(None) if b.index.tz is not None else b.index; z = dn(ALL[tk])
    run('sc', '1h', tk, EM.resample(b, '1h', 'rth'), z); run('sc', '4h', tk, EM.resample(b, '4h', 'rth'), z)
R = pd.DataFrame(ROWS); R.to_pickle('/home/claude/data833/r865_ma.pkl'); print(R.groupby(['book', 'tf']).MA.value_counts(normalize=True).round(3).unstack())
