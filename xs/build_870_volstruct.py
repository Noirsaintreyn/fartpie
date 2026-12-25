"""870: intraday volatility structure + own IV at each flip (IDEOLOGY 870)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main')
import expmove as EM
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
D6 = pd.read_pickle(S + 'daily660.pkl'); D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl'); ALL = {**D7, **FR}
KEEP = pd.read_pickle('/home/claude/data833/r853.pkl')[['book', 'tf', 'tk', 't']]; KEEP['t'] = pd.to_datetime(KEEP.t)
LEN = {'15m': pd.Timedelta('15min'), '1h': pd.Timedelta('1h'), '4h': pd.Timedelta('4h')}
def dn(z):
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].dropna(); z.index = pd.to_datetime(z.index); return z.sort_index()
IV = {}
for f in glob.glob('/home/claude/wt_main/live_data/gex/*.csv'):
    tk = f.split('/')[-1][:-4]; x = pd.read_csv(f, parse_dates=['date']).set_index('date'); IV[tk] = x.atm_iv.where(x.atm_iv > 0)
def feats(f, step, tau, nS, nL, nU, ahead):
    """f: RTH intraday bars (bar-start index). Returns per-bar arrays of the structure inputs, valid at each bar's close."""
    day = f.index.normalize(); first = np.r_[True, day[1:] != day[:-1]]
    r = np.log(f.close.values / np.where(first, f.open.values, np.r_[np.nan, f.close.values[:-1]]))
    slot = ((f.index - day - pd.Timedelta('9h30min')) / pd.Timedelta(minutes=step)).astype(int).values
    P = pd.DataFrame({'day': day, 'slot': slot, 'a': np.abs(r)}); piv = P.pivot_table(index='day', columns='slot', values='a', aggfunc='mean'); piv = piv.reindex(columns=range(int(390 / step) + 1))
    prof = piv.rolling(20, min_periods=10).mean().shift(1)                                    # trailing 20 days, excluding today
    sig = prof.stack().rename('s').reset_index(); sig.columns = ['day', 'slot', 's']
    sg = P.merge(sig, on=['day', 'slot'], how='left').s.values * 1.25; z = r / sg
    big = np.abs(z) > 2.5; bigu = z > 2.5; dec = np.exp(-1 / tau); H, HU = np.zeros(len(r)), np.zeros(len(r)); h = hu = 0.0
    for i in range(len(r)):
        h = h * dec + (1.0 if big[i] else 0.0); hu = hu * dec + (1.0 if bigu[i] else 0.0); H[i], HU[i] = h, hu
    z2 = pd.Series(np.where(np.isfinite(z), z ** 2, np.nan)); SQZ = (z2.rolling(nS, min_periods=nS // 2).mean() / z2.rolling(nL, min_periods=nL // 2).mean()).values
    r2 = pd.Series(r ** 2); up = pd.Series(np.where(r > 0, r ** 2, 0.0)); USV = (up.rolling(nU).sum() / r2.rolling(nU).sum()).values
    bp = pd.Series(np.where(first, 0.0, np.abs(r) * np.abs(np.r_[np.nan, r[:-1]]))); nper = int(round(390 / step))
    RV2, BV2 = r2.rolling(2 * nper, min_periods=nper).sum(), (np.pi / 2) * bp.rolling(2 * nper, min_periods=nper).sum(); JSH = ((RV2 - BV2).clip(lower=0) / RV2).values
    profm = prof.reindex(day); pv = profm.values; VA = np.full(len(r), np.nan)
    for i in range(len(r)):
        s = slot[i]; row = pv[i]
        if not np.isfinite(row).any(): continue
        a_ = row[s + 1:s + 1 + ahead]; b_ = row[max(0, s - ahead + 1):s + 1]; a_, b_ = a_[np.isfinite(a_)], b_[np.isfinite(b_)]
        VA[i] = a_.mean() / b_.mean() if len(a_) and len(b_) and b_.mean() > 0 else np.nan
    dv = pd.Series(r2.values, index=day).groupby(level=0).sum() ** .5; VOVd = (dv.rolling(20).std() / dv.rolling(20).mean()).shift(1)
    end = np.minimum((f.index + pd.Timedelta(minutes=step)).values, (day + pd.Timedelta('16h')).values)
    return pd.DataFrame({'HAWK': H, 'HAWK_UP': HU, 'JSH': JSH, 'SQZ': SQZ, 'USV': USV, 'VAHEAD': VA, 'VOV': VOVd.reindex(day).values}, index=pd.DatetimeIndex(end))
def daily_feats(z, tk):
    o, c = z.open, z.close; on = np.log(o / c.shift(1)) ** 2; idr = np.log(c / o) ** 2; ONS = (on.rolling(20).sum() / (on.rolling(20).sum() + idr.rolling(20).sum())).shift(1)
    out = pd.DataFrame({'ONS': ONS})
    if tk in IV:
        iv = IV[tk].reindex(z.index).ffill(limit=3); rv20 = np.log(c / c.shift(1)).rolling(20).std() * np.sqrt(252)
        out['IV'] = iv.shift(1); out['IVRV'] = (iv / rv20).shift(1); out['IVCH5'] = np.log(iv / iv.shift(5)).shift(1); out['IVZ'] = ((iv - iv.rolling(252).mean()) / iv.rolling(252).std()).shift(1)
    return out
ROWS = []
def attach(book, tf, tk, F, Dd):
    K = KEEP[(KEEP.book == book) & (KEEP.tf == tf) & (KEEP.tk == tk)]
    if not len(K): return
    end = K.t + LEN[tf]; end = pd.Series(np.minimum(end.values, (K.t.dt.normalize() + pd.Timedelta('16h')).values), index=K.index)
    j = F.index.searchsorted(end.values, 'right') - 1; ok = j >= 0
    X = F.iloc[np.clip(j, 0, None)].reset_index(drop=True); X.loc[~ok, :] = np.nan
    dd = Dd.reindex(K.t.dt.normalize().values).reset_index(drop=True)
    ROWS.append(pd.concat([K.reset_index(drop=True), X, dd], axis=1))
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk not in D6: continue
    x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]
    rth = b[(b.index.time >= pd.Timestamp('09:30').time()) & (b.index.time < pd.Timestamp('16:00').time())]
    F = feats(rth, 15, 8, 8, 80, 26, 4); Dd = daily_feats(dn(D6[tk]), tk)
    attach('lc', '15m', tk, F, Dd); attach('lc', '1h', tk, F, Dd)
Hh = pickle.load(open('/home/claude/data833/h1.pkl', 'rb'))
for tk, b in Hh.items():
    if b is None or len(b) < 200 or tk not in ALL: continue
    b = b.copy(); b.index = pd.to_datetime(b.index); b.index = b.index.tz_localize(None) if b.index.tz is not None else b.index
    q1 = EM.resample(b, '1h', 'rth'); F = feats(q1, 60, 3, 4, 40, 7, 2); Dd = daily_feats(dn(ALL[tk]), tk)
    attach('sc', '1h', tk, F, Dd); attach('sc', '4h', tk, F, Dd)
V = pd.concat(ROWS, ignore_index=True); V.to_pickle('/home/claude/data833/r870_vol.pkl')
print(V.groupby(['book', 'tf']).size()); print(V.groupby(['book', 'tf'])[['HAWK', 'JSH', 'SQZ', 'USV', 'VAHEAD', 'VOV', 'ONS', 'IV']].mean().round(3))
