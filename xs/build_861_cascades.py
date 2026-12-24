"""861: next-timeframe triggers and cascades per flip, incl. 30m / 45m steps for large-cap 15m flips (IDEOLOGY 861)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); sys.path.insert(0, '/home/claude/wt_main/xs')
import expmove as EM
from vector_core import BREAK_ATR
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
D6 = pd.read_pickle(S + 'daily660.pkl'); D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl'); ALL = {**D7, **FR}
KEEP = set(map(tuple, pd.read_pickle('/home/claude/data833/r853.pkl')[['book', 'tf', 'tk', 't']].astype({'t': 'datetime64[ns]'}).values.tolist()))
LEN = {'15m': pd.Timedelta('15min'), '30m': pd.Timedelta('30min'), '45m': pd.Timedelta('45min'), '1h': pd.Timedelta('1h'), '4h': pd.Timedelta('4h'), 'D': pd.Timedelta('16h')}
def dn(z):
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].dropna(); z.index = pd.to_datetime(z.index); return z.sort_index()
def sm(q):
    reg, lv, atr, _ = EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q)))); return np.asarray(reg), np.asarray(lv, float), np.asarray(atr, float)
def ends(q, tf):
    st = q.index
    if tf == 'D': return (st.normalize() + pd.Timedelta('16h')).values
    return np.minimum((st + LEN[tf]).values, (st.normalize() + pd.Timedelta('16h')).values)
def rs_pre(b15, minutes):                       # 30m / 45m bars on the premarket+RTH session, bins anchored at 04:00
    b = EM.resample(b15, '15m', 'pre'); g = b.groupby([b.index.normalize(), pd.Grouper(freq=f'{minutes}min', origin='start_day', offset='4h')])
    r = g.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum')).dropna(subset=['close']); r.index = r.index.get_level_values(1); return r
ROWS = []
def run(book, tf, tk, q, nxs):
    reg, lv, atr = sm(q); h, c = q.high.values.astype(float), q.close.values.astype(float); e = ends(q, tf)
    P = {}
    for nm, (qq, ttf) in nxs.items():
        if qq is None or len(qq) < 60: continue
        rr, ll, aa = sm(qq); P[nm] = (rr, ll, aa, ends(qq, ttf))
    for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
        t = q.index[i]
        if (book, tf, tk, t) not in KEEP: continue
        nx = np.where(reg[i + 1:] != 1)[0]
        if not len(nx): continue
        j = i + 1 + nx[0]; hi = h[i + 1:j + 1].max(); row = dict(book=book, tf=tf, tk=tk, t=t)
        for nm, (rr, ll, aa, ee) in P.items():
            k = np.searchsorted(ee, e[i], 'right') - 1
            if k < 1 or not aa[k] > 0: continue
            trig = ll[k] + BREAK_ATR * aa[k] if rr[k] != 1 else np.nan
            kj = np.searchsorted(ee, e[j], 'right') - 1
            row[f'{nm}_AL'] = rr[k] == 1; row[f'{nm}_TRIG'] = trig / c[i] - 1 if rr[k] != 1 else np.nan; row[f'{nm}_ATRP'] = aa[k] / c[i]
            row[f'{nm}_CASC'] = bool(rr[k] == 1 or (kj > k and (rr[k + 1:kj + 1] == 1).any()))
            row[f'{nm}_TGT'] = np.log(hi / max(trig if rr[k] != 1 else c[i], c[i]))
        ROWS.append(row)
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk not in D6: continue
    x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]
    q15, q1, q4 = EM.resample(b, '15m', 'pre'), EM.resample(b, '1h', 'pre'), EM.resample(b, '4h', 'rth')
    run('lc', '15m', tk, q15, {'N30': (rs_pre(b, 30), '30m'), 'N45': (rs_pre(b, 45), '45m'), 'N1h': (q1, '1h')}); run('lc', '1h', tk, q1, {'N4h': (q4, '4h')})
Hh = pickle.load(open('/home/claude/data833/h1.pkl', 'rb'))
for tk, b in Hh.items():
    if b is None or len(b) < 200 or tk not in ALL: continue
    b = b.copy(); b.index = pd.to_datetime(b.index); b.index = b.index.tz_localize(None) if b.index.tz is not None else b.index; z = dn(ALL[tk])
    q1, q4 = EM.resample(b, '1h', 'rth'), EM.resample(b, '4h', 'rth')
    run('sc', '1h', tk, q1, {'N4h': (q4, '4h')}); run('sc', '4h', tk, q4, {'ND': (z, 'D')})
C = pd.DataFrame(ROWS); C.to_pickle('/home/claude/data833/r861_casc.pkl'); print(C.groupby(['book', 'tf']).size())
for (bk, tf), g in C.groupby(['book', 'tf']):
    for nm in [c[:-5] for c in g.columns if c.endswith('_CASC') and g[c].notna().any()]:
        na = g[g[f'{nm}_AL'] == False]; print(bk, tf, nm, f"already bull {g[f'{nm}_AL'].mean():.0%} | not bull: cascade {na[f'{nm}_CASC'].mean():.0%}, trigger median {na[f'{nm}_TRIG'].median():+.2%}, travel past trigger median {na[f'{nm}_TGT'].median():+.2%}")
