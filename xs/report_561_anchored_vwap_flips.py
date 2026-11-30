"""Nov 30 2026 (Rey): does pairing vector flips with ANNUAL or QUARTERLY anchored VWAP +-k sigma bands work? (rejection then flip, flip and VWAP cross together, where the flip sits vs the bands.) NQ and stocks.
Anchored VWAP: start of calendar year (Y) / calendar quarter (Q), typical price (H+L+C)/3 x volume, cumulative; sigma = volume-weighted std of typical price around VWAP (TradingView anchored-VWAP band definition). Needs >= 10 sessions after the anchor.
Books: NQ 15m vector flips (reg.pkl; trade = next open to next opposite flip, NQ points, both sides); large-cap flips (b302, 12,360, long only, ret); sub-$5 daily flips (flip_history, long only, r50 / winsorized r). Stocks use DAILY bars and only information up to the prior session.
Declared patterns (flip direction = side; long uses lower bands, short mirrors):
 R2/R3  rejection then flip: in the K prior bars (NQ K=16 x 15m, stocks K=5 sessions) a bar's low reached VWAP -k sigma (k=2,3) AND that bar closed back above the band; then the flip.
 X      cross together: price crossed VWAP in the flip direction within the last L bars (NQ L=4 incl. flip bar, stocks L=3 sessions).
 Z      zone descriptive: signed distance of flip close from VWAP in sigma (positive = same side as the trade) in bins <-2, -2..-1, -1..0, 0..1, 1..2, >2 (so 'long flip at z<-2' = long at the lower band).
Primary (declared) tests: R3 and X, anchors Y and Q, 3 books = 12; Bonferroni alpha .004 (|t|>=2.9). R2 and Z bins are descriptive (reported, not admitted on their own).
Statistic: tag ON minus tag OFF among flips where VWAP is available (same eligible set), OLS with date-clustered SE (same-day flips are correlated). Eras: train 2019-21 | test 2018+2022-26 (NQ; 2017 dropped, partial year) / 2022+ (stocks, data from 2019) and 2022-23 | 2024-26.
Admit only if |t|>=2.9 in test AND same sign in train AND same sign in both 2022-23 and 2024-26."""
import glob, os, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
MINB_NQ, MINB_ST = 10 * 92, 10   # 10 sessions of 15m ETH bars (~92/session), 10 daily sessions
def avwap(df, anchor, minb):
    """df: index datetime, columns high low close volume. returns vwap, sd (NaN until minb bars into the anchor)."""
    tp = ((df.high + df.low + df.close) / 3).values; v = df.volume.values.astype(float); idx = df.index
    key = (idx.year * 10 + (0 if anchor == 'Y' else (idx.quarter))).values if anchor == 'Q' else idx.year.values
    key = (idx.year * 10 + idx.quarter).values if anchor == 'Q' else idx.year.values
    vw = np.full(len(df), np.nan); sd = np.full(len(df), np.nan); st = 0
    while st < len(df):
        en = st
        while en < len(df) and key[en] == key[st]: en += 1
        cv = np.cumsum(v[st:en]); cpv = np.cumsum(tp[st:en] * v[st:en]); cp2 = np.cumsum(tp[st:en] ** 2 * v[st:en])
        with np.errstate(all='ignore'): m = cpv / cv; var = cp2 / cv - m ** 2
        sdv = np.sqrt(np.clip(var, 0, None)); ok = (np.arange(en - st) >= minb) & (cv > 0) & (sdv > 0)
        vw[st:en] = np.where(ok, m, np.nan); sd[st:en] = np.where(ok, sdv, np.nan); st = en
    return vw, sd
def patterns(low, high, close, vw, sd, j, side, K, L, with_flip_bar):
    """tags for a flip known at bar j (inclusive). with_flip_bar: window includes bar j (NQ); else bars <= j are prior sessions (stocks)."""
    out = {}
    if np.isnan(vw[j]) or np.isnan(sd[j]): return None
    a = max(j - K + (1 if with_flip_bar else 1), 1); lo_i = j - K if with_flip_bar else j - K + 1
    lo_i = max(lo_i, 1); hi_i = j - 1 if with_flip_bar else j   # rejection bars strictly before the flip bar (NQ) / any prior session (stocks)
    ww = np.arange(lo_i, hi_i + 1)
    for k in (2, 3):
        if side == 1: bnd = vw[ww] - k * sd[ww]; hit = (low[ww] <= bnd) & (close[ww] > bnd)
        else: bnd = vw[ww] + k * sd[ww]; hit = (high[ww] >= bnd) & (close[ww] < bnd)
        out[f'R{k}'] = bool(np.nan_to_num(hit).any())
    ww = np.arange(max(j - L + 1, 1), j + 1)
    if side == 1: cr = (close[ww - 1] < vw[ww - 1]) & (close[ww] >= vw[ww])
    else: cr = (close[ww - 1] > vw[ww - 1]) & (close[ww] <= vw[ww])
    out['X'] = bool(np.nan_to_num(cr).any())
    out['z'] = side * (close[j] - vw[j]) / sd[j]; return out
def eraof(d):
    y = pd.to_datetime(d).dt.year; return np.select([y <= 2018, y <= 2021, y <= 2023], ['2018', '2019-21', '2022-23'], '2024-26')
def cell(D, mask, y):
    res = {}
    for nm, sel in (('train 2019-21', D.era == '2019-21'), ('test', D.era != '2019-21'), ('2022-23', D.era == '2022-23'), ('2024-26', D.era == '2024-26')):
        g = D[sel & D.elig]; m = mask[g.index]
        if m.sum() < 12 or (~m).sum() < 12: res[nm] = None; continue
        X = sm.add_constant(m.astype(float)); f = sm.OLS(g[y], X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.day)[0]})
        res[nm] = (int(m.sum()), g[y][m].mean(), g[y][~m].mean(), f.params.iloc[1], f.tvalues.iloc[1])
    return res
def show(name, D, y, unit, tagcols):
    print(f'\n===== {name}  (outcome {y}, {unit}); eligible flips {D.elig.sum()} of {len(D)}')
    for anc in ('Y', 'Q'):
        print(f'  -- anchor {anc}')
        for pat in ('R3', 'R2', 'X'):
            for sd_, snm in ((None, 'all'), (1, 'long'), (-1, 'short')):
                if sd_ is not None and 'side' not in D: continue
                m = D[f'{pat}_{anc}'].fillna(False).astype(bool)
                if sd_ is not None: m = m & (D.side == sd_)
                r = cell(D, m, y); s = f'   {pat:<3} {snm:<5} '
                for k_, v in r.items(): s += f'| {k_}: ' + ('n/a' if v is None else f'n{v[0]:4d} on {v[1]:+.3f} off {v[2]:+.3f} d {v[3]:+.3f} t{v[4]:+.1f} ') + ' '
                print(s)
        z = D[f'z_{anc}']; bins = [-99, -2, -1, 0, 1, 2, 99]; lab = ['<-2', '-2..-1', '-1..0', '0..1', '1..2', '>2']
        for b, l in zip(zip(bins[:-1], bins[1:]), lab):
            m = (z > b[0]) & (z <= b[1]); r = cell(D, m, y); s = f'   Z {l:<7}'
            for k_, v in r.items(): s += f'| {k_}: ' + ('n/a' if v is None else f'n{v[0]:4d} on {v[1]:+.3f} off {v[2]:+.3f} d {v[3]:+.3f} t{v[4]:+.1f} ') + ' '
            print(s)
# ---------------- NQ
def nq_book():
    d = pd.read_csv('/home/claude/nqdrive/NQ_1m_ETH.csv', parse_dates=['timestamp']).set_index('timestamp'); d = d[d.index >= '2017-06-01']
    b = d.resample('15min').agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum')).dropna()
    G = pd.read_pickle('/tmp/cyc/reg.pkl').set_index('t'); b = b.join(G.reg, how='inner'); reg = b.reg.values; op = b.open.values; cl = b.close.values; hi = b.high.values; lo = b.low.values; idx = b.index
    chg = np.flatnonzero((reg[1:] != reg[:-1]) & (reg[1:] != 0) & (reg[:-1] != 0)) + 1
    VW = {a: avwap(b, a, MINB_NQ) for a in ('Y', 'Q')}; rows = []
    for n_, i in enumerate(chg):
        if n_ + 1 >= len(chg) or i + 2 >= len(b): continue
        e = i + 1; xx = chg[n_ + 1] + 1
        if xx >= len(b): continue
        side = int(reg[i]); r = dict(t=idx[i], side=side, pts=(op[xx] - op[e]) * side, day=idx[i].normalize())
        for a in ('Y', 'Q'):
            p = patterns(lo, hi, cl, VW[a][0], VW[a][1], i, side, 16, 4, True)
            if p is None: r[f'R3_{a}'] = r[f'R2_{a}'] = r[f'X_{a}'] = np.nan; r[f'z_{a}'] = np.nan
            else: r[f'R3_{a}'] = p['R3']; r[f'R2_{a}'] = p['R2']; r[f'X_{a}'] = p['X']; r[f'z_{a}'] = p['z']
        rows.append(r)
    D = pd.DataFrame(rows); D = D[D.t.dt.year >= 2018].reset_index(drop=True); D['era'] = eraof(D.t); D['elig'] = D.z_Y.notna() & D.z_Q.notna(); return D
# ---------------- stocks (daily bars)
def stock_book(D0, tkc, dcol, bars):
    VW = {}; rows = []
    for tk in D0[tkc].unique():
        q = bars(tk)
        if q is None or len(q) < 60: continue
        q = q[['high', 'low', 'close', 'volume']].dropna(); q = q[q.volume > 0]; VW[tk] = (q, {a: avwap(q, a, MINB_ST) for a in ('Y', 'Q')})
    for k_, r0 in D0.iterrows():
        v = VW.get(r0[tkc]); out = dict(ix=k_)
        if v is None: rows.append(out); continue
        q, vv = v; j = q.index.searchsorted(pd.Timestamp(r0[dcol])) - 1
        if j < 12: rows.append(out); continue
        for a in ('Y', 'Q'):
            p = patterns(q.low.values, q.high.values, q.close.values, vv[a][0], vv[a][1], j, 1, 5, 3, False)
            if p is None: out[f'R3_{a}'] = out[f'R2_{a}'] = out[f'X_{a}'] = out[f'z_{a}'] = np.nan
            else: out[f'R3_{a}'] = p['R3']; out[f'R2_{a}'] = p['R2']; out[f'X_{a}'] = p['X']; out[f'z_{a}'] = p['z']
        rows.append(out)
    T = pd.DataFrame(rows).set_index('ix'); D = D0.join(T); D['day'] = pd.to_datetime(D[dcol]).dt.normalize(); D['era'] = eraof(D[dcol]); D['elig'] = D.z_Y.notna() & D.z_Q.notna(); return D
def daily_large(tk):
    p = f'data/yahoo/daily_v/{tk}.parquet'
    if not os.path.exists(p): return None
    q = pd.read_parquet(p); q.columns = [c.lower() for c in q.columns]; q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) is not None else pd.to_datetime(q.index); return q.sort_index()
if __name__ == '__main__':
    N = nq_book(); show('NQ 15m vector flips, both sides', N, 'pts', 'NQ points per trade', None)
    B = pd.read_parquet(S + 'b302.parquet'); B['entry'] = pd.to_datetime(B.entry); B['d'] = B.entry.dt.normalize(); B = B[['tk', 'd', 'ret']].reset_index(drop=True)
    DL = stock_book(B, 'tk', 'd', daily_large); show('LARGE-cap flips (54 names), daily anchored VWAP, long only', DL, 'ret', 'return per flip', None)
    W = pickle.load(open(S + 'ext/wide_daily_ohlcv.pkl', 'rb')); F = pd.read_csv('flip_history.csv', parse_dates=['d']); F['rw'] = F.r.clip(F.r.quantile(.05), F.r.quantile(.95)); F['r50'] = (F.PEAK >= .5).astype(float)
    DS = stock_book(F[['tk', 'd', 'rw', 'r50']].reset_index(drop=True), 'tk', 'd', lambda tk: W.get(tk))
    show('SMALL sub-$5 daily flips, long only', DS, 'rw', 'winsorized r', None); show('SMALL sub-$5 daily flips, long only', DS, 'r50', 'share reaching +50%', None)
