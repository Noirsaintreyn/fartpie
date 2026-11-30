"""Nov 30 2026 (Rey: "not only the 3 band, all bands"): report 561 extended to EVERY band. Same anchored VWAP (calendar year Y / quarter Q), same books, same flips, same date-clustered tag-ON-minus-OFF statistic.
Levels m in {-3,-2,-1,0,+1,+2,+3} sigma, signed so + = trade side (long: band = VWAP + m*sigma; short: band = VWAP - m*sigma), i.e. m=+1 is above VWAP for a long flip and below VWAP for a short flip.
Patterns at each level: R_m rejection then flip = in the K prior bars a bar reached the band from the trade side's far side and closed back on the trade side of it (long: low <= band < close; short mirrored), flip afterwards;
 X_m cross together = close crossed the band in the flip direction within the last L bars (incl. flip bar for NQ). K,L as 561 (NQ K=16 x 15m, L=4; stocks K=5, L=3 sessions, prior-session info only).
Declared trials: 2 patterns x 7 levels x 2 anchors x 3 books (NQ, large, small[winsorized r]) = 84 -> Bonferroni alpha .0006, admit only |t|>=3.4 in test AND same sign train AND same sign 2022-23 and 2024-26; ~4 cells expected |t|>=2 by chance.
NQ also reported by side (long/short) as descriptive. Eras as 561."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); import report_561_anchored_vwap_flips as R
LV = [-3, -2, -1, 0, 1, 2, 3]
def tags(low, high, close, vw, sd, j, side, K, L, with_flip):
    if np.isnan(vw[j]) or np.isnan(sd[j]): return None
    lo_i = max(j - K if with_flip else j - K + 1, 1); hi_i = j - 1 if with_flip else j; w = np.arange(lo_i, hi_i + 1); out = {}
    wx = np.arange(max(j - L + 1, 1), j + 1)
    for m in LV:
        b = vw[w] + side * m * sd[w]; bx = vw[wx] + side * m * sd[wx]; bx0 = vw[wx - 1] + side * m * sd[wx - 1]
        if side == 1: rj = (low[w] <= b) & (close[w] > b); cr = (close[wx - 1] < bx0) & (close[wx] >= bx)
        else: rj = (high[w] >= b) & (close[w] < b); cr = (close[wx - 1] > bx0) & (close[wx] <= bx)
        out[f'R{m}'] = bool(np.nan_to_num(rj).any()); out[f'X{m}'] = bool(np.nan_to_num(cr).any())
    return out
def nq():
    import pandas as pd
    d = pd.read_csv('/home/claude/nqdrive/NQ_1m_ETH.csv', parse_dates=['timestamp']).set_index('timestamp'); d = d[d.index >= '2017-06-01']
    b = d.resample('15min').agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum')).dropna()
    G = pd.read_pickle('/tmp/cyc/reg.pkl').set_index('t'); b = b.join(G.reg, how='inner'); reg = b.reg.values; op = b.open.values; cl = b.close.values; hi = b.high.values; lo = b.low.values; idx = b.index
    chg = np.flatnonzero((reg[1:] != reg[:-1]) & (reg[1:] != 0) & (reg[:-1] != 0)) + 1; VW = {a: R.avwap(b, a, R.MINB_NQ) for a in ('Y', 'Q')}; rows = []
    for n_, i in enumerate(chg):
        if n_ + 1 >= len(chg) or i + 2 >= len(b): continue
        e = i + 1; xx = chg[n_ + 1] + 1
        if xx >= len(b): continue
        side = int(reg[i]); r = dict(t=idx[i], side=side, pts=(op[xx] - op[e]) * side, day=idx[i].normalize()); ok = True
        for a in ('Y', 'Q'):
            p = tags(lo, hi, cl, VW[a][0], VW[a][1], i, side, 16, 4, True)
            if p is None: ok = False; break
            r.update({f'{k}_{a}': v for k, v in p.items()})
        if ok: rows.append(r)
    D = pd.DataFrame(rows); D = D[D.t.dt.year >= 2018].reset_index(drop=True); D['era'] = R.eraof(D.t); D['elig'] = True; return D
def stock(D0, tkc, dcol, bars):
    VW = {}; rows = {}
    for tk in D0[tkc].unique():
        q = bars(tk)
        if q is None or len(q) < 60: continue
        q = q[['high', 'low', 'close', 'volume']].dropna(); q = q[q.volume > 0]; VW[tk] = (q, {a: R.avwap(q, a, R.MINB_ST) for a in ('Y', 'Q')})
    for k_, r0 in D0.iterrows():
        v = VW.get(r0[tkc])
        if v is None: continue
        q, vv = v; j = q.index.searchsorted(pd.Timestamp(r0[dcol])) - 1
        if j < 12: continue
        out = {}; ok = True
        for a in ('Y', 'Q'):
            p = tags(q.low.values, q.high.values, q.close.values, vv[a][0], vv[a][1], j, 1, 5, 3, False)
            if p is None: ok = False; break
            out.update({f'{k}_{a}': x for k, x in p.items()})
        if ok: rows[k_] = out
    T = pd.DataFrame.from_dict(rows, orient='index'); D = D0.loc[T.index].join(T); D['day'] = pd.to_datetime(D[dcol]).dt.normalize(); D['era'] = R.eraof(D[dcol]); D['elig'] = True; return D
ALL = []
def table(name, D, y, sides=False):
    print(f'\n===== {name} (outcome {y}); eligible {len(D)}')
    for anc in ('Y', 'Q'):
        for pat in ('R', 'X'):
            print(f'  -- anchor {anc}, pattern {pat} (R = rejection then flip, X = cross together)')
            for m in LV:
                for sd_, snm in ([(None, 'all')] + ([(1, 'long'), (-1, 'short')] if sides else [])):
                    msk = D[f'{pat}{m}_{anc}'].astype(bool)
                    if sd_ is not None: msk = msk & (D.side == sd_)
                    res = R.cell(D, msk, y); s = f'   m={m:+d} {snm:<5}'
                    for k_, v in res.items(): s += f'| {k_[:7]:<7} ' + ('  n/a        ' if v is None else f'n{v[0]:5d} d{v[3]:+8.3f} t{v[4]:+5.1f} ') + ' '
                    print(s)
                    if sd_ is None: ALL.append((name + ' ' + y, anc, pat, m, res))
if __name__ == '__main__':
    N = nq(); table('NQ 15m flips', N, 'pts', sides=True)
    B = pd.read_parquet(R.S + 'b302.parquet'); B['entry'] = pd.to_datetime(B.entry); B['d'] = B.entry.dt.normalize(); B = B[['tk', 'd', 'ret']].reset_index(drop=True)
    DL = stock(B, 'tk', 'd', R.daily_large); table('LARGE-cap flips', DL, 'ret')
    W = pickle.load(open(R.S + 'ext/wide_daily_ohlcv.pkl', 'rb')); F = pd.read_csv('flip_history.csv', parse_dates=['d']); F['rw'] = F.r.clip(F.r.quantile(.05), F.r.quantile(.95))
    DS = stock(F[['tk', 'd', 'rw']].reset_index(drop=True), 'tk', 'd', lambda tk: W.get(tk)); table('SMALL sub-$5 flips', DS, 'rw')
    print('\n===== SCAN: all 84 pooled cells ranked by |t| in test (n_test>=12), with sign agreement')
    rows = []
    for nm, anc, pat, m, res in ALL:
        te, tr, a, b = res.get('test'), res.get('train 2019-21'), res.get('2022-23'), res.get('2024-26')
        if te is None: continue
        sg = lambda v: None if v is None else np.sign(v[3])
        rows.append((abs(te[4]), nm, anc, pat, m, te[0], te[3], te[4], None if tr is None else (tr[3], tr[4]), None if a is None else a[4], None if b is None else b[4],
                     'ADMIT' if abs(te[4]) >= 3.4 and tr is not None and sg(tr) == sg(te) and a is not None and sg(a) == sg(te) and b is not None and sg(b) == sg(te) else ''))
    rows.sort(key=lambda x: -x[0])
    for r in rows[:25]: print(f'  {r[1]:<28} {r[2]} {r[3]} m={r[4]:+d}: n_test {r[5]:5d} d {r[6]:+.3f} t_test {r[7]:+.1f} | train {"n/a" if r[8] is None else f"d {r[8][0]:+.3f} t {r[8][1]:+.1f}"} | 22-23 t {r[9]} | 24-26 t {r[10]} {r[11]}')
    print(f'  cells scanned (test n>=12): {len(rows)}; |t|>=2: {sum(1 for r in rows if r[0] >= 2)} (chance ~{0.05 * len(rows):.0f}); |t|>=3.4: {sum(1 for r in rows if r[0] >= 3.4)}; admitted: {sum(1 for r in rows if r[11])}')
