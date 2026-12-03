"""Report 614 (Dec 3 2026, Rey: 'define consolidation well, not just a 3 bar range'; context: chop-out then the real move, Wyckoff / AMD). DECLARED BEFORE RESULTS.
CONSOLIDATION (a base/coil), measured on the 20 completed daily bars up to the flip close, four independent conditions, all in ATR units so it is scale-free:
 C1 DIRECTIONLESS: Kaufman efficiency ratio ER20 = |close_t - close_t-20| / sum|daily close change| <= 0.30 (net move small versus path travelled).
 C2 CONTAINED: (highest high - lowest low over 20 bars) / ATR14 <= 4.0 (the whole box is only a few ATRs tall; a trending 20 bars is 6-10+).
 C3 OVERLAP: mean over the 20 bars of the share of each bar's range that overlaps the prior bar's range >= 0.55 (stacked, not stepping).
 C4 VOLATILITY CONTRACTION: ATR5 / ATR20 <= 0.90 (range is tightening into the flip, the coil).
CONS = all four true. CONS3 = at least three. Also report each condition alone. Cuts are declared constants (chosen from textbook definitions, not tuned: 0.30 and 0.55 are the usual ER/overlap break points, 4 ATR and 0.90 round numbers); no tuning on any era.
Books: SMALL = report 608 gated daily flips (638; features at the flip-day close; entry next open; net of 1%); LARGE = b302 (12,360 flips, ret, features at the session before entry). Question: do flips that EMERGE from a consolidation do better than flips from trending / non-consolidating tape? Wyckoff hypothesis: yes (accumulation then markup); contrary hypothesis: no, the vector flip after a base is the same as any other.
Bar: same sign in train 2019-21 and in 2022-23 and 2024-26, pooled test (all but 2019-21) cluster t >= 2.8 (CONS, CONS3 and 4 single conditions = 6 looks per book). Also the prior-chop re-test: report 613's CHOP result split by whether the flip came out of a CONS box.
"""
import sys, pickle, numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); import report_561_anchored_vwap_flips as R
SC = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
def feats(q):
    q = q[['high', 'low', 'close', 'volume']].dropna(); q = q[q.volume > 0]; H, L, C = q.high.values, q.low.values, q.close.values; n = len(q)
    pc = np.r_[np.nan, C[:-1]]; tr = pd.Series(np.nanmax(np.c_[H - L, np.abs(H - pc), np.abs(L - pc)], axis=1)); a14 = tr.rolling(14).mean().values; a5 = tr.rolling(5).mean().values; a20 = tr.rolling(20).mean().values
    dC = pd.Series(np.abs(np.diff(C, prepend=np.nan))); path = dC.rolling(20).sum().values; net = np.abs(C - np.r_[[np.nan] * 20, C[:-20]]); er = net / path
    hh = pd.Series(H).rolling(20).max().values; ll = pd.Series(L).rolling(20).min().values; r20 = (hh - ll) / a14
    ov = np.maximum(0, np.minimum(H, np.r_[np.nan, H[:-1]]) - np.maximum(L, np.r_[np.nan, L[:-1]])) / np.where(H - L > 0, H - L, np.nan); ov20 = pd.Series(ov).rolling(20).mean().values; vc = a5 / a20
    o = pd.DataFrame(dict(ER=er, R20=r20, OV=ov20, VC=vc), index=q.index); o['C1'] = o.ER <= .30; o['C2'] = o.R20 <= 4.0; o['C3'] = o.OV >= .55; o['C4'] = o.VC <= .90
    o['NC'] = o[['C1', 'C2', 'C3', 'C4']].sum(axis=1).where(o[['ER', 'R20', 'OV', 'VC']].notna().all(axis=1)); return o
def attach(D, bars, same_day):
    cache = {}; res = []
    for t, d in zip(D.tk, D.day):
        if t not in cache:
            q = bars(t); cache[t] = feats(q) if q is not None and len(q) > 60 else None
        f = cache[t]
        if f is None: res.append([np.nan] * 5); continue
        j = f.index.searchsorted(pd.Timestamp(d), side='right' if same_day else 'left') - 1
        res.append([f.iloc[j][c] for c in ('C1', 'C2', 'C3', 'C4', 'NC')] if j >= 0 else [np.nan] * 5)
    D = pd.concat([D.reset_index(drop=True), pd.DataFrame(res, columns=['C1', 'C2', 'C3', 'C4', 'NC'])], axis=1)
    for c in ('C1', 'C2', 'C3', 'C4'): D[c] = D[c].astype(float) == 1.0
    D['CONS'] = D.NC == 4; D['CONS3'] = D.NC >= 3; return D
def report(D, y, name):
    D['era'] = R.eraof(D.day); D['m'] = D.day.dt.to_period('M'); print(f'\n===== {name}: n {len(D)}; prevalence ' + ' '.join(f'{c} {D[c].mean()*100:.0f}%' for c in ('C1', 'C2', 'C3', 'C4', 'CONS3', 'CONS')))
    for c in ('CONS', 'CONS3', 'C1', 'C2', 'C3', 'C4'):
        out = f'  {c:<6}'; rr = {}
        for per, sel in (('train', D.era == '2019-21'), ('test', D.era != '2019-21'), ('22-23', D.era == '2022-23'), ('24-26', D.era == '2024-26')):
            g = D[sel & D.NC.notna()]; on = g[c]
            if on.sum() < 12 or (~on).sum() < 12: out += f'| {per}: n/a (on {int(on.sum())}) '; continue
            f = sm.OLS(g[y], sm.add_constant(on.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.m)[0]}); rr[per] = (f.params.iloc[1], f.tvalues.iloc[1]); out += f'| {per}: on {int(on.sum()):4d} {f.params.iloc[1]*100:+7.2f}pp t{f.tvalues.iloc[1]:+5.1f} '
        print(out); te = rr.get('test')
        if te and abs(te[1]) >= 2.8 and all(p in rr and np.sign(rr[p][0]) == np.sign(te[0]) for p in ('train', '22-23', '24-26')): print(f'   >> ADMIT {c}: test t {te[1]:+.1f}')
    return D
T = pd.read_pickle(SC + 't608.pkl'); T = T[T.tf == 'D'].copy(); T['y'] = T.gross - .01; T['day'] = T.t.dt.normalize(); W = pickle.load(open(SC + 'ext/wide_daily_ohlcv.pkl', 'rb'))
S = attach(T[['tk', 'day', 'y']], lambda t: W.get(t), True); S = report(S, 'y', 'SMALL gated daily flips (net per trade, on minus off)')
B = pd.read_parquet(R.S + 'b302.parquet'); B['day'] = pd.to_datetime(B.entry).dt.normalize(); B['y'] = B.ret; L = attach(B[['tk', 'day', 'y']], R.daily_large, False); L = report(L, 'y', 'LARGE b302 (return per flip, on minus off)')
# 613 re-test: next trade after a chop-out, split by whether it came out of a CONS box
T2 = T.sort_values(['tk', 't']).copy(); T2['pg'] = T2.groupby('tk').gross.shift(1); T2['ph'] = T2.groupby('tk').hold.shift(1); T2['chop'] = (T2.pg < 0) & (T2.ph <= 10)
S2 = S.merge(T2[['tk', 't', 'chop']].assign(day=lambda x: x.t.dt.normalize()).drop(columns='t').drop_duplicates(['tk', 'day']), on=['tk', 'day'], how='left')
for lab, g in (('after chop, from CONS3', S2[S2.chop & S2.CONS3]), ('after chop, not CONS3', S2[S2.chop & ~S2.CONS3 & S2.NC.notna()]), ('not after chop, CONS3', S2[~S2.chop.fillna(False) & S2.CONS3]), ('not after chop, not CONS3', S2[~S2.chop.fillna(False) & ~S2.CONS3 & S2.NC.notna()])):
    print(f'  {lab:<28} n {len(g):4d} net {g.y.mean()*100:+7.2f}% med {g.y.median()*100:+6.2f}% win {(g.y>0).mean()*100:3.0f}%')
