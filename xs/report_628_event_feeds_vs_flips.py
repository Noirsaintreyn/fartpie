"""Report 628 (Dec 3 2026, Rey: screenshots of an events terminal (insider Form 4 sales/grants, 8-K types, earnings reaction paths + EPS beats); 'test these to see if they're helpful first'). DECLARED BEFORE RESULTS.
Question: does each feed carry information about the return of a vector flip taken after it? Features are known strictly BEFORE the entry date (filing/report date < entry date).
LARGE = t626 trades on the 54 large caps, 1D (n 1,323, the 'long-term' flips) and 1h (n 7,911), 3bp, 2018-Mar 2026 (insider data ends 2026Q1). SMALL = flips517 (1,504 sub-$5 vector flips, net return r), 2019-Feb 2026.
Features (hypotheses with mechanism, priors from earlier null reports 316/327/495/496/533):
INSIDER (SEC Form 3/4/5 open-market codes, filed date): SELLN30 = distinct insiders selling in the prior 30d; SELLCLUS = SELLN30 >= 3; SELLANY90; BUYANY90 (code P). Mechanism: large-cap sales are mostly 10b5-1 diversification (Nadella-type) so SELL should be ~null; clustered sales by several insiders at once may signal peak/weakness (negative); open-market buys are rare and informed (positive), small caps especially.
EARNINGS HISTORY (the event-study screen): HIST_RX = mean day-0 reaction of the previous 4 reports (after-close reports react next session), tercile high vs low; BEAT3 = last 3 reports all beat EPS vs not; MISSLAST = last report missed. Mechanism: repeated positive reactions = persistent under-reaction to good news (drift) so flips after them run further; PEAD itself was null in 316/327, so null is the prior.
8-K TYPES (SMALL only: flips517 has them; no 8-K file for the 54 large caps): DEAL7, PR7, EARN7, NEG7 (8-K item flags in the prior 7d) and E14 (any 8-K in 14d). Mechanism: news already in the ATR/volatility (533 found that), so null expected; NEG7 (departures/impairments) negative.
Read: month-paired diff in return (pp per trade) by era 2018-21 | 22-23 | 24-26 (2019-21 train, test 2018+22+ pooled), t month-clustered. ~(10 large x 2 tf + 10 small) = 30 looks, ~1.5 false |t|>=2 expected. ADMIT = pooled test |t| >= 2.8 and same sign in train, 22-23, 24-26. Screen; direction reported either way."""
import sys, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); import report_561_anchored_vwap_flips as R
SC = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
I = pd.read_pickle(SC + 'ext/insider_PS_all.pkl'); I = I[I.TRANS_CODE.isin(['S', 'P'])].copy(); I['f'] = pd.to_datetime(I.FILING_DATE, errors='coerce'); I['tk'] = I.ISSUERTRADINGSYMBOL.str.upper(); I = I.dropna(subset=['f', 'tk'])[['tk', 'f', 'TRANS_CODE', 'RPTOWNERCIK']]
IG = {k: g.sort_values('f') for k, g in I.groupby('tk')}
def ins_feats(tk, d):
    g = IG.get(tk)
    if g is None: return (np.nan,) * 4
    f = g.f.values; d64 = np.datetime64(d); lo30 = np.searchsorted(f, d64 - np.timedelta64(30, 'D'), 'left'); lo90 = np.searchsorted(f, d64 - np.timedelta64(90, 'D'), 'left'); hi = np.searchsorted(f, d64, 'left')
    s30 = g.iloc[lo30:hi]; s90 = g.iloc[lo90:hi]; n = s30[s30.TRANS_CODE == 'S'].RPTOWNERCIK.nunique()
    return n, float(n >= 3), float((s90.TRANS_CODE == 'S').any()), float((s90.TRANS_CODE == 'P').any())
def earn_hist(tk, d, rx):           # rx: DataFrame(date of reaction, r, beat) sorted
    if rx is None: return (np.nan,) * 3
    p = rx[rx.dt < d - pd.Timedelta(days=1)].tail(4)
    if len(p) < 4: return (np.nan,) * 3
    return p.r.mean(), float(p.tail(3).beat.all()), float(not p.beat.iloc[-1])
def rxtab(tk, close, loader):
    e = loader(tk)
    if e is None or len(e) == 0 or close is None or len(close) < 100: return None
    ix = close.index; C = close.values; out = []
    for ts, est, rep in e:
        ts = pd.Timestamp(ts); ts = ts.tz_convert('America/New_York').tz_localize(None) if ts.tzinfo is not None else ts; day = ts.normalize(); k = ix.searchsorted(day, 'left')
        if ts.hour >= 15 and k < len(ix) and ix[k] == day: k += 1
        if 0 < k < len(ix) and not (np.isnan(est) or np.isnan(rep)): out.append((ix[k], C[k] / C[k - 1] - 1, float(rep > est)))
    return pd.DataFrame(out, columns=['dt', 'r', 'beat']).sort_values('dt') if out else None
def lload(tk):
    f = f'data/fund/earn/{tk}.parquet'
    if not os.path.exists(f): return None
    e = pd.read_parquet(f); e = e[e.rep.notna() & e.est.notna()]; return list(zip(e.when, e.est, e.rep))
def sload(tk):
    f = f'data/fund/yf_small/{tk}_earn.parquet'
    if not os.path.exists(f): return None
    e = pd.read_parquet(f); e = e[e['Reported EPS'].notna() & e['EPS Estimate'].notna()]; return list(zip(e.index, e['EPS Estimate'], e['Reported EPS']))
def paired(a, b, mn=25):
    if len(a) < mn or len(b) < mn: return np.nan, np.nan
    d = (a.groupby('mon').y.mean() - b.groupby('mon').y.mean()).dropna(); return ((d.mean() * 100, d.mean() / (d.std() / np.sqrt(len(d)))) if len(d) > 3 and d.std() > 0 else (np.nan, np.nan))
ERA = ['2018-21', '22-23', '24-26']
def line(lab, D, a, b):
    d, t = paired(D[a], D[b]); s = f'  {lab:34s} {int(a.sum()):5d}/{int(b.sum()):5d} {D[a].y.mean()*100:+6.2f}/{D[b].y.mean()*100:+6.2f}% {d:+6.2f}pp ({t:+4.1f}) |'; rr = {}
    for e in ERA: de, te = paired(D[a & (D.era == e)], D[b & (D.era == e)]); rr[e] = (de, te); s += f' {e} {de:+6.1f}({te:+4.1f})' if not np.isnan(de) else f' {e}   --      '
    print(s)
    return d, t, rr
def run(D, feats, name):
    D = D.copy(); D['mon'] = D.t.dt.strftime('%Y-%m'); y = D.t.dt.year; D['era'] = np.select([y <= 2021, y <= 2023], ERA[:2], ERA[2]); print(f'\n##### {name}: {len(D)} trades, mean {D.y.mean()*100:+.2f}%')
    nad = 0
    for lab, a, b in feats(D):
        if a.sum() < 20 or b.sum() < 20: print(f'  {lab:34s} n/a ({int(a.sum())}/{int(b.sum())})'); continue
        d, t, rr = line(lab, D, a, b); te = paired(D[a & (D.era != '2018-21')], D[b & (D.era != '2018-21')])
        if te[1] == te[1] and abs(te[1]) >= 2.8 and all(rr[e][0] == rr[e][0] and np.sign(rr[e][0]) == np.sign(te[0]) for e in ERA): print(f'   >> ADMIT {lab}: test t {te[1]:+.1f}'); nad += 1
    print(f'  admits: {nad}')
def common(D):
    s = D.SELLCLUS == 1; yield 'SELLCLUS (>=3 sellers 30d) vs not', s, D.SELLCLUS == 0; yield 'SELLANY90 vs none', D.SELLANY90 == 1, D.SELLANY90 == 0; yield 'BUYANY90 vs none', D.BUYANY90 == 1, D.BUYANY90 == 0
    h = D.HIST_RX; yield 'HIST_RX high vs low tercile', h >= h.quantile(2 / 3), h <= h.quantile(1 / 3); yield 'BEAT3 vs not', D.BEAT3 == 1, D.BEAT3 == 0; yield 'MISSLAST vs beat last', D.MISSLAST == 1, D.MISSLAST == 0
# ---- LARGE
T = pd.read_pickle(SC + 't626.pkl'); T = T[T.tf.isin(['1D', '1h'])].copy(); T['y'] = T.gross - .0003; T = T[(T.t >= '2018-01-01') & (T.t < '2026-03-20')]
RXL = {tk: rxtab(tk, R.daily_large(tk)['close'].dropna() if True else None, lload) for tk in T.tk.unique()}
for tf in ('1D', '1h'):
    D = T[T.tf == tf].copy().reset_index(drop=True); f = [ins_feats(tk, t.normalize()) for tk, t in zip(D.tk, D.t)]; D[['SELLN30', 'SELLCLUS', 'SELLANY90', 'BUYANY90']] = pd.DataFrame(f)
    e = [earn_hist(tk, t.normalize(), RXL[tk]) for tk, t in zip(D.tk, D.t)]; D[['HIST_RX', 'BEAT3', 'MISSLAST']] = pd.DataFrame(e); run(D.dropna(subset=['SELLN30']), common, f'LARGE {tf} (54 names)')
# ---- SMALL
F = pd.read_pickle(SC + 'ext/flips517.pkl'); F = F.copy(); F['t'] = pd.to_datetime(F.d); F['y'] = F.r; W = pd.read_pickle(SC + 'ext/wide_daily_ohlcv.pkl')
RXS = {tk: rxtab(tk, W[tk]['close'].dropna() if tk in W else None, sload) for tk in F.tk.unique()}
f = [ins_feats(tk, t) for tk, t in zip(F.tk, F.t)]; F[['SELLN30', 'SELLCLUS', 'SELLANY90', 'BUYANY90']] = pd.DataFrame(f); e = [earn_hist(tk, t, RXS[tk]) for tk, t in zip(F.tk, F.t)]; F[['HIST_RX', 'BEAT3', 'MISSLAST']] = pd.DataFrame(e)
def small(D):
    yield from common(D)
    for c in ('DEAL7', 'PR7', 'EARN7', 'NEG7', 'E14'): yield f'{c} vs none', D[c].astype(float) > 0, D[c].astype(float) == 0
run(F, small, 'SMALL sub-$5 flips (flips517)')
