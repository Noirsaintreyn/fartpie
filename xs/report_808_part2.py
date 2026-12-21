"""808 part 2: against the crowd (AAII, put/call, short interest, everyone flipping) and the long/short momentum basket. Declared in IDEOLOGY.md before results."""
import sys, numpy as np, pandas as pd, pickle, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
import lib808 as L
from vector_pine import run_state_machine
ERA3 = [('19-21', '2019', '2021'), ('22-23', '2022', '2023'), ('24-26', '2024', '2026')]
ERA7 = [('00-02', '2000', '2002'), ('03-07', '2003', '2007'), ('08-09', '2008', '2009'), ('10-19', '2010', '2019'), ('20-21', '2020', '2021'), ('22-23', '2022', '2023'), ('24-26', '2024', '2026')]
def row(nm, s, eras, extra=''):
    a = L.stats(s); ee = [L.stats(s[x:y])['sh'] for _, x, y in eras]
    print(f"  {nm:38s} Sh {a['sh']:5.2f} | CAGR {a['cagr']:+6.1%} | DD {a['dd']:6.1%} | " + ' '.join(f"{e} {v:5.2f}" for (e, _, _), v in zip(eras, ee)) + (f" | {extra}" if extra else ''))
def verdict(s, bh, eras):
    a, b = L.stats(s), L.stats(bh); w = sum(L.stats(s[x:y])['sh'] > L.stats(bh[x:y])['sh'] for _, x, y in eras if len(s[x:y].dropna()) > 20)
    k = sum(len(s[x:y].dropna()) > 20 for _, x, y in eras); need = 2 if len(eras) == 3 else 4; ok = w >= min(need, k) and a['dd'] >= b['dd'] - 1e-9
    return f"beats B&H Sharpe {w}/{k} eras, DD {'no worse' if a['dd'] >= b['dd'] - 1e-9 else 'WORSE'} -> {'YES' if ok else 'no'}"
def in_out(dates, enter, exit_):
    """state machine on a date-indexed signal: 1 after an enter, 0 after an exit."""
    st = 0; out = []
    for e, x in zip(enter, exit_):
        if st == 0 and e: st = 1
        elif st == 1 and x: st = 0
        out.append(st)
    return pd.Series(out, index=dates)
OUT = {}
PX = L.load_px805(); SPY, QQQ = PX['SPY'].close, PX['QQQ'].close; IX = {'SPY': SPY, 'QQQ': QQQ}
try:
    import yfinance as yf
    IWM = yf.download('IWM', start='2017-01-01', end='2026-12-20', progress=False, auto_adjust=True)['Close'].squeeze()
except Exception: IWM = None

# ---------------------------------------------------------------- data
LCd = L.load_lc(); calL = SPY.index[SPY.index >= '2017-01-03']; namesL = sorted(LCd); stL = '2019-08-13'
CLL = pd.DataFrame({t: LCd[t].close for t in namesL}).reindex(calL); RL = CLL.pct_change(); ewL = RL.mean(1)
SCd = L.load_sc(); calS = SPY.index[SPY.index >= '2017-06-01']; namesS = sorted(SCd); stS = '2019-01-02'
CLS = pd.DataFrame({t: SCd[t].close for t in namesS}).reindex(calS); DVS = pd.DataFrame({t: SCd[t].dv for t in namesS}).reindex(calS)
ELS = (CLS < 5) & (DVS >= 5e5); RS = CLS.pct_change().clip(-.9, 3); ewS = RS.where(ELS.shift(1).fillna(False)).mean(1)
iwm = IWM.pct_change().reindex(calS) if IWM is not None else None
mdates, msets = L.load_members()
calI = SPY.index[SPY.index >= '1999-01-01']; mem_ix = np.searchsorted(mdates, calI.values, 'right') - 1
namesI = sorted(t for t, v in PX.items() if v is not None and len(v) > 250 and t not in ('SPY', 'QQQ'))
CLI = pd.DataFrame({t: PX[t].close for t in namesI}).reindex(calI); RI = CLI.pct_change().clip(-.9, 3)
MEM = pd.DataFrame(False, index=calI, columns=namesI)
for k in np.unique(mem_ix):
    rows = np.where(mem_ix == k)[0]; cols = [t for t in msets[k] if t in MEM.columns]
    MEM.iloc[rows, [MEM.columns.get_loc(c) for c in cols]] = True
print(f"data: LC {len(namesL)} | SC {len(namesS)} | S&P names with data {len(namesI)}", flush=True)

def bull_matrix(data, cal, names):
    B = {}
    for t in names:
        q = data[t] if isinstance(data, dict) else None
        q = q.dropna(subset=['close']); q = q[q.close > 0]
        if len(q) < 60: continue
        reg, _, _, _ = run_state_machine(q.assign(datetime=q.index)[['open', 'high', 'low', 'close', 'volume', 'datetime']])
        B[t] = pd.Series((np.asarray(reg) == 1).astype(float), index=q.index)
    return pd.DataFrame(B).reindex(cal).ffill(limit=3)

# ================================================================ S6 against the crowd
print('\n' + '=' * 30, 'S6 AGAINST THE CROWD', '=' * 30)
# (a) AAII
A = pd.read_csv('/home/claude/data808/src/aaii_b/AAII_SENTIMENT_CSV.csv')
A['d'] = pd.to_datetime(A.Date, format='%m-%d-%y', errors='coerce'); A = A.dropna(subset=['d']).sort_values('d')
A['sp'] = pd.to_numeric(A.Bullish, errors='coerce') - pd.to_numeric(A.Bearish, errors='coerce'); A = A.dropna(subset=['sp']).reset_index(drop=True)
q10 = A.sp.shift(1).rolling(52, min_periods=40).quantile(.10); q90 = A.sp.shift(1).rolling(52, min_periods=40).quantile(.90)
sig = in_out(A.d, (A.sp <= q10).values, (A.sp >= q90).values)
print(f"  (a) AAII bull-bear, {A.d.min():%Y-%m} -> {A.d.max():%Y-%m}: buy when the spread is at its 52-week low decile, sell at the high decile")
for tk, px in IX.items():
    ret = px.pct_change()['2000':str(A.d.max().date())]; pos = sig.reindex(ret.index, method='ffill').fillna(0)
    s = L.timing(pos, ret, .0005); OUT[(tk, 'S6a AAII')] = s
    row(f"{tk} AAII contrarian", s, ERA7, f"in market {pos.mean():.0%} | {verdict(s, ret, ERA7)}"); row(f"{tk} buy & hold (same window)", ret, ERA7)
# (b) CBOE equity put/call
P = pd.read_csv('/home/claude/data808/src/equitypc.csv', skiprows=2); P.columns = [c.strip() for c in P.columns]
P['d'] = pd.to_datetime(P.DATE.astype(str).str.strip(), format='mixed', errors='coerce'); P = P.dropna(subset=['d']).sort_values('d')
P['pc'] = pd.to_numeric(P['P/C Ratio'], errors='coerce').rolling(10).mean()
hi = P.pc.shift(1).rolling(252, min_periods=200).quantile(.9); lo = P.pc.shift(1).rolling(252, min_periods=200).quantile(.1)
sigP = in_out(P.d, (P.pc >= hi).values, (P.pc <= lo).values)
print(f"\n  (b) CBOE equity put/call 10d, {P.d.min():%Y-%m} -> {P.d.max():%Y-%m}: buy at the 1-year high decile (fear), sell at the low decile")
for tk, px in IX.items():
    ret = px.pct_change()['2007-11':str(P.d.max().date())]; pos = sigP.reindex(ret.index, method='ffill').fillna(0)
    s = L.timing(pos, ret, .0005); OUT[(tk, 'S6b put/call')] = s
    row(f"{tk} put/call contrarian", s, ERA7, f"in market {pos.mean():.0%} | {verdict(s, ret, ERA7)}"); row(f"{tk} buy & hold (same window)", ret, ERA7)
# (c) short interest: top-decile days to cover, re-formed at each publication (settlement + 8 business days)
SI = pd.read_pickle('/home/claude/data808/si.pkl'); SI['sd'] = pd.to_datetime(SI.settlementDate)
SI['avail'] = SI.sd + pd.offsets.BDay(8); SI = SI[SI.daysToCoverQuantity.notna()]
print(f"\n  (c) short interest (FINRA {SI.sd.min():%Y-%m} -> {SI.sd.max():%Y-%m}, {SI.symbolCode.nunique()} names): hold the most-shorted (days to cover), squeeze side")
def si_basket(R, cal, elig, k_frac, kmin, cost, start):
    w = pd.DataFrame(0.0, index=cal, columns=R.columns); prev = set(); tc = pd.Series(0.0, index=cal); held = set()
    for av, g in SI.groupby('avail'):
        p = cal.searchsorted(av)
        if p >= len(cal): continue
        g = g[g.symbolCode.isin(R.columns)]
        if elig is not None: g = g[g.symbolCode.map(lambda t: bool(elig.iloc[p - 1][t]) if t in elig.columns else False)]
        if len(g) < kmin: continue
        k = max(kmin, int(round(len(g) * k_frac))); held = set(g.nlargest(k, 'daysToCoverQuantity').symbolCode)
        tc.iloc[p] = (len(held ^ prev) / max(len(held), 1)) * cost; prev = held
        w.iloc[p:, :] = 0.0; w.iloc[p:, [w.columns.get_loc(t) for t in held]] = 1.0 / len(held)
    r = (w.shift(1) * R.fillna(0)).sum(1) - tc.shift(1).fillna(0)
    return r[start:]
s = si_basket(RL, calL, None, .1, 5, .001, stL); OUT[('LC', 'S6c short interest')] = s
row('LC most-shorted 5', s, ERA3, verdict(s, ewL[stL:], ERA3)); row('LC EW 54 (B&H)', ewL[stL:], ERA3)
s = si_basket(RS, calS, ELS, .1, 3, .004, stS); OUT[('SC', 'S6c short interest')] = s
row('SC most-shorted decile', s, ERA3, verdict(s, ewS[stS:], ERA3)); row('SC EW eligible (B&H, inflated)', ewS[stS:], ERA3)
if iwm is not None: row('IWM buy & hold (sanity)', iwm[stS:], ERA3)
# (d) everyone flipping: breadth of daily vector bull states
print(f"\n  (d) everyone flipping: buy when < 20% of the universe is in a daily vector bull state, sell when > 80%", flush=True)
BI = bull_matrix(PX, calI, namesI); brI = BI.where(MEM.reindex(columns=BI.columns).fillna(False)).mean(1)
posI = in_out(calI, (brI < .2).values, (brI > .8).values)
for tk, px in IX.items():
    ret = px.pct_change().reindex(calI)['2000':]; s = L.timing(posI, ret, .0005)['2000':]; OUT[(tk, 'S6d breadth')] = s
    row(f"{tk} breadth contrarian", s, ERA7, f"in market {posI['2000':].mean():.0%} | {verdict(s, ret, ERA7)}")
BL = bull_matrix(LCd, calL, namesL); brL = BL.mean(1); posL = in_out(calL, (brL < .2).values, (brL > .8).values)
s = L.timing(posL, ewL, .001)[stL:]; OUT[('LC', 'S6d breadth')] = s
row('LC EW 54 timed by breadth', s, ERA3, f"in market {posL[stL:].mean():.0%} | {verdict(s, ewL[stL:], ERA3)}")
BS = bull_matrix(SCd, calS, namesS); brS = BS.where(ELS).mean(1); posS = in_out(calS, (brS < .2).values, (brS > .8).values)
s = L.timing(posS, ewS, .004)[stS:]; OUT[('SC', 'S6d breadth')] = s
row('SC EW eligible timed by breadth', s, ERA3, f"in market {posS[stS:].mean():.0%} | {verdict(s, ewS[stS:], ERA3)}")
if iwm is not None:
    s2 = L.timing(posS, iwm.fillna(0), .0005)[stS:]; row('(info) IWM timed by SC breadth', s2, ERA3, verdict(s2, iwm[stS:], ERA3))

# ================================================================ S7 long/short momentum (12-1), month-end
print('\n' + '=' * 30, 'S7 LONG/SHORT MOMENTUM BASKET (12-1, month-end, dollar neutral)', '=' * 30)
def ls_mom(CL, R, elig, start, frac, kmin, cost, borrow):
    cal = CL.index; me = cal[(cal.to_series().dt.month != cal.to_series().shift(-1).dt.month).values]
    mom = CL.shift(21) / CL.shift(252) - 1
    wl = pd.DataFrame(0.0, index=cal, columns=CL.columns); ws = wl.copy(); tc = pd.Series(0.0, index=cal); pl, ps = set(), set()
    for d in me:
        if d < pd.Timestamp(start) - pd.Timedelta(days=40): continue
        m = mom.loc[d].dropna()
        if elig is not None: m = m[elig.loc[d].reindex(m.index).fillna(False)]
        if len(m) < 2 * kmin: continue
        k = max(kmin, int(round(len(m) * frac))); lg, sh = set(m.nlargest(k).index), set(m.nsmallest(k).index)
        p = cal.get_loc(d); tc.iloc[p] = (len(lg ^ pl) + len(sh ^ ps)) / k * cost; pl, ps = lg, sh
        wl.iloc[p + 1:, :] = 0.0; ws.iloc[p + 1:, :] = 0.0
        wl.iloc[p + 1:, [wl.columns.get_loc(t) for t in lg]] = 1.0 / k; ws.iloc[p + 1:, [ws.columns.get_loc(t) for t in sh]] = 1.0 / k
    Rf = R.fillna(0); long_ = (wl.shift(1) * Rf).sum(1); short_ = (ws.shift(1) * Rf).sum(1)
    ls = long_ - short_ - tc.shift(1).fillna(0) - borrow / 252 * (ws.shift(1).sum(1) > 0)
    return ls[start:], long_[start:], -short_[start:]
for nm, CL_, R_, el, st, fr, km, c, b, bh, eras in (
        ('LC (top 5 / bottom 5 of 54)', CLL, RL, None, stL, .1, 5, .001, .005, ewL[stL:], ERA3),
        ('S&P members since 2000 (deciles)', CLI, RI, MEM, '2000-01-03', .1, 20, .001, .005, SPY.pct_change().reindex(calI)['2000':], ERA7),
        ('SC sub-$5 (deciles, 10%/yr borrow)', CLS, RS, ELS, stS, .1, 5, .004, .10, ewS[stS:], ERA3)):
    ls, lg, sh = ls_mom(CL_, R_, el, st, fr, km, c, b); OUT[(nm, 'S7 L/S momentum')] = ls
    row(nm + ' L/S', ls, eras, verdict(ls, bh, eras)); row('   long leg (info)', lg, eras); row('   short leg (info)', sh, eras)
pickle.dump(OUT, open('/home/claude/data808/r808_part2.pkl', 'wb')); print('\npart 2 done')
