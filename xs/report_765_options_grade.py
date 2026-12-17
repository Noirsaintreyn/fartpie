"""765: QQQ options positioning as a day-level overlay on the live large-cap book (declared in IDEOLOGY.md before results).
States at the PRIOR close: GNEG (real net GEX < 0), GLO / VLO / VEGLO (greeks_daily flow, bottom third of own 252d), IVRICH (ATM IV / HAR above own 252d median),
HAREXP (HAR forecast > GK22), VOLHOT (contracts top third of 252d), PCVHI (put/call volume top third). Then today's states from the live Yahoo chain."""
import sys, json, time, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, clean
from report_713_dealer_learner import naive, yclose
from report_755_regime_switch import daily_reads
from vector_pine import run_state_machine
from scipy.stats import norm
LD = '/home/claude/wt_main/live_data/'
HC = json.load(open('xs/HOLDOUT_669_frozen.json'))['har_coef']
RAW = pd.read_pickle(SP + 'daily660.pkl'); R = pd.read_pickle(SP + 'r757.pkl')['R']

def har(q):
    gk = (0.5 * np.log(q.high / q.low) ** 2 - (2 * np.log(2) - 1) * np.log(q.close / q.open) ** 2).clip(lower=1e-8)
    f = np.exp(HC['const'] + HC['d1'] * np.log(np.sqrt(gk)) + HC['w5'] * np.log(np.sqrt(gk.rolling(5).mean())) + HC['m22'] * np.log(np.sqrt(gk.rolling(22).mean())))
    return f, np.sqrt(gk.rolling(22).mean())

def rpct(s, w=252): return s.rolling(w, min_periods=126).rank(pct=True)

# ---------------- QQQ day table
qq = clean(RAW['QQQ']); qq.index = naive(qq.index).normalize(); qq = qq[~qq.index.duplicated()]
harf, gk22 = har(qq)
gx = pd.read_csv(LD + 'gex/QQQ.csv', parse_dates=['date']).set_index('date').sort_index()
G = pd.read_parquet(LD + 'greeks_daily.parquet'); G = G[G.tk == 'QQQ'].set_index('d').sort_index(); G.index = pd.DatetimeIndex(G.index).normalize()
Q = pd.DataFrame(index=gx.index.union(G.index))
Q['net_gex'] = gx.net_gex; Q['atm_iv'] = gx.atm_iv; Q['act'] = gx.call_vol + gx.put_vol; Q['pcv'] = gx.put_vol / gx.call_vol
for c in ('gamma_net', 'vanna_net', 'vega_net'): Q[c] = G[c]
Q['ivhar'] = Q.atm_iv / (harf.reindex(Q.index) * np.sqrt(252))
Q['harx'] = (harf / gk22).reindex(Q.index)
ST = pd.DataFrame(index=Q.index)
ST['GNEG'] = (Q.net_gex < 0).astype(float).where(Q.net_gex.notna())
for s, c in (('GLO', 'gamma_net'), ('VLO', 'vanna_net'), ('VEGLO', 'vega_net')):
    p = rpct(Q[c].dropna()).reindex(Q.index); ST[s] = (p <= 1 / 3).astype(float).where(p.notna())
m = Q.ivhar.dropna().rolling(252, min_periods=126).median().reindex(Q.index); ST['IVRICH'] = (Q.ivhar > m).astype(float).where(m.notna() & Q.ivhar.notna())
ST['HAREXP'] = (Q.harx > 1).astype(float).where(Q.harx.notna())
p = rpct(Q.act.dropna()).reindex(Q.index); ST['VOLHOT'] = (p >= 2 / 3).astype(float).where(p.notna())
p = rpct(Q.pcv.dropna()).reindex(Q.index); ST['PCVHI'] = (p >= 2 / 3).astype(float).where(p.notna())
COND = list(ST.columns)

def prior_fresh(D, ts, maxd=7):
    """row of the last date strictly before each entry day; NaN if that row is more than maxd calendar days old (data end guard)"""
    out = []
    for c in D.columns:
        s = D[c].dropna(); idx = s.index.values; e = pd.DatetimeIndex(ts).normalize().values
        k = np.searchsorted(idx, e, side='left') - 1; v = np.where(k >= 0, s.values[np.clip(k, 0, None)], np.nan)
        age = (e - idx[np.clip(k, 0, None)]) / np.timedelta64(1, 'D'); v = np.where((k >= 0) & (age <= maxd), v, np.nan); out.append(pd.Series(v, name=c))
    return pd.concat(out, axis=1)

# ---------------- book (757d)
q = clean(RAW['SPY']); q.index = naive(q.index).normalize(); q = q[~q.index.duplicated()]
R['SPYBULL'] = pd.Series(np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]) == 1, index=q.index).astype(float).reindex(R.index)
vx = yclose('^VIX'); vx.index = naive(vx.index).normalize(); R['VIXCALM'] = (vx <= vx.rolling(20).mean()).astype(float).reindex(R.index).ffill()
T = pd.read_pickle(SP + 't713A.pkl')['T']; S = T[T.entry >= '2019-08-13'].reset_index(drop=True)
R['DISP'] = daily_reads(RAW, sorted(S.tk.unique()))['DISP'].reindex(R.index)
R['GROWTHOK'] = 1 - R.GROWTH; R['NOINFL'] = 1 - R.INFLRISK
FAV = ['SPYBULL', 'VIXCALM', 'GROWTHOK', 'NOINFL']; R['GRADE'] = R[FAV].sum(axis=1, min_count=4)
S = pd.concat([S, prior_fresh(R[FAV + ['GRADE', 'DISP']], S.entry.values, 10), prior_fresh(ST, S.entry.values)], axis=1)
order = S.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = np.zeros(len(S), bool)
for j in order:
    e = S.entry.values[j]; op = [o for o in op if o > e]
    if len(op) >= N: continue
    op.append(S.exit.values[j]); took[j] = True
S['TOOK'] = took; yr = S.entry.dt.year
ERAS = [('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)]
def row(m):
    x = S[m].ret; return f"{x.mean():+.2%} win {(x > 0).mean():.0%} (n {len(x)})" if len(x) else 'n 0'
print(f"765: {len(S)} candidates, {int(took.sum())} taken trades 2019-08 -> {S.entry.max():%Y-%m-%d}; QQQ options data to {Q.net_gex.dropna().index.max():%Y-%m-%d} (GEX) / {Q.gamma_net.dropna().index.max():%Y-%m-%d} (greeks)")
print('share ON among taken trades with data: ' + ' '.join(f"{c} {S[S.TOOK][c].mean():.0%}" for c in COND))
res = {}
for nm, base in (('TAKEN TRADES', S.TOOK.values), ('CANDIDATES', np.ones(len(S), bool))):
    print(f"\n  {nm}: on | off | on-minus-off by era 19-21 / 22-23 / 24-26 (n on/off)")
    for c in COND:
        on, off = base & (S[c] == 1).values, base & (S[c] == 0).values
        d = []; ns = []
        for _, a, b in ERAS:
            e_ = ((yr >= a) & (yr <= b)).values; d.append(S[on & e_].ret.mean() - S[off & e_].ret.mean()); ns.append((int((on & e_).sum()), int((off & e_).sum())))
        ok = (all(x > 0 for x in d) or all(x < 0 for x in d)) and all(abs(x) >= .0015 for x in d) and all(min(n) >= 100 for n in ns)
        if nm == 'TAKEN TRADES': res[c] = dict(diff=[round(x * 100, 2) for x in d], n=ns, passed=bool(ok), on=row(on), off=row(off))
        print(f"   {c:7s} on {row(on)} | off {row(off)} | " + ' / '.join(f"{x:+.2%} ({a}/{b})" for x, (a, b) in zip(d, ns)) + ('  PASS' if ok and nm == 'TAKEN TRADES' else ''))

# ---------------- 5th grade point for passing states (good side = the side with the higher mean)
P = [c for c in COND if res[c]['passed']]
print('\nPASS: ' + (', '.join(P) if P else 'none'))
for c in P:
    good = (S[c] == 1) if res[c]['diff'][0] > 0 else (S[c] == 0)
    G5 = S.GRADE + good.astype(float).where(S[c].notna())
    for nm_, g, lo in (('grade 4-pt', S.GRADE, 1), ('grade + ' + c, G5, 2)):
        sp = []
        for _, a, b in ERAS:
            e_ = S.TOOK & (yr >= a) & (yr <= b) & g.notna()
            sp.append(S[e_ & (g > lo)].ret.mean() - S[e_ & (g <= lo)].ret.mean())
        print(f"   {nm_:16s} top-minus-bottom (cut > {lo}) by era: " + ' / '.join(f"{x:+.2%}" for x in sp))

# ---------------- today's states from the live Yahoo QQQ chain (same formulas)
import yfinance as yf
tq = yf.Ticker('QQQ'); dq = tq.history(period='2y', auto_adjust=False); dq.index = dq.index.tz_localize(None).normalize(); dq.columns = [c.lower() for c in dq.columns]
hf, g22 = har(dq); spot = float(dq.close.iloc[-1]); asof = dq.index[-1]
rows = []
for e in tq.options:
    dte = (pd.Timestamp(e) - asof).days
    if dte > 400: continue
    try: oc = tq.option_chain(e)
    except Exception: time.sleep(2); oc = tq.option_chain(e)
    for df, cp in ((oc.calls, 1), (oc.puts, -1)):
        d = df[['strike', 'bid', 'ask', 'lastPrice', 'volume', 'openInterest', 'impliedVolatility']].copy(); d['cp'] = cp; d['dte'] = max(dte, 0); rows.append(d)
    time.sleep(.3)
C = pd.concat(rows).fillna({'volume': 0, 'openInterest': 0}); C['m'] = C.strike / spot
C['mid'] = np.where((C.bid > 0) & (C.ask >= C.bid), (C.bid + C.ask) / 2, C.lastPrice)
def bs_iv(S_, K, T_, mid, cp, r=.04):
    lo, hi = np.full(len(K), 1e-3), np.full(len(K), 5.)
    for _ in range(60):
        s = (lo + hi) / 2; d1 = (np.log(S_ / K) + (r + s * s / 2) * T_) / (s * np.sqrt(T_)); d2 = d1 - s * np.sqrt(T_)
        p = np.where(cp > 0, S_ * norm.cdf(d1) - K * np.exp(-r * T_) * norm.cdf(d2), K * np.exp(-r * T_) * norm.cdf(-d2) - S_ * norm.cdf(-d1))
        hi = np.where(p > mid, s, hi); lo = np.where(p > mid, lo, s)
    return (lo + hi) / 2
F = C[(C.dte >= 2) & (C.dte <= 60) & (C.volume > 0) & C.m.between(.8, 1.2) & (C.mid >= .05)].copy()
T_ = F.dte.values / 365.; F['iv'] = bs_iv(spot, F.strike.values, T_, F.mid.values, F.cp.values)
s = F.iv.values; d1 = (np.log(spot / F.strike.values) + (.04 + s * s / 2) * T_) / (s * np.sqrt(T_)); d2 = d1 - s * np.sqrt(T_); pdf = norm.pdf(d1)
gam = pdf / (spot * s * np.sqrt(T_)); veg = spot * pdf * np.sqrt(T_); van = -pdf * d2 / s; w = F.volume.values * F.cp.values
today = dict(gamma_net=float((gam * w * spot).sum()), vega_net=float((veg * w * spot).sum()), vanna_net=float((van * w).sum()))
atm = F[(F.m.sub(1).abs() <= .03) & F.dte.between(7, 45)]; today['atm_iv'] = float(atm.iv.mean())
O = C[(C.dte <= 60) & C.m.between(.8, 1.2) & (C.openInterest > 0) & (C.impliedVolatility > .01)].copy(); To = np.maximum(O.dte.values, 1) / 365.; so = O.impliedVolatility.values
g_oi = norm.pdf((np.log(spot / O.strike.values) + (so * so / 2) * To) / (so * np.sqrt(To))) / (spot * so * np.sqrt(To))
today['net_gex'] = float((g_oi * O.openInterest.values * O.cp.values * 100 * spot ** 2 * .01).sum())
today['act'] = float(C.volume.sum()); today['pcv'] = float(C[C.cp < 0].volume.sum() / C[C.cp > 0].volume.sum())
today['ivhar'] = today['atm_iv'] / (float(hf.iloc[-1]) * np.sqrt(252)); today['harx'] = float(hf.iloc[-1] / g22.iloc[-1])
def pct_vs(c, v):
    h = Q[c].dropna().iloc[-251:]; return float((h < v).mean())
TS = dict(GNEG=int(today['net_gex'] < 0), GLO=int(pct_vs('gamma_net', today['gamma_net']) <= 1 / 3), VLO=int(pct_vs('vanna_net', today['vanna_net']) <= 1 / 3),
          VEGLO=int(pct_vs('vega_net', today['vega_net']) <= 1 / 3), IVRICH=int(today['ivhar'] > Q.ivhar.dropna().iloc[-252:].median()), HAREXP=int(today['harx'] > 1),
          VOLHOT=int(pct_vs('act', today['act']) >= 2 / 3), PCVHI=int(pct_vs('pcv', today['pcv']) >= 2 / 3))
print(f"\nTODAY (Yahoo QQQ chain, close {asof:%Y-%m-%d}, spot {spot:.2f}): " + ' '.join(f"{k}={v}" for k, v in TS.items()))
print('   raw: ' + ' '.join(f"{k} {v:.4g}" for k, v in today.items()) + ' | pct vs history: ' + ' '.join(f"{c} {pct_vs(c, today[c]):.2f}" for c in ('gamma_net', 'vanna_net', 'vega_net', 'act', 'pcv')))
print('\n  ANALOG (taken trades on days matching today on each state; all / 19-21 / 22-23 / 24-26)')
mall = S.TOOK.copy()
for c in COND:
    mm = S.TOOK & (S[c] == TS[c]); mall &= (S[c] == TS[c])
    print(f"   {c:7s}={TS[c]}: {row(mm)} | " + ' | '.join(row(mm & (yr >= a) & (yr <= b)) for _, a, b in ERAS))
print(f"   ALL 8 match: {row(mall)} | " + ' | '.join(row(mall & (yr >= a) & (yr <= b)) for _, a, b in ERAS) + f"  vs all taken {row(S.TOOK & S[COND].notna().all(axis=1))}")
for k in (7, 6):
    mk = S.TOOK & (sum((S[c] == TS[c]).astype(int) for c in COND) >= k)
    print(f"   >= {k} of 8 match: {row(mk)} | " + ' | '.join(row(mk & (yr >= a) & (yr <= b)) for _, a, b in ERAS))
json.dump(dict(res=res, today=TS, raw=today, asof=f'{asof:%Y-%m-%d}'), open(SP + 'r765.json', 'w'), indent=1)
