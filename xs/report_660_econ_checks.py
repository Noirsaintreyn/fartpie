"""Report 660 A-D (declared in IDEOLOGY.md 660). Panel = scratchpad/ext/daily660.pkl (yfinance, rebuilt after the container reset)."""
import sys, os, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
import statsmodels.api as sm; from statsmodels.tsa.stattools import adfuller, kpss
from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
RAW = pd.read_pickle(SP + 'daily660.pkl'); SEC = json.load(open('sp500_sectors.json')); SEC = {k.replace('.', '-'): v for k, v in SEC.items()}
C = SP + 'panel660.pkl'
if os.path.exists(C): REG, LV, ATR, CL, VO = pd.read_pickle(C)
else:
    d = {k: {} for k in ('reg', 'lv', 'a', 'cl', 'vo')}
    for tk, q in RAW.items():
        q = q[q.close > 0]; q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
        r, l, a, _ = run_state_machine(q[['high', 'low', 'close']]); r = pd.Series(r, index=q.index).astype(float); r.iloc[:120] = np.nan
        d['reg'][tk] = r; d['lv'][tk] = pd.Series(l, index=q.index); d['a'][tk] = pd.Series(a, index=q.index); d['cl'][tk] = q.close; d['vo'][tk] = q.volume
    REG, LV, ATR, CL, VO = (pd.DataFrame(d[k]).sort_index() for k in ('reg', 'lv', 'a', 'cl', 'vo')); pd.to_pickle((REG, LV, ATR, CL, VO), C)
idx = REG.index; spl = lambda ix: np.where((ix.year >= 2019) & (ix.year <= 2021), 'train', 'test')
def era(ix): return np.select([ix.year <= 2018, ix.year <= 2021, ix.year <= 2023], ['18', '19-21', '22-23'], '24-26')
print(f'panel {REG.shape[1]} names, {idx[0].date()}..{idx[-1].date()}', flush=True)
# ============ A
fixed = [t for t in SEC if t in CL.columns and CL[t].first_valid_index() is not None and CL[t].first_valid_index() <= pd.Timestamp('2017-06-30')]
alive = REG[fixed].notna(); bull = (REG[fixed] == 1) & alive
SB = pd.DataFrame({s: bull[[t for t in fixed if SEC[t] == s]].sum(1) / alive[[t for t in fixed if SEC[t] == s]].sum(1).replace(0, np.nan) for s in sorted(set(SEC[t] for t in fixed))})
SD = SB.std(1); BALL = bull.sum(1) / alive.sum(1).replace(0, np.nan)
spy = RAW['SPY'].copy(); spy.index = pd.to_datetime(spy.index).tz_localize(None) if getattr(spy.index, 'tz', None) else pd.to_datetime(spy.index); spy = spy.close.reindex(idx)
sr = np.log(spy).diff(); D = pd.DataFrame(index=idx)
D['SD'] = SD; D['B'] = BALL; D['dB5'] = BALL - BALL.shift(5)
D['RV1'] = np.log(sr.abs() + 1e-4); D['RV5'] = np.log(np.sqrt((sr ** 2).rolling(5).mean()) + 1e-4); D['RV22'] = np.log(np.sqrt((sr ** 2).rolling(22).mean()) + 1e-4)
mn = pd.concat([spy.shift(-k) for k in range(1, 21)], axis=1).min(1); D['DD'] = ((mn / spy - 1) <= -0.05).astype(float); D.loc[spy.shift(-20).isna(), 'DD'] = np.nan
D = D[(D.index >= '2017-07-01')].dropna(subset=['SD', 'RV22']); D['split'] = spl(D.index)
print(f'\n=== A: fixed S&P panel {len(fixed)} names, {SB.shape[1]} GICS sectors; SD mean train {D[D.split=="train"].SD.mean():.3f} test {D[D.split=="test"].SD.mean():.3f}')
cut = D[D.split == 'train'].SD.quantile(2 / 3)
print('  A1 share of days above train top-tercile cut, by year: ' + ' '.join(f"{y}:{(g.SD >= cut).mean():.2f}" for y, g in D.groupby(D.index.year)))
print(f'  A1 ADF p {adfuller(D.SD, autolag="AIC")[1]:.3f} (null unit root) | KPSS p {kpss(D.SD, regression="c", nlags="auto")[1]:.3f} (null stationary)')
Z = D.dropna(subset=['DD']); tr = Z[Z.split == 'train']; te = Z[Z.split == 'test']; H = ['RV1', 'RV5', 'RV22']; HS = H + ['SD']
def fitp(cols, a, b):
    mu, sd = a[cols].mean(), a[cols].std(); m = LogisticRegression(max_iter=3000).fit((a[cols] - mu) / sd, a.DD); return m.predict_proba((b[cols] - mu) / sd)[:, 1]
p0, p1 = fitp(H, tr, te), fitp(HS, tr, te); a0, a1 = roc_auc_score(te.DD, p0), roc_auc_score(te.DD, p1)
rng = np.random.default_rng(0); n = len(te); B = 40; gains = []
for _ in range(1000):
    st = rng.integers(0, n - B, size=n // B + 1); ii = np.concatenate([np.arange(s, s + B) for s in st])[:n]
    y = te.DD.values[ii]
    if y.min() == y.max(): continue
    gains.append(roc_auc_score(y, p1[ii]) - roc_auc_score(y, p0[ii]))
lo, hi = np.percentile(gains, [2.5, 97.5])
print(f'  A2 test AUC HAR {a0:.3f} | HAR+SD {a1:.3f} | gain {a1-a0:+.3f}, block-bootstrap 95% CI [{lo:+.3f}, {hi:+.3f}]  (episodes test {(te.DD.diff()==1).sum()}, base {te.DD.mean():.2f})')
q = tr.SD.quantile([1 / 3, 2 / 3]).values
print(f'  A2 P(DD) by SD tercile (train cuts) test low/mid/high {te[te.SD<=q[0]].DD.mean():.2f}/{te[(te.SD>q[0])&(te.SD<q[1])].DD.mean():.2f}/{te[te.SD>=q[1]].DD.mean():.2f}; train {tr[tr.SD<=q[0]].DD.mean():.2f}/{tr[(tr.SD>q[0])&(tr.SD<q[1])].DD.mean():.2f}/{tr[tr.SD>=q[1]].DD.mean():.2f}')
oos = []
for Y in range(2019, 2027):
    te_ = Z[Z.index.year == Y]
    if not len(te_): continue
    cutoff = Z.index[Z.index < pd.Timestamp(f'{Y}-01-01')]
    if len(cutoff) < 300: continue
    tr_ = Z[Z.index <= cutoff[-21]]
    if tr_.DD.nunique() < 2: continue
    oos.append(pd.DataFrame(dict(y=te_.DD, p0=fitp(H, tr_, te_), p1=fitp(HS, tr_, te_), yr=Y), index=te_.index))
O = pd.concat(oos); g0, g1 = roc_auc_score(O.y, O.p0), roc_auc_score(O.y, O.p1)
print(f'  A3 purged walk-forward (expanding, 20-session purge) pooled OOS AUC HAR {g0:.3f} | HAR+SD {g1:.3f} | gain {g1-g0:+.3f}; per year: ' + ' '.join(f"{y}:{(roc_auc_score(g.y,g.p1)-roc_auc_score(g.y,g.p0)):+.2f}(n_dd {int(g.y.sum())})" if g.y.nunique() > 1 else f"{y}:n/a" for y, g in O.groupby('yr')))
D.to_pickle(SP + 'd660.pkl')
# ============ D local projections
print('\n=== D: local projections, coefficient per 1 s.d. of x on SPY log RV over (t, t+h], HAR controls, Newey-West')
for h in (1, 5, 10, 20):
    D[f'y{h}'] = np.log(np.sqrt((sr.shift(-1) ** 2).rolling(h).mean().shift(-(h - 1)).reindex(D.index)) + 1e-4)
for x in ('SD', 'dB5'):
    out = []
    for h in (1, 5, 10, 20):
        cells = []
        for sp_ in ('train', 'test'):
            z = D[D.split == sp_].dropna(subset=[f'y{h}', x] + H); X = sm.add_constant(pd.concat([(z[x] - D[x].mean()) / D[x].std(), z[H]], axis=1))
            r = sm.OLS(z[f'y{h}'], X).fit(cov_type='HAC', cov_kwds={'maxlags': h + 1}); cells.append(f'{r.params[x]:+.3f} [t {r.tvalues[x]:+.1f}]')
        out.append(f'h{h}: ' + ' | '.join(cells))
    print(f'  {x}: ' + '   '.join(out))
for sp_ in ('train', 'test'):
    z = D[D.split == sp_].dropna(subset=['DD'] + H + ['SD']); X = sm.add_constant(pd.concat([(z.SD - D.SD.mean()) / D.SD.std(), z[H]], axis=1))
    r = sm.OLS(z.DD, X).fit(cov_type='HAC', cov_kwds={'maxlags': 21}); print(f'  DD20 linear probability on SD ({sp_}): {r.params["SD"]:+.3f} per s.d. [t {r.tvalues["SD"]:+.1f}]')
# ============ B RDD
print('\n=== B: regression discontinuity at the vector level (x = (close - prior level)/ATR - 0.35; x > 0 = flip)', flush=True)
rows = []
for tk in REG.columns:
    r = REG[tk].values; l = LV[tk].values; a = ATR[tk].values; c = CL[tk].values; ok = ~np.isnan(c)
    if ok.sum() < 300: continue
    for side in (1, -1):                      # side = direction of the potential flip
        prev = np.r_[np.nan, r[:-1]]; lvp = np.r_[np.nan, l[:-1]]
        m = (prev == -side) & ~np.isnan(a) & (a > 0) & ~np.isnan(lvp)
        x = side * (c - lvp) / a - 0.35
        sel = np.where(m & (np.abs(x) <= 1.0))[0]; sel = sel[(sel >= 6) & (sel < len(c) - 21)]
        if not len(sel): continue
        f = lambda h: side * (c[sel + h] - c[sel]) / a[sel]
        rows.append(pd.DataFrame(dict(tk=tk, t=idx[sel], side=side, x=x[sel], y5=f(5), y10=f(10), y20=f(20), pre=side * (c[sel] - c[sel - 5]) / a[sel])))
R = pd.concat(rows).dropna(); R = R[np.isfinite(R[['y5', 'y10', 'y20', 'pre']]).all(1)]; R['D'] = (R.x > 0).astype(float); R['mon'] = R.t.dt.to_period('M').astype(str); R['split'] = spl(pd.DatetimeIndex(R.t)); R['era'] = era(pd.DatetimeIndex(R.t))
for c_ in ('y5', 'y10', 'y20', 'pre'): R[c_] = R[c_].clip(-30, 30)
R.to_pickle(SP + 'r660.pkl'); print(f'  rows {len(R)} ({R.tk.nunique()} names); within 0.05 ATR below/above: {((R.x>-0.05)&(R.x<=0)).sum()}/{((R.x>0)&(R.x<0.05)).sum()} (mechanically asymmetric: bars below can repeat, a cross happens once)')
def rdd(z, y, bw):
    z = z[z.x.abs() <= bw]; w = 1 - z.x.abs() / bw; X = sm.add_constant(pd.DataFrame(dict(D=z.D, x=z.x, Dx=z.D * z.x)))
    r = sm.WLS(z[y], X, weights=w).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z.mon)[0]}); return r.params['D'], r.tvalues['D'], len(z)
for sd_, nm in ((1, 'BULL flips (bear->bull)'), (-1, 'BEAR flips (bull->bear, outcome sign-flipped)')):
    S = R[R.side == sd_]; print(f'  {nm}')
    for y in ('pre', 'y5', 'y10', 'y20'):
        cells = [f"bw{bw}: {rdd(S, y, bw)[0]:+.3f} [t {rdd(S, y, bw)[1]:+.1f}]" for bw in (0.25, 0.5, 1.0)]
        sp_ = ' | '.join(f"{s} {rdd(S[S.split==s], y, 0.5)[0]:+.3f} [t {rdd(S[S.split==s], y, 0.5)[1]:+.1f}]" for s in ('train', 'test'))
        er = ' '.join(f"{e} {rdd(S[S.era==e], y, 0.5)[0]:+.2f}" for e in ('18', '19-21', '22-23', '24-26'))
        print(f'    {y:4s} jump (ATR): ' + '  '.join(cells) + f'  || bw0.5 {sp_} || era {er}')
# ============ C event study
print('\n=== C: event study around stock-specific shocks (market model vs SPY)', flush=True)
LR = np.log(CL).diff(); mk = LR['SPY']; spyA = ATR['SPY']; spyr = (CL['SPY'].diff() / spyA.shift(1)).abs()
rr = CL.diff() / ATR.shift(1); shock = (rr.abs() >= 3) & REG.shift(1).notna()
share = shock.sum(1) / CL.notna().sum(1); dv = (CL * VO).rolling(20).median().shift(1)
ev = []
for tk in CL.columns:
    if tk in ('SPY', 'QQQ', 'IWM', 'RSP'): continue
    s = shock[tk]; days = s.index[s.values & (spyr.reindex(s.index).values < 1.5) & (share.reindex(s.index).values < 0.03)]
    y = LR[tk].values; mm = mk.values
    for d in days:
        i = idx.get_loc(d)
        if i < 280 or i + 11 > len(idx): continue
        est = slice(i - 260, i - 20); ye, me = y[est], mm[est]; ok = ~np.isnan(ye) & ~np.isnan(me)
        if ok.sum() < 150: continue
        b, a_ = np.polyfit(me[ok], ye[ok], 1); w = np.arange(i - 10, i + 11); ar = y[w] - (a_ + b * mm[w])
        if np.isnan(ar).any(): continue
        ev.append(dict(tk=tk, t=d, up=rr[tk].iloc[i] > 0, pre=ar[:10].sum(), ar0=ar[10], post=ar[11:].sum(), st=REG[tk].iloc[i - 1], liq=dv[tk].iloc[i] > 2e8, spx=tk in SEC))
E = pd.DataFrame(ev); E['mon'] = E.t.dt.to_period('M'); E['split'] = spl(pd.DatetimeIndex(E.t)); E['al'] = np.where(E.up, E.st == 1, E.st == -1); E.to_pickle(SP + 'e660.pkl')
def ct(z, c):
    m = z[c].mean(); g = z.groupby('mon')[c].apply(lambda s: (s - m).sum()); se = np.sqrt((g ** 2).sum()) / len(z); return m, (m / se if se > 0 else np.nan)
print(f'  events {len(E)} ({E.tk.nunique()} names); AR in %, t clustered by event month')
for nm, z0 in (('ALL', E), ('S&P 500', E[E.spx]), ('non-S&P (midsmall)', E[~E.spx]), ('liquid >$200M', E[E.liq]), ('less liquid', E[~E.liq]), ('vector aligned before', E[E.al]), ('vector against before', E[~E.al])):
    out = []
    for u, lab in ((True, 'UP'), (False, 'DOWN')):
        z = z0[z0.up == u]
        if len(z) < 30: out.append(f'{lab} n {len(z)}'); continue
        pm, pt = ct(z, 'pre'); am, at_ = ct(z, 'ar0'); qm, qt = ct(z, 'post')
        trs = ' / '.join(f"{(ct(z[z.split==s],'pre')[0])*100:+.2f}" for s in ('train', 'test'))
        out.append(f'{lab} n {len(z)}: pre[-10,-1] {pm*100:+.2f} [t {pt:+.1f}] (train/test {trs}) | day0 {am*100:+.1f} | post[+1,+10] {qm*100:+.2f} [t {qt:+.1f}]')
    print(f'  {nm:22s} ' + '  ||  '.join(out))
