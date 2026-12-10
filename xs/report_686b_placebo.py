"""Report 686 (declared in IDEOLOGY.md 686): volatility z-score levels (daily / weekly) as S/R - bounce-before-break by z."""
import glob, os, numpy as np, pandas as pd, warnings, statsmodels.api as sm, yfinance as yf
warnings.filterwarnings('ignore')
MAIN = '/home/claude/wt_main/live_data/'; ZG = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0); RACE = 0.5
ERAS = (('18', lambda y: y <= 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))

def rth15(tk):
    q = pd.read_parquet(f'{MAIN}qr_bars/{tk}_15m.parquet'); q.index = pd.to_datetime(q.datetime).dt.tz_localize('UTC').dt.tz_convert('America/New_York').dt.tz_localize(None)
    m = q.index.hour * 60 + q.index.minute; q = q[(m >= 570) & (m < 960) & (q.index.dayofweek < 5)]; return q[~q.index.duplicated()].sort_index()[['open', 'high', 'low', 'close']]
def daily(q):
    g = q.groupby(q.index.normalize()); D = pd.DataFrame(dict(o=g.open.first(), h=g.high.max(), l=g.low.min(), c=g.close.last(), n=g.close.size())); return D[D.n >= 4]
# ---- 685 ATRP model, fit 2019-21 on 15m RV (same as 685 / the charts)
rows = []
for tk in ['AAPL', 'AMD', 'MSFT', 'NVDA', 'QQQ']:
    q = rth15(tk); D = daily(q); D = D[D.n >= 20]; g = q.groupby(q.index.normalize())
    ri = g.apply(lambda x: float(np.sum(np.diff(np.log(np.r_[x.open.values[0], x.close.values])) ** 2))).reindex(D.index); RV = ri + np.log(D.o / D.c.shift()).fillna(0) ** 2
    tr = np.maximum(D.h - D.l, np.maximum((D.h - D.c.shift()).abs(), (D.l - D.c.shift()).abs())); atrp = np.log(tr.ewm(alpha=1 / 14, adjust=False).mean() / D.c)
    rows.append(pd.DataFrame(dict(x=atrp, y1=np.log(np.sqrt(RV.shift(-1) * 252)), y5=np.log(np.sqrt(RV[::-1].rolling(5).sum()[::-1].shift(-1) * 252 / 5))), index=D.index))
X = pd.concat(rows).replace([np.inf, -np.inf], np.nan).dropna(); X = X[(X.index.year >= 2019) & (X.index.year <= 2021)]
CO = {h: np.polyfit(X.x, X[f'y{h}'], 1) for h in (1, 5)}
def sig(atrp_log, h): b, a = CO[h]; return np.exp(a + b * atrp_log) * np.sqrt(h / 252)

def events(q, tk, placebo=False, rng=None):
    """q: intraday bars (ET, bar start). Returns one row per (level, period) that got touched: kind, z, side, bounce (0 / 0.5 / 1)."""
    D = daily(q); tr = np.maximum(D.h - D.l, np.maximum((D.h - D.c.shift()).abs(), (D.l - D.c.shift()).abs())); atrp = np.log(tr.ewm(alpha=1 / 14, adjust=False).mean() / D.c)
    D['s1'] = sig(atrp, 1).shift(1); D['pc'] = D.c.shift(1)
    wk = D.index.to_period('W-FRI'); D['wc'] = D.groupby(wk).c.last().shift(1).reindex(wk).values; D['s5'] = D.groupby(wk).apply(lambda x: atrp.loc[x.index].iloc[-1]).pipe(lambda s: sig(s, 5)).shift(1).reindex(wk).values
    D['s1w'] = D.groupby(wk).s1.transform('first')                          # the race size inside a week = that week's first-day daily sigma
    hi, lo, cl = q.high.values, q.low.values, q.close.values; day = q.index.normalize(); out = []
    idx = {d: np.flatnonzero(day == d) for d in D.index}
    periods = [('D', d, idx[d], D.loc[d, 'pc'], D.loc[d, 's1'] * D.loc[d, 'pc'], D.loc[d, 's1'] * D.loc[d, 'pc']) for d in D.index]
    for w, Dw in D.groupby(wk):
        ii = np.concatenate([idx[d] for d in Dw.index]); r = Dw.iloc[0]
        periods.append(('W', Dw.index[0], ii, r.wc, r.s5 * r.wc, r.s1w * r.wc))
    for kind, d0, ii, A, S, Rs in periods:
        if not (A == A and S == S and S > 0 and Rs == Rs and len(ii)): continue
        if placebo: A = A + rng.uniform(-2, 2) * S
        op = q.open.values[ii[0]]
        for z in ZG:
            for side in (1, -1):
                L = A + side * z * S
                if (side > 0 and op >= L) or (side < 0 and op <= L): continue
                t = next((k for k in range(len(ii)) if (hi[ii[k]] >= L if side > 0 else lo[ii[k]] <= L)), None)
                if t is None: continue
                back, thru = L - side * RACE * Rs, L + side * RACE * Rs; res = None
                if (cl[ii[t]] >= thru) if side > 0 else (cl[ii[t]] <= thru): res = 0.0          # 686b: the touch bar only counts if it CLOSES through
                for k in (range(t + 1, len(ii)) if res is None else []):
                    j = ii[k]; b = (lo[j] <= back) if side > 0 else (hi[j] >= back); f = (hi[j] >= thru) if side > 0 else (lo[j] <= thru)
                    if b and f: res = 0.5; break
                    if b: res = 1.0; break
                    if f: res = 0.0; break
                if res is None: res = float((cl[ii[-1]] < L) if side > 0 else (cl[ii[-1]] > L))
                out.append(dict(tk=tk, kind=kind, day=d0, z=z, side=side, bounce=res, placebo=placebo))
    return out
def cl(Z, ind):
    Z = Z[ind.notna()]; ind = ind[ind.notna()]
    if (ind == 1).sum() < 30 or (ind == 0).sum() < 30: return np.nan, np.nan
    m = sm.OLS(Z.bounce.values, sm.add_constant(ind.values.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(Z.day)[0]}); return m.params[1], m.tvalues[1]
def tvs50(s):
    if len(s) < 30: return np.nan
    m = sm.OLS(s.bounce.values - 0.5, np.ones(len(s))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(s.day)[0]}); return m.tvalues[0]
def table(E, lab, split=True):
    print(f"\n{lab}: {len(E)} first touches")
    for kind, nm in (('D', 'daily z (prior close)'), ('W', 'weekly z (last week close)')):
        K = E[E.kind == kind]
        print(f"  {nm}:  " + '  '.join(f"|z| {z:g}: {K[K.z == z].bounce.mean():.0%} (n {int((K.z == z).sum())}, t {tvs50(K[K.z == z]):+.1f})" for z in ZG))
        print(f"     upper / lower at |z|>=2: {K[(K.z >= 2) & (K.side > 0)].bounce.mean():.0%} / {K[(K.z >= 2) & (K.side < 0)].bounce.mean():.0%} | at |z|<=1: {K[(K.z <= 1) & (K.side > 0)].bounce.mean():.0%} / {K[(K.z <= 1) & (K.side < 0)].bounce.mean():.0%}")
        ind = pd.Series(np.where(K.z >= 2, 1.0, np.where(K.z <= 1, 0.0, np.nan)), index=K.index); d = cl(K, ind)
        line = f"     |z|>=2 minus |z|<=1: {d[0]:+.3f} [t {d[1]:+.1f}]"
        if split:
            tr, te = K.day.dt.year.between(2019, 2021), ~K.day.dt.year.between(2019, 2021)
            a, b = cl(K[tr], ind[tr]), cl(K[te], ind[te]); er = [cl(K[f(K.day.dt.year)], ind[f(K.day.dt.year)])[0] for _, f in ERAS]
            line += f" | train {a[0]:+.3f} [t {a[1]:+.1f}] | test {b[0]:+.3f} [t {b[1]:+.1f}] | eras " + ' '.join(f'{e:+.3f}' for e in er) + f" | test bounce at |z|>=2 {K[te & (K.z >= 2)].bounce.mean():.0%}"
            if kind == 'D': res = (a, b, er, K[te & (K.z >= 2)].bounce.mean())
        else:
            line += ' | by year ' + ' '.join(f"{y} {cl(K[K.day.dt.year == y], ind[K.day.dt.year == y])[0]:+.3f}" for y in sorted(K.day.dt.year.unique()))
            if kind == 'D': res = d
        print(line)
    return res


rng = np.random.default_rng(686)
def compare(E, lab, split):
    print(f"\n{lab}: real {int((~E.placebo).sum())} / placebo {int(E.placebo.sum())} first touches (fixed race)")
    for kind, nm in (('D', 'daily z'), ('W', 'weekly z')):
        K = E[E.kind == kind]; out = []
        for z in ZG:
            s = K[K.z == z]; d = cl(s, (~s.placebo).astype(float)); out.append(f"|z| {z:g}: real {s[~s.placebo].bounce.mean():.0%} vs random {s[s.placebo].bounce.mean():.0%} ({d[0]*100:+.1f} pts, t {d[1]:+.1f})")
        print(f"  {nm}:  " + '  '.join(out))
        hi = K[K.z >= 2]; lo = K[K.z <= 1]; dh = cl(hi, (~hi.placebo).astype(float)); dl = cl(lo, (~lo.placebo).astype(float))
        line = f"     real minus random: |z|>=2 {dh[0]*100:+.1f} pts [t {dh[1]:+.1f}] | |z|<=1 {dl[0]*100:+.1f} pts [t {dl[1]:+.1f}] | real |z|>=2 minus real |z|<=1: {(hi[~hi.placebo].bounce.mean()-lo[~lo.placebo].bounce.mean())*100:+.1f} pts"
        if split:
            yy = K.day.dt.year
            for nm2, f in (('train 19-21', yy.between(2019, 2021)), ('test 18+22+', ~yy.between(2019, 2021))):
                s2 = K[f & (K.z >= 2)]; d2 = cl(s2, (~s2.placebo).astype(float)); line += f" | {nm2} |z|>=2 edge {d2[0]*100:+.1f} [t {d2[1]:+.1f}]"
        print(line)
EA = pd.DataFrame(sum((events(rth15(tk), tk) + events(rth15(tk), tk, True, rng) for tk in ['AAPL', 'AMD', 'MSFT', 'NVDA', 'QQQ']), []))
compare(EA, 'A 15m, AAPL AMD MSFT NVDA QQQ 2018 -> 2026-10', True)
NM = sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{MAIN}opt_feat_seed/*.csv'))
Y = yf.download(NM, period='729d', interval='1h', prepost=False, group_by='ticker', progress=False, auto_adjust=False, threads=True); EB = []
for tk in NM:
    try:
        q = (Y[tk] if isinstance(Y.columns, pd.MultiIndex) else Y).dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close']]
        q.index = q.index.tz_convert('America/New_York').tz_localize(None); m = q.index.hour * 60 + q.index.minute; q = q[(m >= 570) & (m < 960)]
    except Exception: continue
    if len(q) > 600: q = q[~q.index.duplicated()]; EB += events(q, tk) + events(q, tk, True, rng)
compare(pd.DataFrame(EB), f'B Yahoo 1h, {len(set(e["tk"] for e in EB))} names, 2024-26', False)
