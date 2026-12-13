"""Report 723b (declared in IDEOLOGY.md 723b): value state vs distance to the vector stop. Built from 723 (declared in IDEOLOGY.md 723): searching for value vs in value, and whether news / shocks extend or flip a bullish daily vector differently.
Daily S&P, point in time. Run from the repo root."""
import sys, numpy as np, pandas as pd, warnings
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_705_online_learner import SPX
from report_707_learner_largecap import clean
from vector_pine import run_state_machine

ERA = (('2018', (2018, 2018)), ('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))
COST = 0.0004

def ctest(D, ycol, gcol, hi, lo):
    """mean(y | g == hi) - mean(y | g == lo), month-clustered t, era diffs"""
    x = D[D[gcol].isin([hi, lo])].dropna(subset=[ycol]).copy(); x['g'] = (x[gcol] == hi).astype(float)
    if x.g.nunique() < 2 or len(x) < 40: return np.nan, np.nan, [np.nan] * 4, 0, 0
    d = x[x.g == 1][ycol].mean() - x[x.g == 0][ycol].mean(); t = smf.ols(f'{ycol} ~ g', x).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(x.mon)[0]}).tvalues['g']
    er = []
    for _, (a, b) in ERA:
        z = x[x.yr.between(a, b)]; er.append(z[z.g == 1][ycol].mean() - z[z.g == 0][ycol].mean() if min((z.g == 1).sum(), (z.g == 0).sum()) >= 15 else np.nan)
    return d, t, er, int((x.g == 1).sum()), int((x.g == 0).sum())

if __name__ == '__main__':
    RAW = pd.read_pickle(SP + 'daily660.pkl'); E = pd.read_pickle(SP + 'earn690.pkl'); E['acc'] = pd.to_datetime(E.acc, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    spy = clean(RAW['SPY']); sr = spy.close.pct_change(); ssd = sr.rolling(20).std().shift(1); ev, fl = [], []
    for tk in sorted(SPX & set(RAW)):
        if tk == 'SPY': continue
        q = clean(RAW[tk])
        if len(q) < 300: continue
        reg, lvl, vatr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg, lvl, vatr = np.asarray(reg), np.asarray(lvl, float), np.asarray(vatr, float); o, h, l, c, v = (q[k].values.astype(float) for k in ('open', 'high', 'low', 'close', 'volume')); ix = q.index; n = len(q)
        tp = (h + l + c) / 3; s = lambda a, w: pd.Series(a).rolling(w).sum().values
        vw20 = s(tp * v, 20) / s(v, 20); sd20 = np.sqrt(np.maximum(s(tp * tp * v, 20) / s(v, 20) - vw20 ** 2, 0)); vw5 = s(tp * v, 5) / s(v, 5)
        er20 = np.abs(c - np.r_[np.full(20, np.nan), c[:-20]]) / pd.Series(np.abs(np.diff(c, prepend=np.nan))).rolling(20).sum().values
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.r_[np.nan, c[:-1]]), np.abs(l - np.r_[np.nan, c[:-1]]))); atrp = pd.Series(tr).rolling(14).mean().values / c
        st = np.where((c > vw20 + sd20) & (vw5 > vw20 + 0.5 * sd20), 'SEARCH', np.where((c >= vw20 - sd20) & (c <= vw20 + sd20) & (np.abs(vw5 - vw20) <= 0.5 * sd20), 'IN_VALUE', 'OTHER'))
        a = E[E.tk == tk].acc; earn = set()
        if len(a):
            day = a.dt.normalize().values; late = ((a.dt.hour * 60 + a.dt.minute) >= 960).values
            rx = np.where(late, np.searchsorted(ix.values, day, side='right'), np.searchsorted(ix.values, day, side='left')); earn = set(rx[rx < n])
        ends = np.full(n, -1); nxt = -1                                                                       # index of the first non-bull bar at or after i
        for i in range(n - 1, -1, -1): nxt = i if reg[i] != 1 else nxt; ends[i] = nxt
        k0 = ix.searchsorted(pd.Timestamp('2018-01-01'))
        for k in range(max(k0, 60), n - 1):
            p = k - 1
            if reg[p] != 1 or c[p] < 5 or np.isnan(vw20[p]): continue
            gap = o[k] / c[p] - 1; shocks = []
            if k in earn: shocks.append(('EARN', np.sign(gap)))
            elif abs(gap) >= atrp[p]: shocks.append(('GAP', np.sign(gap)))
            m = sr.get(ix[k], np.nan); sd = ssd.get(ix[k], np.nan)
            if pd.notna(m) and pd.notna(sd) and abs(m) >= 1.5 * sd: shocks.append(('MKT', np.sign(m)))
            for typ, sg in shocks:
                j = ends[k]; cont = c[j] / c[k] - 1 - COST if (reg[k] == 1 and j > k) else np.nan
                ev.append(dict(tk=tk, d=ix[k], typ=typ, adverse=sg < 0, VA=st[p], ER=er20[p], FLIP=float(reg[k] != 1 or reg[k + 1] != 1), CONT=cont, RISKD=(c[p] - (lvl[p] - 0.35 * vatr[p])) / vatr[p] if vatr[p] > 0 else np.nan, GAPA=abs(gap) / atrp[p] if atrp[p] > 0 else np.nan))
        for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
            if i < max(k0, 60) or c[i] < 5: continue
            j = ends[i]
            if j > i: fl.append(dict(tk=tk, d=ix[i], VA=st[i - 1], ER=er20[i - 1], net=c[j] / c[i] - 1 - 2 * COST))
    V = pd.DataFrame(ev); V['yr'] = V.d.dt.year; V['mon'] = V.d.dt.strftime('%Y-%m'); A = V[V.adverse & V.RISKD.notna() & V.GAPA.notna()].copy()
    cuts = A[A.yr.between(2019, 2021)].RISKD.quantile([1 / 3, 2 / 3]).values; A['RT'] = np.where(A.RISKD >= cuts[1], 'FAR', np.where(A.RISKD <= cuts[0], 'NEAR', 'MID'))
    print(f"723b: {len(A)} adverse shock events; RISKD (prior close to vector stop, ATR) tercile cuts {cuts.round(2)}; median RISKD SEARCH {A[A.VA == 'SEARCH'].RISKD.median():.2f} vs IN_VALUE {A[A.VA == 'IN_VALUE'].RISKD.median():.2f}")
    print('  share of SEARCH / IN_VALUE events in each RISKD tercile: ' + ' | '.join(f"{r} {np.mean(A[A.VA == 'SEARCH'].RT == r):.0%} / {np.mean(A[A.VA == 'IN_VALUE'].RT == r):.0%}" for r in ('NEAR', 'MID', 'FAR')))
    res = {}
    for typ in ('EARN', 'GAP', 'MKT'):
        g = A[A.typ == typ]; parts = []; allpos = True
        for r in ('NEAR', 'MID', 'FAR'):
            z = g[g.RT == r]; d = z[z.VA == 'IN_VALUE'].FLIP.mean() - z[z.VA == 'SEARCH'].FLIP.mean(); allpos &= bool(d > 0)
            parts.append(f"{r} {d:+.1%} (in value {z[z.VA == 'IN_VALUE'].FLIP.mean():.0%} n {(z.VA == 'IN_VALUE').sum()} vs searching {z[z.VA == 'SEARCH'].FLIP.mean():.0%} n {(z.VA == 'SEARCH').sum()})")
        x = g[g.VA.isin(['SEARCH', 'IN_VALUE', 'OTHER'])].copy(); x['IV'] = (x.VA == 'IN_VALUE').astype(float); x['SE'] = (x.VA == 'SEARCH').astype(float)
        f = smf.ols('FLIP ~ IV + SE + C(RT) + GAPA', x).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(x.mon)[0]})
        d = f.params['IV'] - f.params['SE']; se = np.sqrt(f.cov_params().loc['IV', 'IV'] + f.cov_params().loc['SE', 'SE'] - 2 * f.cov_params().loc['IV', 'SE']); t = d / se
        res[typ] = (d >= .05 and t >= 2 and allpos)
        print(f"  {typ:4s} within stop-distance terciles: " + ' | '.join(parts))
        print(f"       controlled (LPM with stop-distance terciles + gap size): in value minus searching {d:+.1%} (t {t:+.1f}); stop-distance NEAR vs FAR {f.params.get('C(RT)[T.NEAR]', np.nan):+.1%} ; gap size per ATR {f.params['GAPA']:+.1%}")
    print(f"  -> value state REAL beyond stop distance: {'YES' if res['EARN'] and res['GAP'] else 'NO'} (EARN {res['EARN']}, GAP {res['GAP']}, MKT {res['MKT']})")
