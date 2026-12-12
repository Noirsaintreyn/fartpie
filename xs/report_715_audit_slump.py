"""Report 715 (declared in IDEOLOGY.md 715): candidate-level scoreboard + overfitting audit of the POOL high-prob selector (part 1),
and the slump-rebound as a fixed-sign hypothesis on candidate flips (part 2). Run from the repo root: python3 xs/report_715_audit_slump.py"""
import sys, numpy as np, pandas as pd, warnings
from scipy.stats import norm, spearmanr, skew, kurtosis
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_713_dealer_learner import online, naive, yclose
from report_713b_greeks_only import trailing_cut
from report_714_multiwindow import mw_feats

TRIAL_SHARPES = [0.33, 0.46, 0.71, 0.88, 0.76,                                   # 697 B0-B4 (6 slots)
                 0.88, 0.82, 0.66, 0.77, 0.76, 0.57, 0.79, 0.56, 0.76,           # 700 gate forms (6 slots, excl. 'none' = 697 B1)
                 0.87, 0.84, 0.71, 0.65, 0.95, 0.83, 0.65,                       # 705
                 0.65, 0.67, 0.38,                                               # 706
                 0.99, 0.74, 1.19, 1.06,                                         # 708 ENS EXPW ADAPT POOL
                 0.85, 1.09, 0.79,                                               # 713
                 0.57, 0.78, 1.19,                                               # 713b
                 0.60, 1.09, 0.91, 0.47, 0.69]                                    # 714  -> 40 trials
ERA = (('2018', (2018, 2018)), ('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))

def clustered(df, col_v, col_g='mon'):
    m = df.groupby(col_g)[col_v].mean().dropna(); return m.mean(), m.mean() / m.std() * np.sqrt(len(m)) if len(m) > 2 else np.nan

def mstats(r):
    e = (1 + r).cumprod(); y = len(r) / 252; return r.mean() / r.std() * np.sqrt(252), e[-1] ** (1 / y) - 1, (e / np.maximum.accumulate(e) - 1).min()

if __name__ == '__main__':
    from report_697_highprob_book import book, metrics
    from report_705_online_learner import FW
    L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr, base_r, rec = {}, {}, {}, {}, {}; hist = {}; gw = gn = 0.0; p = 0
    for d, g in L.groupby('t'):
        while p < len(ev) and ev[p][0] < d:
            tk = ev[p][1]; sw[tk] = sw.get(tk, 0.0) + ev[p][2]; sn[tk] = sn.get(tk, 0.0) + 1; hist.setdefault(tk, []).append(ev[p][2]); gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else 0.3
        for ix, tk in zip(g.index, g.tk):
            pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20); base_r[ix] = b; h = hist.get(tk, [])
            rec[ix] = np.mean(h[-5:]) - pr[ix] if len(h) >= 5 else np.nan
    L['PRATE'] = pd.Series(pr); L['BASE'] = pd.Series(base_r); L['STK_REC'] = pd.Series(rec)
    L['POOL'] = online(L, 't', FW + ['PRATE']); L['W300'] = online(L, 't', FW); print('scored', flush=True)
    L['y_'] = L.t.dt.year; L['mon'] = L.t.dt.strftime('%Y-%m'); M = ['POOL', 'W300', 'FROZEN']
    for c in M: L[c + '_p80'] = trailing_cut(L.t.values, L[c].values, 365, .8); L[c + '_p90'] = trailing_cut(L.t.values, L[c].values, 365, .9)
    S = L[L[[c for m in M for c in (m, m + '_p80', m + '_p90')]].notna().all(axis=1)].copy(); st = S.t.min()

    # ---------------- PART 1a: candidate-level scoreboard
    print(f"\n715 PART 1: {len(S)} candidate flips scored from {st:%Y-%m-%d} (~{len(S) / ((S.t.max() - st).days / 365.25):.0f} a year)")
    for c in M:
        ic = S.groupby('mon').apply(lambda g: spearmanr(g[c], g.net)[0] if len(g) >= 10 else np.nan).dropna(); icy = pd.Series(ic.values, index=pd.to_datetime(ic.index).year)
        top = S[c] >= S[c + '_p90']
        print(f"  {c:6s} monthly IC {ic.mean():+.3f} (t {ic.mean() / ic.std() * np.sqrt(len(ic)):+.1f}) | by era " + ' '.join(f"{n} {icy[(icy.index >= a) & (icy.index <= b)].mean():+.3f}" for n, (a, b) in ERA)
              + f" | top decile minus all: " + ' '.join(f"{n} {S[top & S.y_.between(a, b)].net.mean() - S[S.y_.between(a, b)].net.mean():+.1%}" for n, (a, b) in ERA))
    for c in ('POOL', 'W300'):
        q = pd.qcut(S[c], 10, labels=False, duplicates='drop'); cal = S.groupby(q).agg(pred=(c, 'mean'), real=('y', 'mean'), n=('y', 'size'))
        br = ((S[c] - S.y) ** 2).mean(); bb = ((S.BASE - S.y) ** 2).mean()
        print(f"  {c} calibration (decile: predicted / realised win): " + ' '.join(f"{a:.2f}/{b:.2f}" for a, b in zip(cal.pred, cal.real)) + f" | Brier {br:.4f} vs base-rate {bb:.4f} (skill {1 - br / bb:+.1%})")

    # ---------------- PART 1b: book bootstrap + deflated Sharpe
    RAW = pd.read_pickle(SP + 'daily660.pkl'); C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yclose('^VIX'); vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    idx = C_.index; R = {}
    for c in M:
        eq, tk_, _ = book(S[(S[c] >= S[c + '_p80']) & S.GATE].assign(score=lambda d, c=c: d[c]), C_, 6, 'score'); R[c] = eq.pct_change().fillna(0)[idx >= st]
        f = metrics(eq, idx >= st); print(f"  book {c:6s} trades {len(tk_)} | CAGR {f['CAGR']:+.1%} Sharpe {f['Sharpe']:.2f} maxDD {f['MDD']:.1%}")
    spy = RAW['SPY'].close.copy(); spy.index = naive(spy.index); R['SPY'] = spy.reindex(idx).ffill().pct_change().fillna(0)[idx >= st]
    Rm = pd.DataFrame(R); mon = Rm.index.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]; rng = np.random.default_rng(7); A = Rm.values; out = []
    for _ in range(5000):
        ix = np.concatenate([blocks[k] for k in rng.integers(0, len(blocks), len(blocks))]); out.append([v for j in range(A.shape[1]) for v in mstats(A[ix, j])])
    O = pd.DataFrame(out, columns=[f'{c}_{k}' for c in Rm.columns for k in ('SH', 'CAGR', 'DD')]); q = lambda s: f"[{s.quantile(.05):+.2f}, {s.quantile(.95):+.2f}]"
    for c in Rm.columns: print(f"  bootstrap 90% {c:6s} Sharpe {q(O[c + '_SH'])}  CAGR [{O[c + '_CAGR'].quantile(.05):+.1%}, {O[c + '_CAGR'].quantile(.95):+.1%}]  maxDD [{O[c + '_DD'].quantile(.05):.1%}, {O[c + '_DD'].quantile(.95):.1%}]")
    for c in ('W300', 'FROZEN', 'SPY'):
        d = O.POOL_SH - O[c + '_SH']; print(f"  Sharpe POOL minus {c}: median {d.median():+.2f}, 90% {q(d)}, P(POOL better) {np.mean(d > 0):.0%}")
    r = Rm.POOL.values; sr = r.mean() / r.std(); T = len(r); vt = np.var(np.array(TRIAL_SHARPES) / np.sqrt(252), ddof=1); N = len(TRIAL_SHARPES); g = 0.5772156649
    sr0 = np.sqrt(vt) * ((1 - g) * norm.ppf(1 - 1 / N) + g * norm.ppf(1 - 1 / (N * np.e)))
    dsr = norm.cdf((sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - skew(r) * sr + (kurtosis(r, fisher=False) - 1) / 4 * sr ** 2))
    psr = norm.cdf(sr * np.sqrt(T - 1) / np.sqrt(1 - skew(r) * sr + (kurtosis(r, fisher=False) - 1) / 4 * sr ** 2))
    print(f"  deflated Sharpe: POOL annual {sr * np.sqrt(252):.2f}; expected best-of-{N} by luck {sr0 * np.sqrt(252):.2f}; P(true Sharpe > 0) {psr:.1%}; DSR (P(true Sharpe > best-of-{N} luck)) {dsr:.1%}")

    # ---------------- PART 2: slump measures, fixed sign (higher = deeper slump)
    F = mw_feats(L, 't', 'net'); L['D_MKTGAP'] = -(F.WR50 - F.WR300)
    sc = spy.copy(); L['D_SPYDD'] = [-(sc.iat[k] / sc.iloc[max(0, k - 251):k + 1].max() - 1) if k >= 0 else np.nan for k in (sc.index.searchsorted(t) - 1 for t in L.t)]
    L['D_VIXZ'] = L.VIXZ
    dd = []
    for tk, g in L.groupby('tk'):
        c = RAW[tk].close.copy(); c.index = naive(c.index); c = c.dropna(); hi = c.rolling(252, min_periods=60).max(); ddv = (c / hi - 1)
        for ix, t in zip(g.index, g.t): k = c.index.searchsorted(t) - 1; dd.append((ix, -ddv.iat[k] if k >= 0 else np.nan))
    L['D_STKDD'] = pd.Series(dict(dd)); L['D_STKREC'] = -L.STK_REC
    L = L.join(S[['GATE']], how='left'); L['GATE'] = L.GATE.fillna(False).astype(bool)
    for c in ('POOL',): L['TOP'] = L[c] >= L[c + '_p80']
    D = ['D_MKTGAP', 'D_SPYDD', 'D_VIXZ', 'D_STKDD', 'D_STKREC']; P = L[L.t >= st].copy()
    print(f"\n715 PART 2: slump depth (higher = deeper), deepest minus shallowest quintile mean net, month-clustered t; quintile cuts from 2019-21 flips")
    for c in D:
        cuts = P[P.y_.between(2019, 2021)][c].quantile([.2, .8]).values; P['Q'] = np.where(P[c] >= cuts[1], 5, np.where(P[c] <= cuts[0], 1, 3)); P.loc[P[c].isna(), 'Q'] = np.nan
        line = []
        for lab, m in (('all', P.Q.notna()), ('gate-open', P.Q.notna() & P.GATE), ('POOL top20 open', P.Q.notna() & P.GATE & P.TOP)):
            x = P[m & P.Q.isin([1, 5])].copy(); x['deep'] = (x.Q == 5).astype(float); spread = x[x.deep == 1].net.mean() - x[x.deep == 0].net.mean()
            t = smf.ols('net ~ deep', x).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(x.mon)[0]}).tvalues['deep'] if x.deep.nunique() == 2 else np.nan   # month-clustered
            eras = []
            for _, (a, b) in ERA:
                z = x[x.y_.between(a, b)]; eras.append(z[z.deep == 1].net.mean() - z[z.deep == 0].net.mean() if z.deep.nunique() == 2 and min((z.deep == 1).sum(), (z.deep == 0).sum()) >= 20 else np.nan)
            pos = sum(e > 0 for e in eras if pd.notna(e))
            line.append(f"{lab}: {spread:+.2%} (t {t:+.1f}; eras " + ' '.join(f"{e:+.1%}" for e in eras) + f"; n deep {int((x.deep == 1).sum())} / shallow {int((x.deep == 0).sum())})")
            if lab == 'gate-open': verdict = 'PASS' if spread > 0 and t >= 2 and pos >= 3 else 'fail'; strong = ' (strong, t >= 2.8)' if verdict == 'PASS' and t >= 2.8 else ''
        print(f"  {c:9s} {verdict}{strong}\n     " + '\n     '.join(line))
    print('  gate-open share of deepest-quintile flips: ' + ', '.join(f"{c} {P[P[c] >= P[P.y_.between(2019, 2021)][c].quantile(.8)].GATE.mean():.0%}" for c in D) + f" (all flips {P.GATE.mean():.0%})")
