"""Report 722 (declared in IDEOLOGY.md 722): vector forest - votes from 54 vector settings, 4 timeframes and the 5 most-correlated names.
(a) model-free vote filter, (b) the 720 runner forest + votes, (c) VOTE-FLIP remodel system. 54 large caps, 15m / 1h / 4h long flips. Run from the repo root."""
import os, sys, glob, itertools, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import UP, clean, bars15
from report_718_intraday_learner import tf_bars, mstats, day_cut, book, COST, TF_LEN
from report_720_forest_runners import build, FEATS, RF, OWN
from vector_core import compute_atr_series, ema
from vector_pine import _piv, run_state_machine
from sklearn.ensemble import RandomForestClassifier

GRID = list(itertools.product((5, 8, 13), (0.2, 0.35, 0.6), (0.1, 0.15, 0.3), (1, 2)))           # pivot, break, level, confirm (default 8 / .35 / .15 / 1 included)
ATR_LEN, FAST, SLOW, MIN_MOVE, MIN_RATCH = 14, 21, 55, 0.80, 8
VOTES = ['V_PARAM', 'V15', 'V1H', 'V4H', 'VD', 'V_TF', 'V_CORR', 'V_CORRD', 'V_ALL']

def vec(high, low, close, atr, ef, es, P, BRK, LVL, CONF):
    """vector_pine.run_state_machine with the four settings as arguments (regimes only)"""
    n = len(close); pl, ph = _piv(low, P, False), _piv(high, P, True); patr = np.r_[np.full(P, np.nan), atr[:-P]]
    regime, level, bc, ac, lr = 0, np.nan, 0, 0, None; regs = np.zeros(n, np.int8)
    for i in range(n):
        a = atr[i]
        if np.isnan(a) or np.isnan(ef[i]) or np.isnan(es[i]) and regime == 0: regs[i] = regime; continue
        cs = pl[i] - patr[i] * LVL if not np.isnan(pl[i]) and not np.isnan(patr[i]) else np.nan
        cr = ph[i] + patr[i] * LVL if not np.isnan(ph[i]) and not np.isnan(patr[i]) else np.nan
        if regime == 0: regime = 1 if ef[i] >= es[i] else -1; level = low[i] - a * LVL if regime == 1 else high[i] + a * LVL; lr = i
        sb = regime == 1 and close[i] < level - a * BRK; rb = regime == -1 and close[i] > level + a * BRK
        if regime == 1: bc, ac = (bc + 1 if sb else 0), 0
        elif regime == -1: ac, bc = (ac + 1 if rb else 0), 0
        if regime == 1 and bc >= CONF:
            regime, bc, ac = -1, 0, 0; nr = cr if (not np.isnan(cr) and cr > close[i]) else high[i] + a * LVL; level = max(nr, close[i] + a * LVL); lr = i
        elif regime == -1 and ac >= CONF:
            regime, bc, ac = 1, 0, 0; ns = cs if (not np.isnan(cs) and cs < close[i]) else low[i] - a * LVL; level = min(ns, close[i] - a * LVL); lr = i
        elif regime == 1 and not np.isnan(cs) and cs < close[i] and cs > level + a * MIN_MOVE and (lr is None or i - lr >= MIN_RATCH): level, lr = cs, i
        elif regime == -1 and not np.isnan(cr) and cr > close[i] and cr < level - a * MIN_MOVE and (lr is None or i - lr >= MIN_RATCH): level, lr = cr, i
        regs[i] = regime
    return regs

def forest_states():
    cache = SP + 'v722.pkl'
    if os.path.exists(cache): return pd.read_pickle(cache)
    files = {os.path.basename(f).split('_15m_')[0]: f for f in sorted(glob.glob(UP + 'lse_ohlcv_cache/*_15m_*.parquet'))}; out = {}
    for tk, f in files.items():
        H = bars15(f); out[tk] = {}
        for tf in TF_LEN:
            B = tf_bars(H, tf); h, l, c = B.high.values, B.low.values, B.close.values; atr = compute_atr_series(h, l, c, ATR_LEN); ef, es = ema(c, FAST), ema(c, SLOW)
            R = np.vstack([vec(h, l, c, atr, ef, es, *g) for g in GRID]); dflt = R[GRID.index((8, 0.35, 0.15, 1))]
            out[tk][tf] = dict(end=B.end.values, close=c, share=(R == 1).mean(axis=0), dreg=dflt)
        print(f'  {tk}', flush=True)
    pd.to_pickle(out, cache); return out

if __name__ == '__main__':
    A = build(); FS = forest_states(); names = sorted(FS); RAW = pd.read_pickle(SP + 'daily660.pkl'); DR, RET = {}, {}
    for tk in names:
        q = clean(RAW[tk]); DR[tk] = pd.Series(np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]), index=q.index); RET[tk] = q.close.pct_change()
    Rt = pd.DataFrame(RET).dropna(how='all'); days = Rt.index; Rv = Rt.values; peers = {}
    for k in range(60, len(days)):
        w = Rv[k - 60:k]; ok = (~np.isnan(w)).sum(axis=0) >= 50; C = pd.DataFrame(w[:, ok]).corr().values; nm = np.array(names)[ok]
        for a, tk in enumerate(nm): o = np.argsort(-np.where(np.arange(len(nm)) == a, -9, C[a]))[:5]; peers[(days[k], tk)] = list(nm[o])      # window ends at the prior close of days[k]
    def state_at(tk, tf, t):
        d = FS[tk][tf]; k = np.searchsorted(d['end'], np.datetime64(t), side='right') - 1; return (d['dreg'][k] == 1, d['share'][k]) if k >= 0 else (np.nan, np.nan)
    def dstate(tk, t):
        s = DR[tk]; k = s.index.searchsorted(t.normalize()) - 1; return float(s.iat[k] == 1) if k >= 0 else np.nan
    vrows = []
    for ix, tk, tf, t in zip(A.index, A.tk, A.tf, A.t):
        r = dict(ix=ix, V_PARAM=state_at(tk, tf, t)[1], V15=float(state_at(tk, '15m', t)[0]), V1H=float(state_at(tk, '1h', t)[0]), V4H=float(state_at(tk, '4h', t)[0]), VD=dstate(tk, t))
        kd = days.searchsorted(t.normalize()); pp = peers.get((days[kd], tk)) if kd < len(days) else None
        if pp: r['V_CORR'] = np.nanmean([float(state_at(p, tf, t)[0]) for p in pp]); r['V_CORRD'] = np.nanmean([dstate(p, t) for p in pp])
        vrows.append(r)
    V = pd.DataFrame(vrows).set_index('ix'); A = A.join(V); A['V_TF'] = A[['V15', 'V1H', 'V4H', 'VD']].mean(axis=1); A['V_ALL'] = A[['V_PARAM', 'V_TF', 'V_CORR']].mean(axis=1)
    print(f"722: {len(A)} flips with votes; mean V_PARAM at flip {A.V_PARAM.mean():.2f}, V_TF {A.V_TF.mean():.2f}, V_CORR {A.V_CORR.mean():.2f}; coverage V_CORR {A.V_CORR.notna().mean():.0%}", flush=True)
    trn = A.y_.between(2019, 2021) & (A.exit < '2022-01-01')
    for k in OWN[:-1] + ['IVS', 'IVRV']: A[k] = A[k].astype(float).clip(-10, 10).fillna(0)
    FV = FEATS + VOTES; X = A[FV].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); A[FV] = X.fillna(X[trn].median()); lines = []
    for tf in TF_LEN:
        T = A[A.tf == tf].sort_values('t').reset_index(drop=True); tr = T.y_.between(2019, 2021) & (T.exit < '2022-01-01'); thr = T[tr].net.quantile(.9); T['RUN'] = (T.net >= thr).astype(int)
        rf = RandomForestClassifier(**RF).fit(T.loc[tr, FV], T.loc[tr, 'RUN']); T['RFV_FROZEN'] = rf.predict_proba(T[FV])[:, 1]; imp = pd.Series(rf.feature_importances_, index=FV)
        T['RFV_ROLL'] = np.nan
        for m in pd.date_range('2020-01-01', T.t.max(), freq='MS'):
            W = T[(T.exit < m) & (T.exit >= m - pd.Timedelta(days=730))]; cur = (T.t >= m) & (T.t < m + pd.offsets.MonthBegin(1))
            if cur.any() and W.RUN.nunique() == 2: T.loc[cur, 'RFV_ROLL'] = RandomForestClassifier(**RF).fit(W[FV], W.RUN).predict_proba(T.loc[cur, FV])[:, 1]
        T['VOTE'] = T.V_ALL; T['HRV'] = T.HRV22; cd = 365 if tf == '4h' else 90
        for c in ('VOTE', 'HRV', 'RFV_FROZEN', 'RFV_ROLL'): T[c + '_c'] = day_cut(T, c, days=cd)
        print(f"\n{tf} LONG: {len(T)} flips, runner >= {thr:+.2%}. Votes' share of RF importance {imp[VOTES].sum():.0%}; top: " + ', '.join(f"{k} {v:.3f}" for k, v in imp.sort_values(ascending=False).head(8).items()))
        print('  mean net by V_ALL tercile (low / mid / high): ' + ' | '.join(f"{y} " + ' / '.join(f"{g.net.mean():+.2%}" for _, g in T[T.y_.between(a, b)].groupby(pd.qcut(T[T.y_.between(a, b)].V_ALL, 3, labels=False, duplicates='drop'))) for y, (a, b) in (('2018', (2018, 2018)), ('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))))
        for mdl, eras, sample in (('VOTE', ('2018', '19-21', '22-23', '24-26'), lambda S: S), ('RFV_FROZEN', ('2018', '22-23', '24-26'), lambda S: S[~S.y_.between(2019, 2021)]), ('RFV_ROLL', ('20-21', '22-23', '24-26'), lambda S: S[S.t >= '2020-01-01'])):
            S = sample(T[T[mdl].notna() & T[mdl + '_c'].notna() & T.HRV_c.notna()].copy()); top = S[mdl] >= S[mdl + '_c']; caps = []
            for n in eras:
                a, b = {'2018': (2018, 2018), '19-21': (2019, 2021), '20-21': (2020, 2021), '22-23': (2022, 2023), '24-26': (2024, 2026)}[n]; r = S.y_.between(a, b) & (S.RUN == 1); caps.append(top[r].mean() if r.sum() >= 10 else np.nan)
            bdays = pd.bdate_range(S.t.min().normalize(), S.exit.max().normalize()); rnd = []
            for i in range(50):
                g = np.random.default_rng(400 + i); keep = g.random(len(S)) < .2; rnd.append(mstats(book(S[keep], mdl, bdays, g)[0].values)[0])
            r, ntr = book(S[top], mdl, bdays); rh, _ = book(S[S.HRV >= S.HRV_c], 'HRV', bdays); cs, ch = mstats(r.values), mstats(rh.values)
            mon = bdays.to_period('M'); blocks = [np.where(mon == q)[0] for q in mon.unique()]; g = np.random.default_rng(7)
            bs = np.array([[mstats(v[ix])[0] for v in (r.values, rh.values)] for ix in (np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]) for _ in range(2000))]); pb = np.mean(bs[:, 0] > bs[:, 1])
            ok = all(pd.notna(c) and c >= .30 for c in caps) and cs[0] > np.quantile(rnd, .9) and pb >= .8
            line = (f"{tf} {mdl}: capture " + ' / '.join(f"{n} {c:.0%}" for n, c in zip(eras, caps)) + f" | book trades {ntr} CAGR {cs[1]:+.1%} Sharpe {cs[0]:.2f} DD {cs[2]:.1%} | HRV_TOP {ch[1]:+.1%} / {ch[0]:.2f} / {ch[2]:.1%} | "
                    f"random-20% 90th {np.quantile(rnd, .9):.2f} | P(beats HRV_TOP) {pb:.0%} -> {'PASS' if ok else 'fail'}")
            print('  ' + line, flush=True); lines.append(line)
        # (c) VOTE-FLIP remodel vs the default vector's all-flip book
        vr = []
        for tk in names:
            d = FS[tk][tf]; s, c, end = d['share'], d['close'], d['end']; n = len(s)
            for i in np.where((s >= .5) & (np.r_[1.0, s[:-1]] < .5))[0]:
                if i < 30: continue
                j = i + 1
                while j < n and s[j] >= .5: j += 1
                if j < n: vr.append(dict(tk=tk, t=pd.Timestamp(end[i]), exit=pd.Timestamp(end[j]), net=c[j] / c[i] - 1 - 2 * COST))
        VF = pd.DataFrame(vr); VF = VF[VF.t >= '2018-03-01']; DF = T[T.t >= '2018-03-01'][['tk', 't', 'exit', 'net']]; bdays = pd.bdate_range('2018-03-01', max(VF.exit.max(), DF.exit.max()).normalize())
        rv_ = [book(VF.assign(s=0.0), 's', bdays, np.random.default_rng(k))[0] for k in range(10)]; rd_ = [book(DF.assign(s=0.0), 's', bdays, np.random.default_rng(k))[0] for k in range(10)]
        rv, rd = pd.concat(rv_, axis=1).mean(axis=1), pd.concat(rd_, axis=1).mean(axis=1); cv, cdf = mstats(rv.values), mstats(rd.values)
        mon = bdays.to_period('M'); blocks = [np.where(mon == q)[0] for q in mon.unique()]; g = np.random.default_rng(7)
        pb = np.mean([mstats(rv.values[ix])[0] > mstats(rd.values[ix])[0] for ix in (np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]) for _ in range(2000))])
        er = [(mstats(rv[(rv.index.year >= a) & (rv.index.year <= b)].values)[1], mstats(rd[(rd.index.year >= a) & (rd.index.year <= b)].values)[1]) for a, b in ((2018, 2018), (2019, 2021), (2022, 2023), (2024, 2026))]
        ok = pb >= .8 and sum(x >= y for x, y in er) >= 3
        line = (f"{tf} VOTE-FLIP: {len(VF)} trades (default vector {len(DF)}), mean {VF.net.mean():+.2%} median {VF.net.median():+.2%} win {np.mean(VF.net > 0):.0%} (default {DF.net.mean():+.2%} / {DF.net.median():+.2%} / {np.mean(DF.net > 0):.0%}) | "
                f"book CAGR {cv[1]:+.1%} Sharpe {cv[0]:.2f} DD {cv[2]:.1%} vs default {cdf[1]:+.1%} / {cdf[0]:.2f} / {cdf[2]:.1%} | eras " + ' '.join(f"{x:+.1%}/{y:+.1%}" for x, y in er) + f" | P(better) {pb:.0%} -> {'PASS' if ok else 'fail'}")
        print('  ' + line, flush=True); lines.append(line)
    print('\nSUMMARY\n' + '\n'.join(lines))
