"""Report 709 part A (declared in IDEOLOGY.md 709): the stock's shrunk win rate (PRATE) on the large-cap screener book, learner+PRATE and PRATE alone."""
import os, sys, glob, json, numpy as np, pandas as pd, warnings, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import UP, N, COST, WINDOW, naive, clean, asof_prior, bars15, intraday_feats, daily_context, SECT
from sklearn.linear_model import LogisticRegression

if __name__ == '__main__':
    bars_dir = os.getenv('TEST_BARS', UP + 'lse_ohlcv_cache'); trades = os.getenv('TEST_TRADES')
    if trades: T = pd.read_pickle(trades)
    else: T = pd.read_parquet(UP + 'xs/ext/wide_T.parquet'); T = T[T.sp & (T.ratio >= 1.5)].copy()
    T['entry'] = naive(T.entry); T['exit'] = naive(T.exit); T = T.sort_values(['entry', 'ratio', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').reset_index(drop=True)
    T['y'] = (T.ret > 0).astype(int); names = sorted(set(T.tk)); RAW = pd.read_pickle(SP + 'daily660.pkl')
    ctx, per = daily_context(RAW, names); OP, CL, parts = {}, {}, []
    for tk in names:
        f = sorted(glob.glob(f'{bars_dir}/{tk}_15m_*.parquet'))
        if not f: print('no bars', tk); continue
        H = bars15(f[-1]); OP[tk] = H.open; CL[tk] = H.close.groupby(H.index.normalize()).last()
        g = T[T.tk == tk]; F = intraday_feats(H, list(g.entry)); F.index = g.index; parts.append(F)
    T = T.join(pd.concat(parts))
    for k, s in ctx.items(): T[k] = [asof_prior(s, e) for e in T.entry]
    for k in ('DBULL', 'DATRP', 'D5', 'RS5', 'N1', 'WBULL', 'WD', 'OWNCTA', 'CORR', 'BETA', 'SBULL', 'SREL'):
        T[k] = [asof_prior(per[t][k], e) if t in per and per[t][k] is not None else np.nan for t, e in zip(T.tk, T.entry)]
    E = pd.read_pickle(SP + 'earn690.pkl') if os.path.exists(SP + 'earn690.pkl') else None                       # earnings reaction in the last 5 sessions (gap sign)
    T['E_UP'] = 0.0; T['E_DN'] = 0.0
    if E is not None:
        E = E.copy(); E['acc'] = pd.to_datetime(E.acc, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
        for tk in names:
            if tk not in RAW or tk not in set(E.tk): continue
            q = clean(RAW[tk]); di = q.index; a = E[E.tk == tk].acc; day = a.dt.normalize(); late = (a.dt.hour * 60 + a.dt.minute) >= 960
            rx = np.unique(np.where(late, np.searchsorted(di.values, day.values, side='right'), np.searchsorted(di.values, day.values, side='left'))); rx = rx[rx < len(di)]
            gap = pd.Series(q.open.values[rx] / q.close.values[np.maximum(rx - 1, 0)] - 1, index=di[rx])
            for ix, e in zip(T.index[T.tk == tk], T.entry[T.tk == tk]):
                k = di.searchsorted(e.normalize()); w = gap[(gap.index <= e.normalize()) & (gap.index >= di[max(0, k - 4)])]
                if len(w): T.loc[ix, 'E_UP'], T.loc[ix, 'E_DN'] = float(w.iloc[-1] > 0), float(w.iloc[-1] <= 0)
    hw, hn = [], []
    for tk, g in T.groupby('tk'):
        ex = g.sort_values('exit')
        for ix, e in zip(g.index, g.entry): m = ex[ex.exit < e].tail(10); hw.append((ix, m.y.mean() if len(m) else np.nan)); hn.append((ix, float(len(m))))
    T['HWIN'] = pd.Series(dict(hw)); T['HN'] = pd.Series(dict(hn)); T['H1F'] = T.h1.astype(float); T['RATIO'] = T.ratio.astype(float)
    ev = T.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr, pool = {}, {}, {}, {}; gw = gn = 0.0; p = 0       # 709 PRATE, point in time
    for ix in T.sort_values('entry').index:
        e = T.at[ix, 'entry']
        while p < len(ev) and ev[p][0] < e: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        base = gw / gn if gn else 0.3; tk = T.at[ix, 'tk']; pr[ix] = (sw.get(tk, 0.0) + 20 * base) / (sn.get(tk, 0.0) + 20); pool[ix] = base
    T['PRATE'] = pd.Series(pr); T['POOLR'] = pd.Series(pool)
    FEATS = ['H1F', 'RATIO', 'RISK15', 'ATRP15', 'RVOL15', 'PUSH15', 'STR15', 'TOD', 'BULL1H', 'RISK1H', 'DBULL', 'DATRP', 'D5', 'RS5', 'N1', 'WBULL', 'WD', 'OWNCTA', 'CORR', 'BETA', 'SBULL', 'SREL',
             'VIXREL', 'VIXZ', 'SPYRV', 'SPYCTA', 'SPYDCTA', 'MKT', 'NFL', 'E_UP', 'E_DN', 'HWIN', 'HN']
    X = T[FEATS].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); print('coverage: ' + ', '.join(f"{f} {X[f].notna().mean():.0%}" for f in FEATS if X[f].notna().mean() < .97)); T[FEATS] = X.fillna(X.median())
    FP = FEATS + ['PRATE']; T['day'] = T.entry.dt.normalize(); T['score'] = np.nan; ex = T.sort_values('exit')
    for d in np.sort(T.day.unique()):
        Wn = ex[ex.exit < d].tail(WINDOW); today = T.index[T.day == d]
        if len(Wn) < WINDOW or Wn.y.nunique() < 2: continue
        m_, s_ = Wn[FP].mean(), Wn[FP].std().replace(0, 1).fillna(1)
        T.loc[today, 'score'] = LogisticRegression(C=0.1, max_iter=500).fit((Wn[FP] - m_) / s_, Wn.y).predict_proba((T.loc[today, FP] - m_) / s_)[:, 1]
    tt = T.entry.values; v = T.score.values; p50 = np.full(len(T), np.nan); p80 = np.full(len(T), np.nan)
    for d in np.unique(T.day.values):
        a, b = np.searchsorted(tt, d - np.timedelta64(90, 'D')), np.searchsorted(tt, d); m = T.day.values == d; w = v[a:b]; w = w[~np.isnan(w)]
        if len(w) >= int(os.getenv('MINH', '100')): p50[m], p80[m] = np.quantile(w, .5), np.quantile(w, .8)
    T['p50'], T['p80'] = p50, p80; S = T[T.score.notna() & T.p50.notna()].copy(); st = S.entry.min()
    S['y_'] = S.entry.dt.year; ERA = (('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))
    print(f"\n709A: {len(T)} candidate trades ({T.tk.nunique()} names), scored from {st:%Y-%m-%d}: {len(S)}")
    for lab, m in (('top 20%', S.score >= S.p80), ('top half', S.score >= S.p50), ('bottom half', S.score < S.p50)):
        print(f"  {lab:11s} " + ' | '.join(f"{n} {S[m & S.y_.between(*yy)].ret.mean():+.2%} win {np.mean(S[m & S.y_.between(*yy)].ret > 0):.0%} (n {int((m & S.y_.between(*yy)).sum())})" for n, yy in ERA))
    def taken(D, key):
        D = D.sort_values(['entry', key, 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; out = []
        for e, x, r, tk in zip(D.entry.values, D.exit.values, D.ret.values, D.tk.values):
            op = [o for o in op if o > e]
            if len(op) >= N: continue
            op.append(x); out.append((tk, pd.Timestamp(e), pd.Timestamp(x), r))
        return out
    allc = pd.DataFrame(CL).sort_index(); Dx = allc.index[allc.index >= st]
    def book(TK):
        Rr = pd.Series(0.0, index=Dx)
        for tk, e, x, r in TK:
            if tk not in OP: continue
            p0, p1 = OP[tk].get(e), OP[tk].get(x)
            if p0 is None or p1 is None or not p0 > 0: p0, p1 = 1.0, 1.0 + r
            d0, d1 = e.normalize(), x.normalize(); c = CL[tk]; mid = c[(c.index >= d0) & (c.index < d1)]
            path = pd.concat([pd.Series([p0], index=[d0 - pd.Timedelta(seconds=1)]), mid, pd.Series([p1 * (1 - COST)], index=[d1])])
            rr = path.pct_change().dropna(); rr.index = rr.index.normalize(); rr = rr.groupby(level=0).apply(lambda z: (1 + z).prod() - 1)
            Rr = Rr.add(rr.reindex(Dx).fillna(0) / N, fill_value=0)
        return Rr
    def stats(s):
        e = (1 + s).cumprod(); y = (s.index[-1] - s.index[0]).days / 365.25; return e.iloc[-1] ** (1 / y) - 1, (e / e.cummax() - 1).min(), s.mean() / s.std() * 252 ** .5
    print('  PRATE thirds (cuts from trades before 2022): ' + ' | '.join(f"{n} " + ' / '.join(f"{S[S.y_.between(*yy) & (S.PRATE <= q1)].ret.mean():+.2%} {S[S.y_.between(*yy) & (S.PRATE > q1) & (S.PRATE <= q2)].ret.mean():+.2%} {S[S.y_.between(*yy) & (S.PRATE > q2)].ret.mean():+.2%}" for q1, q2 in [tuple(S[S.y_ < 2022].PRATE.quantile([1 / 3, 2 / 3]))]) for n, yy in ERA))
    V = {'LIVE': (S, 'RATIO'), 'A1_FILTER': (S[S.score >= S.p50], 'RATIO'), 'A1_TOP': (S[S.score >= S.p80], 'RATIO'), 'A1_RANK': (S, 'score'),
         'A2_SKIP': (S[S.PRATE >= S.POOLR], 'RATIO'), 'A2_RANKP': (S, 'PRATE')}; R = {}
    print(f'\nBook: 6 slots, no breaker, 2bp, daily MTM, from {st:%Y-%m-%d}')
    for nm, (D, key) in V.items():
        TK = taken(D, key); s = book(TK); R[nm] = s; c_, dd, sh = stats(s)
        print(f"  {nm:7s} trades {len(TK):5d} win {np.mean([t[3] > 0 for t in TK]):.0%} | CAGR {c_:+.1%} Sharpe {sh:.2f} maxDD {dd:.1%} | " + ' '.join(f"{n} {stats(s[str(yy[0]):str(yy[1])])[0]:+.1%}/{stats(s[str(yy[0]):str(yy[1])])[1]:.0%}" for n, yy in ERA))
    b = R['LIVE']; cb = stats(b)
    for nm in ('A1_FILTER', 'A1_TOP', 'A1_RANK', 'A2_SKIP', 'A2_RANKP'):
        s = R[nm]; cs = stats(s); ne = sum(stats(s[str(yy[0]):str(yy[1])])[0] >= stats(b[str(yy[0]):str(yy[1])])[0] for _, yy in ERA)
        print(f"  {nm} vs LIVE: Sharpe {cs[2]:.2f} vs {cb[2]:.2f}, maxDD {cs[1]:.1%} vs {cb[1]:.1%}, eras >= {ne}/3 -> {'REPLACE' if cs[2] > cb[2] and cs[1] >= cb[1] and ne >= 2 else 'keep LIVE'}")
    pd.DataFrame(R).to_parquet(SP + 'site709_daily.parquet')
