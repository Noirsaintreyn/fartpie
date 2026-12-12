"""Report 713 (declared in IDEOLOGY.md 713): dealer-hedging Greeks + vol-surface features inside the 300-flip online learner.
A = large-cap screener trades (709A data, learner+PRATE), B = S&P daily high-prob flips (708 POOL). Run from the repo root.
   python3 xs/report_713_dealer_learner.py A|B"""
import os, sys, glob, json, numpy as np, pandas as pd, warnings, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from sklearn.linear_model import LogisticRegression

GPATH = 'live_data/greeks_daily.parquet'; SEEDDIR = '/home/claude/wt_main/live_data/opt_feat_seed/'
OWN = ['OWN_GZ', 'OWN_NEG', 'OWN_DG', 'OWN_PCZ', 'OWN_SKZ', 'OWN_CHZ', 'OWN_VAZ', 'OWN_VEZ', 'HASG']
MKTD = ['SPY_GZ', 'SPY_GNEG', 'SPY_DG', 'QQQ_GZ', 'QQQ_GNEG', 'SPY_VAZ', 'SPY_VEZ', 'SPY_SKZ']
DEALER = OWN + MKTD; VOL = ['VTS', 'VVIXZ', 'VRP']

def naive(ix):
    ix = pd.to_datetime(ix); return ix.tz_localize(None) if getattr(ix, 'tz', None) is not None else ix

def zs(s, n):
    s = s.astype(float); return (s - s.rolling(n, min_periods=n // 2).mean()) / s.rolling(n, min_periods=n // 2).std()

def prior(s, day):
    """value at the last date strictly before `day` (prior-session close)"""
    d = pd.Timestamp(day).normalize(); k = s.index.searchsorted(d) - 1
    return s.iat[k] if k >= 0 and (d - s.index[k]).days <= 7 else np.nan                          # stale data (> 7 days old, e.g. SPY Greeks end 2025) counts as missing

def yclose(t):
    x = yf.download(t, start='2015-01-01', end='2026-12-11', progress=False, auto_adjust=False)['Close']; x = x.iloc[:, 0] if isinstance(x, pd.DataFrame) else x; x.index = naive(x.index); return x

def dealer_series(spy_close):
    GD = pd.read_parquet(GPATH); GD['d'] = naive(GD.d); mk = {}
    for tk in ('SPY', 'QQQ'):
        g = GD[GD.tk == tk].set_index('d').sort_index(); mk[f'{tk}_GZ'] = zs(g.gamma_net, 252); mk[f'{tk}_GNEG'] = (g.gamma_net < 0).astype(float)
        if tk == 'SPY': mk['SPY_DG'] = mk['SPY_GZ'].diff(); mk['SPY_VAZ'] = zs(g.vanna_net, 252); mk['SPY_VEZ'] = zs(g.vega_net, 252); mk['SPY_SKZ'] = zs(g['skew'], 252)
    vix, v3, vv = yclose('^VIX'), yclose('^VIX3M'), yclose('^VVIX'); rv = np.log(spy_close).diff().rolling(20).std() * np.sqrt(252) * 100
    mk['VTS'] = (vix / v3).dropna(); mk['VVIXZ'] = zs(vv, 252).dropna(); mk['VRP'] = (vix - rv.reindex(vix.index).ffill()).dropna()
    own = {}
    for tk in set(GD.tk) | {os.path.basename(f)[:-4] for f in glob.glob(SEEDDIR + '*.csv')}:
        o = {}
        if os.path.exists(SEEDDIR + tk + '.csv'):
            q = pd.read_csv(SEEDDIR + tk + '.csv', parse_dates=['date']).set_index('date').sort_index(); q.index = naive(q.index)
            o['OWN_PCZ'] = zs(q.pc_vol.clip(upper=20), 126); qg = q.dropna(subset=['gex'])
            if len(qg) > 200: o['OWN_GZ'] = zs(qg.gex, 126); o['OWN_NEG'] = (qg.gex < 0).astype(float); o['OWN_SKZ'] = zs(qg['skew'], 126); o['OWN_CHZ'] = zs(qg.charm, 126)
        g = GD[GD.tk == tk].set_index('d').sort_index()
        if len(g) > 200:
            if 'OWN_GZ' not in o: o['OWN_GZ'] = zs(g.gamma_net, 126); o['OWN_NEG'] = (g.gamma_net < 0).astype(float); o['OWN_SKZ'] = zs(g['skew'], 126)
            o['OWN_VAZ'] = zs(g.vanna_net, 126); o['OWN_VEZ'] = zs(g.vega_net, 126)
        if 'OWN_GZ' in o: o['OWN_DG'] = o['OWN_GZ'].diff()
        own[tk] = o
    return mk, own

def attach(T, tcol, mk, own):
    for k in MKTD + VOL: T[k] = [prior(mk[k], e) for e in T[tcol]]
    for k in OWN[:-1]: T[k] = [prior(own[t][k], e) if t in own and k in own[t] else np.nan for t, e in zip(T.tk, T[tcol])]
    T['HASG'] = T.OWN_GZ.notna().astype(float)
    print('dealer coverage: ' + ', '.join(f"{k} {T[k].notna().mean():.0%}" for k in DEALER + VOL), flush=True)
    for k in OWN[:-1]: T[k] = T[k].astype(float).clip(-10, 10).fillna(0)                          # missing own data -> 0, flagged by HASG (PCZ has no flag: 31 names have it only)
    for k in MKTD + VOL: x = T[k].astype(float).clip(-50, 50); T[k] = x.fillna(x.median())
    return T

def online(T, tcol, feats, window=300, coef_log=None):
    """daily refit on the `window` most recently exited flips (exit < today), C=0.1, standardised on the window"""
    sc = pd.Series(np.nan, index=T.index); ex = T.sort_values('exit'); xv = ex.exit.values; day = T[tcol].dt.normalize()
    for d in np.sort(day.unique()):
        Wn = ex.iloc[:np.searchsorted(xv, d)].tail(window); today = T.index[day == d]
        if len(Wn) < window or Wn.y.nunique() < 2: continue
        m_, s_ = Wn[feats].mean(), Wn[feats].std().replace(0, 1).fillna(1)
        lg = LogisticRegression(C=0.1, max_iter=500).fit((Wn[feats] - m_) / s_, Wn.y); sc[today] = lg.predict_proba((T.loc[today, feats] - m_) / s_)[:, 1]
        if coef_log is not None: coef_log.append(pd.Series(lg.coef_[0], index=feats))
    return sc

def coef_report(log, keys):
    C = pd.DataFrame(log); m, f = C[keys].mean(), (C[keys] > 0).mean()
    return ', '.join(f"{k} {m[k]:+.2f} (pos {f[k]:.0%})" for k in keys)

# ---------------------------------------------------------------- A: large-cap screener (709A pipeline)
def build_A():
    from report_707_learner_largecap import UP, clean, asof_prior, bars15, intraday_feats, daily_context
    cache = SP + 't713A.pkl'
    if os.path.exists(cache): return pd.read_pickle(cache)
    T = pd.read_parquet(UP + 'xs/ext/wide_T.parquet'); T = T[T.sp & (T.ratio >= 1.5)].copy()
    T['entry'] = naive(T.entry); T['exit'] = naive(T.exit); T = T.sort_values(['entry', 'ratio', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').reset_index(drop=True)
    T['y'] = (T.ret > 0).astype(int); names = sorted(set(T.tk)); RAW = pd.read_pickle(SP + 'daily660.pkl')
    ctx, per = daily_context(RAW, names); OP, CL, parts = {}, {}, []
    for tk in names:
        f = sorted(glob.glob(f'{UP}lse_ohlcv_cache/{tk}_15m_*.parquet'))
        if not f: print('no bars', tk); continue
        H = bars15(f[-1]); OP[tk] = H.open; CL[tk] = H.close.groupby(H.index.normalize()).last()
        g = T[T.tk == tk]; F = intraday_feats(H, list(g.entry)); F.index = g.index; parts.append(F)
    T = T.join(pd.concat(parts))
    for k, s in ctx.items(): T[k] = [asof_prior(s, e) for e in T.entry]
    for k in ('DBULL', 'DATRP', 'D5', 'RS5', 'N1', 'WBULL', 'WD', 'OWNCTA', 'CORR', 'BETA', 'SBULL', 'SREL'):
        T[k] = [asof_prior(per[t][k], e) if t in per and per[t][k] is not None else np.nan for t, e in zip(T.tk, T.entry)]
    E = pd.read_pickle(SP + 'earn690.pkl'); T['E_UP'] = 0.0; T['E_DN'] = 0.0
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
    ev = T.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr, pool = {}, {}, {}, {}; gw = gn = 0.0; p = 0
    for ix in T.sort_values('entry').index:
        e = T.at[ix, 'entry']
        while p < len(ev) and ev[p][0] < e: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        base = gw / gn if gn else 0.3; tk = T.at[ix, 'tk']; pr[ix] = (sw.get(tk, 0.0) + 20 * base) / (sn.get(tk, 0.0) + 20); pool[ix] = base
    T['PRATE'] = pd.Series(pr); T['POOLR'] = pd.Series(pool)
    FEATS = ['H1F', 'RATIO', 'RISK15', 'ATRP15', 'RVOL15', 'PUSH15', 'STR15', 'TOD', 'BULL1H', 'RISK1H', 'DBULL', 'DATRP', 'D5', 'RS5', 'N1', 'WBULL', 'WD', 'OWNCTA', 'CORR', 'BETA', 'SBULL', 'SREL',
             'VIXREL', 'VIXZ', 'SPYRV', 'SPYCTA', 'SPYDCTA', 'MKT', 'NFL', 'E_UP', 'E_DN', 'HWIN', 'HN']
    X = T[FEATS].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); T[FEATS] = X.fillna(X.median())
    spy = clean(RAW['SPY']); mk, own = dealer_series(spy.close); T = attach(T, 'entry', mk, own)
    out = dict(T=T, OP=OP, CL=CL, FEATS=FEATS); pd.to_pickle(out, cache); return out

def run_A():
    from report_707_learner_largecap import N, COST
    D = build_A(); T, OP, CL, FEATS = D['T'], D['OP'], D['CL'], D['FEATS']
    base = FEATS + ['PRATE']; V = {'BASE': base, 'DEALER': base + DEALER, 'VOL': base + VOL, 'DV': base + DEALER + VOL}; logs = []
    for nm, fs in V.items(): T['S_' + nm] = online(T, 'entry', fs, coef_log=logs if nm == 'DV' else None); print('scored', nm, flush=True)
    T['day'] = T.entry.dt.normalize(); tt = T.entry.values
    for nm in V:
        v = T['S_' + nm].values; p50 = np.full(len(T), np.nan)
        for d in np.unique(T.day.values):
            a, b = np.searchsorted(tt, d - np.timedelta64(90, 'D')), np.searchsorted(tt, d); w = v[a:b]; w = w[~np.isnan(w)]
            if len(w) >= 100: p50[T.day.values == d] = np.quantile(w, .5)
        T['P_' + nm] = p50
    S = T[T[[f'S_{n}' for n in V] + [f'P_{n}' for n in V]].notna().all(axis=1)].copy(); st = S.entry.min(); S['y_'] = S.entry.dt.year
    ERA = (('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))
    print(f"\n713A: {len(T)} large-cap candidate trades ({T.tk.nunique()} names), common scored sample from {st:%Y-%m-%d}: {len(S)}; HASG share {S.HASG.mean():.0%}")
    print('  what the learner learned (DV model, mean standardised coef, share of days > 0): ' + coef_report(logs, DEALER + VOL))
    for nm in V:
        m = S['S_' + nm] >= S['P_' + nm]; print(f"  top half {nm:6s} " + ' | '.join(f"{n} {S[m & S.y_.between(*yy)].ret.mean():+.2%} win {np.mean(S[m & S.y_.between(*yy)].ret > 0):.0%}" for n, yy in ERA))
    def taken(Dd, key):
        Dd = Dd.sort_values(['entry', key, 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; out = []
        for e, x, r, tk in zip(Dd.entry.values, Dd.exit.values, Dd.ret.values, Dd.tk.values):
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
    B = {'LIVE': (S, 'RATIO'), 'A2_SKIP': (S[S.PRATE >= S.POOLR], 'RATIO')}
    for nm in V: B[f'{nm}_FILTER'] = (S[S['S_' + nm] >= S['P_' + nm]], 'RATIO'); B[f'{nm}_RANK'] = (S, 'S_' + nm)
    R = {}; print(f'\nBook: 6 slots, no breaker, 2bp, daily MTM, from {st:%Y-%m-%d}')
    for nm, (Dd, key) in B.items():
        TK = taken(Dd, key); s = book(TK); R[nm] = s; c_, dd, sh = stats(s)
        print(f"  {nm:14s} trades {len(TK):5d} win {np.mean([t[3] > 0 for t in TK]):.0%} | CAGR {c_:+.1%} Sharpe {sh:.2f} maxDD {dd:.1%} | " + ' '.join(f"{n} {stats(s[str(yy[0]):str(yy[1])])[0]:+.1%}/{stats(s[str(yy[0]):str(yy[1])])[1]:.0%}" for n, yy in ERA))
    for use in ('FILTER', 'RANK'):
        b = R[f'BASE_{use}']; cb = stats(b)
        for nm in ('DEALER', 'VOL', 'DV'):
            s = R[f'{nm}_{use}']; cs = stats(s); ne = sum(stats(s[str(yy[0]):str(yy[1])])[0] >= stats(b[str(yy[0]):str(yy[1])])[0] for _, yy in ERA)
            print(f"  {nm}_{use} vs BASE_{use}: Sharpe {cs[2]:.2f} vs {cb[2]:.2f}, maxDD {cs[1]:.1%} vs {cb[1]:.1%}, eras >= {ne}/3 -> {'REPLACE' if cs[2] > cb[2] and cs[1] >= cb[1] and ne >= 2 else 'keep base'}")
    pd.DataFrame(R).to_parquet(SP + 'r713A_daily.parquet')

# ---------------------------------------------------------------- B: S&P daily high-prob flips (708 POOL)
def run_B():
    from report_697_highprob_book import book, metrics
    from report_705_online_learner import FW
    L = pd.read_pickle(SP + 'e705.pkl'); L = L.sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0                # PRATE as 708 (exits strictly before the flip day)
    for d, g in L.groupby('t'):
        while p < len(ev) and ev[p][0] < d: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        base = gw / gn if gn else 0.3
        for ix, tk in zip(g.index, g.tk): pr[ix] = (sw.get(tk, 0.0) + 20 * base) / (sn.get(tk, 0.0) + 20)
    L['PRATE'] = pd.Series(pr); RAW = pd.read_pickle(SP + 'daily660.pkl'); spy = RAW['SPY'].copy(); spy.index = naive(spy.index)
    mk, own = dealer_series(spy.close.dropna()); L = attach(L, 't', mk, own)
    base = FW + ['PRATE']; V = {'POOL': base, 'DEALER': base + DEALER, 'VOL': base + VOL, 'DV': base + DEALER + VOL}; logs = []
    for nm, fs in V.items(): L[nm] = online(L, 't', fs, coef_log=logs if nm == 'DV' else None); print('scored', nm, flush=True)
    L['y_'] = L.t.dt.year; S = L[L[list(V)].notna().all(axis=1)].copy().sort_values('t'); tt = S.t.values
    for c in V:
        v = S[c].values; cut = np.full(len(S), np.nan)
        for d in np.unique(tt):
            a, b = np.searchsorted(tt, d - np.timedelta64(365, 'D')), np.searchsorted(tt, d)
            if b - a >= 100: cut[tt == d] = np.quantile(v[a:b], .8)
        S[c + '_top'] = np.where(np.isnan(cut), np.nan, (v >= cut).astype(float))
    ERA = (('2018', lambda y: y == 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))
    print(f"\n713B: {len(L)} S&P daily flips, scored from {S.t.min():%Y-%m-%d} (n {len(S)}); own Greeks on {S.HASG.mean():.0%} of flips")
    print('  what the learner learned (DV model, mean standardised coef, share of days > 0): ' + coef_report(logs, DEALER + VOL))
    for c in V:
        tp = S[S[c + '_top'] == 1]; print(f"  top20 {c:6s} n {len(tp):5d} " + ' / '.join(f"{tp[f(tp.y_)].net.mean():+.1%}" for _, f in ERA) + f" | all {tp.net.mean():+.2%} win {np.mean(tp.net > 0):.0%}")
    C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yclose('^VIX'); vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    idx = C_.index; st = S.t.min(); eras = {'2018': (idx >= '2018-01-01') & (idx < '2019-01-01'), '19-21': (idx >= '2019-01-01') & (idx < '2022-01-01'), '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}
    print(f'\nBook, 6 slots, VIX gate, from {st:%Y-%m-%d}'); Bk = {}
    for c in V:
        D = S[(S[c + '_top'] == 1) & S.GATE].assign(score=lambda d: d[c]); eq, tk_, _ = book(D, C_, 6, 'score'); full = metrics(eq, idx >= st); ev_ = {k: metrics(eq, m & (idx >= st)) for k, m in eras.items()}; Bk[c] = (full, ev_)
        print(f"  {c:6s} trades {len(tk_):4d} win {np.mean(tk_ > 0):.0%} | CAGR {full['CAGR']:+.1%} Sharpe {full['Sharpe']:.2f} maxDD {full['MDD']:.1%} | eras " + ' '.join(f"{k} {v['CAGR']:+.1%}" for k, v in ev_.items()))
    b = Bk['POOL']
    for c in ('DEALER', 'VOL', 'DV'):
        g = Bk[c]; ne = sum(g[1][e]['CAGR'] >= b[1][e]['CAGR'] for e in ('19-21', '22-23', '24-26'))
        print(f"  {c} vs POOL: Sharpe {g[0]['Sharpe']:.2f} vs {b[0]['Sharpe']:.2f}, maxDD {g[0]['MDD']:.1%} vs {b[0]['MDD']:.1%}, eras >= {ne}/3 -> {'REPLACE' if g[0]['Sharpe'] > b[0]['Sharpe'] and g[0]['MDD'] >= b[0]['MDD'] and ne >= 2 else 'keep POOL'}")

if __name__ == '__main__':
    run_A() if sys.argv[1] == 'A' else run_B()
