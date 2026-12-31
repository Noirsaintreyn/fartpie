"""938 (declared in IDEOLOGY before results): one model for big vector setups (daily + 4h flips and rejections, both directions), with a chop / volatility / bias story.
Usage: python3 -I report_938_setup_model.py build|model   (run from the repo root)."""
import sys, glob, json, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; YR = '/home/claude/data938/raw'; OUT = '/home/claude/data938/'
AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}; TODAY = pd.Timestamp('2026-12-30')
ETF = {'SPY', 'QQQ', 'IWM', 'SMH', 'SOXX', 'XLK', 'GLD', 'SLV', 'TLT'}
CHOP = ['ENT20', 'ENT40', 'CHOP14', 'ER20', 'FLIPS60', 'TFFLIPS60']
VOL = ['ATRP', 'ATRP_PCT', 'RV20_PCT', 'VIX', 'VIX_PCT', 'VIX_CHG5', 'VIX_TERM', 'VVIX_R', 'VRP']
BIAS = ['W_AGREE', 'D_AGREE', 'W_DIST', 'AGE', 'NDX_D_AGREE', 'NDX_W_AGREE', 'BREADTH_DIR', 'GOLD_W', 'DXY_W', 'TNX_W']
EVT = ['D', 'IS_FLIP', 'IS_4H', 'IS_INDEX', 'PUSH12', 'CLV', 'RNG_ATR', 'VOLR']
FEATS = CHOP + VOL + BIAS + EVT

def yj(path, daily):
    r = json.load(open(path))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t.normalize() if daily else t).dropna(subset=['close']); d['volume'] = d.volume.fillna(0)
    return d[~d.index.duplicated(keep='last')].sort_index()

def shan(x, nb=10):
    x = x[np.isfinite(x)]
    if len(x) < 5: return np.nan
    lo, hi = x.min(), x.max()
    if hi <= lo: return np.nan
    c = np.bincount(np.minimum(((x - lo) / (hi - lo) * nb).astype(int), nb - 1), minlength=nb) / len(x); c = c[c > 0]; return -(c * np.log(c)).sum() / np.log(nb)

def pct_rank(s, w=252):
    return s.rolling(w, min_periods=120).apply(lambda a: (a <= a[-1]).mean(), raw=True)

def vec(X):
    rg, lv, at, fl = run_state_machine(X[['open', 'high', 'low', 'close', 'volume']]); return np.asarray(rg), np.asarray(lv, float), np.asarray(at, float), [(i, s) for i, s in fl]

def weekly_regime(D):
    W = D.resample('W-FRI').agg(AGG).dropna(subset=['close']); rg, lv, at, fl = vec(W)
    return pd.DataFrame({'wreg': rg, 'wlv': lv, 'wat': at}, index=W.index)

def daily_context(D):
    """features known at each day's close for one name (daily OHLCV)."""
    c, h, l = D.close, D.high, D.low; lr = np.log(c).diff(); pc = c.shift()
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1); atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    F = pd.DataFrame(index=D.index)
    F['ENT20'] = lr.rolling(20).apply(shan, raw=True); F['ENT40'] = lr.rolling(40).apply(shan, raw=True)
    F['CHOP14'] = 100 * np.log10(tr.rolling(14).sum() / (h.rolling(14).max() - l.rolling(14).min())) / np.log10(14)
    F['ER20'] = (c - c.shift(20)).abs() / c.diff().abs().rolling(20).sum()
    rg, lv, at, fl = vec(D); fz = np.zeros(len(D)); fz[[i for i, s in fl]] = 1; F['FLIPS60'] = pd.Series(fz, index=D.index).rolling(60, min_periods=20).sum()
    F['ATRP'] = atr / c; F['ATRP_PCT'] = pct_rank(F.ATRP); F['RV20'] = lr.rolling(20).std() * np.sqrt(252); F['RV20_PCT'] = pct_rank(F.RV20)
    F['dreg'] = rg; F['dlv'] = lv; F['datr_px'] = atr
    st = np.zeros(len(D), int); s0 = 0
    for i in range(len(D)):
        if i == 0 or rg[i] != rg[i - 1]: s0 = i
        st[i] = i - s0
    F['AGE'] = np.log1p(st)
    W = weekly_regime(D); F = F.join(W.reindex(F.index, method='ffill'))   # Friday's weekly bar is complete at Friday's close; Mon-Thu carry the prior Friday's
    F.loc[F.index < W.index[0], ['wreg', 'wlv', 'wat']] = np.nan
    return F, (rg, lv, at, fl)

def market_context(breadth):
    def s(n): return yj(f'{YR}/IDX_{n}_1d.json', True).close
    V, V3, VV, SPX = s('VIX'), s('VIX3M'), s('VVIX'), s('GSPC')
    M = pd.DataFrame({'VIX': V}); M['VIX_PCT'] = pct_rank(M.VIX); M['VIX_CHG5'] = np.log(M.VIX / M.VIX.shift(5))
    M['VIX_TERM'] = V / V3.reindex(M.index); M['VVIX_R'] = VV.reindex(M.index) / V
    rv = np.log(SPX).diff().rolling(20).std() * np.sqrt(252) * 100; M['VRP'] = V - rv.reindex(M.index)
    for n, col in (('NDX', 'NDX'), ('GC=F', 'GOLD'), ('DX-Y.NYB', 'DXY'), ('TNX', 'TNX')):
        D = yj(f'{YR}/IDX_{n}_1d.json', True); W = weekly_regime(D); M[col + '_W'] = W.wreg.reindex(M.index, method='ffill')
        if n == 'NDX': rg, lv, at, fl = vec(D); M['NDX_D'] = pd.Series(rg, index=D.index).reindex(M.index, method='ffill')
    M['BREADTH'] = breadth.reindex(M.index, method='ffill'); return M

def events(X, tf, F, Fshift, name, is_index, flips_tf=None):
    """flips + rejections on X (daily or 4h). F = daily context (row for the event's day for daily events, the PRIOR day for 4h events)."""
    rg, lv, at, fl = vec(X); o, h, l, c, v = (X[k].values for k in ('open', 'high', 'low', 'close', 'volume')); n = len(X); idx = X.index
    fz = np.zeros(n); fz[[i for i, s in fl]] = 1; tff = pd.Series(fz).rolling(60, min_periods=20).sum().values
    nxt = {}
    for sgn in (1, -1):                                   # first flip of sign sgn strictly after each bar
        arr = np.full(n, -1); j = -1; pset = {i for i, s_ in fl if s_ == sgn}
        for i in range(n - 1, -1, -1):
            arr[i] = j
            if i in pset: j = i
        nxt[sgn] = arr
    ev = []; lastev = -10
    flipd = dict(fl)
    for i in range(13, n):
        kind = None
        if i in flipd: kind, d = 'flip', flipd[i]
        elif rg[i - 1] == 1 and rg[i] == 1 and np.isfinite(lv[i - 1]) and l[i] <= lv[i - 1] + .25 * at[i - 1] and c[i] > lv[i - 1] and i - lastev > 3: kind, d = 'rej', 1
        elif rg[i - 1] == -1 and rg[i] == -1 and np.isfinite(lv[i - 1]) and h[i] >= lv[i - 1] - .25 * at[i - 1] and c[i] < lv[i - 1] and i - lastev > 3: kind, d = 'rej', -1
        if kind is None or not np.isfinite(at[i]) or at[i] <= 0: continue
        lastev = i; day = idx[i].normalize(); ctx = Fshift if tf == '4h' else F
        k = ctx.index.searchsorted(day, side='right') - 1   # daily: that day's close; 4h: Fshift row = the prior day's close
        if k < 0: continue
        row = ctx.iloc[k]; datr = row.datr_px
        j = nxt[-d][i]; open_ = j < 0; jj = j if not open_ else n - 1
        mv = (h[i + 1:jj + 1] - c[i]) if d == 1 else (c[i] - l[i + 1:jj + 1])   # directional excursion bar by bar up to the exit (or the data end)
        hit = np.where(mv >= 2 * datr)[0] if datr > 0 and len(mv) else np.array([], int)
        t_big = idx[i + 1 + hit[0]] if len(hit) else pd.NaT
        if not open_:
            ret = d * (c[j] / c[i] - 1); pk_atr = mv.max() / datr if datr > 0 and len(mv) else 0.0
        else: ret = pk_atr = np.nan
        big_known = 1.0 if len(hit) else (0.0 if not open_ else np.nan); t_known = t_big if len(hit) else (idx[j] if not open_ else pd.NaT)
        rngb = h[i] - l[i]
        e = dict(name=name, tf=tf, t=idx[i], day=day, D=d, kind=kind, open=open_, ret=ret, peak_atr=pk_atr, BIG=float(pk_atr >= 2) if not open_ else np.nan, BIGK=big_known, t_known=t_known, WIN=float(ret > 0) if not open_ else np.nan,
                 exit_t=idx[j] if not open_ else pd.NaT, IS_FLIP=float(kind == 'flip'), IS_4H=float(tf == '4h'), IS_INDEX=float(is_index),
                 PUSH12=d * (c[i] - c[i - 12]) / at[i], CLV=((c[i] - l[i]) / rngb if d == 1 else (h[i] - c[i]) / rngb) if rngb > 0 else .5, RNG_ATR=rngb / at[i],
                 VOLR=v[i] / v[i - 20:i].mean() if v[i - 20:i].mean() > 0 else np.nan, TFFLIPS60=tff[i] if tf == '4h' else row.FLIPS60, close=c[i], level=lv[i])
        for f in ('ENT20', 'ENT40', 'CHOP14', 'ER20', 'FLIPS60', 'ATRP', 'ATRP_PCT', 'RV20_PCT', 'AGE'): e[f] = row[f]
        e['W_AGREE'] = float(row.wreg == d) if np.isfinite(row.wreg) else np.nan; e['D_AGREE'] = float(row.dreg == d)
        e['W_DIST'] = d * (c[i] - row.wlv) / row.wat if np.isfinite(row.wlv) and row.wat > 0 else np.nan
        ev.append(e)
    return ev

def lse_bars(f):
    b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b['volume'] = b.volume.fillna(0)
    m = b.index.hour * 60 + b.index.minute; b = b[(m >= 570) & (m < 960)]; mm = b.index.hour * 60 + b.index.minute
    D = b.groupby(b.index.normalize()).agg(AGG); H4 = b.groupby(b.index.normalize() + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(AGG); return D, H4

def yahoo_bars(s):
    D = yj(f'{YR}/{s}_1d.json', True); H = yj(f'{YR}/{s}_60m.json', False); m = H.index.hour * 60 + H.index.minute; H = H[(m >= 570) & (m < 960) & (H.index.minute == 30)]
    td = H[H.index.normalize() == TODAY]
    if len(td) and TODAY not in D.index: D.loc[TODAY] = [td.open.iat[0], td.high.max(), td.low.min(), td.close.iat[-1], td.volume.sum()]
    D = D.sort_index(); mm = H.index.hour * 60 + H.index.minute
    H4 = H.groupby(H.index.normalize() + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(AGG); return D, H4

def build():
    lse = {f.split('/')[-1].split('_15m')[0]: f for f in sorted(glob.glob(LSE + '*_15m_*.parquet'))}; lse.pop('SPY', None)
    U = [s for s in open('/home/claude/data931/universe2.txt').read().split() if s not in ETF]
    # breadth: share of the 55 names on a bull daily vector (LSE daily spliced with Yahoo daily after the LSE end)
    regs = {}
    for s, f in lse.items():
        D, _ = lse_bars(f)
        try: Dy, _ = yahoo_bars(s); D = pd.concat([D, Dy[Dy.index > D.index[-1]]])
        except Exception: pass
        regs[s] = pd.Series(vec(D)[0], index=D.index)
    br = pd.concat(regs, axis=1); breadth = (br == 1).sum(axis=1) / br.notna().sum(axis=1)
    M = market_context(breadth); M.to_pickle(OUT + 'market938.pkl'); print('market context', M.index.min().date(), M.index.max().date(), flush=True)
    ev = []
    for nm, path in (('NDX', 'NDX'), ('SPX', 'GSPC')):                     # index events, daily, 1990+
        D = yj(f'{YR}/IDX_{path}_1d.json', True); D = D[D.index >= '1988-01-01']; F, _ = daily_context(D)
        ev += events(D, 'D', F, F.shift(1), nm, True)
    print('index events', len(ev), flush=True)
    for s in U:
        try:
            if s in lse:
                D, H4 = lse_bars(lse[s]); Dy, H4y = yahoo_bars(s)
                Dx = pd.concat([D, Dy[Dy.index > D.index[-1]]]); H4x = pd.concat([H4, H4y[H4y.index > H4.index[-1]]])
            else: Dx, H4x = yahoo_bars(s)
            F, _ = daily_context(Dx); Fs = F.shift(1)
            ev += events(Dx, 'D', F, Fs, s, False) + events(H4x, '4h', F, Fs, s, False)
        except Exception as e: print('skip', s, e, flush=True)
    E = pd.DataFrame(ev); E = E.merge(M, left_on='day', right_index=True, how='left')
    for col, base in (('NDX_D_AGREE', 'NDX_D'), ('NDX_W_AGREE', 'NDX_W')): E[col] = np.where(E[base].notna(), (E[base] == E.D).astype(float), np.nan)
    E['BREADTH_DIR'] = np.where(E.D == 1, E.BREADTH, 1 - E.BREADTH)
    E.to_pickle(OUT + 'events938.pkl'); print('events', len(E), 'closed', (~E.open).sum(), E.groupby(['tf', 'kind', 'D']).size().to_dict(), flush=True)

if __name__ == '__main__' and sys.argv[1] == 'build': build()

def model():
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    E = pd.read_pickle(OUT + 'events938.pkl').sort_values('t').reset_index(drop=True); E['yr'] = E.day.dt.year
    C = E[~E.open & E.BIG.notna()].copy(); C = C[C.yr >= 1990]; K = E[E.BIGK.notna() & (E.yr >= 1990)].copy()   # K: label known (closed, or open but already reached 2 ATR)
    era = lambda y: np.select([y <= 2017, y == 2018, y.between(2019, 2019), y.between(2020, 2021), y == 2022, y.between(2023, 2024), y >= 2025], ['<=2017', '2018', '2019', '20-21', '2022', '23-24', '25-26'], 'x')
    C['era'] = era(C.yr)
    hgb = lambda: HGB(max_depth=3, learning_rate=.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=80, random_state=0)
    print(f'938: {len(C):,} closed events ({C.yr.min()}-{C.yr.max()}), base BIG {C.BIG.mean():.1%} WIN {C.WIN.mean():.1%}; by side: ' + ', '.join(f"{'long' if d == 1 else 'short'} BIG {g.BIG.mean():.1%} WIN {g.WIN.mean():.1%}" for d, g in C.groupby('D')))
    def report(S, score, cutser, label):
        S = S.assign(sc=score, top=score >= cutser)
        print(f'\n--- {label}: n {len(S):,}, AUC(BIG) {roc_auc_score(S.BIG, S.sc):.3f}, AUC(WIN) {roc_auc_score(S.WIN, S.sc):.3f}')
        for nm, g in (('TOP fifth', S[S.top]), ('rest', S[~S.top])):
            print(f'   {nm:9s} n {len(g):6,} WIN {g.WIN.mean():5.1%} BIG {g.BIG.mean():5.1%} peak(med) {g.peak_atr.median():.2f} ATR ret(mean) {g.ret.mean():+.2%}')
        rows = []
        for e_, g in S.groupby('era'):
            a, b = g[g.top], g[~g.top]
            if len(a) >= 20: rows.append((e_, len(a), a.WIN.mean(), b.WIN.mean(), a.BIG.mean(), b.BIG.mean(), a.ret.mean(), b.ret.mean()))
        print('   by era: ' + ' | '.join(f"{e_} n{n_} WIN {aw:.0%}/{bw:.0%} BIG {ab:.0%}/{bb:.0%} ret {ar:+.1%}/{br:+.1%}" for e_, n_, aw, bw, ab, bb, ar, br in rows))
        for nm, m in (('long', S.D == 1), ('short', S.D == -1), ('daily', S.tf == 'D'), ('4h', S.tf == '4h'), ('flip', S.kind == 'flip'), ('rejection', S.kind == 'rej'), ('index', S.IS_INDEX == 1)):
            g = S[m]
            if g.top.sum() >= 20: print(f'   {nm:9s} top WIN {g[g.top].WIN.mean():.1%} vs {g[~g.top].WIN.mean():.1%} | BIG {g[g.top].BIG.mean():.1%} vs {g[~g.top].BIG.mean():.1%} | ret {g[g.top].ret.mean():+.2%} vs {g[~g.top].ret.mean():+.2%} (n top {g.top.sum()})')
        return S, rows
    # ---- M1: fixed split
    tr = C[C.yr.between(2019, 2021)]; te = C[~C.yr.between(2019, 2021) & (C.yr >= 2018)]
    m1 = hgb().fit(tr[FEATS], tr.BIG); ptr = m1.predict_proba(tr[FEATS])[:, 1]; cut1 = np.quantile(ptr, .8)
    report(te, m1.predict_proba(te[FEATS])[:, 1], cut1, 'M1 (train 2019-21) on the TEST years 2018 + 2022+')
    # ---- M2: monthly refit on the 3,000 most recently exited events, scored out of sample 2019+
    months = pd.period_range('2019-01', '2026-12', freq='M'); sc = pd.Series(np.nan, index=C.index); allsc = pd.Series(np.nan, index=E.index)
    for mo in months:
        st_, en_ = mo.start_time, mo.end_time
        pool = K[K.t_known < st_].sort_values('t_known').tail(3000)
        tgt = E[(E.day >= st_) & (E.day <= en_)]
        if len(pool) < 1000 or not len(tgt): continue
        m = hgb().fit(pool[FEATS], pool.BIGK); p = m.predict_proba(tgt[FEATS])[:, 1]; allsc.loc[tgt.index] = p
    C['M2'] = allsc.reindex(C.index); E['M2'] = allsc
    # rolling 12-month 80th percentile cut, point in time
    t_ = E.day.values; v_ = E.M2.values; cutE = np.full(len(E), np.nan)
    for d in np.unique(t_[~np.isnan(v_)]):
        a, b = np.searchsorted(t_, d - np.timedelta64(365, 'D')), np.searchsorted(t_, d)
        w = v_[a:b]; w = w[np.isfinite(w)]
        if len(w) >= 500: cutE[t_ == d] = np.quantile(w, .8)
    E['CUT'] = cutE; C['CUT'] = E.CUT.reindex(C.index)
    S2 = C[C.M2.notna() & C.CUT.notna()]
    S2r, rows = report(S2, S2.M2.values, S2.CUT.values, 'M2 rolling (3,000 latest exited, monthly refit), out of sample 2019+')
    ok = sum(aw > bw and ar > br for ename, _n, aw, bw, _ab, _bb, ar, br in rows if ename in ('2019', '20-21', '2022', '23-24', '25-26'))
    print(f'\nVERDICT M2: top fifth beats the rest on WIN and mean return in {ok}/5 eras -> {"PASS" if ok >= 4 else "FAIL"}')
    # ---- STORY: one small model per pillar, then a logistic on the three pillar scores (fit on 2019-21, shown on the test years and used for today's calls)
    pill = {'chop': CHOP + ['D', 'IS_4H'], 'vol': VOL + ['D', 'IS_4H'], 'bias': BIAS + ['D', 'IS_4H']}
    PM = {}; Ptr = {}; Pte = {}
    for k, f in pill.items():
        mm = HGB(max_depth=2, learning_rate=.05, max_iter=200, l2_regularization=1.0, min_samples_leaf=150, random_state=0).fit(tr[f], tr.BIG); PM[k] = mm
        Ptr[k] = mm.predict_proba(tr[f])[:, 1]; Pte[k] = mm.predict_proba(te[f])[:, 1]
        print(f'   pillar {k:5s}: test AUC(BIG) {roc_auc_score(te.BIG, Pte[k]):.3f}')
    lgt = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    Ztr = np.column_stack([lgt(Ptr[k]) for k in pill]); Zte = np.column_stack([lgt(Pte[k]) for k in pill]); LG = LogisticRegression(C=1.0).fit(Ztr, tr.BIG)
    print(f'   STORY combined: test AUC(BIG) {roc_auc_score(te.BIG, LG.predict_proba(Zte)[:, 1]):.3f} (M1 full model {roc_auc_score(te.BIG, m1.predict_proba(te[FEATS])[:, 1]):.3f}); weights chop {LG.coef_[0][0]:+.2f} vol {LG.coef_[0][1]:+.2f} bias {LG.coef_[0][2]:+.2f}')
    base_tr = tr.BIG.mean()
    # ---- today's events: M2 refit on the latest 3,000 exited events + the story
    pool = K.sort_values('t_known').tail(3000); mlast = hgb().fit(pool[FEATS], pool.BIGK); cut_now = np.nanmax(E.CUT.values[-500:]) if np.isfinite(E.CUT.values[-500:]).any() else np.nan
    T = E[E.day == TODAY].copy()
    if len(T):
        T['P'] = mlast.predict_proba(T[FEATS])[:, 1]
        for k, f in pill.items(): T['p_' + k] = PM[k].predict_proba(T[f])[:, 1]
        T['STORY'] = LG.predict_proba(np.column_stack([lgt(T['p_' + k].values) for k in pill]))[:, 1]
        T['TOP'] = T.P >= E.CUT.dropna().iloc[-1]
        T = T.sort_values('P', ascending=False); pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
        print(f"\nTODAY {TODAY.date()}: {len(T)} events; top-fifth cut {E.CUT.dropna().iloc[-1]:.3f}; base BIG rate (last 3,000 known) {pool.BIGK.mean():.1%}; pillar base {base_tr:.1%}")
        T['side'] = np.where(T.D == 1, 'LONG', 'SHORT')
        print(T[['name', 'tf', 'kind', 'side', 'close', 'level', 'P', 'TOP', 'p_chop', 'p_vol', 'p_bias', 'STORY']].round(3).to_string(index=False))
        T.to_csv(OUT + 'today938.csv', index=False)
    S2r.to_pickle(OUT + 'm2scores938.pkl')

if __name__ == '__main__' and sys.argv[1] == 'model': model()
