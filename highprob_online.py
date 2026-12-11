"""Dec 10 2026: ONLINE high-prob selector (research report 705b 'W_O300'; Rey: "this is the current top model"). Dec 11 2026: + PRATE (708 POOL, replaced W_O300 by the declared rule).
Every run it rebuilds the S&P daily bull flips of the last ~3 years from the same daily bars the bot downloads, computes ~35 features per flip
(all known at that flip's close), and for each day refits a logistic regression (C=0.1, standardized on the window) on the 300 most recently EXITED flips,
then scores that day's flips. Today's flip qualifies when its score >= the 80th percentile of the model's own scores over the prior 365 days
(point in time, as tested). Backtest 2017-12 -> 2026-10 as a 6-slot book with the VIX gate: +16.4%/yr, Sharpe 0.95, max DD -27.5%
(frozen selector +15.8%, 0.87, -35.1%); it adapts to the last 2-3 months, which paid after 2022 and cost in 2018-21.
Live difference vs the research run: the options flags (NEG / PCZ / SKZ, ~40 names) are not rebuilt for history here, so they are 0 for every flip
(train and score alike)."""
import json, os, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from vector_pine import run_state_machine
import highprob as HP

HERE = os.path.dirname(os.path.abspath(__file__))
SECT = {k.replace('.', '-'): v for k, v in json.load(open(os.path.join(HERE, 'sp500_sectors.json'))).items()}
F9 = HP.REF['features']
FW = F9 + ['VIXREL', 'VIXZ', 'SPYRV', 'SPYCTA', 'SPYDCTA', 'N1', 'RVR', 'SBULL', 'SREL', 'NEG', 'PCZ', 'SKZ', 'HASOPT', 'LDV', 'HWIN', 'HN', 'WDAY', 'MSIN', 'MCOS', 'WBULL', 'WD', 'OWNCTA', 'CORR', 'BETA', 'NFL', 'FL60',
                'PRATE']   # Dec 11 2026 (708 POOL): the stock's own win rate over ALL its exited flips, shrunk to the market rate: (wins + 20 x pooled) / (n + 20)
WINDOW, C_REG, COST = 300, 0.1, 0.0004
RX_CACHE = os.path.join(HP.LIVE, 'earn_rx'); os.makedirs(RX_CACHE, exist_ok=True)


def cta_pos(c, h, l):
    atr = (h - l).rolling(14).mean(); out = []
    for w in (21, 63, 126):
        tr = np.sign(c - c.shift(w)); pk = c.rolling(w).max(); tg = c.rolling(w).min()
        for k in (3, 4, 5, 6): out.append(((tr > 0) & (c > pk - k * atr)).astype(float) - ((tr < 0) & (c < tg + k * atr)).astype(float))
    return pd.concat(out, axis=1).mean(axis=1).where(atr.notna() & c.shift(126).notna())


def asof(s, t):
    k = s.index.searchsorted(t, side='right') - 1; return s.iat[k] if k >= 0 else np.nan


def reactions_cached(tk, idx, today):
    """earnings reaction dates (as Timestamps) for the name, cached per day (preview and close runs share it)."""
    f = os.path.join(RX_CACHE, f'{tk}.json')
    try:
        j = json.load(open(f))
        if j.get('day') == str(today.date()): return pd.DatetimeIndex(j['dates'])
    except Exception: pass
    rx = HP.earnings_reactions(tk, idx)
    if rx is None: return None
    dates = idx[rx]; json.dump(dict(day=str(today.date()), dates=[str(d.date()) for d in dates]), open(f, 'w')); time.sleep(0.12)   # SEC: stay under 10 requests/s
    return pd.DatetimeIndex(dates)


def build(D, vix, today, need_earn=True, days_back=800):
    """S&P daily bull flips in D (dict tk -> adjusted daily OHLCV, incl. SPY / IWM) with the 705b features for flips of the last `days_back` days;
    older flips keep only (exit, net) for the stock-history feature. Long history (10y) is needed: the weekly vector and the stock history warm up slowly."""
    since = today - pd.Timedelta(days=days_back)
    spy = D['SPY']; sc = spy.close; slr = np.log(sc).diff(); spy_rv = slr.rolling(20).std() * np.sqrt(252); spy_pos = cta_pos(sc, spy.high, spy.low); spy_dpos = spy_pos.diff()
    spy_reg = pd.Series(np.asarray(run_state_machine(spy[['open', 'high', 'low', 'close']].assign(datetime=spy.index))[0]), index=spy.index); iwm = D['IWM'].close
    vrel = (vix <= vix.rolling(20).mean()).astype(float).shift(1); vz = ((vix - vix.rolling(252).mean()) / vix.rolling(252).std()).shift(1)
    names = [t for t in D if t not in ('SPY', 'IWM')]; P = {}
    for tk in names:
        q = D[tk]
        if len(q) < 300: continue
        reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); P[tk] = (np.asarray(reg), np.asarray(lv, float), np.asarray(atr, float))
    REG = pd.DataFrame({tk: pd.Series(P[tk][0], index=D[tk].index) for tk in P}).sort_index()
    bull = (REG == 1).astype(float).where(REG.notna()); nfl = ((REG == 1) & (REG.shift(1) != 1) & REG.shift(1).notna()).sum(axis=1)
    R20 = pd.DataFrame({tk: D[tk].close.pct_change(20) for tk in P}).sort_index(); spy20 = sc.pct_change(20).reindex(R20.index)
    secs = sorted(set(SECT.get(t) for t in P) - {None})
    sbull = {s: bull[[t for t in bull.columns if SECT.get(t) == s]].mean(axis=1) for s in secs}
    srel = {s: R20[[t for t in R20.columns if SECT.get(t) == s]].mean(axis=1) - spy20 for s in secs}
    rows = []
    for tk, (reg, lv, atr) in P.items():
        q = D[tk]; o, h, l, c, v = (q[k].values for k in ('open', 'high', 'low', 'close', 'volume')); idx = q.index; n = len(c)
        flips = np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1; flips = flips[flips >= 260]
        if not len(flips): continue
        cs = q.close; lr = np.log(cs).diff(); rv10 = lr.rolling(10).std(); n1 = (rv10 <= rv10.rolling(20).mean()).astype(float); rvr = rv10 / lr.rolling(60).std()
        ldv = np.log((cs * q.volume).rolling(20).median().clip(lower=1)); own = cta_pos(cs, q.high, q.low); sp_al = slr.reindex(idx)
        corr = lr.rolling(60).corr(sp_al); beta = lr.rolling(60).cov(sp_al) / sp_al.rolling(60).var()
        W = q.resample('W-FRI').agg(dict(open='first', high='max', low='min', close='last')).dropna(subset=['close'])
        W.index = idx[idx.searchsorted(W.index, side='right') - 1]; W = W[~W.index.duplicated()]
        rw, lw, aw, _ = run_state_machine(W[['open', 'high', 'low', 'close']].assign(datetime=W.index)); rw, lw, aw = np.asarray(rw), np.asarray(lw, float), np.asarray(aw, float)
        dfl = pd.Series(((reg == 1) & (np.r_[0, reg[:-1]] != 1)).astype(float), index=idx); fl60 = dfl.rolling(60).sum().shift(1)
        s5 = HP.sig5(o, h, l, c); sec = SECT.get(tk); rxd = reactions_cached(tk, idx, today) if need_earn else None
        rxi = idx.get_indexer(rxd) if rxd is not None and len(rxd) else np.array([], int); rxi = rxi[rxi >= 0]
        nxt = np.where(reg != 1)[0]
        for i in flips:
            t = idx[i]
            if c[i] < 5 or not atr[i] > 0: continue
            x = nxt[nxt > i]; x = int(x[0]) if len(x) else None
            if t < since: rows.append(dict(tk=tk, t=t, exit=idx[x] if x is not None else pd.NaT, net=(c[x] / c[i] - 1 - 2 * COST) if x is not None else np.nan, old=True)); continue
            push = np.log(c[i] / c[i - 5]); risk = c[i] - (lv[i] - HP.BREAK_ATR * atr[i]); prv = v[i - 64:i - 4]; ib = iwm.reindex(idx[[i - 5, i]]).values
            d = dict(tk=tk, t=t, i=i, px=float(c[i]), exit=idx[x] if x is not None else pd.NaT, net=(c[x] / c[i] - 1 - 2 * COST) if x is not None else np.nan,
                     PUSH_Z=push / s5[i - 5], GAPSHARE=np.sum(np.log(o[i - 4:i + 1] / c[i - 5:i])) / push if push > 0 else np.nan,
                     RVOL=v[i - 4:i + 1].sum() / (prv.sum() / 12) if prv.sum() > 0 else np.nan, RISK=risk / atr[i] if risk > 0 else np.nan, ATRP=np.log(atr[i] / c[i]),
                     MKT=float(asof(spy_reg, t) == 1), RS5=np.log(c[i] / c[i - 5]) - (np.log(ib[1] / ib[0]) if np.all(np.isfinite(ib)) else np.nan), E_UP=0.0, E_DN=0.0)
            w_ = rxi[(rxi >= i - 4) & (rxi <= i)]
            if len(w_):
                j = int(w_.max()); eg = o[j] / c[j - 1] - 1 if j > 0 else np.nan; d['E_UP'], d['E_DN'] = float(eg > 0), float(eg <= 0)
            jw = W.index.searchsorted(t, side='right') - 1
            d.update(VIXREL=asof(vrel, t), VIXZ=asof(vz, t), SPYRV=asof(spy_rv, t), SPYCTA=asof(spy_pos, t), SPYDCTA=asof(spy_dpos, t), N1=n1.iat[i], RVR=rvr.iat[i],
                     SBULL=asof(sbull[sec], t) if sec in sbull else np.nan, SREL=asof(srel[sec], t) if sec in srel else np.nan, NEG=0.0, PCZ=0.0, SKZ=0.0, HASOPT=0.0,
                     LDV=ldv.iat[i], WDAY=t.weekday(), MSIN=np.sin(2 * np.pi * t.month / 12), MCOS=np.cos(2 * np.pi * t.month / 12),
                     WBULL=float(rw[jw] == 1) if jw >= 0 else np.nan, WD=(lw[jw] - c[i]) / aw[jw] if jw >= 0 and aw[jw] > 0 else np.nan,
                     OWNCTA=own.iat[i], CORR=corr.iat[i], BETA=beta.iat[i], NFL=asof(nfl, t), FL60=fl60.iat[i])
            rows.append(d)
    Z = pd.DataFrame(rows)
    if not len(Z): return Z
    Z['y'] = (Z.net > 0).astype(float).where(Z.net.notna())
    hw, hn = [], []                                                                           # stock history: the name's last 10 EXITED flips
    for tk, g in Z.groupby('tk'):
        ex = g[g.exit.notna()].sort_values('exit')
        for ix, t in zip(g.index, g.t):
            m = ex[ex.exit < t].tail(10); hw.append((ix, m.y.mean() if len(m) else np.nan)); hn.append((ix, float(len(m))))
    Z['HWIN'] = pd.Series(dict(hw)); Z['HN'] = pd.Series(dict(hn))
    ev = Z[Z.exit.notna()].sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0   # PRATE (708 POOL), point in time
    for ix in Z.sort_values('t').index:
        t = Z.at[ix, 't']
        while p < len(ev) and ev[p][0] < t: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        tk = Z.at[ix, 'tk']; pr[ix] = (sw.get(tk, 0.0) + 20 * (gw / gn if gn else 0.3)) / (sn.get(tk, 0.0) + 20)
    Z['PRATE'] = pd.Series(pr); Z = Z[Z.get('old', pd.Series(False, index=Z.index)).ne(True)].copy()
    X = Z[FW].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); Z[FW] = X.fillna(X.median())
    return Z.sort_values('t').reset_index(drop=True)


def score_days(Z, days):
    """for each day: fit on the WINDOW most recently exited flips (exit < day), score that day's flips -> Series of scores by Z index."""
    out = pd.Series(np.nan, index=Z.index); ex = Z[Z.exit.notna()].sort_values('exit')
    for d in days:
        Wn = ex[ex.exit < d].tail(WINDOW); today = Z.index[Z.t == d]
        if len(Wn) < WINDOW or Wn.y.nunique() < 2 or not len(today): continue
        m_, s_ = Wn[FW].mean(), Wn[FW].std().replace(0, 1).fillna(1)
        lg = LogisticRegression(C=C_REG, max_iter=500).fit((Wn[FW] - m_) / s_, Wn.y); out.loc[today] = lg.predict_proba((Z.loc[today, FW] - m_) / s_)[:, 1]
    return out


def online(D, today):
    """-> (DataFrame of today's flips with score / cut / qualifies, info dict)."""
    import yfinance as yf
    vx = yf.Ticker('^VIX').history(period='5y', interval='1d', auto_adjust=False)['Close'].dropna(); vx.index = pd.DatetimeIndex(pd.to_datetime(vx.index).date)
    t0 = time.time(); Z = build(D, vx, today); day = D['SPY'].index[-1]
    if not len(Z): return Z, {}
    hist_days = sorted(d for d in Z.t.unique() if day - pd.Timedelta(days=365) <= d < day)
    Z['score'] = score_days(Z, hist_days + [day]); H = Z[(Z.t < day) & Z.score.notna()]
    cut = float(H.score.quantile(.8)) if len(H) >= 100 else np.nan
    T = Z[Z.t == day].copy(); T['cut'] = cut; T['qualifies'] = T.score >= cut
    info = dict(n_flips=len(Z), n_hist=len(H), cut=cut, secs=round(time.time() - t0), window_from=str(Z[Z.exit.notna() & (Z.exit < day)].sort_values('exit').tail(WINDOW).t.min().date()) if Z.exit.notna().any() else None)
    return T, info
