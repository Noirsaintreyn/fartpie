"""Report 695 (declared in IDEOLOGY.md 695): high-probability flip model per universe x timeframe. Target WIN = net > 0 with Rey's fills and the vector exit.
Models fit on TRAIN only: LOGIT, GBM, COUNT (fixed-direction ledger flags), ENS (mean train-percentile rank). Selector = top 20% by a train-frozen cut."""
import sys, os, glob, json, re, numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from vector_core import BREAK_ATR
from report_689_reversal_regime import SP
from report_691_followups import wilder, reactions
from report_692_risk_residual_holdout import X as VX, sig5
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
MAIN = '/home/claude/wt_main/live_data/'
SPX = set(t.replace('.', '-') for t in json.load(open('sp500_tickers.json')))
OPTN = set(os.path.basename(f)[:-4] for f in glob.glob(f'{MAIN}opt_feat_seed/*.csv'))
B1, A1 = np.polyfit(VX.x, VX.y5, 1)  # placeholder overwritten below with the 1-day fit

def naive(ix): return pd.to_datetime(ix).tz_localize(None) if getattr(pd.to_datetime(ix), 'tz', None) else pd.to_datetime(ix)

# ---- 1-day vol forecast (685 ATRP model, fit 2019-21 on 15m RV, as 687)
def _fit1():
    from report_692_risk_residual_holdout import rth15
    rows = []
    for tk in ['AAPL', 'AMD', 'MSFT', 'NVDA', 'QQQ']:
        q = rth15(tk); g = q.groupby(q.index.normalize()); D = pd.DataFrame(dict(o=g.open.first(), h=g.high.max(), l=g.low.min(), c=g.close.last(), n=g.close.size())); D = D[D.n >= 20]
        ri = g.apply(lambda x: float(np.sum(np.diff(np.log(np.r_[x.open.values[0], x.close.values])) ** 2))).reindex(D.index); RV = ri + np.log(D.o / D.c.shift()).fillna(0) ** 2
        tr_ = np.maximum(D.h - D.l, np.maximum((D.h - D.c.shift()).abs(), (D.l - D.c.shift()).abs())); atrp = np.log(tr_.ewm(alpha=1 / 14, adjust=False).mean() / D.c)
        rows.append(pd.DataFrame(dict(x=atrp, y1=np.log(np.sqrt(RV.shift(-1) * 252))), index=D.index))
    X = pd.concat(rows).replace([np.inf, -np.inf], np.nan).dropna(); X = X[(X.index.year >= 2019) & (X.index.year <= 2021)]; return np.polyfit(X.x, X.y1, 1)
B1, A1 = _fit1()
def sig1(o, h, l, c):
    pc = np.r_[np.nan, c[:-1]]; tr_ = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)
    return np.exp(A1 + B1 * np.log(pd.Series(tr_).ewm(alpha=1 / 14, adjust=False).mean().values / c)) * np.sqrt(1 / 252)

# ---- options features (prior day), z vs own prior 60 rows
def opt_table():
    out = {}
    for f in glob.glob(f'{MAIN}opt_feat_seed/*.csv'):
        x = pd.read_csv(f, parse_dates=['date']).sort_values('date').set_index('date')
        z = lambda s: (s - s.rolling(60, min_periods=40).mean().shift(1)) / s.rolling(60, min_periods=40).std().shift(1)
        out[os.path.basename(f)[:-4]] = pd.DataFrame(dict(NEG=(x.gex < 0).astype(float), PCZ=z(x['pc_vol']), SKZ=z(x['skew']), CHZ=z(x['charm'])))
    return out
def opt_asof(OT, tk, day):
    if tk not in OT: return {}
    o = OT[tk]; k = o.index.searchsorted(day) - 1
    if k < 0 or (day - o.index[k]).days > 5: return {}
    return o.iloc[k].to_dict()

def earn_days(E):
    E = E.copy(); E['acc'] = pd.to_datetime(E.acc, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); return E

def daily_ctx(RAW):
    """per name: daily frame with reg (vector), close, open; SPY reg; IWM close"""
    ctx = {}
    for tk, q in RAW.items():
        q = q.dropna(subset=['open', 'high', 'low', 'close']); q = q[(q.close > 0) & (q.high >= q.low)].copy(); q.index = naive(q.index)
        if len(q) < 100: continue
        q['reg'] = np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]); ctx[tk] = q
    return ctx

# ================================================================= DAILY TABLE
def daily_table(E692, RAW, ctx, OT, spy_reg, iwm):
    rows = []
    for tk, z in E692.groupby('tk'):
        if tk not in ctx: continue
        q = ctx[tk]; o, h, l, c, v = (q[k].values.astype(float) for k in ('open', 'high', 'low', 'close', 'volume')); pos = {d: k for k, d in enumerate(q.index)}
        reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); atr = np.asarray(atr)
        for k, t in z.t.items():
            i = pos.get(t)
            if i is None or i < 70: continue
            prv = v[i - 64:i - 4]; ib = iwm.reindex(q.index[[i - 5, i]]).values
            r = dict(k=k, px=c[i], RVOL=v[i - 4:i + 1].sum() / (prv.sum() / 12) if prv.sum() > 0 else np.nan, ATRP=np.log(atr[i] / c[i]) if atr[i] > 0 else np.nan,
                     MKT=float(spy_reg.asof(t) == 1), RS5=np.log(c[i] / c[i - 5]) - (np.log(ib[1] / ib[0]) if np.all(np.isfinite(ib)) else np.nan))
            r.update(opt_asof(OT, tk, t.normalize())); rows.append(r)
    Z = E692.join(pd.DataFrame(rows).set_index('k'), how='inner'); Z['tf'] = 'daily'; Z['grp'] = Z.mon; return Z

# ================================================================= INTRADAY TABLES
def rth(q, bar):
    q = q.copy(); q.index = naive(q.index.tz_convert('America/New_York') if getattr(q.index, 'tz', None) else q.index); mm = q.index.hour * 60 + q.index.minute
    q = q[(mm >= 570) & (mm < 960) & (q.index.dayofweek < 5)]; q = q[~q.index.duplicated()].sort_index()
    if bar == '4h':
        half = np.where(q.index.hour * 60 + q.index.minute < 810, 0, 1); key = [q.index.normalize(), half]
        g = q.groupby(key); q = pd.DataFrame(dict(open=g.open.first(), high=g.high.max(), low=g.low.min(), close=g.close.last(), volume=g.volume.sum()))
        q.index = [d + pd.Timedelta(minutes=570 if hh == 0 else 810) for d, hh in q.index]; q = q.sort_index()
    return q

def intraday_flips(tk, q, n, barmin, dctx, spy_reg, iwm, rx_dates, OT, cost=0.0003):
    o, h, l, c, v = (q[k].values.astype(float) for k in ('open', 'high', 'low', 'close', 'volume')); day = q.index.normalize()
    g = q.groupby(day); Dd = pd.DataFrame(dict(o=g.open.first(), h=g.high.max(), l=g.low.min(), c=g.close.last(), v=g.volume.sum()))
    s1 = pd.Series(sig1(Dd.o.values, Dd.h.values, Dd.l.values, Dd.c.values), index=Dd.index).shift(1); vavg = Dd.v.rolling(20).mean().shift(1) * n / g.size().rolling(20).mean().shift(1)
    first = np.r_[True, day[1:] != day[:-1]]; pc = np.r_[np.nan, c[:-1]]
    reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg, lv, atr = np.asarray(reg), np.asarray(lv), np.asarray(atr)
    dd = dctx.get(tk); rows = []
    for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
        if i < 200 or not atr[i] > 0: continue
        x = next((j for j in range(i + 1, len(c)) if reg[j] != 1), None)
        if x is None: continue
        d0 = day[i]; sd = s1.get(d0, np.nan); va = vavg.get(d0, np.nan)
        if not (sd == sd and va == va and va > 0): continue
        net = c[x] / c[i] - 1 - 2 * cost; risk = c[i] - (lv[i] - BREAK_ATR * atr[i]); w = slice(i - n + 1, i + 1); push = np.log(c[i] / c[i - n])
        r = dict(tk=tk, t=q.index[i], day=d0, y=q.index[i].year, mon=q.index[i].strftime('%Y-%m'), R=float(np.clip(net / (atr[i] / c[i]), -30, 60)), net=net, px=c[i],
                 RISK=risk / atr[i] if risk > 0 else np.nan, RET_Rc=float(np.clip((c[x] - c[i]) / risk, -5, 30)) if risk > 0 else np.nan,
                 PUSH_Z=push / sd, GAPSHARE=np.sum(np.log(o[w][first[w]] / pc[w][first[w]])) / push if push > 0 else np.nan, RVOL=v[w].sum() / va,
                 ATRP=np.log(atr[i] / c[i]), MKT=float(spy_reg.asof(d0 - pd.Timedelta('1D')) == 1),
                 TOD=float((q.index[i].hour * 60 + q.index[i].minute) - 570 + barmin))
        if dd is not None:
            p = dd.index.searchsorted(d0) - 1
            if p >= 6:
                r['D_BULL'] = float(dd.reg.values[p] == 1); ib = iwm.reindex(dd.index[[p - 5, p]]).values
                r['RS5'] = np.log(dd.close.values[p] / dd.close.values[p - 5]) - (np.log(ib[1] / ib[0]) if np.all(np.isfinite(ib)) else np.nan)
                if rx_dates is not None:
                    k0 = dd.index.searchsorted(d0); lo = dd.index[max(k0 - 4, 0)]; hit = [rd for rd in rx_dates if lo <= rd <= d0]
                    if hit:
                        j = dd.index.searchsorted(max(hit)); gp = dd.open.values[j] / dd.close.values[j - 1] - 1 if 0 < j < len(dd) else np.nan
                        r['E_UP'], r['E_DN'] = float(gp > 0), float(gp <= 0)
                    else: r['E_UP'] = r['E_DN'] = 0.0
        r.update(opt_asof(OT, tk, d0)); rows.append(r)
    return rows

def reaction_dates(E, dctx):
    out = {}
    for tk, e in E.groupby('tk'):
        if tk not in dctx: continue
        idx = dctx[tk].index; rx = reactions(e, idx, tk); out[tk] = [idx[j] for j in rx]
    return out

# ================================================================= MODELS
BASE = ['PUSH_Z', 'GAPSHARE', 'RVOL', 'RISK', 'ATRP', 'MKT', 'E_UP', 'E_DN', 'RS5']
INTRA = ['D_BULL', 'TOD']; OPTF = ['NEG', 'PCZ', 'SKZ', 'CHZ']

def cl_t(df, ind, col, grp):
    ok = ind.notna() & df[col].notna(); d, i_ = df[ok], ind[ok]
    if (i_ == 1).sum() < 15 or (i_ == 0).sum() < 15: return np.nan, np.nan
    m = sm.OLS(d[col].values, sm.add_constant(i_.values.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d[grp])[0]}); return m.params[1], m.tvalues[1]

def fit_score(TR, TE_list, feats, tf, full):
    X = TR[feats].astype(float).clip(-50, 50); med = X.median(); mu = X.fillna(med).mean(); sd = X.fillna(med).std().replace(0, 1)
    prep = lambda D: ((D[feats].astype(float).clip(-50, 50).fillna(med) - mu) / sd).values
    y = (TR.net > 0).astype(int).values; Xt = prep(TR)
    lg = LogisticRegression(C=0.5, max_iter=3000).fit(Xt, y)
    gb = HistGradientBoostingClassifier(max_depth=2, max_iter=150, learning_rate=0.05, min_samples_leaf=100, l2_regularization=1.0, random_state=695).fit(Xt, y)
    pz = TR.PUSH_Z.quantile(2 / 3); gs = TR[TR.PUSH_Z >= pz].GAPSHARE.quantile(2 / 3); rv = TR.RVOL.quantile(2 / 3); rk = TR.RISK.quantile(2 / 3)
    def count(D):
        s = ((D.PUSH_Z >= pz) & (D.GAPSHARE >= gs)).astype(float) + D.E_UP.fillna(0) - D.E_DN.fillna(0)
        if tf == 'daily': s = s + (D.RVOL >= rv).astype(float)
        if full: s = s + (D.RISK >= rk).astype(float)
        return s.values
    tr_s = dict(LOGIT=lg.predict_proba(Xt)[:, 1], GBM=gb.predict_proba(Xt)[:, 1], COUNT=count(TR))
    srt = {k: np.sort(v) for k, v in tr_s.items()}; rank = lambda k, s: np.searchsorted(srt[k], s, side='right') / len(srt[k])
    tr_s['ENS'] = np.mean([rank(k, tr_s[k]) for k in ('LOGIT', 'GBM', 'COUNT')], axis=0)
    cuts = {k: np.quantile(v, 0.8) for k, v in tr_s.items()}
    outs = []
    for D in TE_list:
        if D is None or not len(D): outs.append(None); continue
        Xd = prep(D); s = dict(LOGIT=lg.predict_proba(Xd)[:, 1], GBM=gb.predict_proba(Xd)[:, 1], COUNT=count(D))
        s['ENS'] = np.mean([rank(k, s[k]) for k in ('LOGIT', 'GBM', 'COUNT')], axis=0); outs.append(s)
    return tr_s, cuts, outs, lg

def evaluate(lab, TR, TE, HO, feats, tf, full, split_fn, grp):
    tr_s, cuts, (te_s, ho_s), lg = fit_score(TR, [TE, HO], feats, tf, full)
    res = []
    for m in ('LOGIT', 'GBM', 'COUNT', 'ENS'):
        D = TE.copy(); D['TOP'] = (te_s[m] >= cuts[m]).astype(float); D['WIN'] = (D.net > 0).astype(float)
        if D.TOP.sum() < 15 or (D.TOP == 0).sum() < 15: continue
        auc = roc_auc_score(D.WIN, te_s[m]) if D.WIN.nunique() > 1 else np.nan; dw = cl_t(D, D.TOP, 'WIN', grp)
        T, Rr = D[D.TOP == 1], D[D.TOP == 0]
        parts = [cl_t(f, f.TOP, 'WIN', grp)[0] for f in split_fn(D)]
        rr_ok = T.RET_Rc.mean() >= Rr.RET_Rc.mean()
        hd = (np.nan, np.nan, 0)
        if ho_s is not None:
            Hh = HO.copy(); Hh['TOP'] = (ho_s[m] >= cuts[m]).astype(float); Hh['WIN'] = (Hh.net > 0).astype(float); x = cl_t(Hh, Hh.TOP, 'WIN', grp); hd = (x[0], x[1], int(Hh.TOP.sum()))
        need = sum(p == p for p in parts)
        ok = (dw[0] >= 0.05 and dw[1] >= 3 and sum(p > 0 for p in parts if p == p) >= need and rr_ok and (ho_s is None or (hd[0] > 0 and hd[1] >= 1.65)))
        res.append(dict(lab=lab, set='FULL' if full else 'NORISK', model=m, n_tr=len(TR), n_te=len(D), auc=auc, top_share=D.TOP.mean(), win_top=T.WIN.mean(), win_rest=Rr.WIN.mean(), diff=dw[0], t=dw[1],
                        R_top=T.R.mean(), R_rest=Rr.R.mean(), loss_top=T[T.net <= 0].R.mean(), loss_rest=Rr[Rr.net <= 0].R.mean(), rr_top=T.RET_Rc.mean(), rr_rest=Rr.RET_Rc.mean(),
                        parts=' '.join(f'{p:+.3f}' for p in parts), ho_diff=hd[0], ho_t=hd[1], ho_n=hd[2], PASS=ok))
    # calibration (LOGIT) on test
    p = lg.predict_proba(((TE[feats].astype(float).clip(-50, 50).fillna(TR[feats].astype(float).clip(-50, 50).median()) - TR[feats].astype(float).clip(-50, 50).fillna(TR[feats].astype(float).clip(-50, 50).median()).mean())
                          / TR[feats].astype(float).clip(-50, 50).fillna(TR[feats].astype(float).clip(-50, 50).median()).std().replace(0, 1)).values)[:, 1]
    qb = pd.qcut(p, 5, labels=False, duplicates='drop'); cal = ' | '.join(f"{p[qb == b].mean():.0%}->{(TE.net > 0).values[qb == b].mean():.0%}" for b in sorted(set(qb)))
    return res, cal

if __name__ == '__main__':
    RAW = pd.read_pickle(SP + 'daily660.pkl'); HR = pd.read_pickle(SP + 'hold692_daily.pkl'); OT = opt_table()
    ctx = daily_ctx(RAW); hctx = daily_ctx({k: v for k, v in HR.items() if k != 'SPY'}); allctx = {**ctx, **hctx}
    spy_reg = ctx['SPY'].reg; iwm = ctx['IWM'].close
    cache = SP + 'tables695.pkl'
    if os.path.exists(cache): T = pd.read_pickle(cache)
    else:
        T = {}
        D = daily_table(pd.read_pickle(SP + 'e692.pkl'), RAW, ctx, OT, spy_reg, iwm); T['daily'] = D
        T['daily_ho'] = daily_table(pd.read_pickle(SP + 'e692h.pkl'), HR, hctx, OT, spy_reg, iwm)
        E = earn_days(pd.concat([pd.read_pickle(SP + 'earn690.pkl'), pd.read_pickle(SP + 'hold692_earn.pkl')])); RX = reaction_dates(E, allctx)
        H1 = {**pd.read_pickle(SP + 'h1_660.pkl'), **{k: v for k, v in pd.read_pickle(SP + 'h1_695.pkl').items() if k not in ('SPY', 'IWM')}}; HO1 = pd.read_pickle(SP + 'hold692_1h.pkl')
        for tf, n, bm in (('1h', 7, 60), ('4h', 2, 240)):
            for key, src in ((tf, H1), (tf + '_ho', HO1)):
                rows = []
                for tk, q in src.items():
                    qq = rth(q, tf)
                    if len(qq) < 400: continue
                    rows += intraday_flips(tk, qq, n, bm, allctx, spy_reg, iwm, RX.get(tk), OT)
                X = pd.DataFrame(rows); X['tf'] = tf; X['grp'] = X.day.astype(str); T[key] = X; print(key, len(X), flush=True)
        from report_692_risk_residual_holdout import rth15
        rows = []
        for tk in ['AAPL', 'AMD', 'MSFT', 'NVDA', 'QQQ']: rows += intraday_flips(tk, rth15(tk), 26, 15, allctx, spy_reg, iwm, RX.get(tk), OT)
        X = pd.DataFrame(rows); X['tf'] = '15m'; X['grp'] = X.mon; T['15m'] = X
        pd.to_pickle(T, cache)
    for k, X in T.items():
        X['U'] = np.where(X.px < 5, 'SUB5', np.where(X.tk.isin(SPX), 'LARGE', 'MIDSMALL')); X['OPT'] = X.tk.isin(OPTN)
        print(f"{k}: {len(X)} flips, {X.tk.nunique()} names, {X.t.min():%Y-%m} -> {X.t.max():%Y-%m}; win {np.mean(X.net > 0):.1%}; by universe " + ', '.join(f"{u} {np.sum(X.U == u)}" for u in ('LARGE', 'MIDSMALL', 'SUB5')) + f", OPT {int(X.OPT.sum())}")
    ALL, CAL = [], []
    def run(lab, TR, TE, HO, tf, feats, split_fn, grp):
        for full in (True, False):
            f = feats if full else [x for x in feats if x != 'RISK']
            if len(TR) < 400 or len(TE) < 200: print(f'  skip {lab}: train {len(TR)} test {len(TE)}'); return
            r, cal = evaluate(lab, TR, TE, HO, f, tf, full, split_fn, grp); ALL.extend(r); CAL.append((lab, 'FULL' if full else 'NORISK', cal))
    eras = lambda D: [D[D.y <= 2018], D[D.y.between(2019, 2021)], D[D.y.between(2022, 2023)], D[D.y >= 2024]]
    halves = lambda D: [D[D.t < '2026-01-01'], D[D.t >= '2026-01-01']]
    D = T['daily']; Dh = T['daily_ho']
    for u in ('LARGE', 'MIDSMALL', 'SUB5'):
        S = D[D.U == u]; tr = S.y.between(2019, 2021); H = Dh[Dh.U == u] if u != 'LARGE' else None
        run(f'daily {u}', S[tr], S[~tr], H if H is not None and len(H) >= 100 else None, 'daily', BASE, eras, 'mon')
    S = D[D.OPT]; tr = S.y.between(2019, 2021); run('daily OPT', S[tr], S[~tr], None, 'daily', BASE + OPTF, eras, 'mon')
    for tf in ('1h', '4h'):
        X = T[tf]; Xh = T[tf + '_ho']
        for u in ('LARGE', 'MIDSMALL', 'SUB5'):
            S = X[X.U == u]; tr = S.t < '2025-07-01'; H = Xh[Xh.U == u]
            run(f'{tf} {u}', S[tr], S[~tr], H[H.t >= '2025-07-01'] if len(H) >= 100 else None, tf, BASE + INTRA, halves, 'grp')
        S = X[X.OPT]; tr = S.t < '2025-07-01'; run(f'{tf} OPT', S[tr], S[~tr], None, tf, BASE + INTRA + OPTF, halves, 'grp')
    X = T['15m']; tr = X.y.between(2019, 2021); run('15m LARGE (5 names)', X[tr], X[~tr], None, '15m', BASE + INTRA, eras, 'grp')
    S = X[X.OPT]; tr = S.y.between(2019, 2021); run('15m OPT (4 names)', S[tr], S[~tr], None, '15m', BASE + INTRA + OPTF, eras, 'grp')
    R = pd.DataFrame(ALL); pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300); pd.set_option('display.max_columns', 40)
    print('\nRESULTS (test period; top 20% by train-frozen cut; win rates, R, losses in R, return per unit of initial risk; holdout = fresh names)')
    for _, r in R.iterrows():
        print(f"{r.lab:22s} {r['set']:6s} {r.model:5s} AUC {r.auc:.3f} | top {r.top_share:.0%}: win {r.win_top:.1%} vs {r.win_rest:.1%} ({100 * r['diff']:+.1f} pts, t {r['t']:+.1f}) | R {r.R_top:+.2f} vs {r.R_rest:+.2f} | loss {r.loss_top:+.2f} vs {r.loss_rest:+.2f} | per risk {r.rr_top:+.2f} vs {r.rr_rest:+.2f} | parts {r.parts} | holdout {100 * r.ho_diff:+.1f} pts t {r.ho_t:+.1f} (n {r.ho_n}) | {'PASS' if r.PASS else 'fail'}")
    print('\nCALIBRATION (LOGIT, test quintiles: predicted -> realized win rate)')
    for lab, s, cal in CAL: print(f'  {lab:22s} {s:6s} {cal}')
    print(f"\nVERDICT 695: {int(R.PASS.sum())} of {len(R)} cells leverage-ready: " + (', '.join(f"{r.lab} {r.set} {r.model}" for _, r in R[R.PASS].iterrows()) or 'none'))
    R.to_pickle(SP + 'r695.pkl')
