"""Report 692 (declared in IDEOLOGY.md 692): A gap share per unit of risk, B residual run-up share, C percentile paths, D fresh-universe holdout.
Daily bull flips (677 rules): buy at the flip close, sell at the close of the bar that ends the bull state, 4bp/side, R = net / ATRP."""
import sys, numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from vector_core import BREAK_ATR
from report_689_reversal_regime import cl, ERAS, SP
from report_691_followups import contrast, reactions, wilder
PNG = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/report692_percentile_paths.png'
MAIN = '/home/claude/wt_main/live_data/'

# ---- 685 ATRP vol model, exactly as 687 (fit 2019-21 on 15m RV of AAPL AMD MSFT NVDA QQQ)
def rth15(tk):
    q = pd.read_parquet(f'{MAIN}qr_bars/{tk}_15m.parquet'); q.index = pd.to_datetime(q.datetime).dt.tz_localize('UTC').dt.tz_convert('America/New_York').dt.tz_localize(None)
    m = q.index.hour * 60 + q.index.minute; q = q[(m >= 570) & (m < 960) & (q.index.dayofweek < 5)]; return q[~q.index.duplicated()].sort_index()[['open', 'high', 'low', 'close', 'volume']]
rows = []
for tk in ['AAPL', 'AMD', 'MSFT', 'NVDA', 'QQQ']:
    q = rth15(tk); g = q.groupby(q.index.normalize()); D = pd.DataFrame(dict(o=g.open.first(), h=g.high.max(), l=g.low.min(), c=g.close.last(), n=g.close.size())); D = D[D.n >= 20]
    ri = g.apply(lambda x: float(np.sum(np.diff(np.log(np.r_[x.open.values[0], x.close.values])) ** 2))).reindex(D.index); RV = ri + np.log(D.o / D.c.shift()).fillna(0) ** 2
    tr_ = np.maximum(D.h - D.l, np.maximum((D.h - D.c.shift()).abs(), (D.l - D.c.shift()).abs())); atrp = np.log(tr_.ewm(alpha=1 / 14, adjust=False).mean() / D.c)
    rows.append(pd.DataFrame(dict(x=atrp, y5=np.log(np.sqrt(RV[::-1].rolling(5).sum()[::-1].shift(-1) * 252 / 5))), index=D.index))
X = pd.concat(rows).replace([np.inf, -np.inf], np.nan).dropna(); X = X[(X.index.year >= 2019) & (X.index.year <= 2021)]; B5, A5 = np.polyfit(X.x, X.y5, 1)
def sig5(o, h, l, c):
    pc = np.r_[np.nan, c[:-1]]; tr_ = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)
    return np.exp(A5 + B5 * np.log(pd.Series(tr_).ewm(alpha=1 / 14, adjust=False).mean().values / c)) * np.sqrt(5 / 252)

def daily_flips(tk, q, spy_c, rx, elig, keys=None, cost=0.0004):
    q = q.dropna(subset=['open', 'high', 'low', 'close']); q = q[(q.close > 0) & (q.high >= q.low)]
    q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
    if len(q) < 400: return []
    o, h, l, c = (q[k].values.astype(float) for k in ('open', 'high', 'low', 'close')); n = len(c)
    reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg, lv, atr = np.asarray(reg), np.asarray(lv), np.asarray(atr)
    aw = wilder(o, h, l, c); g = np.r_[np.nan, (o[1:] - c[:-1]) / aw[:-1]]; s5 = sig5(o, h, l, c)
    r = np.r_[np.nan, np.diff(np.log(c))]; rs = np.log(spy_c.reindex(q.index).ffill()).diff().values
    out = []
    for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
        t = q.index[i]
        if keys is not None and (tk, t) not in keys: continue
        if keys is None and (i < 260 or t < pd.Timestamp('2017-06-01')): continue
        if not atr[i] > 0 or i < 270: continue
        x = next((j for j in range(i + 1, n) if reg[j] != 1), None)
        if x is None: continue
        net = c[x] / c[i] - 1 - 2 * cost; risk = c[i] - (lv[i] - BREAK_ATR * atr[i])
        push = np.log(c[i] / c[i - 5]); wv = slice(i - 4, i + 1)
        d = dict(tk=tk, t=t, R=float(np.clip(net / (atr[i] / c[i]), -30, 60)), net=net, PUSH_Z=push / s5[i - 5], GAPSHARE=np.sum(np.log(o[wv] / c[i - 5:i])) / push if push > 0 else np.nan,
                 RISK=risk / atr[i] if risk > 0 else np.nan, RET_Rc=float(np.clip((c[x] - c[i]) / risk, -5, 30)) if risk > 0 else np.nan,
                 RUN2R=float((h[i + 1:x + 1].max() - c[i]) / risk >= 2) if risk > 0 else np.nan, DGAP=float(np.nanmin(g[i - 4:i + 1]) <= -1.0))
        yy, xx = r[i - 260:i - 20], rs[i - 260:i - 20]; ok = np.isfinite(yy) & np.isfinite(xx); tot = np.nansum(r[i - 9:i + 1])
        if ok.sum() >= 150 and tot > 0 and np.isfinite(rs[i - 9:i + 1]).all():
            beta = np.polyfit(xx[ok], yy[ok], 1)[0]; d['RSHARE'] = np.sum(r[i - 9:i + 1] - beta * rs[i - 9:i + 1]) / tot
        if elig:
            w = rx[(rx >= i - 4) & (rx <= i)]; j = w.max() if len(w) else -1
            d.update(EARN=float(len(w) > 0), NONE=float(not np.any((rx >= i - 20) & (rx <= i))), EGAP=(o[j] / c[j - 1] - 1) if j > 0 else np.nan)
        if i + 20 < n:
            d['PATH'] = (c[i:i + 21] - c[i]) / aw[i]; d['BEST'] = (np.maximum.accumulate(c[i:i + 21]) - c[i]) / aw[i]
        out.append(d)
    return out

def build(RAW, E, keys=None):
    E = E.copy(); E['acc'] = pd.to_datetime(E.acc, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    cnt = E[E.acc >= '2017-01-01'].groupby('tk').acc.apply(lambda s: s.dt.normalize().nunique()); elig = set(cnt[cnt >= 8].index)
    spy_c = RAW['SPY'].close; spy_c.index = pd.to_datetime(spy_c.index).tz_localize(None) if getattr(spy_c.index, 'tz', None) else pd.to_datetime(spy_c.index); rows = []
    for tk, q in RAW.items():
        if tk in ('SPY', 'QQQ', 'IWM', 'RSP'): continue
        idx = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
        rx = reactions(E, pd.DatetimeIndex(idx).sort_values(), tk) if tk in elig else np.array([], int)
        rows += daily_flips(tk, q, spy_c, rx, tk in elig, keys)
    Z = pd.DataFrame(rows); num = Z.select_dtypes('number').columns; Z[num] = Z[num].replace([np.inf, -np.inf], np.nan); Z['y'] = Z.t.dt.year; Z['mon'] = Z.t.dt.to_period('M').astype(str); Z['ELIG'] = Z.EARN.notna()
    Z['E_UP'] = ((Z.EARN == 1) & (Z.EGAP > 0)).astype(float); Z['E_DN'] = ((Z.EARN == 1) & (Z.EGAP <= 0)).astype(float); return Z

def tri(x, lo, hi): return pd.Series(np.where(x >= hi, 1.0, np.where(x <= lo, 0.0, np.nan)), index=x.index)

def holdout(Z, ind, col, lab, sgn):
    ind = pd.Series(ind, index=Z.index).astype(float); a = cl(Z, ind, col); er = [cl(Z[f(Z.y)], ind[f(Z.y)], col)[0] for _, f in ERAS]
    ok = (a[0] == a[0]) and np.sign(a[0]) == sgn and a[1] * sgn >= 1.65 and sum(np.sign(e) == sgn for e in er if e == e) >= 3
    print(f"  {lab:34s} [{col}] {Z[ind == 1][col].mean():+.3f} (n {a[2]}) vs {Z[ind == 0][col].mean():+.3f} (n {a[3]}) | diff {a[0]:+.3f} [t {a[1]:+.1f}] | eras "
          + ' '.join(f'{e:+.3f}' for e in er) + f" | hyp {'+' if sgn > 0 else '-'} -> {'HOLDOUT PASS' if ok else 'fail'}"); return ok

if __name__ == '__main__':
    P0 = pd.read_pickle(SP + 'e691.pkl'); keys = set(zip(P0.tk, P0.t))
    Z = build(pd.read_pickle(SP + 'daily660.pkl'), pd.read_pickle(SP + 'earn690.pkl'), keys)
    Z = Z.merge(P0[['tk', 't', 'R', 'F_SD']].rename(columns={'R': 'R677'}), on=['tk', 't'], how='inner')
    print(f"692 panel: {len(Z)} flips rebuilt; R vs 677: corr {np.corrcoef(Z.R, Z.R677)[0, 1]:.4f}, max diff {np.abs(Z.R - Z.R677).max():.3f}")
    tr = Z.y.between(2019, 2021)
    scut = Z[tr].PUSH_Z.quantile(2 / 3); S = Z[Z.PUSH_Z >= scut].copy(); g_lo, g_hi = S[S.y.between(2019, 2021)].GAPSHARE.quantile([1 / 3, 2 / 3]).values
    gall = Z[tr].GAPSHARE.quantile(2 / 3); r_lo, r_hi = Z[tr].RSHARE.quantile([1 / 3, 2 / 3]).values
    print(f"frozen cuts: STRONG PUSH_Z >= {scut:.3f}; GAPSHARE inside STRONG {g_lo:.3f} / {g_hi:.3f}; GAPSHARE all-flip top third {gall:.3f}; RSHARE {r_lo:.3f} / {r_hi:.3f}")

    print('\nA  GAPSHARE PER UNIT OF RISK (inside STRONG, top vs bottom third)')
    S['GT'] = tri(S.GAPSHARE, g_lo, g_hi); Sg = S[S.GT.notna()]
    print(f"  median RISK: top {Sg[Sg.GT == 1].RISK.median():.2f} ATR vs bottom {Sg[Sg.GT == 0].RISK.median():.2f}")
    contrast(Sg, Sg.GT, 'R', 'A R (reference, 687)', +1); contrast(Sg, Sg.GT, 'RET_Rc', 'A return / initial risk', +1); contrast(Sg, Sg.GT, 'RUN2R', 'A P(peak >= 2x risk)', +1)
    coefs = {}
    for lab, s in (('train', Sg[Sg.y.between(2019, 2021)]), ('test', Sg[~Sg.y.between(2019, 2021)])):
        s = s.dropna(subset=['RISK']); grp = pd.factorize(s.mon)[0]
        m0 = sm.OLS(s.R.values, sm.add_constant(s.GT.values)).fit(cov_type='cluster', cov_kwds={'groups': grp})
        m1 = sm.OLS(s.R.values, sm.add_constant(np.c_[s.GT.values, s.RISK.values, s.RISK.values ** 2])).fit(cov_type='cluster', cov_kwds={'groups': grp})
        coefs[lab] = (m0.params[1], m1.params[1]); print(f"  {lab}: R ~ GT {m0.params[1]:+.3f} [t {m0.tvalues[1]:+.1f}] -> with RISK + RISK^2 {m1.params[1]:+.3f} [t {m1.tvalues[1]:+.1f}] (n {len(s)})")
    trd = cl(Sg[Sg.y.between(2019, 2021)], Sg[Sg.y.between(2019, 2021)].GT, 'RET_Rc')[0]; ted = cl(Sg[~Sg.y.between(2019, 2021)], Sg[~Sg.y.between(2019, 2021)].GT, 'RET_Rc')[0]
    surv = trd > 0 and ted > 0 and all(v[1] >= 0.5 * v[0] > 0 for v in coefs.values())
    print(f"  A verdict: {'SURVIVES' if surv else 'DOWNGRADED'} (risk-scaled diff train {trd:+.3f} / test {ted:+.3f}; controlled coef kept " + ', '.join(f"{k} {v[1] / v[0]:.0%}" for k, v in coefs.items()) + ')')

    print('\nB  RESIDUAL RUN-UP SHARE (10 sessions, beta vs SPY), top vs bottom third')
    print(f"  RSHARE available on {Z.RSHARE.notna().mean():.0%}; corr with GAPSHARE {Z[['RSHARE', 'GAPSHARE']].corr().iloc[0, 1]:+.2f}")
    Z['RT'] = tri(Z.RSHARE, r_lo, r_hi); okB1 = contrast(Z, Z.RT, 'R', 'B R', +1); okB2 = contrast(Z, Z.RT, 'RET_Rc', 'B return / initial risk', +1); contrast(Z, Z.RT, 'RUN2R', 'B P(peak >= 2x risk)', +1)

    print('\nC  PERCENTILE PATHS (k = 0..20; median close path and 90th pct of running best close, ATR)')
    Zp = Z[Z.PATH.notna()].copy(); Zp['F_GAP'] = (Zp.GAPSHARE >= gall).astype(float); Zp['RS_TOP'] = (Zp.RSHARE >= r_hi).astype(float)
    flags = (('F_GAP', 'gap-built push'), ('F_SD', 'sweep + displacement'), ('DGAP', 'down gap <= -1 ATR in 5d'), ('E_DN', 'gap-down earnings in 5d'), ('RS_TOP', 'residual run-up top third'))
    PA, BE = np.vstack(Zp.PATH.values), np.vstack(Zp.BEST.values); months = pd.factorize(Zp.mon)[0]; rng = np.random.default_rng(692)
    def bands(mask, arr, pct, reps=200):
        idx = np.where(mask)[0]; mo = months[idx]; um = np.unique(mo); by = {m_: idx[mo == m_] for m_ in um}; est = np.percentile(arr[idx], pct, axis=0); bs = []
        for _ in range(reps):
            pick = np.concatenate([by[m_] for m_ in rng.choice(um, len(um))]); bs.append(np.percentile(arr[pick], pct, axis=0))
        return est, np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)
    res = {}
    for f, lab in flags:
        for val in (1, 0):
            mk = (Zp[f] == val).values; res[(f, val)] = (bands(mk, BE, 90), bands(mk, PA, 50), int(mk.sum()))
        (b1, m1, n1), (b0, m0, n0) = res[(f, 1)], res[(f, 0)]
        print(f"  {lab:28s} on n {n1:5d}: p90 best k5/k10/k20 {b1[0][5]:.2f}/{b1[0][10]:.2f}/{b1[0][20]:.2f} [k20 band {b1[1][20]:.2f}-{b1[2][20]:.2f}], median close k20 {m1[0][20]:+.2f} [{m1[1][20]:+.2f}, {m1[2][20]:+.2f}]"
              f" | off: p90 best {b0[0][5]:.2f}/{b0[0][10]:.2f}/{b0[0][20]:.2f}, median k20 {m0[0][20]:+.2f}")
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 5, figsize=(17, 7), sharex=True, sharey='row'); kk = np.arange(21)
        for j, (f, lab) in enumerate(flags):
            for val, colr, nm in ((1, '#c2410c', 'on'), (0, '#64748b', 'off')):
                (b, m, nn) = res[(f, val)]
                ax[0, j].plot(kk, b[0], color=colr, lw=2, label=f'{nm} (n {nn:,})'); ax[0, j].fill_between(kk, b[1], b[2], color=colr, alpha=.18, lw=0)
                ax[1, j].plot(kk, m[0], color=colr, lw=2, label=f'{nm}'); ax[1, j].fill_between(kk, m[1], m[2], color=colr, alpha=.18, lw=0)
            ax[0, j].set_title(lab, fontsize=10.5, loc='left'); ax[0, j].legend(frameon=False, fontsize=8.5, loc='upper left')
            for a in ax[:, j]: a.grid(alpha=.25); a.axhline(0, color='#cbd5e1', lw=1)
            ax[1, j].set_xlabel('sessions after the flip close')
        ax[0, 0].set_ylabel('90th pct of best close so far (ATR)'); ax[1, 0].set_ylabel('median close move (ATR)')
        fig.suptitle('692C: tail (top) and typical (bottom) paths after daily bull flips, flag on vs off, 95% month-bootstrap bands', x=0.01, ha='left', fontsize=12)
        fig.tight_layout(); fig.savefig(PNG, dpi=140); print(f"  chart: {PNG}")
    except Exception as e: print('  chart failed', e)

    print('\nD  FRESH-UNIVERSE HOLDOUT (cuts frozen from the panel; one-sided t >= 1.65 and >= 3 of 4 eras)')
    HR = pd.read_pickle(SP + 'hold692_daily.pkl'); H = build(HR, pd.read_pickle(SP + 'hold692_earn.pkl'))
    print(f"  holdout: {len(HR) - 1} names kept, {len(H)} daily bull flips {H.t.min():%Y-%m} -> {H.t.max():%Y-%m}; mean R {H.R.mean():+.2f} (panel {Z.R.mean():+.2f}); earnings-eligible names {H[H.ELIG].tk.nunique()}")
    HS = H[H.PUSH_Z >= scut].copy(); HS['GT'] = tri(HS.GAPSHARE, g_lo, g_hi); HSg = HS[HS.GT.notna()]
    okD = {}
    okD['i GAPSHARE in STRONG (R)'] = holdout(HSg, HSg.GT, 'R', 'i GAPSHARE top vs bottom, STRONG', +1)
    holdout(HSg, HSg.GT, 'RET_Rc', 'i same, return / initial risk', +1)
    He = H[H.ELIG]
    okD['ii E_DN vs NONE'] = holdout(He, np.where(He.E_DN == 1, 1.0, np.where(He.NONE == 1, 0.0, np.nan)), 'R', 'ii E_DN vs NONE', -1)
    okD['ii E_UP vs E_DN'] = holdout(He, np.where(He.E_UP == 1, 1.0, np.where(He.E_DN == 1, 0.0, np.nan)), 'R', 'ii E_UP vs E_DN', +1)
    okD['iii RSHARE'] = holdout(H, tri(H.RSHARE, r_lo, r_hi), 'R', 'iii RSHARE top vs bottom', +1)
    # (iv) 1h D_VOL on the 120 most liquid holdout names
    H1 = pd.read_pickle(SP + 'hold692_1h.pkl'); rows = []
    for tk, q in H1.items():
        q = q.copy(); q.index = (q.index.tz_convert('America/New_York').tz_localize(None) if getattr(q.index, 'tz', None) else q.index); mm = q.index.hour * 60 + q.index.minute
        q = q[(mm >= 570) & (mm < 960)]; q = q[~q.index.duplicated()].sort_index()
        if len(q) < 800 or tk not in HR: continue
        o, c = q.open.values.astype(float), q.close.values.astype(float); reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg, atr = np.asarray(reg), np.asarray(atr)
        dq = HR[tk]; dq.index = pd.to_datetime(dq.index).tz_localize(None) if getattr(dq.index, 'tz', None) else pd.to_datetime(dq.index); dv = dq.volume.values.astype(float)
        for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
            if i < 400 or not atr[i] > 0: continue
            x = next((j for j in range(i + 1, len(c)) if reg[j] != 1), None)
            if x is None: continue
            p = dq.index.searchsorted(q.index[i].normalize()) - 1
            if p < 70: continue
            net = c[x] / c[i] - 1 - 2 * 0.0003
            rows.append(dict(tk=tk, t=q.index[i], R=float(np.clip(net / (atr[i] / c[i]), -30, 60)), D_VOL=float(dv[p - 4:p + 1].sum() >= 1.25 * 5 * dv[p - 64:p - 4].mean())))
    I = pd.DataFrame(rows); I['y'] = I.t.dt.year; I['mon'] = I.t.dt.to_period('M').astype(str)
    a = cl(I, I.D_VOL, 'R'); print(f"  iv 1h D_VOL ({I.tk.nunique()} names, {len(I)} flips {I.t.min():%Y-%m} -> {I.t.max():%Y-%m}): on {I[I.D_VOL == 1].R.mean():+.3f} (n {a[2]}) vs off {I[I.D_VOL == 0].R.mean():+.3f} (n {a[3]}) | diff {a[0]:+.3f} [t {a[1]:+.1f}] | by year "
          + ' '.join(f"{y} {cl(I[I.y == y], I[I.y == y].D_VOL, 'R')[0]:+.3f}" for y in sorted(I.y.unique())) + f" -> {'HOLDOUT PASS' if a[0] < 0 and a[1] <= -1.65 else 'fail'}")
    okD['iv 1h D_VOL'] = bool(a[0] < 0 and a[1] <= -1.65)
    print(f"\nVERDICT 692: A {'survives' if surv else 'downgraded'}; B R {'PASS' if okB1 else 'fail'}, B risk {'PASS' if okB2 else 'fail'}; holdout " + ', '.join(f"{k} {'PASS' if v else 'fail'}" for k, v in okD.items()))
    Z.drop(columns=['PATH', 'BEST']).to_pickle(SP + 'e692.pkl'); H.drop(columns=['PATH', 'BEST'], errors='ignore').to_pickle(SP + 'e692h.pkl')
