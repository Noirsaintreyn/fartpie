"""983d (declared): HAR range-vol Monte Carlo touch odds before the weekly bull flip + calibration vs leave-one-leg-out base rates. python -I."""
import sys, json, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M
RAW = '/home/claude/data983/raw/'; LAST = pd.Timestamp('2026-12-28'); LOOK, NP, CAP = 1000, 3000, 104; LEV = np.array([0.5, 1, 1.5, 2, 3])
START = {'IDX_NDX': '1990-01-01', 'IDX_GSPC': '1974-01-01', 'IDX_DJI': '1996-01-01', 'IDX_RUT': '1991-01-01', 'QQQ': '2003-01-01'}
rng = np.random.default_rng(983)
def load(f):
    r = json.load(open(f'{RAW}{f}_1d.json'))['chart']['result'][0]; q = r['indicators']['quote'][0]
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize())
    d = d.dropna(subset=['open', 'high', 'low', 'close']); d = d[(d[['open', 'high', 'low', 'close']] > 0).all(axis=1)]; d['volume'] = d.volume.fillna(0); return d[~d.index.duplicated(keep='last')]
def weekly(d): return d.groupby(d.index - pd.to_timedelta(d.index.weekday, unit='D')).agg(M.AGG)
def watr(W):
    c, h, l = W.close.values, W.high.values, W.low.values; pc = np.r_[np.nan, c[:-1]]
    return pd.Series(np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)).ewm(alpha=1 / 14, adjust=False).mean().values
def touch_odds(d, ti, S0, U, levels_px, iv_daily=None):
    hl = np.log(np.log(d.high.values / d.low.values).clip(1e-5)); x5 = pd.Series(hl).rolling(5).mean().values; x22 = pd.Series(hl).rolling(22).mean().values
    s = np.arange(ti - LOOK, ti); A = np.c_[np.ones(len(s)), hl[s], x5[s], x22[s]]; y = hl[s + 1]
    b = np.linalg.lstsq(A, y, rcond=None)[0]; v = np.var(y - A @ b)
    sig_hat = np.exp(A @ b + v / 2) / 1.665                                   # one-step forecast for days s+1
    c, lo = d.close.values, d.low.values; j = s + 1
    zc = np.log(c[j] / c[j - 1]) / sig_hat; zl = np.log(lo[j] / c[j - 1]) / sig_hat; m = zc.mean(); zc, zl = zc - m, zl - m
    H = CAP * 5; hist = np.empty(22 + H); hist[:22] = hl[ti - 21:ti + 1]
    for h in range(H):
        t = 21 + h; hist[t + 1] = b[0] + b[1] * hist[t] + b[2] * hist[t - 4:t + 1].mean() + b[3] * hist[t - 21:t + 1].mean()
    sig = np.exp(hist[22:] + v / 2) / 1.665; zsd = zc.std(); cc1 = sig[:21].mean() * zsd
    if iv_daily is not None: sig = sig * iv_daily / cc1
    lv = np.log(np.maximum(levels_px, 1e-9) / S0); u = np.log(U / S0)
    logS = np.zeros(NP); act = np.ones(NP, bool); hit = np.zeros((NP, len(lv)), bool); day = 0; wk_end = np.full(NP, CAP)
    for w in range(CAP):
        idx = np.flatnonzero(act)
        if not len(idx): break
        dr = rng.integers(0, len(zc), size=(len(idx), 5)); sg = sig[day:day + 5]
        cum = logS[idx, None] + np.cumsum(zc[dr] * sg, axis=1); prev = np.c_[logS[idx], cum[:, :-1]]
        wl = (prev + zl[dr] * sg).min(axis=1); hit[idx] |= wl[:, None] <= lv[None, :]
        logS[idx] = cum[:, -1]; f = cum[:, -1] > u; act[idx[f]] = False; wk_end[idx[f]] = w + 1; day += 5
    if iv_daily is not None: return hit.mean(0), np.median(wk_end), cc1, b
    return hit.mean(0), np.median(wk_end), sig[0], b
if __name__ == '__main__':
    rows = []; t0 = time.time()
    for sym in ('IDX_NDX', 'IDX_GSPC', 'IDX_DJI', 'IDX_RUT'):
        d = load(sym); W = weekly(d); W = W[W.index <= LAST]; rg, lv, at, fl = M.vec(W); a = watr(W); drg, *_ = M.vec(d); dreg = pd.Series(drg, index=d.index)
        c, l = W.close.values, W.low.values
        for k, sgn in fl:
            if sgn != -1 or k < 30: continue
            nx = np.where(rg[k + 1:] != -1)[0]
            if not len(nx): continue
            e = k + 1 + nx[0]
            for jw in range(k, e):
                ti = np.searchsorted(d.index, W.index[jw] + pd.Timedelta(days=7)) - 1
                if W.index[jw] < pd.Timestamp(START[sym]) or ti - LOOK - 25 < 0: continue
                S0 = c[jw]; assert abs(d.close.values[ti] / S0 - 1) < 1e-9
                U = lv[jw] + .35 * at[jw]; lvl = S0 - LEV * a[jw]
                p, mw, s1, b = touch_odds(d, ti, S0, U, lvl)
                fut = l[jw + 1:e + 1].min()
                rows.append(dict(sym=sym, leg=f'{sym}_{k}', t=W.index[jw], wk=jw - k, wk_left=e - jw, dbear=dreg.iloc[ti] == -1, sig1=s1, mw=mw,
                                 **{f'p{x:g}': p[i] for i, x in enumerate(LEV)}, **{f'y{x:g}': fut <= lvl[i] for i, x in enumerate(LEV)}))
        print(sym, len(rows), f'{time.time() - t0:.0f}s', flush=True)
    R = pd.DataFrame(rows); pd.to_pickle(R, '/home/claude/fartpie/xs/s983d.pkl')
    # current QQQ
    d = load('QQQ'); W = weekly(d); W = W[W.index <= LAST]; rg, lv, at, fl = M.vec(W); a = watr(W); ti = len(d) - 1; S0 = d.close.values[-1]; U = lv[-1] + .35 * at[-1]
    low_leg = W.low.values[-6:].min(); levs = np.r_[S0 - LEV * a[-1], low_leg, S0 - 4 * a[-1]]
    p, mw, s1, b = touch_odds(d, ti, S0, U, levs)
    pd.to_pickle(dict(levs=levs, p=p, mw=mw, s1=s1, b=b, U=U, S0=S0, A=a[-1]), '/home/claude/fartpie/xs/s983d_now.pkl')
    print(f"QQQ now: S0 {S0:.2f} U {U:.2f} weekly ATR {a[-1]:.2f}; HAR daily sigma next {s1:.2%}; coefs {np.round(b, 3)}; model median weeks to the bull flip {mw:.0f}")
    for lv_, pp in zip(levs, p): print(f"   {lv_:.2f} ({lv_ / S0 - 1:+.1%}): vol model {pp:.0%}")
