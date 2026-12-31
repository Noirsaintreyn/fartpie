"""951 scan (Dec 30 2026 close -> Dec 31 session): the 942 watchlist re-ranked with the 943-949 findings.
Reads per setup:
 - MOM12: the name's 12-1 month return x side (949: counts on 54 names, same direction on unseen names).
 - HTF: weekly regime of the last completed week agrees (daily setups; 946 confirmed on unseen names) / daily regime agrees (4h setups; 943e).
 - BREADTH: share of the 54 names on a bear daily vector at today's close (948a: long flips best at >= 50%; shorts worst at >= 70%).
 - XR_D: the daily excess-over-noise model (949b 3b feature set, the one that transferred to unseen names), fit on all 54-name daily flips, scoring a typical flip bar
   that closes at the trigger (range = median daily flip bar, volume = 20-day mean).
Run from the repo root."""
import sys, json, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
import report_938_setup_model as R
import report_943_remodel as R9
from vector_pine import run_state_machine
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
TODAY = R.TODAY; AGG = R9.AGG; W = R9.W
L = pd.read_csv('/home/claude/data938/tomorrow942.csv'); HL = pd.read_csv('/home/claude/data938/tomorrow942_hl.csv')
L54 = sorted({f.split('/')[-1].split('_')[0] for f in glob.glob(R9.LSE + '*_15m_*.parquet')} - {'SPY'})

def feat_last(X, s, lv_i, A):
    """943 reads at the last bar (a flip bar for side s with new vector level lv_i)."""
    o, h, l, c = (X[k].values for k in ('open', 'high', 'low', 'close')); i = len(X) - 1
    ema = pd.Series(c).ewm(span=20, adjust=False).mean().values; rraw = np.log(X.close).diff().values; ra = np.log(X.close).diff(); rav = ra.values
    vol = X.volume.astype(float); vm = vol.rolling(20, min_periods=10).mean().shift(1).values
    bvbar = (np.pi / 2) * (ra.abs() * ra.abs().shift(1)).rolling(W, min_periods=W // 2).mean(); sig_prev = np.sqrt(bvbar.shift(1)).values; sig_now = np.sqrt(bvbar).values
    z = rav / sig_prev; xs = np.clip(z, -4, 4); cp10, drift = R9.bocpd(np.where(np.isfinite(xs), xs, np.nan), R9.HAZ, R9.TAU, R9.RMAX); hu, hd = R9.hawkes(z, R9.JZ_CUT, R9.HAWK_DECAY)
    wr = rav[i - W:i]; wr = wr[np.isfinite(wr)]; v1 = wr.var(); s4 = np.convolve(wr, np.ones(4), 'valid')
    rv = (wr ** 2).sum(); bv = (np.pi / 2) * (np.abs(wr[1:]) * np.abs(wr[:-1])).sum() * len(wr) / (len(wr) - 1); sigw = np.sqrt(bv / len(wr))
    stopd = s * (c[i] - lv_i) + 0.35 * A; sp = sig_now[i] * c[i]; d_sd = s * drift[i]; th = 2 * d_sd / sp if sp > 0 else np.nan
    hi40, lo40 = h[i - 40:i + 1].max(), l[i - 40:i + 1].min(); rp = (c[i] - lo40) / (hi40 - lo40) if hi40 > lo40 else .5; rp = rp if s == 1 else 1 - rp
    return dict(ENT40=R9.shan(rraw[i - 40:i + 1]), DIST=abs(c[i] - lv_i) / A, FLIPBAR=(h[i] - l[i]) / A, PUSH12=s * (c[i] - c[i - 12]) / A, EXT_EMA20=s * (c[i] - ema[i]) / A, RANGE_POS=rp,
                VR4=s4.var() / (4 * v1), AC1=np.corrcoef(wr[1:], wr[:-1])[0, 1], PERM=R9.perm_entropy(np.cumsum(wr)), JSHARE=max(rv - bv, 0) / rv,
                SEMI=s * ((wr[wr > 0] ** 2).sum() - (wr[wr < 0] ** 2).sum()) / rv, JZ=s * rav[i] / sigw, HAWK=hu[i] if s == 1 else hd[i], CP10=cp10[i], DRIFT=d_sd,
                FPP=R9.fpp(th, 2 * A, stopd), RVOL=vol.iat[i] / vm[i], side=s, stop_atr=stopd / A, atrp=A / c[i])

# ---- breadth at today's close (54 names, Yahoo daily with today rebuilt from 60m)
regs = {}
for tk in L54:
    try: D, _ = R.yahoo_bars(tk)
    except Exception: continue
    regs[tk] = pd.Series(np.asarray(run_state_machine(D)[0]), index=D.index)
Rg = pd.DataFrame(regs).sort_index(); bs = (Rg == -1).sum(axis=1) / Rg.notna().sum(axis=1)
print(f"BREADTH: {bs.iloc[-1]:.0%} of {Rg.shape[1]} names on a bear daily vector at the {bs.index[-1]:%b %d} close (last 5: " + ', '.join(f"{d:%m-%d} {v:.0%}" for d, v in bs.tail(5).items()) + ')')
spx = R.yj(f'{R.YR}/IDX_GSPC_1d.json', True); sreg = np.asarray(run_state_machine(spx)[0])[-1]
Wk = spx.resample('W-FRI').agg(AGG).dropna(subset=['close']); print(f"S&P 500: daily vector {'bull' if sreg == 1 else 'bear'}, weekly vector {'bull' if np.asarray(run_state_machine(Wk)[0])[-1] == 1 else 'bear'}")

# ---- daily XR model (949b 3b features), fit on all 54-name daily flips
E = pd.read_pickle('/home/claude/data938/events949.pkl'); FS = ['ENT40', 'DIST', 'FLIPBAR', 'PUSH12', 'EXT_EMA20', 'RANGE_POS', 'VR4', 'AC1', 'PERM', 'JSHARE', 'SEMI', 'JZ', 'HAWK', 'CP10', 'DRIFT', 'FPP',
                                                                'RVOL', 'HTF_AGREE', 'MKT_AGREE', 'side', 'stop_atr', 'atrp', 'MOM12']
TR = E[(E.tf == 'D') & E.XR.notna()]; mdl = HGBR(max_depth=3, learning_rate=.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=80, random_state=0).fit(TR[FS], TR.XR)
ptr = mdl.predict(TR[FS]); CUT80, CUT50 = np.quantile(ptr, .8), np.quantile(ptr, .5); MEDFB = TR.FLIPBAR.median()
print(f"daily XR model: {len(TR):,} flips (54 names, 2018-2026); top-fifth cut {CUT80:+.2f}, median {CUT50:+.2f}; typical flip bar {MEDFB:.2f} ATR")

rows = []
for _, r in L.iterrows():
    s = 1 if r.side == 'LONG' else -1
    try: D, H4 = R.yahoo_bars(r.tk)
    except Exception: continue
    lp = np.log(D.close); mom = (lp.shift(21) - lp.shift(252)).iloc[-1]
    dreg = np.asarray(run_state_machine(D)[0])[-1]; Wd = D.resample('W-FRI').agg(AGG).dropna(subset=['close']); wv = np.asarray(run_state_machine(Wd)[0])
    wlast = wv[-2] if Wd.index[-1] >= TODAY else wv[-1]                  # last COMPLETED week (this week is partial)
    htf = (wlast == s) if r.tf == 'D' else (dreg == s)
    xr = np.nan
    if r.tf == 'D' and r.setup == 'flip':
        A = r.atr; c0 = D.close.iat[-1]; flipped = False
        for step in np.arange(0, 0.6, 0.02):            # the smallest close past the trigger that flips once the new bar's range enters the ATR
            px = r.entry + s * step * A; lo = min(c0, px); hi = max(c0, px); ext = max(0, MEDFB * A - (hi - lo))
            nb = pd.DataFrame({'open': [c0], 'high': [hi + (0 if s == 1 else ext)], 'low': [lo - (ext if s == 1 else 0)], 'close': [px], 'volume': [D.volume.iloc[-20:].mean()]}, index=[TODAY + pd.Timedelta('1D')])   # wick opposite the flip
            Y = pd.concat([D[['open', 'high', 'low', 'close', 'volume']], nb]); rg, lv, at, fl = run_state_machine(Y)
            if np.asarray(rg)[-1] == s: flipped = True; break
        if flipped:
            f = feat_last(Y, s, float(np.asarray(lv)[-1]), float(np.asarray(at)[-1])); f.update(HTF_AGREE=s * wlast, MKT_AGREE=s * sreg, MOM12=s * mom); xr = mdl.predict(pd.DataFrame([f])[FS])[0]
    rows.append(dict(tk=r.tk, tf=r.tf, setup=r.setup, side=r.side, close=r.close, trigger=r.entry, sim_close=px if (r.tf == 'D' and r.setup == 'flip' and np.isfinite(xr)) else np.nan, stop=r.stop, risk=r.risk_sh, sh10=r.sh10, sh20=r.sh20, P940=r.P, MOM12=s * mom,
                     mom_ok=bool(s * mom > 0) if np.isfinite(mom) else None, htf_ok=bool(htf), XR_D=xr))
O = pd.DataFrame(rows)
br_ok = (bs.iloc[-1] >= .5)
O['breadth'] = np.where(O.side == 'LONG', 'favours longs' if br_ok else 'neutral', 'shorts ok' if bs.iloc[-1] < .7 else 'AVOID shorts')
O['checks'] = O.mom_ok.fillna(False).astype(int) + O.htf_ok.astype(int) + ((O.side == 'LONG') & br_ok).astype(int) + (O.XR_D >= CUT80).fillna(False).astype(int)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print('\nSETUPS (trigger within 0.6 ATR of a daily / 4h flip or vector touch), ranked by checks then the 940 score:')
print(O.sort_values(['checks', 'P940'], ascending=False).to_string(index=False, float_format=lambda x: f'{x:.2f}'))
hl = []
for _, r in HL.iterrows():
    try: D, _ = R.yahoo_bars(r.tk)
    except Exception: continue
    lp = np.log(D.close); mom = (lp.shift(21) - lp.shift(252)).iloc[-1]; Wd = D.resample('W-FRI').agg(AGG).dropna(subset=['close']); wv = np.asarray(run_state_machine(Wd)[0])
    dreg = np.asarray(run_state_machine(D)[0])[-1]; hl.append(dict(tk=r.tk, tf=r.tf, close=r.close, vector=r.vector, risk=r.risk_to_vector, MOM12=mom, weekly=(wv[-2] if Wd.index[-1] >= TODAY else wv[-1]), daily=dreg))
print('\nHH -> HL LONGS FORMING (942) with momentum and HTF:'); print(pd.DataFrame(hl).to_string(index=False, float_format=lambda x: f'{x:.2f}'))
O.to_csv('/home/claude/data938/tomorrow951.csv', index=False)
