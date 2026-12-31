"""942 scan (Dec 30 2026 close -> Dec 31 session): names near a daily / 4h vector flip or rejection, scored by 940's model as if the setup fires tomorrow; stop from a simulated
minimal flip; shares for a $10 / $20 risk; HH -> HL long setups forming. Regular-hours bars (932). Run from the repo root after 940."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
import report_938_setup_model as R
import report_940_stock_vol_model as V
import report_933_hh_hl as M
from vector_pine import run_state_machine
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
TODAY = R.TODAY
E = pd.read_pickle(R.OUT + 'events940.pkl'); E['yr'] = E.day.dt.year; K = E[E.BIGK.notna() & (E.yr >= 1990)]
pool = K.sort_values('t_known').tail(3000); mdl = HGB(max_depth=3, learning_rate=.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=80, random_state=0).fit(pool[V.FEATS], pool.BIGK)
cut = np.quantile(mdl.predict_proba(pool[V.FEATS])[:, 1], .8); base = pool.BIGK.mean()
MED = pool.groupby(['IS_FLIP', 'IS_4H', 'D'])[['CLV', 'RNG_ATR', 'VOLR', 'RNG_DATR', 'TFRV_REL']].median()
Mk = pd.read_pickle(R.OUT + 'market938.pkl'); mk = Mk.loc[:TODAY].iloc[-1]
ETF = {'SPY', 'QQQ', 'IWM', 'SMH', 'SOXX', 'XLK', 'GLD', 'SLV', 'TLT'}

def sim_stop(X, trig, d):
    """vector level right after a minimal flip: append a bar that closes just past the trigger."""
    c0 = X.close.iat[-1]; px = trig * (1 + 1e-4 * d); nb = pd.DataFrame({'open': [c0], 'high': [max(c0, px)], 'low': [min(c0, px)], 'close': [px], 'volume': [X.volume.iloc[-20:].mean()]},
                                                                       index=[X.index[-1] + pd.Timedelta('1D')])
    Y = pd.concat([X[['open', 'high', 'low', 'close', 'volume']], nb]); rg, lv, at, fl = run_state_machine(Y)
    return (lv[-1], rg[-1] == d)

rows, hl = [], []
for s in open('/home/claude/data931/universe2.txt').read().split():
    if s in ETF: continue
    try: D, H4 = R.yahoo_bars(s)
    except Exception: continue
    if D.index[-1] != TODAY or len(D) < 300: continue
    F, (rgD, lvD, atD, flD) = R.daily_context(D); Vc = V.vol_context(D); f = F.iloc[-1]; v = Vc.iloc[-1]
    for tf, X in (('D', D), ('4h', H4)):
        if len(X) < 200 or X.index[-1].normalize() != TODAY: continue
        rg, lv, at, fl = run_state_machine(X[['open', 'high', 'low', 'close', 'volume']]); rg = np.asarray(rg); lv = np.asarray(lv, float); at = np.asarray(at, float)
        c = X.close.values; A = at[-1]; L = lv[-1]; r = rg[-1]
        if not (np.isfinite(A) and A > 0 and np.isfinite(L)): continue
        fz = np.zeros(len(X)); fz[[i for i, _ in fl]] = 1; tff = fz[-60:].sum()
        cands = []
        trig = L + .35 * A if r == -1 else L - .35 * A; d_flip = -r                 # flip against the current regime
        if abs(trig - c[-1]) <= .6 * A: cands.append(('flip', d_flip, trig))
        if 0 < r * (c[-1] - L) <= .6 * A: cands.append(('rej', r, L + r * .25 * A))   # price within 0.6 ATR of its own vector: a touch tomorrow is a rejection setup
        for kind, d, entry in cands:
            if kind == 'flip':
                stop, ok = sim_stop(X, entry, d)
                if not ok: continue
            else: stop = L
            risk = abs(entry - stop)
            if risk <= 0: continue
            med = MED.loc[(1.0 if kind == 'flip' else 0.0, 1.0 if tf == '4h' else 0.0, d)]
            row = {k: f[k] for k in ('ENT20', 'ENT40', 'CHOP14', 'ER20', 'FLIPS60', 'ATRP', 'ATRP_PCT', 'RV20_PCT', 'AGE')}
            row.update({k: v[k] for k in ('LRVD', 'LRVW', 'LRVM', 'RVW_M', 'RVD_M', 'LGK', 'YZ20', 'VV_GK', 'VV_HAR')})
            row.update(TFFLIPS60=tff if tf == '4h' else f.FLIPS60, W_AGREE=float(f.wreg == d), D_AGREE=1.0 if tf == 'D' else float(f.dreg == d),
                       W_DIST=d * (c[-1] - f.wlv) / f.wat if f.wat > 0 else np.nan, NDX_D_AGREE=float(mk.NDX_D == d), NDX_W_AGREE=float(mk.NDX_W == d),
                       BREADTH_DIR=mk.BREADTH if d == 1 else 1 - mk.BREADTH, GOLD_W=mk.GOLD_W, DXY_W=mk.DXY_W, TNX_W=mk.TNX_W, D=float(d), IS_FLIP=float(kind == 'flip'),
                       IS_4H=float(tf == '4h'), IS_INDEX=0.0, PUSH12=d * (c[-1] - c[-13]) / A, CLV=med.CLV, RNG_ATR=med.RNG_ATR, VOLR=med.VOLR, RNG_DATR=med.RNG_DATR, TFRV_REL=med.TFRV_REL,
                       IV=np.nan, IV_PCT=np.nan, IV_RV=np.nan, IV_CHG5=np.nan, SKEW_D=np.nan)
            P = mdl.predict_proba(pd.DataFrame([row])[V.FEATS])[:, 1][0]
            rows.append(dict(tk=s, tf=tf, setup=kind, side='LONG' if d == 1 else 'SHORT', close=c[-1], entry=entry, away_atr=(entry - c[-1]) / A * d, stop=stop, risk_sh=risk,
                             sh10=int(10 // risk), sh20=int(20 // risk), P=P, weekly_agrees=bool(row['W_AGREE']), vol_expanding=bool(v.RVD_M > 0 or v.RVW_M > 0), atr=A))
        # HH -> HL long setups forming: a bull flip in the last 20 bars, a close above the last 5-bar pivot high since, pullback low still above the move's bottom, no confirmed HL yet
        if r == 1:
            ups = [i for i, s_ in fl if s_ == 1]; dns = [i for i, s_ in fl if s_ == -1]
            if ups and len(X) - 1 - ups[-1] <= 20:
                i0 = ups[-1]; p0 = max([k for k in dns if k < i0], default=i0 - 40); B = X.low.values[p0:i0 + 1].min()
                ph = M.pivots(X.high.values, 5, True); pr = np.where(np.isfinite(ph[:i0 + 1]))[0]
                if len(pr):
                    RH = ph[pr[-1]]; hh = next((t for t in range(i0 + 1, len(X)) if c[t] > RH), None)
                    if hh is not None:
                        pl = M.pivots(X.low.values, 5, False); conf = [t for t in range(hh + 1, len(X)) if np.isfinite(pl[t]) and pl[t] > B]
                        pb_low = X.low.values[hh:].min(); pulling = c[-1] < X.high.values[hh:].max() - .5 * A
                        if not conf and pulling and pb_low > B:
                            hl.append(dict(tk=s, tf=tf, flipped=f"{X.index[i0]:%m-%d}", bottom=B, pullback_low=pb_low, close=c[-1], vector=L, risk_to_vector=c[-1] - L, sh20=int(20 // max(c[-1] - L, 1e-9))))
T = pd.DataFrame(rows); H = pd.DataFrame(hl); pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
print(f'942: setups that can fire on Dec 31 (regular hours). Model 940 (latest 3,000 known events): base chance of a 2-ATR run {base:.0%}, top-fifth cut {cut:.2f}. '
      f'Candle shape at the trigger is unknown, so the model assumes a typical bar: a real candle (>= 1 ATR) should beat this score, a small poke should not (941).')
cols = ['tk', 'tf', 'setup', 'close', 'entry', 'away_atr', 'stop', 'risk_sh', 'sh10', 'sh20', 'P', 'weekly_agrees', 'vol_expanding']
for side in ('LONG', 'SHORT'):
    g = T[(T.side == side) & (T.risk_sh <= 20) & (T.close >= 3)].sort_values('P', ascending=False)
    print(f'\n{side}S near a trigger (risk per share <= $20), by model score:'); print(g[cols].head(25).round(2).to_string(index=False))
print('\nHH -> HL LONG setups forming (bull flip in the last 20 bars, higher high made, pulling back above the bottom, HL not confirmed yet):')
if len(H): print(H.sort_values('risk_to_vector').round(2).to_string(index=False))
T.to_csv('/home/claude/data938/tomorrow942.csv', index=False); H.to_csv('/home/claude/data938/tomorrow942_hl.csv', index=False)
