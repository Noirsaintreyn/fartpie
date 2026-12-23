"""Dec 22 2026 (Rey: "add it to the grade"): EXPECTED-MOVE forecast for sub-$5 daily vector flips (research 829 / 830 / 831 A1).
Each scan rebuilds the sub-$5 daily bull flips of the last ~2 years from the same daily bars daily_small downloads, fits a ridge model of
log(1 + run) (run = highest high after the flip day up to the bear flip / flip close - 1) on flips that EXITED in the last 12 months, and scores
today's flip. Flag (+1 grade point) = forecast in the top 40% of the last 12 months' sub-$5 flips.
Inputs at the flip close: ATR(14)%, daily RV (day / 5d / 22d), volume vs its 20d median, log distance to SMA 20 / 50 / 200, 5d / 20d return,
flip-bar range / ATR, opening gap, log price, log 20d $volume.
Tested (831 A1, 2022+, $vol >= $500k): flagged flips reached +30% in 48-53% (ATR top third) / 34-35% (rest) vs 27-31% / 18-20% unflagged; +100% 22-23% / 12-16% vs 16-19% / 3-4%.
Display only - nothing here changes which flips post."""
import json, os
import numpy as np, pandas as pd
from vector_pine import run_state_machine
HERE = os.path.dirname(os.path.abspath(__file__)); LIVE = os.getenv('LIVE_DIR', os.path.join(HERE, 'live'))
FEAT = ['ATRP', 'RVd', 'RVw', 'RVm', 'RVOL', 'D20', 'D50', 'D200', 'R5', 'R20', 'FLIPR', 'GAP', 'LPX', 'LDV']; LOGF = {'ATRP', 'RVd', 'RVw', 'RVm', 'RVOL', 'FLIPR'}
MAX_PX, MIN_TRAIN, TOP = 5.0, 150, 0.6
STATS = ('flagged sub-$5 flips reached +30% in 48-53% (ATR top third) / 34-35% (rest) vs 27-31% / 18-20% unflagged, '
         '+100% in 22-23% / 12-16% vs 16-19% / 3-4% (2022-26, 831) · +1 point')


def feats(b):
    c, h, l, o, v = b.close, b.high, b.low, b.open, b.volume.astype(float); pc = c.shift()
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1); atr = tr.ewm(alpha=1 / 14, adjust=False).mean(); r2 = np.log(c / pc) ** 2
    return pd.DataFrame(dict(ATRP=atr / c, RVd=r2, RVw=r2.rolling(5).mean(), RVm=r2.rolling(22).mean(), RVOL=v / v.rolling(20).median().shift(1), D20=np.log(c / c.rolling(20).mean()),
                             D50=np.log(c / c.rolling(50).mean()), D200=np.log(c / c.rolling(200).mean()), R5=np.log(c / c.shift(5)), R20=np.log(c / c.shift(20)), FLIPR=(h - l) / atr,
                             GAP=o / pc - 1, LPX=np.log(c), LDV=np.log((c * v).rolling(20).median())), index=b.index)


def _x(F):
    X = F[FEAT].copy()
    for f in LOGF: X[f] = np.log(X[f].clip(lower=1e-8))
    return X.replace([np.inf, -np.inf], np.nan)


def flips(D, asof):
    """all sub-$5 daily bull flips up to asof: DataFrame tk, t, exit (NaT if open), px, run + inputs"""
    rows = []
    for tk, q in D.items():
        b = q[q.index <= asof].dropna(subset=['close'])
        if len(b) < 260: continue
        try: reg, lev, atr, _ = run_state_machine(b.assign(datetime=b.index))
        except Exception: continue
        reg = np.asarray(reg); F = feats(b); hv = b.high.values; cv = b.close.values
        for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
            if i < 200 or cv[i] >= MAX_PX: continue
            nx = np.where(reg[i + 1:] != 1)[0]; j = i + 1 + nx[0] if len(nx) else None
            rows.append(dict(tk=tk, t=b.index[i], exit=b.index[j] if j is not None else pd.NaT, px=cv[i], run=(hv[i + 1:j + 1].max() / cv[i] - 1) if j is not None else np.nan, **F.iloc[i].to_dict()))
    return pd.DataFrame(rows)


def model(D, asof, cache=True):
    asof = pd.Timestamp(asof).normalize(); f = os.path.join(LIVE, 'runfc_sub5.json')
    if cache:
        try:
            m = json.load(open(f))
            if m.get('asof') == f"{asof:%Y-%m-%d}" and 'cut80' in m: return m
        except Exception: pass
    R = flips(D, asof)
    if R.empty: return None
    X = _x(R); y = np.log1p(R.run); lo = asof - pd.Timedelta(days=365)
    tr = (R.exit < asof) & (R.t >= lo) & X.notna().all(axis=1) & y.notna()
    if tr.sum() < MIN_TRAIN: print(f'  ! runfc: only {int(tr.sum())} training flips'); return None
    A = X[tr].values; mu, sd = A.mean(0), A.std(0); sd[sd == 0] = 1; Az = np.c_[np.ones(len(A)), (A - mu) / sd]
    beta = np.linalg.solve(Az.T @ Az + np.eye(Az.shape[1]), Az.T @ y[tr].values)
    w = (R.t >= lo) & (R.t < asof) & X.notna().all(axis=1); P = np.c_[np.ones(w.sum()), (X[w].values - mu) / sd] @ beta
    m = dict(asof=f"{asof:%Y-%m-%d}", n=int(tr.sum()), cut=float(np.quantile(P, TOP)), cut80=float(np.quantile(P, .8)), mu=mu.tolist(), sd=sd.tolist(), beta=beta.tolist())
    try: os.makedirs(LIVE, exist_ok=True); json.dump(m, open(f, 'w'))
    except Exception: pass
    return m


def score(m, q, day=None):
    """-> dict(run=forecast run, flag=bool) for the flip on `day` (default the last bar); None if inputs are missing"""
    if not m: return None
    b = q if day is None else q[q.index <= pd.Timestamp(day)]
    x = _x(feats(b)).iloc[-1]
    if x.isna().any(): return None
    p = float(np.r_[1.0, (x.values - np.array(m['mu'])) / np.array(m['sd'])] @ np.array(m['beta']))
    c80 = m.get('cut80', float('inf'))                                     # Dec 22 2026: top fifth -> also posted to the expected-move channel
    return dict(run=float(np.expm1(p)), flag=bool(p >= m['cut']), cut_run=float(np.expm1(m['cut'])), n=m['n'], top=bool(p >= c80), cut80_run=float(np.expm1(c80)))
