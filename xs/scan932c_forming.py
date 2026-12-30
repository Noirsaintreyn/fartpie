"""932c: flips happening on the bar that is still forming (1h closes 15:30, 4h and daily 16:00), regular hours, live price as the close; stop and shares for $10/$20 risk; near-flips with trigger price.
Usage: python3 -I scan932c_forming.py <raw dir> <universe file>"""
import json, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
from vector_pine import run_state_machine
R, UF = sys.argv[1:3]; AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}; TODAY = pd.Timestamp('2026-12-30')
def raw(f):
    r = json.load(open(f))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t).dropna(subset=['close']); d['volume'] = d.volume.fillna(0)
    return d[~d.index.duplicated(keep='last')], r['meta'].get('regularMarketPrice'), r['meta'].get('regularMarketTime')
def with_close(X, c):
    X = X.copy(); X.iloc[-1, X.columns.get_loc('close')] = c; X.iloc[-1, X.columns.get_loc('high')] = max(X.high.iloc[-1], c); X.iloc[-1, X.columns.get_loc('low')] = min(X.low.iloc[-1], c); return X
def flip_on_last(X):
    rg, lv, at, fl = run_state_machine(X); return (fl[-1][1] if fl and fl[-1][0] == len(X) - 1 else 0), np.asarray(rg), np.asarray(lv, float), np.asarray(at, float)
def trigger(X, px, side, a):   # bisection: the close at which the forming bar flips (side +1 bull / -1 bear)
    lo, hi = (px, px + 3 * a) if side == 1 else (px - 3 * a, px)
    if flip_on_last(with_close(X, hi if side == 1 else lo))[0] != side: return np.nan
    for _ in range(14):
        mid = (lo + hi) / 2; f = flip_on_last(with_close(X, mid))[0] == side
        if side == 1: hi, lo = (mid, lo) if f else (hi, mid)
        else: lo, hi = (mid, hi) if f else (lo, mid)
    return hi if side == 1 else lo
rows, near = [], []; asof = None
for s in open(UF).read().split():
    try: H, px, tm = raw(f'{R}/{s}_60m.json'); D, _, _ = raw(f'{R}/{s}_1d.json')
    except Exception: continue
    if not px or H.index[-1].normalize() != TODAY: continue
    asof = pd.to_datetime(tm, unit='s', utc=True).tz_convert('America/New_York')
    m = H.index.hour * 60 + H.index.minute; H = H[(m >= 570) & (m < 960)]
    key = H.index.floor('h') + pd.Timedelta('30min'); key = key.where(H.index.minute >= 30, key - pd.Timedelta('1h'))   # 1h bars from :30; the live tick joins its bar
    H1 = H.groupby(key).agg(AGG); mm = H1.index.hour * 60 + H1.index.minute
    H4 = H1.groupby(H1.index.normalize() + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(AGG)
    D.index = D.index.normalize(); D = D[~D.index.duplicated(keep='last')]
    for tf, X, closes in (('1h', H1, '15:30'), ('4h', H4, '16:00'), ('D', D, '16:00')):
        if len(X) < 200 or X.index[-1].normalize() != TODAY: continue
        X = with_close(X[['open', 'high', 'low', 'close', 'volume']], px); f, rg, lv, at = flip_on_last(X); a = at[-2]
        if f:
            stop = lv[-1]; dist = abs(px - stop)
            rows.append(dict(tk=s, tf=tf, closes=closes, side='LONG' if f == 1 else 'SHORT', px=px, stop=stop, risk_sh=dist, dist_atr=dist / a, sh_10=int(10 // dist), sh_20=int(20 // dist)))
        else:
            side = 1 if rg[-2] == -1 else -1; lvl = lv[-2]
            if np.isfinite(lvl) and abs(px - lvl) <= 1.0 * a:
                tg = trigger(X, px, side, a)
                if np.isfinite(tg) and abs(tg - px) <= .5 * a:
                    near.append(dict(tk=s, tf=tf, closes=closes, would='LONG' if side == 1 else 'SHORT', px=px, trigger=tg, away=tg - px, away_atr=(tg - px) / a))
T = pd.DataFrame(rows); N = pd.DataFrame(near); pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
print(f'as of {asof:%H:%M} ET, regular hours, live price used as the close of the bar still forming')
if len(T):
    T = T[T.px >= 3]; print('\nFLIPPING ON THE FORMING BAR (confirms only if the bar closes like this):'); print(T.sort_values(['tf', 'dist_atr'])[['tk', 'tf', 'closes', 'side', 'px', 'stop', 'risk_sh', 'dist_atr', 'sh_10', 'sh_20']].round(2).to_string(index=False))
if len(N):
    N = N[N.px >= 3]; print('\nCLOSE TO FLIPPING (within 0.5 ATR of the flip price on the forming bar):'); print(N.sort_values(['tf', N.away_atr.abs().name])[['tk', 'tf', 'closes', 'would', 'px', 'trigger', 'away', 'away_atr']].round(2).to_string(index=False))
T.to_csv('/home/claude/data931/scan932c.csv', index=False); N.to_csv('/home/claude/data931/scan932c_near.csv', index=False)
