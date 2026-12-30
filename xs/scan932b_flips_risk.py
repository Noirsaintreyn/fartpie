"""932b: recent 1h / 4h vector flips on REGULAR-hours bars, stop = the vector level, shares for a $10 / $20 risk. Usage: python3 -I scan932b_flips_risk.py <raw dir> <universe file>"""
import json, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
from vector_pine import run_state_machine
R, UF = sys.argv[1:3]; AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}; TODAY = pd.Timestamp('2026-12-30')
def load(f, daily=False):
    r = json.load(open(f))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t.normalize() if daily else t).dropna(subset=['close']); d['volume'] = d.volume.fillna(0)
    return d[~d.index.duplicated(keep='last')], r['meta'].get('regularMarketPrice'), r['meta'].get('regularMarketTime')
rows = []; asof = None
for s in open(UF).read().split():
    try: H, px, tm = load(f'{R}/{s}_60m.json')
    except Exception: continue
    m = H.index.hour * 60 + H.index.minute; H = H[(m >= 570) & (m < 960) & (H.index.minute == 30)]
    if len(H) < 300 or H.index[-1].normalize() != TODAY or not px: continue
    asof = pd.to_datetime(tm, unit='s', utc=True).tz_convert('America/New_York')
    mm = H.index.hour * 60 + H.index.minute; X4 = H.groupby(H.index.normalize() + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(AGG)
    try:
        D, _, _ = load(f'{R}/{s}_1d.json', True); rgD = np.asarray(run_state_machine(D)[0]); dreg = 'BEAR' if rgD[-2] == -1 else 'bull'   # yesterday's close (today is partial)
    except Exception: dreg = '?'
    for tf, X, look in (('1h', H, 7), ('4h', X4, 4)):
        Xc = X.iloc[:-1]   # drop the forming bar
        rg, lv, at, fl = run_state_machine(Xc); rg = np.asarray(rg); lv = np.asarray(lv, float); at = np.asarray(at, float); n = len(Xc)
        rec = [(i, sd) for i, sd in fl if i >= n - look]
        if not rec: continue
        i, sd = rec[-1]
        if rg[-1] != sd: continue   # flipped back since
        lvl = lv[-1]; dist = (px - lvl) if sd == 1 else (lvl - px)
        if dist <= 0: continue      # price already through the stop
        rows.append(dict(tk=s, tf=tf, side='LONG' if sd == 1 else 'SHORT', flipped=f"{Xc.index[i]:%m-%d %H:%M}", bars_ago=n - 1 - i, px=px, stop=lvl, risk_sh=dist,
                         dist_atr=dist / at[-1], sh_10=int(10 // dist), sh_20=int(20 // dist), daily=dreg))
T = pd.DataFrame(rows); T['aligned'] = ((T.side == 'LONG') & (T.daily == 'bull')) | ((T.side == 'SHORT') & (T.daily == 'BEAR'))
T = T[(T.risk_sh <= 20) & (T.px >= 3)]
print(f'as of {asof:%H:%M} ET, regular-hours bars, the forming bar dropped. stop = vector level of the last completed bar (exit on a bar CLOSE through it).')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
cols = ['tk', 'tf', 'side', 'flipped', 'bars_ago', 'px', 'stop', 'risk_sh', 'dist_atr', 'sh_10', 'sh_20', 'daily', 'aligned']
for side in ('LONG', 'SHORT'):
    g = T[T.side == side].sort_values(['aligned', 'dist_atr'], ascending=[False, True])
    print(f'\n{side}S that flipped recently (1h: last 7 bars, 4h: last 4), risk per share <= $20, sorted: daily aligned first, then closest to the stop:'); print(g[cols].round(2).to_string(index=False))
T.to_csv('/home/claude/data931/scan932b.csv', index=False)
