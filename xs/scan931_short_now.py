"""931 scan (Dec 30 2026 intraday): which names just rejected / flipped back bear on daily, 4h or 1h, how far the stop is, beta to QQQ. Usage: python3 -I scan931_short_now.py <raw dir>"""
import json, sys, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
from vector_pine import run_state_machine
R = sys.argv[1]; AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
def load(f, daily=False):
    r = json.load(open(f))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t.normalize() if daily else t).dropna(subset=['close']); d['volume'] = d.volume.fillna(0); return d[~d.index.duplicated(keep='last')]
def st(Z):
    rg, lv, at, fl = run_state_machine(Z); return np.asarray(rg), np.asarray(lv, float), np.asarray(at, float), fl
U = open(f'{R}/universe.txt').read().split(); Q = load(f'{R}/QQQ_1d.json', True).close; qret = Q.iloc[-1] / Q.iloc[-2] - 1
V = load(f'{R}/VIX_1d.json', True).close; print(f"QQQ today {qret:+.2%} | VIX {V.iloc[-1]:.2f}, 1-year percentile {(V.tail(252) <= V.iloc[-1]).mean():.0%}")
rows = []
for s in U:
    try:
        D = load(f'{R}/{s}_1d.json', True); H = load(f'{R}/{s}_60m.json')
    except Exception: continue
    if len(D) < 300 or D.index[-1] < pd.Timestamp('2026-12-30'): continue
    m = H.index.hour * 60 + H.index.minute; H = H[(m >= 570) & (m < 960)]; mm = H.index.hour * 60 + H.index.minute
    X = H.groupby(H.index.normalize() + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(AGG)
    px = D.close.iloc[-1]; r = dict(tk=s, px=round(px, 2), today=(px / D.close.iloc[-2] - 1) * 100)
    x = pd.concat([np.log(D.close).diff(), np.log(Q).diff()], axis=1, sort=True).dropna().tail(60); r['beta'] = np.cov(x.iloc[:, 0], x.iloc[:, 1])[0, 1] / x.iloc[:, 1].var()
    rg, lv, at, fl = st(D); r['D'] = 'BEAR' if rg[-1] == -1 else 'bull'; r['D_stop%'] = (lv[-1] / px - 1) * 100 if rg[-1] == -1 else np.nan
    r['D_rej'] = bool(rg[-2] == -1 and D.high.iloc[-1] >= lv[-2] - .25 * at[-2] and px < lv[-2]); r['D_flipback'] = bool(rg[-2] == 1 and rg[-1] == -1)
    r['off_high_ATR'] = (D.high.iloc[-1] - px) / at[-2]
    rg4, lv4, at4, fl4 = st(X); r['4h'] = 'BEAR' if rg4[-1] == -1 else 'bull'; r['4h_stop%'] = (lv4[-1] / px - 1) * 100 if rg4[-1] == -1 else np.nan
    today4 = [i for i, t in enumerate(X.index) if t.normalize() == pd.Timestamp('2026-12-30')]
    r['4h_flip_today'] = any(i in today4 for i, s_ in fl4 if s_ == -1); ups = [i for i, s_ in fl4 if s_ == 1]
    r['4h_fakeout'] = bool(r['4h_flip_today'] and ups and len(X) - 1 - ups[-1] <= 12)
    r['4h_rej'] = bool(today4 and rg4[today4[0] - 1] == -1 and X.high.iloc[today4].max() >= lv4[today4[0] - 1] - .25 * at4[today4[0] - 1] and px < lv4[today4[0] - 1])
    rg1, lv1, at1, fl1 = st(H); r['1h'] = 'BEAR' if rg1[-1] == -1 else 'bull'; r['1h_stop%'] = (lv1[-1] / px - 1) * 100 if rg1[-1] == -1 else np.nan
    r['1h_flip_today'] = any(H.index[i].normalize() == pd.Timestamp('2026-12-30') for i, s_ in fl1 if s_ == -1)
    rows.append(r)
T = pd.DataFrame(rows); T['signal'] = T.apply(lambda r: ' '.join(k for k in ('D_rej', 'D_flipback', '4h_fakeout', '4h_flip_today', '4h_rej', '1h_flip_today') if r[k]), axis=1)
C = T[(T.signal != '') & ((T.D == 'BEAR') | (T['4h'] == 'BEAR'))].copy()
C['tight_stop%'] = C[['4h_stop%', '1h_stop%']].min(axis=1)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
cols = ['px', 'today', 'beta', 'D', '4h', '1h', 'D_stop%', '4h_stop%', '1h_stop%', 'off_high_ATR', 'signal']
print('\nShort-side signals today (bear on daily or 4h), sorted by beta:'); print(C.sort_values('beta', ascending=False)[cols].round(2).to_string(index=False))
print('\nStill bull on both daily and 4h (no short signal):', ', '.join(T[(T.D == 'bull') & (T['4h'] == 'bull')].tk))
T.to_csv('/home/claude/data931/scan931.csv', index=False)
