"""931b: 1h vector flips today and names close to flipping, with daily / 4h context. Usage: python3 -I scan931b_1h.py <raw dir>"""
import json, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
from vector_pine import run_state_machine
R = sys.argv[1]; T = pd.read_csv('/home/claude/data931/scan931.csv').set_index('tk'); TODAY = pd.Timestamp('2026-12-30')
rows = []; asof = None
for s in open(f'{R}/universe.txt').read().split():
    try:
        r = json.load(open(f'{R}/{s}_60m.json'))['chart']['result'][0]; q = r['indicators']['quote'][0]
    except Exception: continue
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
    H = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t).dropna(subset=['close']); H = H[~H.index.duplicated(keep='last')]
    m = H.index.hour * 60 + H.index.minute; H = H[(m >= 570) & (m < 960) & (H.index.minute == 30)]  # drop Yahoo's live tick row; bars start at :30
    if H.index[-1].normalize() != TODAY: continue
    live = r['meta'].get('regularMarketPrice'); asof = pd.to_datetime(r['meta'].get('regularMarketTime'), unit='s', utc=True).tz_convert('America/New_York')
    rg, lv, at, fl = run_state_machine(H); rg = np.asarray(rg); lv = np.asarray(lv, float); at = np.asarray(at, float)
    # bar i = last bar (forming unless an hour has passed since it opened). Confirmed state = bar i-1.
    i = len(H) - 1; ft = [(H.index[j], s_) for j, s_ in fl if H.index[j].normalize() == TODAY]
    d = dict(tk=s, px=live, conf=('BEAR' if rg[i - 1] == -1 else 'bull'), level=lv[i - 1], dist_atr=(live - lv[i - 1]) / at[i - 1], partial=('BEAR' if rg[i] == -1 else 'bull'),
             flips_today=' '.join(f"{t_:%H:%M}{'v' if s_ == -1 else '^'}{'(forming)' if t_ == H.index[-1] else ''}" for t_, s_ in ft), D=T.D.get(s, '?'), H4=T['4h'].get(s, '?'), beta=T.beta.get(s, np.nan))
    rows.append(d)
X = pd.DataFrame(rows); print(f'as of {asof:%H:%M} ET (the current 1h bar is still forming; v = flipped bear, ^ = flipped bull, bar open times)')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
f = X[X.flips_today != '']; print('\n1) 1h flipped today:'); print(f.sort_values('beta', ascending=False)[['tk', 'px', 'conf', 'partial', 'flips_today', 'level', 'dist_atr', 'D', 'H4', 'beta']].round(2).to_string(index=False))
n = X[(X.conf == 'bull') & (X.dist_atr < .5) & ((X.D == 'BEAR') | (X.H4 == 'BEAR'))]; print('\n2) 1h still bull but within 0.5 ATR of the 1h vector, bear on daily or 4h (closest to flipping):')
print(n.sort_values('dist_atr')[['tk', 'px', 'conf', 'partial', 'level', 'dist_atr', 'D', 'H4', 'beta']].round(2).to_string(index=False))
X.to_csv('/home/claude/data931/scan931b.csv', index=False)
