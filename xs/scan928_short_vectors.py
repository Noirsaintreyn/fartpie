"""928: daily / 4h vector state for Rey's short list (ANT, MSFT, ORCL, AAPL) + QQQ. Usage: python3 -I scan928_short_vectors.py <raw dir>"""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/fartpie/xs'); from vector_pine import run_state_machine
RAW = sys.argv[1]; AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
def load(f, daily=False):
    r = json.load(open(f))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t.normalize() if daily else t).dropna(subset=['close']); d['volume'] = d.volume.fillna(0)
    return d[~d.index.duplicated(keep='last')]
def four(h):
    m = h.index.hour * 60 + h.index.minute; h = h[(m >= 570) & (m < 960)]; mm = h.index.hour * 60 + h.index.minute
    return h.groupby(h.index.normalize() + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(AGG)
def state(X, lab):
    rg, lv, at, fl = run_state_machine(X); i = len(X) - 1; c = X.close.values[i]
    last = [(X.index[j], s) for j, s in fl if j <= i]; fd, fs = last[-1] if last else (None, 0)
    bars_since = i - X.index.get_loc(fd) if fd is not None else None
    hi_since = X.high.values[X.index.get_loc(fd):].max() if fd is not None else np.nan; lo_since = X.low.values[X.index.get_loc(fd):].min() if fd is not None else np.nan
    return {f'{lab} regime': 'BEAR' if rg[i] == -1 else 'bull', f'{lab} level': round(lv[i], 2), f'{lab} dist (ATR)': round((c - lv[i]) / at[i], 2), f'{lab} last flip': f"{fd:%Y-%m-%d %H:%M}"[:16 if lab == '4h' else 10] if fd is not None else '-',
            f'{lab} bars since': bars_since, f'{lab} ATR': round(at[i], 2), f'{lab} low since flip': round(lo_since, 2), f'{lab} high since flip': round(hi_since, 2)}
rows = []
for s in ('ANT', 'MSFT', 'ORCL', 'AAPL', 'QQQ'):
    D = load(f'{RAW}/{s}_1d.json', True); H = four(load(f'{RAW}/{s}_60m.json'))
    r = {'tk': s, 'close': round(D.close.iloc[-1], 2), 'daily bars': len(D), '4h bars': len(H)}
    try: r.update(state(D, 'daily'))
    except Exception as e: r['daily regime'] = f'n/a ({e.__class__.__name__})'
    try: r.update(state(H, '4h'))
    except Exception as e: r['4h regime'] = f'n/a ({e.__class__.__name__})'
    W = D.resample('W-FRI').agg(AGG).dropna(subset=['close'])
    try: r.update(state(W, 'weekly'))
    except Exception as e: r['weekly regime'] = f'n/a ({e.__class__.__name__})'
    r['ret since Nov 20 %'] = round((D.close.iloc[-1] / D.close[D.index <= '2026-11-20'].iloc[-1] - 1) * 100, 1) if (D.index <= '2026-11-20').any() else np.nan
    r['20d realized vol %'] = round(np.log(D.close).diff().tail(20).std() * np.sqrt(252) * 100, 1)
    r['beta to QQQ 60d'] = np.nan
    rows.append(r)
Q = load(f'{RAW}/QQQ_1d.json', True).close
for r in rows:
    D = load(f'{RAW}/{r["tk"]}_1d.json', True).close; x = pd.concat([np.log(D).diff(), np.log(Q).diff()], axis=1).dropna().tail(60)
    if len(x) >= 15: r['beta to QQQ 60d'] = round(np.cov(x.iloc[:, 0], x.iloc[:, 1])[0, 1] / x.iloc[:, 1].var(), 2)
T = pd.DataFrame(rows).set_index('tk').T; pd.set_option('display.width', 250); print(T.to_string())
