import json, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/fartpie/xs')
from vector_pine import run_state_machine
AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
def load(f, daily=True):
    r = json.load(open(f))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
    return pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t.normalize() if daily else t).dropna(subset=['close'])
for sym in ('NDX', 'QQQ'):
    D = load(f'raw/{sym}_1d.json'); W = D.resample('W-FRI').agg(AGG).dropna(subset=['close'])
    rg, lv, at, fl = run_state_machine(W); rgD, lvD, atD, _ = run_state_machine(D)
    print(f"\n{sym} weekly vector ({W.index[0].date()} -> {W.index[-1].date()}, last week partial to {D.index[-1].date()}): regime now {'BULL' if rg[-1] == 1 else 'BEAR'}, level {lv[-1]:.2f}, close {W.close.iloc[-1]:.2f}, "
          f"distance {(W.close.iloc[-1] - lv[-1]) / at[-1]:+.2f} weekly ATR ({(W.close.iloc[-1] / lv[-1] - 1):+.1%}); this week's low {W.low.iloc[-1]:.2f}")
    print(f"{sym} daily vector: {'BULL' if rgD[-1] == 1 else 'BEAR'}, level {lvD[-1]:.2f}, close {D.close.iloc[-1]:.2f} ({(D.close.iloc[-1] / lvD[-1] - 1):+.1%})")
    print(f"{sym} drawdown from all-time high: {D.close.iloc[-1] / D.high.max() - 1:+.1%} (ATH {D.high.max():.2f} on {D.high.idxmax().date()})")
    print(f"{sym} weekly BEAR flips: date | close | weeks until flipped back bull | max drawdown next 52w | return 26w / 52w | low of the move vs flip close")
    for i, s in fl:
        if s != -1: continue
        back = next((j for j, s2 in fl if j > i and s2 == 1), None); wk = (back - i) if back else None
        fwd = W.iloc[i + 1:i + 53]; dd = fwd.low.min() / W.close.iloc[i] - 1 if len(fwd) else np.nan
        r26 = W.close.iloc[min(i + 26, len(W) - 1)] / W.close.iloc[i] - 1; r52 = W.close.iloc[min(i + 52, len(W) - 1)] / W.close.iloc[i] - 1
        print(f"  {W.index[i].date()} | {W.close.iloc[i]:9.2f} | {('%3d' % wk) if wk else 'open'} wk | maxDD {dd:+6.1%} | {r26:+6.1%} / {r52:+6.1%}")
print('\n4h vectors (60m bars, 60 days):')
for s in ('ORCL', 'MSFT', 'NVDA', 'ANT'):
    try: h = load(f'raw/{s}_60m.json', False)
    except Exception as e: print(s, e); continue
    m = h.index.hour * 60 + h.index.minute; h = h[(m >= 570) & (m < 960)]; mm = h.index.hour * 60 + h.index.minute
    X = h.groupby(h.index.normalize() + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(AGG); rg, lv, at, fl = run_state_machine(X)
    lastflip = [(X.index[i], s_) for i, s_ in fl][-1] if fl else None
    print(f"  {s}: {len(X)} 4h bars, regime {'BULL' if rg[-1] == 1 else 'BEAR'}, level {lv[-1]:.2f}, close {X.close.iloc[-1]:.2f}, last flip {lastflip[0]} {'bull' if lastflip[1] == 1 else 'bear'}" if lastflip else f"  {s}: no flips")
