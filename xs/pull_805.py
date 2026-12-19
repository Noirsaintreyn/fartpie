"""805 data: Yahoo daily OHLCV since 1999-06 for every S&P 500 member since 2000 (+ SPY, QQQ)."""
import pandas as pd, yfinance as yf, time, pickle, os, sys
M = pd.read_csv('/home/claude/data805/src/sp500/S&P 500 Historical Components & Changes (Updated).csv'); M['date'] = pd.to_datetime(M.date)
tk = set()
for x in M[M.date >= '2000-01-01'].tickers: tk |= set(x.split(','))
tk = sorted(tk) + ['SPY', 'QQQ']; out = '/home/claude/data805/px805.pkl'
D = pickle.load(open(out, 'rb')) if os.path.exists(out) else {}
todo = [t for t in tk if t not in D]; print('to pull', len(todo), flush=True)
for i in range(0, len(todo), 40):
    ch = todo[i:i + 40]; ym = {t: t.replace('.', '-') for t in ch}
    for attempt in range(3):
        try:
            d = yf.download(list(ym.values()), start='1999-06-01', end='2026-12-19', progress=False, auto_adjust=True, threads=True, group_by='ticker'); break
        except Exception as e: print('retry', e, flush=True); time.sleep(20)
    for t, y in ym.items():
        try:
            q = d[y].dropna(how='all') if len(ch) > 1 else d.dropna(how='all')
            D[t] = q[['Open', 'High', 'Low', 'Close', 'Volume']].rename(columns=str.lower) if len(q) else None
        except Exception: D[t] = None
    pickle.dump(D, open(out, 'wb')); print(i + len(ch), 'done, with data', sum(v is not None and len(v) > 0 for v in D.values()), flush=True); time.sleep(3)
