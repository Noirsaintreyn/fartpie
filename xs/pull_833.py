import pickle, time, os, numpy as np, pandas as pd, yfinance as yf, warnings; warnings.filterwarnings('ignore')
OUT = '/home/claude/data833/'; F = OUT + 'h1.pkl'
D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl'); ALL = {**D7, **FR}
cut = pd.Timestamp.now() - pd.Timedelta(days=730); names = []
for tk, z in ALL.items():
    z = z.rename(columns=str.lower); idx = pd.to_datetime(z.index).tz_localize(None) if getattr(z.index, 'tz', None) else pd.to_datetime(z.index)
    if ((idx >= cut) & (z.close.values < 5)).any(): names.append(tk)
names = sorted(names); H = pickle.load(open(F, 'rb')) if os.path.exists(F) else {}; todo = [t for t in names if t not in H]
print(len(names), 'sub-$5 names in the last 2y;', len(todo), 'to pull', flush=True); t0 = time.time()
for i in range(0, len(todo), 40):
    ch = todo[i:i + 40]
    try:
        X = yf.download(ch, period='730d', interval='60m', group_by='ticker', progress=False, auto_adjust=False, prepost=False, threads=True)
        for tk in ch:
            try:
                q = (X[tk] if isinstance(X.columns, pd.MultiIndex) else X).dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]
                q.index = pd.to_datetime(q.index).tz_convert('America/New_York').tz_localize(None); H[tk] = q if len(q) else None
            except Exception: H[tk] = None
    except Exception as e: print('  ! batch', str(e)[:80], flush=True); time.sleep(20)
    pickle.dump(H, open(F, 'wb')); time.sleep(2)
    if time.time() - t0 > 540: print('time budget hit; rerun to continue', flush=True); break
ok = [t for t, v in H.items() if v is not None and len(v) > 200]; print(f"pulled {len(H)} / {len(names)}; with >200 bars {len(ok)}", flush=True)
