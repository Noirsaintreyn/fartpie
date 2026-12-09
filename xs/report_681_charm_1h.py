"""Report 681 (declared in IDEOLOGY.md 681): charm (CHM, own-252 rank top third, prior close) on 1h vector bull flips. A: 4 names 2018-2026 split; B: Yahoo 1h 2024-26."""
import sys, glob, os, numpy as np, pandas as pd, warnings, statsmodels.api as sm, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
MAIN = '/home/claude/wt_main/live_data/'
ERAS = (('18', lambda y: y <= 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))
def flips(q, cost=0.0003, min_i=150):
    q = q[~q.index.duplicated()].sort_index(); c = q.close.values
    reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg, atr = np.asarray(reg), np.asarray(atr); rows = []
    for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
        if i < min_i or not atr[i] > 0: continue
        x = next((j for j in range(i + 1, len(c)) if reg[j] != 1), None)
        if x is None: continue
        net = c[x] / c[i] - 1 - 2 * cost; rows.append(dict(t=q.index[i], net=net, R=float(np.clip(net / (atr[i] / c[i]), -30, 60))))
    f = pd.DataFrame(rows); f['day'] = f.t.dt.normalize(); return f
def rk(s): return s.rolling(253, min_periods=61).apply(lambda a: (a[:-1][~np.isnan(a[:-1])] < a[-1]).mean() if a[-1] == a[-1] and np.isfinite(a[:-1]).sum() > 30 else np.nan, raw=True)
SEED = {os.path.basename(f)[:-4]: pd.read_csv(f, parse_dates=['date']).set_index('date').sort_index() for f in glob.glob(f'{MAIN}opt_feat_seed/*.csv')}
CHR = {tk: rk(X['charm']).shift(1) for tk, X in SEED.items() if X['charm'].notna().sum() > 300}
def add_chm(f, tk):
    r = CHR[tk]; f['rch'] = r.reindex(f.day).values; f['CHM'] = np.where(f.rch.notna(), (f.rch >= 2 / 3).astype(float), np.nan); f['tk'] = tk; return f.dropna(subset=['CHM'])
def cl(z, col='R'):
    m = sm.OLS(z[col].values, sm.add_constant(z.CHM.values)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z.day)[0]}); return m.params[1], m.tvalues[1]
def line(z, lab):
    a, b = z[z.CHM == 1], z[z.CHM == 0]
    if len(a) < 8 or len(b) < 8: return print(f'  {lab}: n {len(z)} too few'), (np.nan, np.nan)
    r, bp = cl(z), cl(z, 'net')
    print(f"  {lab}: n {len(z)} | CHM {len(a)} ({len(a) / len(z):.0%}): {a.net.mean() * 1e4:+.0f}bp, R {a.R.mean():+.2f}, win {np.mean(a.net > 0):.0%}, median {a.net.median() * 1e4:+.0f}bp | rest {b.net.mean() * 1e4:+.0f}bp, R {b.R.mean():+.2f}, win {np.mean(b.net > 0):.0%} | lift {bp[0] * 1e4:+.0f}bp [t {bp[1]:+.1f}], R {r[0]:+.2f} [t {r[1]:+.1f}]")
    return r
def h1(q15):
    g = q15.groupby([q15.index.normalize(), pd.Grouper(freq='1h', origin='start_day', offset='9h30min')])
    r = g.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last')).dropna(); r.index = r.index.get_level_values(1); return r

# ================================================================ A: 4 names, 1h from 15m, 2018 -> Oct 2026
A, A15 = [], []
for tk in ('AAPL', 'AMD', 'MSFT', 'NVDA'):
    q = pd.read_parquet(f'{MAIN}qr_bars/{tk}_15m.parquet'); q.index = pd.to_datetime(q.datetime).dt.tz_localize('UTC').dt.tz_convert('America/New_York').dt.tz_localize(None); q = q.drop(columns='datetime')
    m = q.index.hour * 60 + q.index.minute; q = q[(m >= 570) & (m < 960) & (q.index.dayofweek < 5)]; q = q[~q.index.duplicated()].sort_index()
    A.append(add_chm(flips(h1(q)), tk)); A15.append(add_chm(flips(q), tk))
A = pd.concat(A, ignore_index=True); A['y'] = A.t.dt.year; A15 = pd.concat(A15, ignore_index=True); A15['y'] = A15.t.dt.year
print(f"A 1h, AAPL/AMD/MSFT/NVDA, {A.t.min():%Y-%m} -> {A.t.max():%Y-%m}")
line(A, 'all')
tr = line(A[(A.y >= 2019) & (A.y <= 2021)], 'train 19-21'); te = line(A[(A.y <= 2018) | (A.y >= 2022)], 'test 18+22+')
for e, f in ERAS: line(A[f(A.y)], f'era {e}')
for tk in sorted(A.tk.unique()): line(A[A.tk == tk], f'name {tk}')
print('\nA 15m (secondary)'); line(A15, 'all'); line(A15[(A15.y >= 2019) & (A15.y <= 2021)], 'train 19-21'); line(A15[(A15.y <= 2018) | (A15.y >= 2022)], 'test 18+22+')

# ================================================================ B: Yahoo 1h, every seed name with charm, Dec 2024 -> Oct 2026
names = sorted(CHR); Y = yf.download(names, period='730d', interval='1h', prepost=False, group_by='ticker', progress=False, auto_adjust=False, threads=True); B = []
for tk in names:
    try:
        q = (Y[tk] if isinstance(Y.columns, pd.MultiIndex) else Y).dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close']]
        q.index = q.index.tz_convert('America/New_York').tz_localize(None); m = q.index.hour * 60 + q.index.minute; q = q[(m >= 570) & (m < 960)]
    except Exception: continue
    if len(q) >= 600: B.append(add_chm(flips(q), tk))
B = pd.concat(B, ignore_index=True); B['y'] = B.t.dt.year
print(f"\nB Yahoo 1h, {B.tk.nunique()} names with charm, {B.t.min():%Y-%m-%d} -> {B.t.max():%Y-%m-%d}")
rb = line(B, 'all')
for y in sorted(B.y.unique()): line(B[B.y == y], f'year {y}')
line(B[~B.tk.isin(['AAPL', 'AMD', 'MSFT', 'NVDA'])], 'excluding the 4 A names')
ok = te[0] > 0 and te[1] >= 2 and tr[0] > 0 and rb[0] > 0
print(f"\nPASS = {ok}  (A test R {te[0]:+.2f} t {te[1]:+.1f}; train {tr[0]:+.2f}; B {rb[0]:+.2f})")
