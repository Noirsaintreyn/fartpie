"""Report 688 (declared in IDEOLOGY.md 688): AMD inside the Zarattini noise band as a label on vector bull flips."""
import sys, glob, os, numpy as np, pandas as pd, warnings, statsmodels.api as sm, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
MAIN = '/home/claude/wt_main/live_data/'
ERAS = (('18', lambda y: y <= 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))

def rth15(tk):
    q = pd.read_parquet(f'{MAIN}qr_bars/{tk}_15m.parquet'); q.index = pd.to_datetime(q.datetime).dt.tz_localize('UTC').dt.tz_convert('America/New_York').dt.tz_localize(None)
    m = q.index.hour * 60 + q.index.minute; q = q[(m >= 570) & (m < 960) & (q.index.dayofweek < 5)]; return q[~q.index.duplicated()].sort_index()[['open', 'high', 'low', 'close']]
def flips(q, tk, cost=0.0003, min_i=300):
    q = q[~q.index.duplicated()].sort_index(); o, h, l, c = (q[k].values.astype(float) for k in ('open', 'high', 'low', 'close'))
    day = q.index.normalize(); slot = q.groupby(day).cumcount().values
    dopen = q.open.groupby(day).transform('first').values; dclose = q.close.groupby(day).last(); pc = dclose.shift(1).reindex(day).values
    mv = pd.DataFrame({'d': day, 's': slot, 'm': np.abs(c / dopen - 1)}).pivot_table(index='d', columns='s', values='m')
    sig = mv.rolling(14, min_periods=10).mean().shift(1)                                  # prior 14 sessions at the same slot
    sg = np.array([sig.at[d, s] if s in sig.columns else np.nan for d, s in zip(day, slot)])
    UB = np.maximum(dopen, pc) * (1 + sg); LB = np.minimum(dopen, pc) * (1 - sg)
    reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg, atr = np.asarray(reg), np.asarray(atr)
    first = np.r_[0, np.flatnonzero(day[1:] != day[:-1]) + 1]; start_of = np.zeros(len(c), int)
    for a, b in zip(first, list(first[1:]) + [len(c)]): start_of[a:b] = a
    rows = []
    for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
        if i < min_i or not atr[i] > 0 or slot[i] < 1 or not (UB[i] == UB[i]): continue
        x = next((j for j in range(i + 1, len(c)) if reg[j] != 1), None)
        if x is None: continue
        s0 = start_of[i]; M = 0.0
        broke = np.flatnonzero(l[s0:i] < LB[s0:i])                                          # bars before the flip that went under the noise band
        if len(broke):
            j = s0 + broke[0]; back = np.flatnonzero(c[j + 1:i + 1] > LB[j + 1:i + 1]) if i > j else []
            M = 1.0 if (len(back) or c[i] > LB[i]) else 0.0
        net = c[x] / c[i] - 1 - 2 * cost
        rows.append(dict(tk=tk, t=q.index[i], day=day[i], y=q.index[i].year, R=float(np.clip(net / (atr[i] / c[i]), -30, 60)), net=net, M=M, ABOVE=float(c[i] > UB[i]), INSIDE=float(LB[i] <= c[i] <= UB[i])))
    return rows
def cl(z, ind):
    ok = ind.notna(); z, ind = z[ok], ind[ok]
    if (ind == 1).sum() < 15 or (ind == 0).sum() < 15: return np.nan, np.nan
    m = sm.OLS(z.R.values, sm.add_constant(ind.values.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z.day)[0]}); return m.params[1], m.tvalues[1]
def show(Z, lab, split=True):
    Z['AMD'] = ((Z.M == 1) & (Z.ABOVE == 1)).astype(float)
    print(f"\n{lab}: {len(Z)} bull flips (from the 2nd bar of the session); after a same-day noise-band sweep (M) {Z.M.mean():.0%}, flip closes above the band {Z.ABOVE.mean():.0%}, both (AMD) {Z.AMD.mean():.0%}")
    for col, nm in (('M', 'H1 after a sweep under the band vs not'), ('AMD', 'H2 sweep + close above the band vs all others'), ('ABOVE', '(context) flip closes above the band vs not')):
        a, b = Z[Z[col] == 1], Z[Z[col] == 0]; d = cl(Z, Z[col])
        line = f"  {nm}: {a.R.mean():+.2f}R lose {np.mean(a.net <= 0):.0%} (n {len(a)}) vs {b.R.mean():+.2f}R lose {np.mean(b.net <= 0):.0%} | diff {d[0]:+.2f} [t {d[1]:+.1f}]"
        if split:
            tr = Z.y.between(2019, 2021); x, yv = cl(Z[tr], Z[tr][col]), cl(Z[~tr], Z[~tr][col]); er = [cl(Z[f(Z.y)], Z[f(Z.y)][col])[0] for _, f in ERAS]
            line += f" | train {x[0]:+.2f} [t {x[1]:+.1f}] | test {yv[0]:+.2f} [t {yv[1]:+.1f}] | eras " + ' '.join(f'{e:+.2f}' for e in er)
            if col == 'M': res = (x, yv, er)
        else:
            line += ' | by year ' + ' '.join(f"{y} {cl(Z[Z.y == y], Z[Z.y == y][col])[0]:+.2f}" for y in sorted(Z.y.unique()))
            if col == 'M': res = d
        print(line)
    return res
A = pd.DataFrame(sum((flips(rth15(tk), tk) for tk in ['AAPL', 'AMD', 'MSFT', 'NVDA', 'QQQ']), []))
rA = show(A, 'A 15m, AAPL AMD MSFT NVDA QQQ 2018-2026')
for tk in sorted(A.tk.unique()): print(f"    {tk}: M diff {cl(A[A.tk == tk], A[A.tk == tk].M)[0]:+.2f}")
NM = sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{MAIN}opt_feat_seed/*.csv'))
Y = yf.download(NM, period='729d', interval='1h', prepost=False, group_by='ticker', progress=False, auto_adjust=False, threads=True); rows = []
for tk in NM:
    try:
        q = (Y[tk] if isinstance(Y.columns, pd.MultiIndex) else Y).dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close']]
        q.index = q.index.tz_convert('America/New_York').tz_localize(None); m = q.index.hour * 60 + q.index.minute; q = q[(m >= 570) & (m < 960)]
    except Exception: continue
    if len(q) > 800: rows += flips(q, tk, min_i=150)
B = pd.DataFrame(rows); rB = show(B, f'B 1h, {B.tk.nunique()} names, 2024-26', split=False)
(x, yv, er) = rA
ok = x[0] > 0 and yv[0] > 0 and yv[1] >= 3 and sum(e > 0 for e in er if e == e) >= 3 and rB[0] > 0
print(f"\nPASS = {ok}")
