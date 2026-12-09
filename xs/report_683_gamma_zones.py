"""Report 683 (declared in IDEOLOGY.md 683): bull flips inside a negative-gamma STRIKE ZONE (prior-close Theta OI), with more room to the zone top than to its bottom.
A daily (15 options-ratio names, 2018-2026, primary) | B 15m AAPL/AMD/MSFT/NVDA 2018-2026 | C 1h Yahoo Dec 2024 - Oct 2026."""
import sys, pickle, numpy as np, pandas as pd, warnings, statsmodels.api as sm, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'; MAIN = '/home/claude/wt_main/live_data/'
U = 'AAPL ADBE AMD AMZN CAT COST GOOGL IBM JPM META MSFT NVDA ORCL TSLA UNH'.split()
ERAS = (('18', lambda y: y <= 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))
PROF = {tk: pickle.load(open(SP + f'gprof/{tk}.pkl', 'rb')) for tk in U}

def zone(P, K, g):
    i = np.searchsorted(K, P, side='right') - 1
    if i < 0 or i >= len(K): return None
    if K[i] == P: a = b = i
    elif i + 1 < len(K): a, b = i, i + 1
    else: return None
    if g[a] >= 0 or g[b] >= 0: return None
    while a - 1 >= 0 and g[a - 1] < 0: a -= 1
    while b + 1 < len(K) and g[b + 1] < 0: b += 1
    return float(K[a]), float(K[b])
def label(tk, day, p_bar, prev_close_bar, atr_bar):
    """p_bar / prev_close_bar / atr_bar in the bar data's units. Returns ZONE, ZONE_UP, UP, DN (ATR units), zone top in bar units."""
    pr = PROF[tk].get(pd.Timestamp(day))
    if pr is None or not prev_close_bar > 0: return dict(have=0)
    S, K, g = pr; ratio = S / prev_close_bar
    if not 0.05 < ratio < 25: return dict(have=0)
    P = p_bar * ratio; z = zone(P, K.astype(float), g.astype(float))
    if z is None: return dict(have=1, ZONE=0.0, ZONE_UP=0.0)
    lo, hi = z; up, dn = (hi - P) / (atr_bar * ratio), (P - lo) / (atr_bar * ratio)
    return dict(have=1, ZONE=1.0, ZONE_UP=float(hi - P > P - lo), UP=up, DN=dn, TOP=hi / ratio)
def cl(z, col, grp):
    z = z[z[col].notna()]
    if (z[col] == 1).sum() < 8 or (z[col] == 0).sum() < 8: return np.nan, np.nan
    m = sm.OLS(z.R.values, sm.add_constant(z[col].values.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z[grp])[0]}); return m.params[1], m.tvalues[1]
def show(Z, lab, grp, split=True):
    print(f"\n{lab}: {len(Z)} flips with a profile; ZONE {Z.ZONE.mean():.0%}, ZONE_UP {Z.ZONE_UP.mean():.0%}; all flips mean R {Z.R.mean():+.2f}")
    for col in ('ZONE_UP', 'ZONE'):
        a, b = Z[Z[col] == 1], Z[Z[col] == 0]; d = cl(Z, col, grp)
        print(f"  {col}: {len(a)} flips mean R {a.R.mean():+.2f} win {np.mean(a.net > 0):.0%} median {a.net.median() * 1e4:+.0f}bp | rest {b.R.mean():+.2f} win {np.mean(b.net > 0):.0%} | diff {d[0]:+.2f} [t {d[1]:+.1f}]")
        if split:
            out = {}
            for nm, f in (('train 19-21', lambda y: (y >= 2019) & (y <= 2021)), ('test 18+22+', lambda y: (y <= 2018) | (y >= 2022))):
                s = Z[f(Z.y)]; out[nm] = cl(s, col, grp)
            print(f"     train {out['train 19-21'][0]:+.2f} [t {out['train 19-21'][1]:+.1f}] | test {out['test 18+22+'][0]:+.2f} [t {out['test 18+22+'][1]:+.1f}] | eras " + ' '.join(f"{e} {cl(Z[f(Z.y)], col, grp)[0]:+.2f}" for e, f in ERAS))
            if col == 'ZONE_UP': res = out
        else:
            print('     by year ' + ' '.join(f"{y} {cl(Z[Z.y == y], col, grp)[0]:+.2f} (n {int(Z[(Z.y == y)][col].sum())})" for y in sorted(Z.y.unique())))
            if col == 'ZONE_UP': res = {'all': d}
    zu = Z[Z.ZONE_UP == 1]; rest = Z[Z.ZONE_UP == 0]
    if len(zu) and 'MFE' in Z:
        hit = (zu.MFE >= zu.UP).mean(); base = np.mean([(rest.MFE >= u).mean() for u in zu.UP.values])
        print(f"  mechanism: ZONE_UP flips that traded up to the zone top before the vector exit {hit:.0%} (median room {zu.UP.median():.2f} ATR) vs other flips reaching the same ATR distance {base:.0%}")
    return res
def walk(q, cost, step, min_i=150):
    """bull flips with exit, MFE (ATR units, after the flip bar), the flip bar's day and the prior day's last close."""
    q = q[~q.index.duplicated()].sort_index(); h, c = q.high.values, q.close.values
    reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg, atr = np.asarray(reg), np.asarray(atr)
    day = q.index.normalize(); dclose = q.close.groupby(day).last(); prevc = dclose.shift(1); rows = []
    for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
        if i < min_i or not atr[i] > 0: continue
        x = next((j for j in range(i + 1, len(c)) if reg[j] != 1), None)
        if x is None: continue
        net = c[x] / c[i] - 1 - 2 * cost; mfe = (h[i + 1:x + 1].max() - c[i]) / atr[i]
        rows.append(dict(t=q.index[i], day=day[i], R=float(np.clip(net / (atr[i] / c[i]), -30, 60)), net=net, MFE=mfe, P=c[i], prev=prevc.get(day[i] if step != 'D' else None, np.nan) if step != 'D' else (c[i - 1]), atr=atr[i]))
    return pd.DataFrame(rows)
def lab_all(F, tk):
    L = [label(tk, r.day, r.P, r.prev, r.atr) for r in F.itertuples()]; return pd.concat([F.reset_index(drop=True), pd.DataFrame(L)], axis=1)

# ================================================================ A: daily, all 15 names
RAW = pd.read_pickle(SP + 'ext/daily660.pkl'); A = []
for tk in U:
    q = RAW[tk].dropna(subset=['open', 'high', 'low', 'close']).copy(); q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
    F = walk(q, 0.0004, 'D'); F = F[F.t >= '2018-01-03']; F['tk'] = tk; A.append(lab_all(F, tk))
A = pd.concat(A, ignore_index=True); A = A[A.have == 1].copy(); A['y'] = A.t.dt.year; A['mon'] = A.t.dt.to_period('M').astype(str)
rA = show(A, 'A daily bull flips, 15 options-ratio names', 'mon')
print('  by name ZONE_UP diff: ' + ' '.join(f"{tk} {cl(A[A.tk == tk], 'ZONE_UP', 'mon')[0]:+.2f}" for tk in U if (A[(A.tk == tk)].ZONE_UP.sum() >= 8)))

# ================================================================ B: 15m, 4 names
B = []
for tk in ('AAPL', 'AMD', 'MSFT', 'NVDA'):
    q = pd.read_parquet(f'{MAIN}qr_bars/{tk}_15m.parquet'); q.index = pd.to_datetime(q.datetime).dt.tz_localize('UTC').dt.tz_convert('America/New_York').dt.tz_localize(None); q = q.drop(columns='datetime')
    m = q.index.hour * 60 + q.index.minute; q = q[(m >= 570) & (m < 960) & (q.index.dayofweek < 5)]
    F = walk(q, 0.0003, '15m'); F['tk'] = tk; B.append(lab_all(F, tk))
B = pd.concat(B, ignore_index=True); B = B[B.have == 1].copy(); B['y'] = B.t.dt.year
rB = show(B, 'B 15m bull flips, AAPL/AMD/MSFT/NVDA', 'day')

# ================================================================ C: 1h Yahoo, 15 names
Y = yf.download(U, period='730d', interval='1h', prepost=False, group_by='ticker', progress=False, auto_adjust=False, threads=True); C = []
for tk in U:
    try:
        q = (Y[tk] if isinstance(Y.columns, pd.MultiIndex) else Y).dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close']]
        q.index = q.index.tz_convert('America/New_York').tz_localize(None); m = q.index.hour * 60 + q.index.minute; q = q[(m >= 570) & (m < 960)]
    except Exception: continue
    if len(q) < 600: continue
    F = walk(q, 0.0003, '1h'); F['tk'] = tk; C.append(lab_all(F, tk))
C = pd.concat(C, ignore_index=True); C = C[C.have == 1].copy(); C['y'] = C.t.dt.year
rC = show(C, 'C 1h bull flips (Yahoo), 15 names', 'day', split=False)

te, tr = rA['test 18+22+'], rA['train 19-21']; eras = [cl(A[f(A.y)], 'ZONE_UP', 'mon')[0] for _, f in ERAS]
ok = te[0] > 0 and te[1] >= 3 and tr[0] > 0 and sum(e > 0 for e in eras) >= 3 and rB['test 18+22+'][0] > 0
print(f"\nPASS = {ok}  (A test {te[0]:+.2f} t {te[1]:+.1f}, train {tr[0]:+.2f}, eras {sum(e > 0 for e in eras)}/4 positive; B test {rB['test 18+22+'][0]:+.2f})")
for nm, Z in (('e683a', A), ('e683b', B), ('e683c', C)): Z.to_pickle(SP + 'ext/' + nm + '.pkl')
