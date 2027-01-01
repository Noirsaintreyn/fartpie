"""984b (declared): which weekday starts trends, no vector. (A) weekly extreme day vs exact 120-permutation null; (B) zigzag pivots vs trading-day base. python -I."""
import sys, json, itertools, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
def load(path):
    r = json.load(open(path))['chart']['result'][0]; q = r['indicators']['quote'][0]
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close')}, index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize())
    d = d.dropna(); d = d[(d > 0).all(axis=1)]; return d[~d.index.duplicated(keep='last')].loc[:'2026-12-31']
def nq():
    b = pd.read_parquet('/home/claude/nqdrive/nq5_drive_et.parquet'); b['s'] = (b.dt + pd.Timedelta(hours=6)).dt.normalize()   # 18:00 ET starts the next session
    d = b.groupby('s').agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last')); return d[d.index.weekday < 5]
PERMS = np.array(list(itertools.permutations(range(5))))
def weekly_A(sym, uni, d):
    out = []; c = d.close.values; wk = d.index - pd.to_timedelta(d.index.weekday, unit='D')
    pos = pd.Series(np.arange(len(d)), index=d.index)
    for w, idx in pos.groupby(wk):
        ix = idx.values
        if len(ix) != 5 or list(d.index[ix].weekday) != [0, 1, 2, 3, 4] or ix[0] == 0: continue
        pc = c[ix[0] - 1]; prev = np.r_[pc, c[ix[:-1]]]
        r = c[ix] / prev; hi = d.high.values[ix] / prev; lo = d.low.values[ix] / prev
        up = c[ix[-1]] > pc
        ext = (lo if up else -hi)                                          # minimize lo for up weeks, maximize hi for down weeks
        path_pre = np.r_[1, np.cumprod(r)[:-1]]
        actual = int(np.argmin(path_pre * lo)) if up else int(np.argmax(path_pre * hi))
        # exact null: every ordering of the 5 days
        rp, lp, hp = r[PERMS], lo[PERMS], hi[PERMS]; pre = np.c_[np.ones(120), np.cumprod(rp, axis=1)[:, :-1]]
        nd = np.argmin(pre * lp, axis=1) if up else np.argmax(pre * hp, axis=1)
        null = np.bincount(nd, minlength=5) / 120                           # probability the extreme lands on each calendar day
        out.append(dict(uni=uni, sym=sym, t=w, yr=w.year, up=up, day=actual, **{f'n{k}': null[k] for k in range(5)}))
    return out
def zigzag_B(sym, uni, d, K):
    h, l, c = d.high.values, d.low.values, d.close.values; pc = np.r_[np.nan, c[:-1]]
    atr = pd.Series(np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)).ewm(alpha=1 / 14, adjust=False).mean().values
    piv = []; dirn = 0; ext_i = 20; hi_i = lo_i = 20
    for i in range(21, len(d)):
        if h[i] > h[hi_i]: hi_i = i
        if l[i] < l[lo_i]: lo_i = i
        if dirn >= 0 and h[hi_i] - l[i] >= K * atr[hi_i] and hi_i < i and (dirn == 1 or dirn == 0):
            piv.append((hi_i, -1)); dirn = -1; lo_i = i                    # swing high confirmed -> downswing starts at hi_i
        elif dirn <= 0 and h[i] - l[lo_i] >= K * atr[lo_i] and lo_i < i and (dirn == -1 or dirn == 0):
            piv.append((lo_i, 1)); dirn = 1; hi_i = i                      # swing low confirmed -> upswing starts at lo_i
    out = []
    for j, (i, s) in enumerate(piv[:-1]):
        nxt = piv[j + 1][0]; size = (h[nxt] - l[i]) / atr[i] if s == 1 else (h[i] - l[nxt]) / atr[i]
        out.append(dict(uni=uni, sym=sym, t=d.index[i], yr=d.index[i].year, dow=d.index[i].weekday(), dir=s, size=size, days=nxt - i))
    base = pd.Series(d.index.weekday).value_counts(normalize=True).reindex(range(5)).values
    return out, dict(uni=uni, sym=sym, **{f'b{k}': base[k] for k in range(5)}, n_days=len(d))
DATA = {}
for s in ('IDX_NDX', 'IDX_GSPC', 'IDX_DJI', 'IDX_RUT'): DATA[(s, 'index')] = load(f'/home/claude/data983/raw/{s}_1d.json')
for tk in open('/home/claude/data980/names.txt').read().split():
    if tk not in ('SPY', 'QQQ', 'IWM', 'DIA'): DATA[(tk, 'stocks')] = load(f'/home/claude/data980/raw/{tk}_1d.json')
DATA[('NQ', 'NQ futures')] = nq()
A = pd.DataFrame([r for (s, u), d in DATA.items() for r in weekly_A(s, u, d)])
DN = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri']
def sp(y): return np.where((y >= 2019) & (y <= 2021), 'train 19-21', np.where((y == 2018) | (y >= 2022), 'test 18+22+', 'other'))
A['split'] = sp(A.yr)
print("984b (A) WHICH DAY STARTS THE WEEK'S TREND: low of up weeks / high of down weeks. actual share vs exact shuffle null (same 5 days in all 120 orders)")
verdict = {}
for uni, U in A.groupby('uni', sort=False):
    print(f"\n=== {uni} ({U.sym.nunique()} symbols, {len(U)} full weeks, {U.t.min():%Y}-{U.t.max():%Y}) ===")
    for spl in ('all', 'train 19-21', 'test 18+22+'):
        G = U if spl == 'all' else U[U.split == spl]
        act = np.bincount(G.day, minlength=5) / len(G); nul = G[[f'n{k}' for k in range(5)]].mean().values
        se = np.sqrt(nul * (1 - nul) / len(G))
        print(f"  [{spl}] n {len(G)}:  " + ' | '.join(f"{DN[k]} {act[k]:.1%} vs {nul[k]:.1%} ({(act[k] - nul[k]) / se[k]:+.1f}z)" for k in range(5)))
        if spl != 'all': verdict[(uni, 'A', spl)] = act[2] > act[0] and act[2] > act[1] and act[2] > nul[2]
    for upw, G in U.groupby('up'):
        act = np.bincount(G.day, minlength=5) / len(G); nul = G[[f'n{k}' for k in range(5)]].mean().values
        print(f"    {'up weeks: day of the LOW ' if upw else 'down weeks: day of the HIGH'}: " + ' | '.join(f"{DN[k]} {act[k]:.0%} (null {nul[k]:.0%})" for k in range(5)))
print("\n984b (B) MULTI-WEEK TREND STARTS: zigzag pivot day (swing low/high that starts the next swing) by weekday vs that weekday's share of trading days")
for K in (3, 5):
    rows, bases = [], []
    for (s, u), d in DATA.items():
        o, b = zigzag_B(s, u, d, K); rows += o; bases.append(b)
    Z = pd.DataFrame(rows); Bz = pd.DataFrame(bases); Z['split'] = sp(Z.yr)
    for uni, U in Z.groupby('uni', sort=False):
        bb = Bz[Bz.uni == uni]; base = (bb[[f'b{k}' for k in range(5)]].multiply(bb.n_days, axis=0).sum() / bb.n_days.sum()).values
        print(f"\n  [{K} ATR] {uni}: {len(U)} pivots")
        for spl in ('all', 'train 19-21', 'test 18+22+'):
            G = U if spl == 'all' else U[U.split == spl]; act = np.bincount(G.dow, minlength=5) / len(G); se = np.sqrt(base * (1 - base) / len(G))
            print(f"    [{spl}] n {len(G)}: " + ' | '.join(f"{DN[k]} {act[k]:.1%} vs {base[k]:.1%} ({(act[k] - base[k]) / se[k]:+.1f}z)" for k in range(5)))
            if K == 3 and spl != 'all': verdict[(uni, 'B', spl)] = act[2] > act[0] and act[2] > act[1] and act[2] > base[2]
        print("    swing that starts on each day (median size ATR / median days): " + ' | '.join(f"{DN[k]} {U[U.dow == k]['size'].median():.2f} / {U[U.dow == k].days.median():.0f}" for k in range(5)))
print("\nVERDICT (Wed > Mon, Tue and its null):", {f'{k[0]} {k[1]} {k[2]}': v for k, v in verdict.items()})
ok = all(v for k, v in verdict.items() if k[0] in ('index', 'stocks'))
print("PASS:", 'YES' if ok else 'NO')
