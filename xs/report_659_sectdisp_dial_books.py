"""Report 659 (declared in IDEOLOGY.md 659): SECT_DISP exposure dial on simplified LARGE and SUB5 slot books."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
src = open('xs/report_657_shocks_by_segment.py').read(); exec(src[src.index('W = pd.read_pickle'):src.index('M = pd.read_parquet')])
D = pd.read_pickle(SP + 'd658.pkl'); SD = D.SECT_DISP; cut = SD[(SD.index.year >= 2019) & (SD.index.year <= 2021)].quantile(2 / 3)
POOL = set(pd.read_parquet(SP + 'lse_daily_pool.parquet').symbol) | set(pd.read_parquet(SP + 'lse_daily_54.parquet').symbol)
def flips(names, sub5):
    ev = []; px = {}
    for tk in names:
        q = DATA[tk].dropna(subset=['close']); q = q[q.close > 0]
        if len(q) < 300: continue
        reg, lv, a, _ = run_state_machine(q[['high', 'low', 'close']]); reg = np.asarray(reg); a = np.asarray(a); cl = q.close.values; op = q.open.values; idx = q.index
        dv = pd.Series(cl * q.volume.values, index=idx).rolling(20).median().values; px[tk] = q[['open', 'close']]
        for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
            if i < 260 or i + 1 >= len(q): continue
            if sub5 and not (cl[i] < 5 and dv[i] >= 5e5 and a[i] / cl[i] >= 0.0665): continue
            j = i + 1 + np.argmax(reg[i + 1:] != 1) if (reg[i + 1:] != 1).any() else None
            ex = idx[j + 1] if (j is not None and j + 1 < len(q)) else None
            ev.append((tk, idx[i], idx[i + 1], ex, a[i] / cl[i]))
    return pd.DataFrame(ev, columns=['tk', 'sig', 'ent', 'ext', 'atrp']), px
def book(E, px, mult_fn, cost, seed=None, N=10):
    days = pd.DatetimeIndex(sorted(set(E.ent) | set(E.ext.dropna()) | set(SD.index))); days = days[(days >= '2018-01-02') & (days <= '2026-11-19')]
    byday = {d: g for d, g in E.groupby('ent')}; rng = np.random.default_rng(seed); eq = 1.0; cash = 1.0; pos = {}; curve = []
    for d in days:
        val = cash
        for k, p in list(pos.items()):
            c = px[p['tk']].close.get(d, np.nan)
            if c == c: p['last'] = c
            if p['ext'] is not None and d == p['ext']:
                o = px[p['tk']].open.get(d, p['last']); cash += p['sh'] * o * (1 - cost); del pos[k]
        val = cash + sum(p['sh'] * p['last'] for p in pos.values())
        if d in byday:
            g = byday[d]; g = g.sample(frac=1, random_state=int(rng.integers(1e9))) if seed is not None else g.sort_values('atrp', ascending=False)
            for r in g.itertuples():
                if len(pos) >= N: break
                m = mult_fn(r.sig)
                if m <= 0: continue
                o = px[r.tk].open.get(d, np.nan)
                if not o == o or o <= 0: continue
                amt = min(val / N * m, cash)
                if amt <= 0: continue
                cash -= amt; pos[(r.tk, d)] = dict(tk=r.tk, sh=amt * (1 - cost) / o, last=o, ext=r.ext)
            val = cash + sum(p['sh'] * p['last'] for p in pos.values())
        curve.append((d, val))
    return pd.Series(dict(curve))
def stats(c):
    out = {}
    for nm, sel in (('train', (c.index.year >= 2019) & (c.index.year <= 2021)), ('test', ~((c.index.year >= 2019) & (c.index.year <= 2021))), ('18', c.index.year == 2018), ('19-21', (c.index.year >= 2019) & (c.index.year <= 2021)), ('22-23', (c.index.year >= 2022) & (c.index.year <= 2023)), ('24-26', c.index.year >= 2024)):
        r = c.pct_change().fillna(0)[sel]; eq = (1 + r).cumprod(); yrs = len(r) / 252; cagr = eq.iloc[-1] ** (1 / yrs) - 1; dd = (eq / eq.cummax() - 1).min()
        out[nm] = (cagr, dd, cagr / abs(dd) if dd < 0 else np.nan)
    return out
def show(nm, st):
    return f'  {nm:12s} ' + ' | '.join(f"{k} CAGR {v[0]*100:+.1f}% DD {v[1]*100:.1f}% Cal {v[2]:.2f}" for k, v in st.items())
hi = lambda d: SD.get(d, np.nan) >= cut
for bk, names, sub5, cost, seeds in (('LARGE', sorted(POOL & set(DATA)), False, 0.0004, list(range(20))), ('SUB5', sorted(set(DATA)), True, 0.0015, [None])):
    E, px = flips(names, sub5); print(f'\n=== {bk}: {len(E)} bull flips, {E.tk.nunique()} names; share of flip signals on high-SECT_DISP days {np.mean([hi(d) for d in E.sig]):.2f}', flush=True)
    res = {}
    for vn, fn in (('BASE', lambda d: 1.0), ('HALF', lambda d: 0.5 if hi(d) else 1.0), ('SKIP', lambda d: 0.0 if hi(d) else 1.0)):
        cs = [book(E, px, fn, cost, s) for s in seeds]; c = pd.concat(cs, axis=1).mean(1); res[vn] = stats(c); print(show(vn, res[vn]), flush=True)
    share = np.mean([hi(d) for d in SD.index]); rs = []
    for s in range(20):
        rr = np.random.default_rng(100 + s); rd = set(d for d in SD.index if rr.random() < share)
        cs = [book(E, px, lambda d: 0.5 if d in rd else 1.0, cost, (seeds[s % len(seeds)] if seeds[0] is not None else None))]; rs.append(stats(cs[0]))
    pl = {k: tuple(np.nanmean([r[k][i] for r in rs]) for i in range(3)) for k in rs[0]}; print(show('RAND(HALF)', pl))
    for vn in ('HALF', 'SKIP'):
        ok = res[vn]['train'][2] > res['BASE']['train'][2] and res[vn]['test'][2] > res['BASE']['test'][2] and sum(res[vn][e][1] > res['BASE'][e][1] for e in ('18', '19-21', '22-23', '24-26')) >= 3 and res[vn]['test'][2] > pl['test'][2]
        print(f'  {vn} PASS? {ok}')
