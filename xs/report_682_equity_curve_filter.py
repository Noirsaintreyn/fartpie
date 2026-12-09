"""Report 682 (declared in IDEOLOGY.md 682): EMA20 / vector on the daily flip book's own (shadow) equity curve, gating new entries."""
import sys, numpy as np, pandas as pd, warnings, statsmodels.api as sm
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
ERAS = (('17-18', lambda y: y <= 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))
RAW = pd.read_pickle(SP + 'daily660.pkl'); D = pd.read_pickle(SP + 'e677d.pkl'); rng = np.random.default_rng(682)

# ---- rebuild each flip's exit date and daily marks (same rule as 677)
pos, rets = [], {}
for tk, z in D.groupby('tk'):
    q = RAW[tk].dropna(subset=['open', 'high', 'low', 'close']).copy(); q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
    reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg = np.asarray(reg); c = q.close.values; ix = q.index; where = {d: k for k, d in enumerate(ix)}
    for k, row in z.iterrows():
        i = where.get(row.t)
        if i is None: continue
        x = next((j for j in range(i + 1, len(c)) if reg[j] != 1), None)
        if x is None: continue
        dr = c[i + 1:x + 1] / c[i:x] - 1; dr[0] -= 0.0004; dr[-1] -= 0.0004
        pos.append(dict(k=k, tk=tk, t=row.t, exit=ix[x], R=row.R, net=row.net, hv=row.hv, y=row.y, mon=row.mon, chk=c[x] / c[i] - 1 - 0.0008 - row.net)); rets[k] = pd.Series(dr, index=ix[i + 1:x + 1])
P = pd.DataFrame(pos).set_index('k'); print(f"{len(P)} of {len(D)} flips rebuilt; max |net mismatch| {P.chk.abs().max():.2e}")
DAYS = pd.DatetimeIndex(sorted(set().union(*[s.index for s in rets.values()])))

KEYS = list(rets); KPOS = {k: n for n, k in enumerate(KEYS)}; DPOS = {d: n for n, d in enumerate(DAYS)}
E_POS = np.concatenate([np.full(len(rets[k]), KPOS[k]) for k in KEYS]); E_DAY = np.concatenate([[DPOS[d] for d in rets[k].index] for k in KEYS]).astype(int)
E_RET = np.concatenate([rets[k].values for k in KEYS])
def book(keys):
    """equal weight across open positions, daily marks; days with nothing open earn 0 (vectorized: per-day sum / count of the selected positions)."""
    m = np.zeros(len(KEYS), bool); m[[KPOS[k] for k in keys]] = True; sel = m[E_POS]
    s = np.bincount(E_DAY[sel], weights=E_RET[sel], minlength=len(DAYS)); n = np.bincount(E_DAY[sel], minlength=len(DAYS))
    return pd.Series(np.where(n > 0, s / np.maximum(n, 1), 0.0), index=DAYS)
def stats(r):
    r = r[r.index >= pd.Timestamp('2017-07-01')]; eq = (1 + r).cumprod(); dd = (eq / eq.cummax() - 1).min()
    ann = eq.iloc[-1] ** (252 / len(r)) - 1; vol = r.std() * np.sqrt(252); return ann, vol, (r.mean() * 252) / vol if vol > 0 else np.nan, dd
def sh(r): return (r.mean() * 252) / (r.std() * np.sqrt(252)) if r.std() > 0 else np.nan
def gates(shadow):
    idx = (1 + shadow).cumprod(); ema = idx.ewm(span=20, adjust=False).mean(); g_ema = (idx > ema).shift(1).fillna(False)
    o = idx.shift(1).fillna(1.0); bars = pd.DataFrame(dict(open=o, high=np.maximum(o, idx), low=np.minimum(o, idx), close=idx))
    reg, _, _, _ = run_state_machine(bars.assign(datetime=bars.index)); g_vec = pd.Series(np.asarray(reg) == 1, index=idx.index).shift(1).fillna(False)
    return dict(EMA=g_ema.astype(bool), VEC=g_vec.astype(bool))
def shuffle_runs(g):
    v = g.values.astype(int); cut = np.flatnonzero(np.diff(v)) + 1; runs = np.split(v, cut); rng.shuffle(runs); return pd.Series(np.concatenate(runs).astype(bool), index=g.index)
def cl(z, ind):
    m = sm.OLS(z.R.values, sm.add_constant(ind.astype(float).values)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z.mon)[0]}); return m.params[1], m.tvalues[1]

for name, Z in (('ALL', P), ('HV', P[P.hv])):
    shadow = book(Z.index); G = gates(shadow); a0 = stats(shadow)
    print(f"\n=== {name} book: {len(Z)} trades; ungated: ann {a0[0]:+.1%} vol {a0[1]:.1%} Sharpe {a0[2]:.2f} maxDD {a0[3]:.1%}")
    for gn, g in G.items():
        on = g.reindex(Z.t, method='ffill').fillna(False).astype(bool).values; Z2 = Z.assign(on=on); taken, skip = Z2[Z2.on], Z2[~Z2.on]
        gb = book(taken.index); a = stats(gb); d = cl(Z2, Z2.on)
        tr = Z2[Z2.y.between(2019, 2021)]; te = Z2[~Z2.y.between(2019, 2021)]; dtr, dte = cl(tr, tr.on), cl(te, te.on)
        er = [cl(Z2[f(Z2.y)], Z2[f(Z2.y)].on)[0] for _, f in ERAS]
        print(f"  {gn}: gate on {g[g.index >= '2017-07-01'].mean():.0%} of days, took {len(taken)} / skipped {len(skip)} trades | taken mean R {taken.R.mean():+.2f} win {np.mean(taken.net > 0):.0%} vs skipped {skip.R.mean():+.2f} win {np.mean(skip.net > 0):.0%} | taken-skipped {d[0]:+.2f} [t {d[1]:+.1f}]")
        print(f"     train {dtr[0]:+.2f} [t {dtr[1]:+.1f}] | test {dte[0]:+.2f} [t {dte[1]:+.1f}] | eras " + ' '.join(f'{e:+.2f}' for e in er))
        print(f"     book: ann {a[0]:+.1%} vol {a[1]:.1%} Sharpe {a[2]:.2f} maxDD {a[3]:.1%}   (ungated {a0[0]:+.1%} / {a0[2]:.2f} / {a0[3]:.1%})")
        tm = lambda r: r[~r.index.year.isin([2019, 2020, 2021])]; s_te = sh(tm(gb)); s0_te = sh(tm(shadow))
        ps, pdd = [], []
        for _ in range(500):
            gr = shuffle_runs(g); onr = gr.reindex(Z.t, method='ffill').fillna(False).astype(bool).values; rb = book(Z.index[onr]); ps.append(sh(tm(rb))); pdd.append(stats(rb)[3])
        ps, pdd = np.array(ps), np.array(pdd)
        print(f"     placebo (shuffled runs): test Sharpe gated {s_te:.2f} vs ungated {s0_te:.2f}, placebo 50/95% {np.nanpercentile(ps, 50):.2f} / {np.nanpercentile(ps, 95):.2f} -> pct {np.mean(ps < s_te):.0%} | maxDD gated {a[3]:.1%} vs placebo median {np.median(pdd):.1%}")
        print('     by year book return gated / ungated: ' + ' '.join(f"{y}: {((1 + gb[gb.index.year == y]).prod() - 1):+.0%}/{((1 + shadow[shadow.index.year == y]).prod() - 1):+.0%}" for y in range(2017, 2027)))
        if name == 'ALL' and gn == 'EMA': PASS_ALL = (np.sign(dtr[0]) == np.sign(dte[0]) and dte[0] > 0 and dte[1] >= 3 and sum(e > 0 for e in er) >= 3 and s_te > np.nanpercentile(ps, 95))
P.to_pickle(SP + 'e682.pkl')
