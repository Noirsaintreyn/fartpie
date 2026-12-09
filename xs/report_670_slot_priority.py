"""Report 670 (declared in IDEOLOGY.md 670)."""
import json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
RAW = pd.read_pickle(SP + 'daily660.pkl'); E = pd.read_pickle(SP + 'e669.pkl'); FZ = json.load(open('xs/HOLDOUT_669_frozen.json')); cx = FZ['cox']
E['lp'] = sum(((E[k] - cx['mu'][k]) / cx['sd'][k]) * b for k, b in zip(cx['cols'], cx['beta']))
for k, q in RAW.items(): q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
OP = pd.DataFrame({t: RAW[t].open for t in E.tk.unique()}); CLp = pd.DataFrame({t: RAW[t].close for t in E.tk.unique()}); idx = CLp.index.sort_values(); OP, CLp = OP.reindex(idx), CLp.reindex(idx)
E['ent'] = [idx[min(idx.searchsorted(d) + 1, len(idx) - 1)] for d in E.t.dt.normalize()]
E = E.reset_index(drop=True); tks = E.tk.values; exits = E.exit.values; ent = E.ent.values
byent = {}
for k, d in enumerate(ent): byent.setdefault(pd.Timestamp(d), []).append(k)
def book(order, cost=0.001, w0=0.05, slots=20):
    cash, pos, eq, bind = 1.0, {}, [], [0, 0]
    for d in idx[idx >= '2017-06-01']:
        for k in list(pos):
            p = pos[k]; c = CLp.at[d, p['tk']]
            if pd.Timestamp(exits[k]) == d: o = OP.at[d, p['tk']]; cash += p['v'] * (o / p['last']) * (1 - cost); del pos[k]; continue
            if c == c: p['v'] *= c / p['last']; p['last'] = c
        V = cash + sum(p['v'] for p in pos.values()); cand = byent.get(d, [])
        if cand:
            free = slots - len(pos); bind[0] += 1; bind[1] += len(cand) > free
            for k in sorted(cand, key=lambda k: order[k])[:max(free, 0)]:
                o = OP.at[d, tks[k]]
                if not o == o or o <= 0: continue
                w = min(w0, 1.0 - sum(p['v'] for p in pos.values()) / V)
                if w <= 0: break
                v = V * w; cash -= v; c = CLp.at[d, tks[k]]; pos[k] = dict(tk=tks[k], v=v * (1 - cost) * (c / o if c == c else 1), last=c if c == c else o)
        eq.append((d, cash + sum(p['v'] for p in pos.values())))
    s = pd.Series(dict(eq)); return s, bind[1] / max(bind[0], 1)
def st(s):
    out = {}; ix = s.index
    for lab, sel in (('train', (ix.year >= 2019) & (ix.year <= 2021)), ('test', ~((ix.year >= 2019) & (ix.year <= 2021))), ('18', ix.year <= 2018), ('19-21', (ix.year >= 2019) & (ix.year <= 2021)), ('22-23', (ix.year >= 2022) & (ix.year <= 2023)), ('24-26', ix.year >= 2024)):
        r = s.pct_change().fillna(0)[sel]; e = (1 + r).cumprod(); out[lab] = ((e.iloc[-1] ** (252 / len(r)) - 1) * 100, (e / e.cummax() - 1).min() * 100, r.mean() / r.std() * np.sqrt(252))
    return out
lp = E.lp.fillna(1e9).values
s, bf = book(lp); R1 = st(s); print(f'entry days where slots bind: {bf:.0%}')
s2, _ = book(np.where(np.isnan(E.lp.values), 1e9, -E.lp.values)); R2 = st(s2)
rng = np.random.default_rng(5); RR = []
for i in range(20): o = rng.random(len(E)); o[np.isnan(E.lp.values)] += 10; RR.append(st(book(o)[0]))
fmt = lambda R: ' | '.join(f"{k} CAGR {v[0]:+.1f}% DD {v[1]:.0f}% Sh {v[2]:.2f}" for k, v in R.items())
print('RANK (longest predicted hold first): ' + fmt(R1)); print('REV  (shortest first):              ' + fmt(R2))
rm = {k: (np.mean([r[k][0] for r in RR]), np.mean([r[k][1] for r in RR]), np.mean([r[k][2] for r in RR])) for k in R1}; print('RAND mean (20 seeds):               ' + fmt(rm))
p95 = np.percentile([r['test'][2] for r in RR], 95); ep = sum(R1[e][2] > rm[e][2] for e in ('18', '19-21', '22-23', '24-26'))
print(f"RAND test Sharpe range {min(r['test'][2] for r in RR):.2f}..{max(r['test'][2] for r in RR):.2f}, 95th pct {p95:.2f}")
print(f"PASS? train {R1['train'][2]:.2f} > {rm['train'][2]:.2f}: {R1['train'][2]>rm['train'][2]}; test {R1['test'][2]:.2f} > {rm['test'][2]:.2f}: {R1['test'][2]>rm['test'][2]}; eras ahead {ep}/4; test > RAND 95th pct {p95:.2f}: {R1['test'][2]>p95}")
