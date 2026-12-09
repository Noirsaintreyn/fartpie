"""Report 664 (declared in IDEOLOGY.md 664)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
RAW = pd.read_pickle(SP + 'daily660.pkl'); E = pd.read_pickle(SP + 'e663.pkl'); E = E[E.hv].copy()
cut = E[E.split == 'train'].XH.quantile(2 / 3); C = 0.0004; rows = []
for tk, g in E.groupby('tk'):
    q = RAW[tk]; q = q[(q.close > 0) & (q.low > 0) & (q.open > 0)]; reg, lv, a, _ = run_state_machine(q[['high', 'low', 'close']]); reg = np.asarray(reg); a = np.asarray(a)
    op, hi = q.open.values, q.high.values
    for r in g.itertuples():
        i = r.i; nz = np.where(reg[i + 1:] != 1)[0]; j = i + 1 + nz[0]; e = op[i + 1]; atrp = a[i] / q.close.values[i]; x = op[j + 1]
        full = ((x / e - 1) - 2 * C) / atrp
        T = e + 3 * a[i]; k = next((k for k in range(i + 1, j + 1) if hi[k] >= T), None)
        if k is None: part = full; hit = False
        else: fill = max(op[k], T); part = (0.5 * ((fill / e - 1) - 2 * C) + 0.5 * ((x / e - 1) - 2 * C)) / atrp; hit = True
        rows.append(dict(idx=r.Index, BASE=full, CTRL=part, hit=hit, gate=r.XH >= cut))
P = pd.DataFrame(rows).set_index('idx'); E = E.join(P); E['GATED'] = np.where(E.gate, E.CTRL, E.BASE)
for c in ('BASE', 'CTRL', 'GATED'): E[c] = E[c].clip(-30, 80)
rng = np.random.default_rng(7); share = E.gate.mean()
for s in range(20): E[f'RAND{s}'] = np.where(rng.random(len(E)) < share, E.CTRL, E.BASE).clip(-30, 80)
E = E.sort_values('exit'); E.to_pickle(SP + 'e664.pkl')
def mdd(x): c = np.cumsum(x); return (c - np.maximum.accumulate(c)).min()
def pt(z, a, b):
    d = z[a] - z[b]; m = d.mean(); g = d.groupby(z.mon).apply(lambda s: (s - m).sum()); se = np.sqrt((g ** 2).sum()) / len(z); return d.sum(), m / se if se > 0 else np.nan
print(f'HV flips {len(E)}; gate cut XH {cut:.3f}; gated share {share:.0%}; +3 ATR reached by {E.hit.mean():.0%} (gated {E[E.gate].hit.mean():.0%}, ungated {E[~E.gate].hit.mean():.0%})')
for lab, z in (('train 2019-21', E[E.split == 'train']), ('test 2018+2022+', E[E.split == 'test'])) + tuple((f'era {e}', E[E.era == e]) for e in ('18', '19-21', '22-23', '24-26')):
    rnd = np.mean([z[f'RAND{s}'].sum() for s in range(20)])
    cells = ' | '.join(f"{v} exp {z[v].mean():+.2f} tot {z[v].sum():+.0f} win {(z[v]>0).mean():.0%} DD {mdd(z[v].values):.0f}" for v in ('BASE', 'CTRL', 'GATED'))
    gc, gct = pt(z, 'GATED', 'CTRL'); cb, cbt = pt(z, 'CTRL', 'BASE'); gb, gbt = pt(z, 'GATED', 'BASE')
    print(f'{lab} (n {len(z)}): {cells} | RAND tot {rnd:+.0f}\n   paired totals: GATED-CTRL {gc:+.0f} [t {gct:+.1f}]  CTRL-BASE {cb:+.0f} [t {cbt:+.1f}]  GATED-BASE {gb:+.0f} [t {gbt:+.1f}]  GATED-RAND {z.GATED.sum()-rnd:+.0f}')
te = E[E.split == 'test']; gc, gct = pt(te, 'GATED', 'CTRL'); eras_pos = sum(pt(E[E.era == e], 'GATED', 'CTRL')[0] > 0 for e in ('18', '19-21', '22-23', '24-26'))
rnd = np.mean([te[f'RAND{s}'].sum() for s in range(20)])
print(f'\nPASS? GATED-CTRL test {gc:+.0f} t {gct:+.1f} (need >0, t>=3): {gc>0 and gct>=3}; eras positive {eras_pos}/4 (need >=3): {eras_pos>=3}; GATED >= BASE test: {te.GATED.sum()>=te.BASE.sum()}; GATED > RAND: {te.GATED.sum()>rnd}')
print('Banked-half detail (flips that hit +3 ATR): what the banked half gave up vs riding = mean of (vector-exit R - 3 ATR-fill R) on hit flips, gated vs ungated, test: ' +
      ' | '.join(f"{lab} {((zz.BASE - zz.CTRL)*2).mean():+.2f} R (n {len(zz)})" for lab, zz in (('gated', te[te.hit & te.gate]), ('ungated', te[te.hit & ~te.gate]))))
