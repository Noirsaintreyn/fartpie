"""809 + 810b on fresh sub-$5 names (never used before). Declared in IDEOLOGY.md before results."""
import sys, pickle, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
import lib808 as L
from vector_pine import run_state_machine
F = {t: v.dropna(subset=['close']) for t, v in pickle.load(open('/home/claude/data808/fresh809.pkl', 'rb')).items() if v is not None and len(v) > 300}
F = {t: v[v.close > 0] for t, v in F.items()}
PX = L.load_px805(); SPY = PX['SPY'].close; cal = SPY.index[SPY.index >= '2017-06-01']; names = sorted(F); col = {t: i for i, t in enumerate(names)}
CL = np.column_stack([F[t].close.reindex(cal).values for t in names]); DV = np.column_stack([(F[t].close * F[t].volume).reindex(cal).values for t in names])
EL = (CL < 5) & (DV >= 5e5); st = '2019-01-02'
print(f"fresh names with data {len(names)}; ever eligible (sub-$5, $vol >= 500k) since 2019: {int((EL[cal.get_indexer(cal[cal >= st])].any(0)).sum())}")
ERA3 = [('19-21', '2019', '2021'), ('22-23', '2022', '2023'), ('24-26', '2024', '2026')]
def row(nm, s, extra=''):
    a = L.stats(s); ee = [L.stats(s[x:y])['sh'] for _, x, y in ERA3]
    print(f"  {nm:30s} Sh {a['sh']:5.2f} | CAGR {a['cagr']:+7.1%} | DD {a['dd']:6.1%} | " + ' '.join(f"{e} {v:5.2f}" for (e, _, _), v in zip(ERA3, ee)) + (f" | {extra}" if extra else ''))
    return a, ee
def vec_trades(q):
    reg, _, _, _ = run_state_machine(q.assign(datetime=q.index)[['open', 'high', 'low', 'close', 'volume', 'datetime']]); reg = np.asarray(reg); tr = []; inpos = False
    for i in range(1, len(reg)):
        if not inpos and reg[i] == 1 and reg[i - 1] != 1: inpos = True; e = i
        elif inpos and reg[i] != 1: tr.append((e, i, 0.0)); inpos = False
    return tr
def trades(fn, rank_random=False):
    T = []
    for t, q in F.items():
        pos = cal.get_indexer(q.index); c = q.close.values
        for e, x, rk in fn(q):
            if pos[e] < 0 or pos[x] < 0 or q.index[e] < pd.Timestamp(st): continue
            T.append((col[t], pos[e], c[e], pos[x], c[x], np.random.default_rng(pos[e] * 7919 + col[t]).random() if rank_random else rk))
    return T
print('\n809 BOOKS (8 slots, 40bp, eligible names only)')
sv, nv = L.slot_book(trades(vec_trades, True), cal, CL, 8, .004, elig=EL); sv = sv[st:]; a_v, e_v = row('daily vector', sv, f'{nv} trades')
sa, na = L.slot_book(trades(L.s_adx), cal, CL, 8, .004, elig=EL); sa = sa[st:]; a_a, e_a = row('ADX(14)', sa, f'{na} trades')
st_, nt = L.slot_book(trades(lambda q: L.s_turtle(q, 20, 10)), cal, CL, 8, .004, elig=EL); row('(info) Turtle 20/10', st_[st:], f'{nt} trades')
w = sum(a > b for a, b in zip(e_a, e_v)); ok = a_a['sh'] > a_v['sh'] and w >= 2 and a_a['dd'] >= a_v['dd']
print(f"  809 CONFIRM: ADX beats the vector overall {a_a['sh'] > a_v['sh']}, eras {w}/3, DD no worse {a_a['dd'] >= a_v['dd']} -> {'CONFIRMS' if ok else 'does not confirm'}")
print('\n810b PER FLIP: daily vector bull flips of eligible fresh names, ADX(14) state at the flip close')
rows = []
for t, q in F.items():
    adx_on = L.state(q, L.s_adx).values; pos = cal.get_indexer(q.index); c = q.close.values
    for e, x, _ in vec_trades(q):
        if q.index[e] < pd.Timestamp(st) or pos[e] < 0 or not EL[pos[e], col[t]]: continue
        rows.append(dict(tk=t, d=q.index[e], ret=c[x] / c[e] - 1 - .004, on=adx_on[e] == 1, pk=q.high.values[e:x + 1].max() / c[e] - 1))
R = pd.DataFrame(rows); y = R.d.dt.year
print(f"  flips {len(R):,} on {R.tk.nunique()} names; ADX ON {R.on.mean():.0%}")
good = 0
for e, a, b in [('ALL', 2019, 2026)] + [(e, int(x), int(z) if len(z) == 4 else 2026) for e, x, z in [('19-21', '2019', '2021'), ('22-23', '2022', '2023'), ('24-26', '2024', '2026')]]:
    s = R[y.between(a, b)]; on, off = s[s.on], s[~s.on]
    if e != 'ALL': good += on.ret.mean() > off.ret.mean()
    print(f"  {e:5s} ON {on.ret.mean()*100:+6.2f}% (med {on.ret.median()*100:+5.1f}%, win {(on.ret > 0).mean():.0%}, P(peak>=+30%) {(on.pk >= .3).mean():.0%}, n {len(on)}) | "
          f"OFF {off.ret.mean()*100:+6.2f}% (med {off.ret.median()*100:+5.1f}%, win {(off.ret > 0).mean():.0%}, P(peak>=+30%) {(off.pk >= .3).mean():.0%}, n {len(off)})")
ok2 = good >= 2 and R[R.on].ret.mean() > R[~R.on].ret.mean(); print(f"  810b CONFIRM: ON beats OFF in {good}/3 eras and overall -> {'CONFIRMS' if ok2 else 'does not confirm'}")
