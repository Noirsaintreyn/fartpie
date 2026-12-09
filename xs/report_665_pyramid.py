"""Report 665 (declared in IDEOLOGY.md 665)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
RAW = pd.read_pickle(SP + 'daily660.pkl'); E = pd.read_pickle(SP + 'e663.pkl'); E = E[E.hv].copy(); C = 0.0004
INFO = {}; rows = []
for tk, g in E.groupby('tk'):
    q = RAW[tk]; q = q[(q.close > 0) & (q.low > 0) & (q.open > 0)]; reg, lv, a, _ = run_state_machine(q[['high', 'low', 'close']]); reg = np.asarray(reg); lv = np.asarray(lv); a = np.asarray(a)
    op, hi, cl = q.open.values, q.high.values, q.close.values; INFO[tk] = (op, lv, a, cl)
    for r in g.itertuples():
        i = r.i; j = i + 1 + np.where(reg[i + 1:] != 1)[0][0]; e = op[i + 1]; x = op[j + 1]; atrp = a[i] / cl[i]; hold = j + 1 - (i + 1)
        base = ((x / e - 1) - 2 * C) / atrp; T = e + 2 * a[i]; k = next((k for k in range(i + 1, j + 1) if hi[k] >= T), None)
        d = dict(idx=r.Index, tk=tk, i=i, j=j, hold=hold, atrp=atrp, base=base, x=x)
        if k is not None:
            f = max(op[k], T); stop = lv[k] - 0.35 * a[k]; rsk = f - stop
            d.update(has_add=True, off=k - (i + 1), add_atr=((x / f - 1) - 2 * C) / atrp, add_risk=(x - f) / rsk if rsk > 0 else np.nan, gap=x < stop, add_days=j + 1 - k)
        else: d.update(has_add=False)
        rows.append(d)
P = pd.DataFrame(rows).set_index('idx'); E = E.join(P[['has_add', 'off', 'add_atr', 'add_risk', 'gap', 'add_days', 'hold', 'base', 'x']])
yrs = E.t.dt.year; rng = np.random.default_rng(11)
pl_atr = np.full(len(E), np.nan); pl_risk = np.full(len(E), np.nan)
for n_, (ix_, r) in enumerate(E.iterrows()):
    if not r.has_add: continue
    pool = E[(yrs == r.t.year) & (E.hold > r.off + 1)]
    if len(pool) < 5: continue
    pick = pool.sample(50, replace=True, random_state=int(rng.integers(1e9))); va, vr = [], []
    for p in pick.itertuples():
        op, lv, a, cl = INFO[p.tk]; kk = p.i + 1 + int(r.off); f = op[kk]; stop = lv[kk] - 0.35 * a[kk]; rsk = f - stop
        va.append(((p.x / f - 1) - 2 * C) / p.atrp)
        if rsk > 0: vr.append((p.x - f) / rsk)
    pl_atr[n_] = np.mean(np.clip(va, -30, 80)); pl_risk[n_] = np.mean(np.clip(vr, -20, 40)) if vr else np.nan
E['pl_atr'] = pl_atr; E['pl_risk'] = pl_risk
for c in ('base', 'add_atr'): E[c] = E[c].clip(-30, 80)
E['add_risk'] = E.add_risk.clip(-20, 40); E.to_pickle(SP + 'e665.pkl')
def ct(z, c):
    d = z[c].dropna(); m = d.mean(); g = (d - m).groupby(z.loc[d.index, 'mon']).sum(); se = np.sqrt((g ** 2).sum()) / len(d); return m, (m / se if se > 0 else np.nan)
def book(z):
    leg = pd.concat([pd.DataFrame(dict(t=z.exit, r=z.base, ud=z.hold)), pd.DataFrame(dict(t=z[z.has_add].exit, r=z[z.has_add].add_atr, ud=z[z.has_add].add_days))]).sort_values('t')
    b = pd.DataFrame(dict(t=z.exit, r=z.base, ud=z.hold)).sort_values('t'); out = {}
    for nm, L in (('BASE', b), ('PYR', leg)):
        c = L.r.cumsum().values; dd = (c - np.maximum.accumulate(c)).min(); out[nm] = (L.r.sum(), dd, L.r.sum() / abs(dd) if dd < 0 else np.nan, L.r.sum() / L.ud.sum() * 100)
    return out
A = E[E.has_add]; A = A.assign(d_atr=A.add_atr - A.pl_atr, d_risk=A.add_risk - A.pl_risk)
print(f'HV flips {len(E)}; adds triggered {len(A)} ({len(A)/len(E):.0%}); median add offset {A.off.median():.0f} sessions; gap-through-stop exits among adds {A.gap.mean():.0%} (their mean R_risk {A[A.gap].add_risk.mean():+.2f})')
for lab, z, zA in [('train 2019-21', E[E.split == 'train'], A[A.split == 'train']), ('test 2018+2022+', E[E.split == 'test'], A[A.split == 'test'])] + [(f'era {e}', E[E.era == e], A[A.era == e]) for e in ('18', '19-21', '22-23', '24-26')]:
    if len(zA) < 5: print(f'{lab}: adds n {len(zA)} (too few)'); continue
    ma, ta = ct(zA, 'd_atr'); mr, tr_ = ct(zA, 'd_risk'); b = book(z)
    print(f'{lab} (flips {len(z)}, adds {len(zA)}): ADD own R_atr {zA.add_atr.mean():+.2f} (win {(zA.add_atr>0).mean():.0%}) vs placebo {zA.pl_atr.mean():+.2f} -> diff {ma:+.2f} [t {ta:+.1f}] | R_risk {zA.add_risk.mean():+.2f} vs placebo {zA.pl_risk.mean():+.2f} -> diff {mr:+.2f} [t {tr_:+.1f}] | gap-throughs {zA.gap.mean():.0%}')
    print(f'     BASE tot {b["BASE"][0]:+.0f} DD {b["BASE"][1]:.0f} tot/|DD| {b["BASE"][2]:.2f} R per 100 unit-days {b["BASE"][3]:+.2f} || PYR tot {b["PYR"][0]:+.0f} DD {b["PYR"][1]:.0f} tot/|DD| {b["PYR"][2]:.2f} R per 100 unit-days {b["PYR"][3]:+.2f}')
te = A[A.split == 'test']; ma, ta = ct(te, 'd_atr'); mr, tr_ = ct(te, 'd_risk'); bt = book(E[E.split == 'test']); ep = sum(ct(A[A.era == e], 'd_atr')[0] > 0 for e in ('18', '19-21', '22-23', '24-26') if (A.era == e).sum() >= 5)
print(f'\nPASS? test add-placebo R_atr {ma:+.2f} t {ta:+.1f} and R_risk {mr:+.2f} t {tr_:+.1f} (need >0, t>=2 both): {ma>0 and ta>=2 and mr>0 and tr_>=2}; eras positive {ep} (need >=3): {ep>=3}; PYR tot/|DD| {bt["PYR"][2]:.2f} >= BASE {bt["BASE"][2]:.2f}: {bt["PYR"][2]>=bt["BASE"][2]}')
