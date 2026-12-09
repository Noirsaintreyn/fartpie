"""Report 666 (declared in IDEOLOGY.md 666)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
RAW = pd.read_pickle(SP + 'daily660.pkl'); E0 = pd.read_pickle(SP + 'e663.pkl'); C = 0.0004; N = 5; rows = []
for tk, g in E0.groupby('tk'):
    q = RAW[tk]; q = q[(q.close > 0) & (q.low > 0) & (q.open > 0)]; ix = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
    reg, lv, a, _ = run_state_machine(q[['high', 'low', 'close']]); reg = np.asarray(reg); a = np.asarray(a); op = q.open.values; cl = q.close.values
    for r in g.itertuples():
        i = r.i; j = i + 1 + np.where(reg[i + 1:] != 1)[0][0]; atrp = a[i] / cl[i]; e = op[i + 1]; x = op[j + 1]
        base = ((x / e - 1) - 2 * C) / atrp; surv = j > i + N
        d = dict(idx=r.Index, base=base, bdays=j + 1 - (i + 1), bexit=ix[j + 1], surv=surv)
        if surv: e2 = op[i + 1 + N]; d.update(dly=((x / e2 - 1) - 2 * C) / atrp, ddays=j + 1 - (i + 1 + N), first=((e2 / e - 1)) / atrp)
        rows.append(d)
P = pd.DataFrame(rows).set_index('idx'); E0 = E0.join(P)
for c in ('base', 'dly'): E0[c] = E0[c].clip(-30, 80)
E0.to_pickle(SP + 'e666.pkl')
def stats(z, rc, dc):
    z = z.dropna(subset=[rc]).sort_values('bexit'); c = z[rc].cumsum().values; dd = (c - np.maximum.accumulate(c)).min() if len(c) else np.nan
    return len(z), z[rc].mean(), z[rc].sum(), z[rc].sum() / z[dc].sum() * 100, dd, (z[rc].sum() / abs(dd) if dd < 0 else np.nan)
def mt(z):
    m = z.assign(mo=z.bexit.dt.to_period('M')).groupby('mo').apply(lambda g: pd.Series(dict(b=g.base.sum() / g.bdays.sum() * 100, d=(g.dly.sum() / g.ddays.sum() * 100) if g.surv.any() else np.nan))).dropna()
    df = m.d - m.b; return df.mean(), df.mean() / (df.std() / np.sqrt(len(df))) if len(df) > 2 else np.nan
for setn, E in (('HV book', E0[E0.hv]), ('ALL flips', E0)):
    print(f'\n=== {setn}: {len(E)} flips; survive {N} sessions {E.surv.mean():.0%}')
    for lab, z in [('train 2019-21', E[E.split == 'train']), ('test 2018+2022+', E[E.split == 'test'])] + [(f'era {e}', E[E.era == e]) for e in ('18', '19-21', '22-23', '24-26')]:
        b = stats(z, 'base', 'bdays'); d = stats(z[z.surv], 'dly', 'ddays'); md, tt = mt(z)
        early = z[~z.surv].base.sum(); firstwk = z[z.surv].first.sum()
        print(f'  {lab:16s} BASE n {b[0]} R/trade {b[1]:+.2f} tot {b[2]:+.0f} R/100ud {b[3]:+.2f} DD {b[4]:.0f} tot/|DD| {b[5]:.2f} || DELAY n {d[0]} R/trade {d[1]:+.2f} tot {d[2]:+.0f} R/100ud {d[3]:+.2f} DD {d[4]:.0f} tot/|DD| {d[5]:.2f} || monthly R/100ud diff {md:+.2f} [t {tt:+.1f}] || skipped early exits {early:+.0f} R, missed first week on survivors {firstwk:+.0f} R')
E = E0[E0.hv]; te = E[E.split == 'test']; b = stats(te, 'base', 'bdays'); d = stats(te[te.surv], 'dly', 'ddays'); md, tt = mt(te)
ep = sum(stats(E[(E.era == e) & E.surv], 'dly', 'ddays')[3] > stats(E[E.era == e], 'base', 'bdays')[3] for e in ('18', '19-21', '22-23', '24-26'))
print(f'\nPASS (HV)? R/100ud diff test {md:+.2f} t {tt:+.1f} (need >0, t>=2): {md>0 and tt>=2}; tot/|DD| DELAY {d[5]:.2f} >= BASE {b[5]:.2f}: {d[5]>=b[5]}; eras ahead {ep}/4 (need >=3): {ep>=3}')
