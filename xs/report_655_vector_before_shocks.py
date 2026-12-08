"""Report 655 (declared in IDEOLOGY.md 655)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
P = pd.concat([pd.read_parquet(SP + 'lse_daily_pool.parquet'), pd.read_parquet(SP + 'lse_daily_54.parquet')]); P['ts'] = pd.to_datetime(P.ts); P['ts'] = P.ts.dt.tz_localize(None) if P.ts.dt.tz is not None else P.ts
P = P.drop_duplicates(['symbol', 'ts']).sort_values(['symbol', 'ts']); P = P[P.ts.dt.dayofweek < 5]; rows = []
for tk, q in P.groupby('symbol'):
    q = q.set_index('ts')[['open', 'high', 'low', 'close']].dropna(subset=['close'])
    if len(q) < 400 or q.close.iat[-1] < 3: continue
    reg, lv, a, _ = run_state_machine(q[['high', 'low', 'close']]); reg = np.asarray(reg); a = np.asarray(a); cl = q.close.values; op = q.open.values; idx = q.index
    for i in range(260, len(q)):
        ap = a[i - 1]
        if not ap > 0: continue
        r = (cl[i] - cl[i - 1]) / ap; g = (op[i] - cl[i - 1]) / ap; st = reg[i - 1]
        flip5 = int(any(reg[k] != reg[k - 1] and reg[k] == np.sign(r) for k in range(i - 5, i)))
        rows.append((tk, idx[i], st, r, g, flip5))
D = pd.DataFrame(rows, columns=['tk', 't', 'st', 'r', 'g', 'flip5']); yr = D.t.dt.year
D['split'] = np.where((yr >= 2019) & (yr <= 2021), 'train', 'test'); D['era'] = np.select([yr <= 2018, yr <= 2021, yr <= 2023], ['18', '19-21', '22-23'], '24-26'); D['mon'] = D.t.dt.to_period('M')
D.to_pickle(SP + 'd655.pkl'); print(f'name-days {len(D)}; DAY shocks {int((D.r.abs()>=3).sum())}, GAP shocks {int((D.g.abs()>=2).sum())}')
def analyse(S, col, thr, lab):
    print(f'\n== {lab} shocks (|{col}| >= {thr} ATR)')
    for grp, gv in [('split', ('train', 'test')), ('era', ('18', '19-21', '22-23', '24-26'))]:
        out = []
        for v in gv:
            z = S[S[grp] == v]; sh = z[z[col].abs() >= thr].copy(); od = z[z[col].abs() < 1]
            if len(sh) < 30: out.append(f'{v}: n {len(sh)}'); continue
            sh['al'] = (sh.st == np.sign(sh[col])).astype(float)
            pb = (z.st == 1).mean(); pu = (sh[col] > 0).mean(); exp = pb * pu + (1 - pb) * (1 - pu)
            od_al = (od.st == np.sign(od[col])).mean()
            dm = sh.groupby('mon').al.agg(['sum', 'count']); resid = dm['sum'] - exp * dm['count']; se = np.sqrt((resid ** 2).sum()); zz = (sh.al.sum() - exp * len(sh)) / se if se > 0 else np.nan
            dn = sh[sh[col] < 0]; up = sh[sh[col] > 0]
            out.append(f"{v}: n {len(sh)} aligned {sh.al.mean()*100:.1f}% vs expected {exp*100:.1f}% [z {zz:+.1f}], ordinary days {od_al*100:.1f}% | down-shocks with vector short {(dn.st==-1).mean()*100:.0f}% (base short {(z.st==-1).mean()*100:.0f}%), up-shocks with vector long {(up.st==1).mean()*100:.0f}% | flipped toward shock in prior 5d {sh.flip5.mean()*100:.1f}% vs all days {z.flip5.mean()*100:.1f}%")
        print('  ' + '\n  '.join(out))
    sh = S[S[col].abs() >= thr]; al = sh[sh.st == np.sign(sh[col])]; ag = sh[sh.st != np.sign(sh[col])]
    print(f'  held position on shock day: aligned {al[col].abs().mean():+.2f} ATR gained (n {len(al)}) | against -{ag[col].abs().mean():.2f} ATR lost (n {len(ag)}) | net per shock {(np.where(sh.st==np.sign(sh[col]),1,-1)*sh[col].abs()).mean():+.2f} ATR')
analyse(D, 'r', 3, 'DAY'); analyse(D, 'g', 2, 'GAP')
for thr in (5,):
    analyse(D, 'r', thr, 'DAY extreme')
