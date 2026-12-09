"""Report 669 A-B (declared in IDEOLOGY.md 669)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from statsmodels.duration.hazard_regression import PHReg
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
src = open('xs/report_668_path_shape.py').read(); exec(src[:src.index("def tcl(")])         # rebuild E with ID/RESMOM (same code as 668)
E['hold'] = (E.exit - E.t).dt.days.clip(lower=1); E['sess'] = [max(1, np.busday_count(a.date(), b.date())) for a, b in zip(E.t, E.exit)]
E.to_pickle(SP + 'e669.pkl')
print('=== A: R per 100 unit-days by predicted duration (Cox on ID60, RESMOM, XH fit on train)')
for setn, S0 in (('HV', E[E.hv]), ('ALL', E)):
    S = S0.dropna(subset=['ID60', 'RESMOM', 'XH']).copy(); cols = ['ID60', 'RESMOM', 'XH']; tr = S[S.split == 'train']; mu, sd = tr[cols].mean(), tr[cols].std()
    m = PHReg(tr.sess.values, ((tr[cols] - mu) / sd).values, status=np.ones(len(tr))).fit(); S['lp'] = ((S[cols] - mu) / sd).values @ m.params
    q = S[S.split == 'train'].lp.quantile([1 / 3, 2 / 3]).values; S['grp'] = np.where(S.lp >= q[1], 'SHORT', np.where(S.lp <= q[0], 'LONG', 'MID'))   # high hazard = short hold
    for lab, z in [('train', S[S.split == 'train']), ('test', S[S.split == 'test'])] + [(f'era {e}', S[S.era == e]) for e in ('18', '19-21', '22-23', '24-26')]:
        a, b = z[z.grp == 'SHORT'], z[z.grp == 'LONG']
        mm = z.assign(mo=z.exit.dt.to_period('M')).groupby('mo').apply(lambda g: pd.Series(dict(s=g[g.grp == 'SHORT'].R.sum() / max(g[g.grp == 'SHORT'].sess.sum(), 1) * 100, l=g[g.grp == 'LONG'].R.sum() / max(g[g.grp == 'LONG'].sess.sum(), 1) * 100)))
        d = mm.s - mm.l; tt = d.mean() / (d.std() / np.sqrt(len(d))) if len(d) > 2 else np.nan
        print(f"  {setn} {lab:10s} SHORT n {len(a)} R/trade {a.R.mean():+.2f} hold {a.sess.median():.0f} R/100ud {a.R.sum()/a.sess.sum()*100:+.2f} | LONG n {len(b)} R/trade {b.R.mean():+.2f} hold {b.sess.median():.0f} R/100ud {b.R.sum()/b.sess.sum()*100:+.2f} | monthly diff {d.mean():+.2f} [t {tt:+.1f}]")
print('\n=== B: sizing, HV flips, 20 slots, 5% base, gross <= 100%, 15bp/side')
RAW = pd.read_pickle(SP + 'daily660.pkl'); idx = CL.index; alive = REG.notna(); B = ((REG == 1) & alive).sum(1) / alive.sum(1).replace(0, np.nan)
src7 = open('xs/report_667_lit_leads.py').read(); exec(src7[src7.index("H = E[E.hv].copy()"):src7.index("print('\\n=== BOOK")])
res = {}
for nm, m in (('EQUAL', np.ones(len(H))), ('ATR', H.m2A.values), ('HAR', H.m2H.values), ('GJR', H.m2G.values)): res[nm] = show(nm, book(m, w0=0.05, cap=1.0))
ok = any(res[k]['train'] > res['ATR']['train'] and res[k]['test'] > res['ATR']['test'] and res[k]['train'] > res['EQUAL']['train'] and res[k]['test'] > res['EQUAL']['test'] for k in ('HAR', 'GJR'))
print(f'PASS B {ok}')
# cut values for the holdout
A = E.dropna(subset=['RESMOM']); c_res = A[A.split == 'train'].RESMOM.quantile([1 / 3, 2 / 3]).values
Hv = E[E.hv].dropna(subset=['PRET20', 'ID20']); med = Hv[Hv.split == 'train'].PRET20.median(); L = Hv[Hv.PRET20 < med]; c_id = L[L.split == 'train'].ID20.quantile([1 / 3, 2 / 3]).values
print(f'\nHOLDOUT CUTS: RESMOM terciles {c_res[0]:.4f} / {c_res[1]:.4f} (ALL flips, train); HV losers = PRET20 < {med:.4f}; ID20 continuous <= {c_id[0]:.4f}, discrete >= {c_id[1]:.4f}')
