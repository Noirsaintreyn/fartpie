"""Evaluate the frozen forward holdout (xs/HOLDOUT_669.md). Re-pulls yfinance daily for the frozen names into scratchpad/ext/daily660.pkl (old file kept as .bak),
rebuilds the panel and the 662/668/669 features, then scores ONLY flips with signal date >= holdout_start using the frozen numbers."""
import os, sys, json, shutil, subprocess, numpy as np, pandas as pd
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'; FZ = json.load(open('xs/HOLDOUT_669_frozen.json')); T0 = pd.Timestamp(FZ['holdout_start'])
if '--no-pull' not in sys.argv:
    import yfinance as yf
    if os.path.exists(SP + 'daily660.pkl'): shutil.copy(SP + 'daily660.pkl', SP + 'daily660.pkl.bak')
    res = {}
    for i in range(0, len(FZ['panel_names']), 50):
        b = FZ['panel_names'][i:i + 50]; d = yf.download(b, start='2016-06-01', interval='1d', auto_adjust=True, progress=False, threads=True, group_by='ticker')
        for tk in b:
            try: x = d[tk][['Open', 'High', 'Low', 'Close', 'Volume']].dropna(); x.columns = ['open', 'high', 'low', 'close', 'volume']; res[tk] = x
            except Exception: pass
    pd.to_pickle(res, SP + 'daily660.pkl')
    for f in ('panel660.pkl',): os.path.exists(SP + f) and os.remove(SP + f)
    for s in ('xs/report_660_econ_checks.py', 'xs/report_662_vol_models_flips.py', 'xs/report_663_meta_label.py', 'xs/report_667_lit_leads.py', 'xs/report_669_duration_sizing.py'):
        print('rebuilding via', s, flush=True); subprocess.run([sys.executable, s], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
E = pd.read_pickle(SP + 'e669.pkl'); E = E[(E.t >= T0)].copy(); E['mon'] = E.t.dt.to_period('M')
print(f'holdout flips (signal >= {T0.date()}): {len(E)} ALL, {int(E.hv.sum())} HV')
def ct(A, B, c='R'):
    if len(A) < 3 or len(B) < 3: return np.nan, np.nan
    m1, m0 = A[c].mean(), B[c].mean(); g = pd.concat([A.assign(s=1), B.assign(s=-1)]).groupby('mon').apply(lambda x: pd.Series(dict(sa=(x[c][x.s == 1] - m1).sum(), sb=(x[c][x.s == -1] - m0).sum())))
    se = np.sqrt(((g.sa / len(A) - g.sb / len(B)) ** 2).sum()); return m1 - m0, (m1 - m0) / se if se > 0 else np.nan
def verdict(d, t, ok_n, sign): return 'WAIT (n)' if not ok_n else ('PASS' if (d * sign > 0 and t * sign >= 2.3) else 'FAIL')
c = FZ['resmom_cuts']; A = E[E.RESMOM >= c[1]]; B = E[E.RESMOM <= c[0]]; d, t = ct(A, B); print(f'H1 RESMOM top v bottom: n {len(A)}/{len(B)} diff {d:+.2f} R t {t:+.1f} -> {verdict(d, t, min(len(A), len(B)) >= 400, 1)}')
H = E[E.hv & (E.PRET20 < FZ['hv_loser_pret20_median'])]; ci = FZ['id20_cuts']; A = H[H.ID20 <= ci[0]]; B = H[H.ID20 >= ci[1]]; d, t = ct(A, B); print(f'H2 HV loser continuous v discrete: n {len(A)}/{len(B)} diff {d:+.2f} R t {t:+.1f} -> {verdict(d, t, min(len(A), len(B)) >= 60, -1)}')
cx = FZ['cox']; Z = E.dropna(subset=cx['cols']).copy(); Z['lp'] = sum(((Z[k] - cx['mu'][k]) / cx['sd'][k]) * b for k, b in zip(cx['cols'], cx['beta']))
L_, S_ = Z[Z.lp <= cx['lp_cuts'][0]], Z[Z.lp >= cx['lp_cuts'][1]]; mo = Z.exit.dt.to_period('M').nunique()
if len(L_) and len(S_):
    mm = Z.assign(mo=Z.exit.dt.to_period('M')).groupby('mo').apply(lambda g: pd.Series(dict(l=g[g.lp <= cx['lp_cuts'][0]].R.sum() / max(g[g.lp <= cx['lp_cuts'][0]].sess.sum(), 1) * 100, s=g[g.lp >= cx['lp_cuts'][1]].R.sum() / max(g[g.lp >= cx['lp_cuts'][1]].sess.sum(), 1) * 100)))
    dd = mm.l - mm.s; t = dd.mean() / (dd.std() / np.sqrt(len(dd))) if len(dd) > 2 else np.nan; print(f'H3 long v short R/100ud: months {mo} diff {dd.mean():+.2f} t {t:+.1f} -> {verdict(dd.mean(), t, mo >= 12, 1)}')
else: print('H3: no holdout flips yet -> WAIT')
print('H4 GJR sizing: run the 669 B book on dates >= holdout_start once 12 months exist (block bootstrap of the daily GJR-minus-ATR and GJR-minus-equal return differences) -> WAIT until 2027-12-09')
