"""Forward-holdout scorer for xs/HOLDOUT_669.md (standalone; run monthly).
- Pulls yfinance daily (auto-adjusted, from 2016-06-01) for the frozen 1,218 names.
- Finds daily vector bull flips with signal date >= holdout_start, computes the frozen scores AT SIGNAL TIME and appends NEW flips only
  to xs/holdout_669_snapshots.csv (first-seen values are never overwritten; commit hash stored). Outcomes (exit, R, sessions) are filled once, when the exit exists.
- Prints counts per group. A lead's verdict is computed ONCE, from the stored snapshot rows, when its declared minimum is reached, and saved as final in xs/holdout_669_results.json.
Usage: python3 xs/holdout_669_score.py [--since YYYY-MM-DD --dry]   (--since/--dry = validation mode: no files written)"""
import sys, os, json, subprocess, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
FZ = json.load(open('xs/HOLDOUT_669_frozen.json')); SEC = json.load(open('xs/HOLDOUT_669_sectors.json')); SNAP = 'xs/holdout_669_snapshots.csv'; RES = 'xs/holdout_669_results.json'
args = sys.argv; DRY = '--dry' in args; T0 = pd.Timestamp(args[args.index('--since') + 1]) if '--since' in args else pd.Timestamp(FZ['holdout_start'])
COMMIT = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip(); C = 0.0004; HC = FZ['har_coef']
def pull(names):
    import yfinance as yf, time
    out = {}
    for i in range(0, len(names), 50):
        b = names[i:i + 50]
        for k in range(3):
            try: d = yf.download(b, start='2016-06-01', interval='1d', auto_adjust=True, progress=False, threads=True, group_by='ticker'); break
            except Exception: time.sleep(20); d = None
        if d is None: continue
        for tk in b:
            try:
                x = d[tk][['Open', 'High', 'Low', 'Close', 'Volume']].dropna(); x.columns = ['open', 'high', 'low', 'close', 'volume']
                x.index = pd.to_datetime(x.index).tz_localize(None) if getattr(x.index, 'tz', None) else pd.to_datetime(x.index)
                if len(x) > 250: out[tk] = x
            except Exception: pass
    return out
cache = os.environ.get('HOLDOUT_RAW')
RAW = pd.read_pickle(cache) if cache and os.path.exists(cache) else pull(FZ['panel_names'] + ['SPY'])
for k, q in RAW.items(): q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
CL = pd.DataFrame({t: q.close for t, q in RAW.items()}).sort_index(); RET = CL.pct_change(); spy = RET['SPY']
secs = pd.Series({t: SEC.get(t) for t in CL.columns}); SI = {s: RET[secs.index[secs == s]].mean(1) for s in secs.dropna().unique()}
rows = []
for tk, q in RAW.items():
    if tk in ('SPY', 'QQQ', 'IWM', 'RSP'): continue
    q = q[(q.close > 0) & (q.low > 0) & (q.open > 0)]
    if len(q) < 400: continue
    reg, lv, a, _ = run_state_machine(q[['high', 'low', 'close']]); reg = np.asarray(reg); a = np.asarray(a); op, cl, ix = q.open.values, q.close.values, q.index
    sig = [i for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1 if ix[i] >= T0 and i >= 260 and a[i] > 0]
    if not sig: continue
    gkv = (0.5 * np.log(q.high / q.low) ** 2 - (2 * np.log(2) - 1) * np.log(q.close / q.open) ** 2).clip(lower=1e-8)
    d1, w5, m22 = np.log(np.sqrt(gkv)), np.log(np.sqrt(gkv.rolling(5).mean())), np.log(np.sqrt(gkv.rolling(22).mean()))
    harf = np.exp(HC['const'] + HC['d1'] * d1 + HC['w5'] * w5 + HC['m22'] * m22).values; dv = (q.close * q.volume).rolling(20).median().values
    r = q.close.pct_change(); up, dn = (r > 0).astype(float), (r < 0).astype(float)
    s = SEC.get(tk); X = pd.DataFrame(dict(m=spy.reindex(ix), s=(SI[s].reindex(ix) if s in SI else 0 * spy.reindex(ix))))
    bm = (r.rolling(252).cov(X.m) / X.m.rolling(252).var()).shift(60); bs = (r.rolling(252).cov(X.s) / X.s.rolling(252).var()).shift(60).fillna(0) if s in SI else 0
    e = r - bm * X.m - (bs * X.s if s in SI else 0); resm = (e.rolling(60).sum() / (e.rolling(252).std().shift(60) * np.sqrt(60))).values
    lr = np.log(q.close).diff().dropna().values * 100
    for i in sig:
        atrp = a[i] / cl[i]; hv = bool(atrp >= FZ['hv_gate']['atrp_min'] and dv[i] >= FZ['hv_gate']['dv20_min'])
        pr20, pr60 = cl[i] / cl[i - 20] - 1, cl[i] / cl[i - 60] - 1
        id20 = np.sign(pr20) * (dn.iloc[i - 19:i + 1].mean() - up.iloc[i - 19:i + 1].mean()); id60 = np.sign(pr60) * (dn.iloc[i - 59:i + 1].mean() - up.iloc[i - 59:i + 1].mean())
        gj = np.nan
        if hv:
            try:
                from arch import arch_model; m = arch_model(lr[:i][-750:], vol='GARCH', p=1, o=1, q=1, dist='t', mean='Constant').fit(disp='off'); gj = float(np.sqrt(m.forecast(horizon=20, reindex=False).variance.values[-1].mean()) / 100)
            except Exception: pass
        nz = np.where(reg[i + 1:] != 1)[0]; done = len(nz) > 0 and i + 2 + nz[0] < len(q)
        Rv, ex, ses = (np.nan, None, np.nan)
        if done: j = i + 1 + nz[0]; Rv = ((op[j + 1] / op[i + 1] - 1) - 2 * C) / atrp if i + 1 < len(q) else np.nan; ex = ix[j + 1]; ses = j + 1 - (i + 1)
        rows.append(dict(tk=tk, signal=ix[i].date().isoformat(), hv=hv, atrp=atrp, PRET20=pr20, ID20=id20, ID60=id60, RESMOM=resm[i], XH=harf[i] / atrp, GJRF=gj,
                         exit=ex.date().isoformat() if ex is not None else '', R=Rv, sess=ses))
N = pd.DataFrame(rows)
if len(N):
    cx = FZ['cox']; N['lp'] = sum(((N[k] - cx['mu'][k]) / cx['sd'][k]) * b for k, b in zip(cx['cols'], cx['beta']))
print(f'flips with signal >= {T0.date()}: {len(N)} ({int(N.hv.sum()) if len(N) else 0} HV); completed {int(N.R.notna().sum()) if len(N) else 0}')
if DRY: N.to_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/holdout_dry.pkl'); sys.exit()
# ---- snapshot: append new flips with first-seen scores; fill outcomes once
cols = ['tk', 'signal', 'first_seen', 'commit', 'hv', 'atrp', 'PRET20', 'ID20', 'ID60', 'RESMOM', 'XH', 'GJRF', 'lp', 'exit', 'R', 'sess']
S = pd.read_csv(SNAP, dtype={'exit': str}) if os.path.exists(SNAP) else pd.DataFrame(columns=cols)
key = set(zip(S.tk, S.signal)); today = pd.Timestamp.today().date().isoformat()
if len(N):
    new = N[[k not in key for k in zip(N.tk, N.signal)]].copy(); new['first_seen'] = today; new['commit'] = COMMIT; S = pd.concat([S, new[cols]], ignore_index=True)
    M = N.set_index(['tk', 'signal'])
    for k, rw in S.iterrows():
        if (pd.isna(rw.R) or rw.R == '') and (rw.tk, rw.signal) in M.index:
            m = M.loc[(rw.tk, rw.signal)]
            if pd.notna(m.R): S.at[k, 'exit'], S.at[k, 'R'], S.at[k, 'sess'] = m.exit, m.R, m.sess
S.to_csv(SNAP, index=False)
# ---- counts and one-time verdicts from STORED rows (month-clustered t)
S['R'] = pd.to_numeric(S.R, errors='coerce'); S['mon'] = pd.to_datetime(S.signal).dt.to_period('M'); Cm = S[S.R.notna()]
res = json.load(open(RES)) if os.path.exists(RES) else {h: {'status': 'pending'} for h in ('H1', 'H2', 'H3', 'H4')}
def ct(A, B):
    m1, m0 = A.R.mean(), B.R.mean(); g = pd.concat([A.assign(s=1), B.assign(s=-1)]).groupby('mon').apply(lambda x: pd.Series(dict(sa=(x.R[x.s == 1] - m1).sum(), sb=(x.R[x.s == -1] - m0).sum())))
    se = np.sqrt(((g.sa / len(A) - g.sb / len(B)) ** 2).sum()); return m1 - m0, (m1 - m0) / se if se > 0 else np.nan
c = FZ['resmom_cuts']; A1, B1 = Cm[Cm.RESMOM >= c[1]], Cm[Cm.RESMOM <= c[0]]
H2s = Cm[(Cm.hv.astype(str) == 'True') & (Cm.PRET20 < FZ['hv_loser_pret20_median'])]; ci = FZ['id20_cuts']; A2, B2 = H2s[H2s.ID20 <= ci[0]], H2s[H2s.ID20 >= ci[1]]
months = (pd.Timestamp.today() - pd.Timestamp(FZ['holdout_start'])).days / 30.44
print(f'COUNTS completed flips: H1 top {len(A1)} / bottom {len(B1)} (need 400 each) | H2 continuous {len(A2)} / discrete {len(B2)} (need 60 each) | H3 months {months:.1f} (need 12) | H4 until 2027-12-09')
if res['H1']['status'] == 'pending' and min(len(A1), len(B1)) >= 400:
    d, t = ct(A1, B1); res['H1'] = dict(status='final', date=today, n=[len(A1), len(B1)], diff=round(d, 3), t=round(t, 2), verdict='PASS' if d > 0 and t >= 2.3 else 'FAIL')
if res['H2']['status'] == 'pending' and min(len(A2), len(B2)) >= 60:
    d, t = ct(A2, B2); res['H2'] = dict(status='final', date=today, n=[len(A2), len(B2)], diff=round(d, 3), t=round(t, 2), verdict='PASS' if d < 0 and t <= -2.3 else 'FAIL')
if res['H3']['status'] == 'pending' and months >= 12:
    cx = FZ['cox']; Z = Cm.copy(); Z['sess'] = pd.to_numeric(Z.sess); Z['em'] = pd.to_datetime(Z.exit).dt.to_period('M')
    mm = Z.groupby('em').apply(lambda g: pd.Series(dict(l=g[g.lp <= cx['lp_cuts'][0]].R.sum() / max(g[g.lp <= cx['lp_cuts'][0]].sess.sum(), 1) * 100, s=g[g.lp >= cx['lp_cuts'][1]].R.sum() / max(g[g.lp >= cx['lp_cuts'][1]].sess.sum(), 1) * 100)))
    dd = mm.l - mm.s; t = dd.mean() / (dd.std() / np.sqrt(len(dd))); res['H3'] = dict(status='final', date=today, months=len(dd), diff=round(dd.mean(), 3), t=round(t, 2), verdict='PASS' if dd.mean() > 0 and t >= 2.3 else 'FAIL')
json.dump(res, open(RES, 'w'), indent=1); print('VERDICTS', json.dumps(res))
