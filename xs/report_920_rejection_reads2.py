"""920 (declared in IDEOLOGY before results): a further batch of reads on daily / 4h vector rejections. Run from the repo root after 919."""
import sys, glob, json, numpy as np, pandas as pd, warnings, statsmodels.api as sm
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from report_907_tree import S2SEC
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; ERAS = ['18-19', '20-21', '22', '23-24', '25-26']; AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
def yload(f):
    r = json.load(open(f))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
    return pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t).dropna(subset=['close'])
QC = yload('/home/claude/data919/raw/QQQ_1d.json').close
SECREG = {}
for sec in set(S2SEC.values()):
    try:
        b = pd.read_parquet(f'/home/claude/data907/bars/{sec}_1d.parquet'); b.index = pd.to_datetime(b.index).normalize(); r, _, _, _ = run_state_machine(b); SECREG[sec] = pd.Series(r, index=b.index)
    except Exception as e: print('sector', sec, e)
PCV = {}
for f in glob.glob('/home/claude/wt_main/live_data/opt_feat_seed/*.csv'):
    q = pd.read_csv(f, parse_dates=['date']).set_index('date').sort_index(); PCV[f.split('/')[-1][:-4]] = q.pc_vol.clip(upper=20).rolling(252, min_periods=60).apply(lambda w: (w <= w[-1]).mean(), raw=True)
def rth(b):
    b = b.copy(); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); b = b.drop_duplicates('t').set_index('t').sort_index()
    m = b.index.hour * 60 + b.index.minute; return b[(m >= 570) & (m < 960)][['open', 'high', 'low', 'close', 'volume']]
E = pd.read_pickle('/home/claude/data918/out/events919.pkl'); BARS = {}; DREG = {}
for f in sorted(glob.glob(LSE + '*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_15m')[0]
    if tk == 'SPY': continue
    b = rth(pd.read_parquet(f)); mm = b.index.hour * 60 + b.index.minute
    D = b.groupby(b.index.normalize()).agg(AGG); H4 = b.groupby(b.index.normalize() + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(AGG)
    BARS[tk] = (D, H4); r, _, _, _ = run_state_machine(D); DREG[tk] = pd.Series(r == 1, index=D.index)
BR = pd.DataFrame(DREG).mean(axis=1)
rows = []
for tk, (D, H4) in BARS.items():
    ev_all = E[E.tk == tk]
    if not len(ev_all): continue
    s200 = D.close.rolling(200).mean(); s50 = D.close.rolling(50).mean(); _, _, atD, _ = run_state_machine(D); datr = pd.Series(atD, index=D.index)
    for tf, X in (('D', D), ('4h', H4)):
        rg, lv, at, fl = run_state_machine(X); fb = np.array([i for i, s in fl if s == 1]); ev = ev_all[ev_all.tf == tf].sort_values('t'); pos = X.index.get_indexer(ev.t); seen = {}
        for (ix, e), i in zip(ev.iterrows(), pos):
            if i < 25: continue
            lf = fb[fb <= i]; lf = int(lf[-1]) if len(lf) else None; d = X.index[i].normalize(); dp = D.index[D.index < d]
            if lf is None or lf >= i - 1 or len(dp) < 210: continue
            dprev = dp[-1]; L = lv[i - 1]; a = datr.get(dprev, np.nan)
            hi_i = lf + int(np.argmax(X.high.values[lf:i])); runv = X.volume.values[lf:hi_i + 1].mean(); pbv = X.volume.values[hi_i + 1:i].mean() if hi_i + 1 < i else np.nan
            seen[lf] = seen.get(lf, 0) + 1
            q0 = QC[QC.index <= dprev]; s0 = D.close[D.index <= dprev]
            md = D.index[(D.index.year == d.year) & (D.index.month == d.month)]; pos_m = list(md).index(d) if d in md else -1
            pc = PCV.get(tk); sec = S2SEC.get(tk); sr = SECREG.get(sec) if sec else None
            rows.append(dict(ix=ix, RS20=(s0.iloc[-1] / s0.iloc[-21] - 1) - (q0.iloc[-1] / q0.iloc[-21] - 1) if len(q0) > 21 else np.nan,
                             SECBULL=float(sr[sr.index <= dprev].iloc[-1] == 1) if sr is not None and len(sr[sr.index <= dprev]) else np.nan,
                             EARLYTEST=float(seen[lf] <= 2), DRY=pbv / runv if runv > 0 else np.nan, PBARS=i - hi_i, DROP3=X.close.values[i - 1] / X.close.values[i - 4] - 1,
                             ABOVE200=float(D.close.get(dprev) > s200.get(dprev)) if np.isfinite(s200.get(dprev, np.nan)) else np.nan,
                             SMA50AT=float(abs(s50.get(dprev) - L) <= .5 * a) if np.isfinite(s50.get(dprev, np.nan)) else np.nan,
                             MEW=float(pos_m >= 0 and (pos_m <= 1 or pos_m >= len(md) - 3)) if d < D.index[-1] - pd.Timedelta(days=40) else np.nan,
                             BREADTH=BR.get(dprev, np.nan), PCVP=pc[pc.index <= dprev].iloc[-1] if pc is not None and len(pc[pc.index <= dprev].dropna()) else np.nan,
                             GAPTAG=float(X.open.values[i] < X.close.values[i - 1])))
F = pd.DataFrame(rows).set_index('ix'); E = E.join(F, how='inner'); E.to_pickle('/home/claude/data918/out/events920.pkl')
def tert(s, good_high):
    q = pd.qcut(s.rank(method='first'), 3, labels=False); return np.where(s.isna(), np.nan, np.where(q == (2 if good_high else 0), 1.0, np.where(q == (0 if good_high else 2), 0.0, np.nan)))
READS = [('RS20', True, 'relative strength vs QQQ (thirds)'), ('SECBULL', None, 'sector ETF daily vector bull'), ('EARLYTEST', None, '1st or 2nd test of the vector'),
         ('DRY', False, 'volume dry-up on the pullback (thirds)'), ('PBARS', True, 'slow pullback (thirds)'), ('DROP3', False, 'sharp drop into the level (thirds)'),
         ('ABOVE200', None, 'above the 200-day SMA'), ('SMA50AT', None, '50-day SMA at the vector'), ('MEW', None, 'month-end flow window'),
         ('BREADTH', False, 'washed-out breadth (thirds)'), ('PCVP', True, 'put-heavy options volume (thirds)'), ('GAPTAG', None, 'gapped down into the level')]
print('READS on REJECTIONS (yes minus no): WIN pts [t] (train / test) | PEAK | RETURN | n yes / no | yes WIN')
PASS = {}
for tf in ('D', '4h'):
    R = E[E.tf == tf].copy(); print(f"  -- {tf} rejections n {len(R)}, base WIN {R.win.mean():.1%}"); PASS[tf] = []
    for c, gh, lab in READS:
        R['_x'] = R[c] if gh is None else tert(R[c], gh); Z = R.dropna(subset=['_x'])
        if Z._x.nunique() < 2 or Z._x.sum() < 20: print(f"  {lab:38s} too few"); continue
        out = [sm.OLS(Z[yv], sm.add_constant(Z._x)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(Z.day)[0]}) for yv in ('win', 'peak', 'ret')]
        d = lambda g: g[g._x == 1].win.mean() - g[g._x == 0].win.mean(); tr, te = d(Z[Z.half == 'train']), d(Z[Z.half == 'test']); ok = out[0].tvalues['_x'] >= 2 and tr > 0 and te > 0
        if ok: PASS[tf].append(c)
        print(f"  {lab:38s} WIN {out[0].params['_x'] * 100:+5.1f} [{out[0].tvalues['_x']:+5.2f}] ({tr * 100:+.1f} / {te * 100:+.1f}) | PEAK {out[1].params['_x']:+.2%} [{out[1].tvalues['_x']:+.2f}] | "
              f"RET {out[2].params['_x']:+.2%} [{out[2].tvalues['_x']:+.2f}] | n {int(Z._x.sum())}/{int((1 - Z._x).sum())} | yes {Z[Z._x == 1].win.mean():.1%} {'PASS' if ok else ''} | eras " + ' '.join(f"{e} {d(Z[Z.era == e]) * 100:+.0f}" for e in ERAS))
print('\nPASS:', PASS)
D_ = E[E.tf == 'D']; print('\nRS20 vs the QQQ-bear effect (daily): ' + ' | '.join(f"QQQ {'bear' if qb == 0 else 'bull'} RS {'top' if t == 2 else 'bottom'}: WIN {g.win.mean():.1%} n {len(g)}"
      for (qb, t), g in D_.assign(T=pd.qcut(D_.RS20.rank(method='first'), 3, labels=False)).dropna(subset=['QQQB']).groupby(['QQQB', 'T']) if t != 1))
