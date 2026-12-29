"""919 (declared in IDEOLOGY before results): more reads for daily / 4h vector rejections. Run from the repo root after 918."""
import sys, glob, json, math, numpy as np, pandas as pd, warnings, statsmodels.api as sm
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; ERAS = ['18-19', '20-21', '22', '23-24', '25-26']; AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
def yload(f):
    r = json.load(open(f))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
    return pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t).dropna(subset=['close'])
Q = yload('/home/claude/data919/raw/QQQ_1d.json'); qr, _, _, _ = run_state_machine(Q); QREG = pd.Series(qr, index=Q.index)
V = yload('/home/claude/data919/raw/VIX_1d.json').close; VREL = (V <= V.rolling(20).mean()).astype(float)
def rth(b):
    b = b.copy(); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); b = b.drop_duplicates('t').set_index('t').sort_index()
    m = b.index.hour * 60 + b.index.minute; return b[(m >= 570) & (m < 960)][['open', 'high', 'low', 'close', 'volume']]
def ent(r, w=40, nb=10):
    out = np.full(len(r), np.nan)
    for i in range(w, len(r)):
        x = r[i - w + 1:i + 1]; lo, hi = x.min(), x.max()
        if hi <= lo: out[i] = 0.0; continue
        c = np.bincount(np.minimum(((x - lo) / (hi - lo) * nb).astype(int), nb - 1), minlength=nb) / w; c = c[c > 0]; out[i] = -(c * np.log(c)).sum() / np.log(nb)
    return out
Phi = np.vectorize(lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2))))
E8 = pd.read_pickle('/home/claude/data918/out/events918.pkl'); E8 = E8[E8.kind == 'rej']
rows = []
for f in sorted(glob.glob(LSE + '*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_15m')[0]
    if tk == 'SPY' or tk not in set(E8.tk): continue
    b = rth(pd.read_parquet(f)); dp = b.close.diff(); sd = dp.rolling(96).std().shift(1)
    b['sv'] = (2 * pd.Series(Phi((dp / sd).fillna(0).values), index=b.index) - 1) * b.volume; b['H'] = ent(np.log(b.close).diff().values)
    mm = b.index.hour * 60 + b.index.minute; kD = b.index.normalize(); k4 = kD + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')
    D = b.groupby(kD).agg(AGG); D['OF'] = b.groupby(kD).sv.sum() / D.volume; D['ENT'] = b.groupby(kD).H.last()
    H4 = b.groupby(k4).agg(AGG); H4['OF'] = b.groupby(k4).sv.sum() / H4.volume; H4['ENT'] = b.groupby(k4).H.last()
    W = D[['open', 'high', 'low', 'close', 'volume']].resample('W-FRI').agg(AGG).dropna(subset=['close']); wr, _, _, _ = run_state_machine(W); WREG = pd.Series(wr, index=W.index)
    rgD, lvD, atD, flD = run_state_machine(D); DREG = pd.Series(rgD, index=D.index)
    for tf, X in (('D', D), ('4h', H4)):
        rg, lv, at, fl = (rgD, lvD, atD, flD) if tf == 'D' else run_state_machine(X)
        ev = E8[(E8.tk == tk) & (E8.tf == tf)]; pos = X.index.get_indexer(ev.t)
        fb = np.array([i for i, s in fl if s == 1])
        for (ix, e), i in zip(ev.iterrows(), pos):
            if i <= 20: continue
            o, h, l, c, v = (X[k].values[i] for k in ('open', 'high', 'low', 'close', 'volume')); a = at[i - 1]; L = lv[i - 1]; rngb = h - l
            lf = fb[fb <= i]; lf = lf[-1] if len(lf) else None; d = X.index[i].normalize()
            wk = WREG[WREG.index < d - pd.Timedelta(days=d.weekday())]; dpv = DREG[DREG.index < d]; qq = QREG[QREG.index < d]; vr = VREL[VREL.index < d]
            rows.append(dict(ix=ix, CLV=(c - l) / rngb if rngb > 0 else np.nan, WICK=(min(o, c) - l) / a, UNDER=float(l < L), RVOL=v / X.volume.values[i - 20:i].mean(),
                             OF=X.OF.values[i], ENT=X.ENT.values[i], HTF=float((wk.iloc[-1] if len(wk) else 0) == 1) if tf == 'D' else float((dpv.iloc[-1] if len(dpv) else 0) == 1),
                             AGE=(i - lf) if lf is not None else np.nan, EXT=(X.high.values[lf:i].max() - L) / a if lf is not None and lf < i else np.nan,
                             QQQB=float(qq.iloc[-1] == 1) if len(qq) else np.nan, VIXREL=vr.iloc[-1] if len(vr) else np.nan))
    print(tk, len(rows), flush=True) if tk in ('AAPL', 'NVDA', 'WMT') else None
F = pd.DataFrame(rows).set_index('ix'); E = E8.join(F, how='inner'); E['day'] = E.t.dt.normalize()
E.to_pickle('/home/claude/data918/out/events919.pkl')
def tert(s, good_high):
    q = pd.qcut(s.rank(method='first'), 3, labels=False); return np.where(s.isna(), np.nan, np.where(q == (2 if good_high else 0), 1.0, np.where(q == (0 if good_high else 2), 0.0, np.nan)))
READS = [('CLV', True, 'close location top vs bottom third'), ('WICK', True, 'lower wick top vs bottom third'), ('UNDER', None, 'undercut the vector (spring)'),
         ('RVOL', True, 'bar volume top vs bottom third'), ('OF', True, 'order flow top vs bottom third'), ('ENT', False, 'entropy low vs high third'),
         ('HTF', None, 'higher timeframe vector bull'), ('AGE', False, 'young trend vs old (thirds)'), ('EXT', True, 'big run before pullback (thirds)'),
         ('QQQB', None, 'QQQ daily vector bull'), ('VIXREL', None, 'VIX relief (<= 20d mean)')]
print('\nREADS on REJECTIONS (yes minus no): WIN pts [t] (train / test) | PEAK | RETURN | n yes / no')
PASS = {}
for tf in ('D', '4h'):
    R = E[E.tf == tf].copy(); print(f"  -- {tf} rejections n {len(R)}, base WIN {R.win.mean():.1%}"); PASS[tf] = []
    for c, gh, lab in READS:
        R['_x'] = R[c] if gh is None else tert(R[c], gh); Z = R.dropna(subset=['_x'])
        if Z._x.nunique() < 2: continue
        out = [sm.OLS(Z[yv], sm.add_constant(Z._x)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(Z.day)[0]}) for yv in ('win', 'peak', 'ret')]
        d = lambda g: g[g._x == 1].win.mean() - g[g._x == 0].win.mean(); tr, te = d(Z[Z.half == 'train']), d(Z[Z.half == 'test']); ok = out[0].tvalues['_x'] >= 2 and tr > 0 and te > 0
        if ok: PASS[tf].append(c)
        print(f"  {lab:38s} WIN {out[0].params['_x'] * 100:+5.1f} [{out[0].tvalues['_x']:+5.2f}] ({tr * 100:+.1f} / {te * 100:+.1f}) | PEAK {out[1].params['_x']:+.2%} [{out[1].tvalues['_x']:+.2f}] | "
              f"RET {out[2].params['_x']:+.2%} [{out[2].tvalues['_x']:+.2f}] | n {int(Z._x.sum())}/{int((1 - Z._x).sum())} | yes WIN {Z[Z._x == 1].win.mean():.1%} {'PASS' if ok else ''} | eras " + ' '.join(f"{e} {d(Z[Z.era == e]) * 100:+.0f}" for e in ERAS))
print('\nPASS:', PASS)
json.dump({k: v for k, v in PASS.items()}, open('/home/claude/data918/out/pass919.json', 'w'))
