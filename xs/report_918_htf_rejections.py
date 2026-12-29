"""918 (declared in IDEOLOGY before results): higher-timeframe vector rejections, and whether IV / gamma / HTF VWAP make them better. Run from the repo root after build_918_walls.py."""
import sys, glob, numpy as np, pandas as pd, warnings, statsmodels.api as sm
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; ERAS = ['18-19', '20-21', '22', '23-24', '25-26']
SK = pd.read_pickle('/home/claude/data867/skew872.pkl'); WL = pd.read_pickle('/home/claude/data918/out/walls918.pkl')
def rth(b):
    b = b.copy(); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); b = b.drop_duplicates('t').set_index('t').sort_index()
    m = b.index.hour * 60 + b.index.minute; return b[(m >= 570) & (m < 960)][['open', 'high', 'low', 'close', 'volume']]
AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
def pct_rank(s, w=252): return s.rolling(w, min_periods=60).apply(lambda x: (x <= x[-1]).mean(), raw=True)
GEX = {}
for f in glob.glob('/home/claude/wt_main/live_data/opt_feat_seed/*.csv'):
    q = pd.read_csv(f, parse_dates=['date']).set_index('date').sort_index()
    if q.gex.notna().sum() > 200: GEX[f.split('/')[-1][:-4]] = q.gex
rows = []
for f in sorted(glob.glob(LSE + '*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_15m')[0]
    if tk == 'SPY': continue
    b = rth(pd.read_parquet(f)); D = b.groupby(b.index.normalize()).agg(AGG); mm = b.index.hour * 60 + b.index.minute
    H4 = b.groupby(b.index.normalize() + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(AGG)
    rgD, lvD, atD, flD = run_state_machine(D); datr = pd.Series(atD, index=D.index)
    tp = (D.high + D.low + D.close) / 3; pv, vv = tp * D.volume, D.volume
    rv20 = np.log(D.close).diff().rolling(20).std() * np.sqrt(252)
    sk = SK[SK.tk == tk].set_index('day').sort_index(); ivr = pct_rank(sk.ATM) if len(sk) else None
    wl = WL[WL.tk == tk].set_index('day').sort_index(); gx = GEX.get(tk)
    piv = [(D.index[k], D.low.values[k]) for k in range(5, len(D) - 5) if D.low.values[k] == D.low.values[k - 5:k + 6].min()]
    dflips = [D.index[i] for i, s in flD if s == 1]
    lvlD = pd.Series(lvD, index=D.index)
    for tf, X in (('D', D), ('4h', H4)):
        rg, lv, at, fl = (rgD, lvD, atD, flD) if tf == 'D' else run_state_machine(X)
        idx = X.index; n = len(X); flipbars = {i for i, s in fl if s == 1}
        nxt_bear = np.full(n, -1); last = -1
        for j in range(n - 1, -1, -1):
            if j + 1 < n and rg[j + 1] == -1 and rg[j] == 1: last = j + 1
            nxt_bear[j] = last
        phase_first = {}
        for i in range(1, n):
            if not np.isfinite(lv[i - 1]) or not np.isfinite(at[i - 1]): continue
            kind = None
            if i in flipbars: kind = 'flip'
            elif rg[i - 1] == 1 and rg[i] == 1 and X.low.values[i] <= lv[i - 1] + .25 * at[i - 1] and X.close.values[i] > lv[i - 1]: kind = 'rej'
            if kind is None: continue
            j = nxt_bear[i]
            if j < 0: continue
            ep = X.close.values[i]; ret = X.close.values[j] / ep - 1; peak = X.high.values[i + 1:j + 1].max() / ep - 1 if j > i else 0.0
            ph = j; first = kind == 'rej' and ph not in phase_first
            if kind == 'rej': phase_first.setdefault(ph, i)
            d = idx[i].normalize(); dp = D.index[D.index < d]
            if len(dp) < 260: continue
            dprev = dp[-1]; a = datr.get(dprev, np.nan); L = lv[i - 1] if kind == 'rej' else lv[i]
            r = dict(tk=tk, tf=tf, kind=kind, first=first, t=idx[i], ret=ret, peak=peak, win=float(ret > 0), L=L, datr=a)
            def av(start):
                s = (D.index >= start) & (D.index <= dprev); return pv[s].sum() / vv[s].sum() if vv[s].sum() > 0 else np.nan
            qs = pd.Timestamp(year=d.year, month=3 * ((d.month - 1) // 3) + 1, day=1); ms = pd.Timestamp(year=d.year, month=d.month, day=1); ys = pd.Timestamp(year=d.year, month=1, day=1)
            ws = d - pd.Timedelta(days=d.weekday()); lf = max([x for x in dflips if x <= dprev], default=None)
            V = {'VWAP_Y': av(ys), 'VWAP_Q': av(qs), 'VWAP_M': av(ms), 'VWAP_W': av(ws) if ws <= dprev else np.nan, 'VWAP_F': av(lf) if lf is not None else np.nan}
            for k, v in V.items(): r[k] = float(np.isfinite(v) and abs(v - L) <= .5 * a)
            r['PIVOT'] = float(any(abs(p - L) <= .5 * a for t_, p in piv if dprev - pd.Timedelta(days=365) <= t_ <= dprev - pd.Timedelta(days=7)))
            pl = lvlD[(lvlD.index <= dprev) & (lvlD.index >= dprev - pd.Timedelta(days=365))].dropna().round(4).unique()
            r['PRIORLVL'] = float(any(abs(p - L) <= .5 * a for p in pl[:-1])) if len(pl) > 1 else 0.0
            if len(sk):
                s0 = sk[sk.index <= dprev]
                if len(s0) and (dprev - s0.index[-1]).days <= 5:
                    iv = s0.ATM.iloc[-1]; r['IV'] = iv; r['IVR'] = ivr.loc[s0.index[-1]]; r['RR25'] = s0.RR25.iloc[-1]; r['VRP'] = iv - rv20.get(dprev, np.nan)
                    fri = D.close[(D.index <= dprev) & (D.index.weekday == 4)]; me = D.close[D.index < ms]
                    bands = []
                    if len(fri): bands.append(fri.iloc[-1] * (1 - iv * np.sqrt(5 / 252)))
                    if len(me): bands.append(me.iloc[-1] * (1 - iv * np.sqrt(21 / 252)))
                    r['IVZONE'] = float(any(abs(bd - L) <= .5 * a for bd in bands)); r['IVTAG'] = float(any(X.low.values[i] <= bd for bd in bands))
            if gx is not None:
                g0 = gx[gx.index <= dprev].dropna()
                if len(g0) and (dprev - g0.index[-1]).days <= 5: r['GPOS'] = float(g0.iloc[-1] > 0)
            if len(wl):
                w0 = wl[wl.index <= dprev]
                if len(w0) and (dprev - w0.index[-1]).days <= 5 and np.isfinite(w0.PUTWALL.iloc[-1]):
                    adj = D.close.get(dprev) / w0.S.iloc[-1]; r['PUTWALL'] = float(abs(w0.PUTWALL.iloc[-1] * adj - L) <= .5 * a)
            rows.append(r)
    print(tk, len(rows), flush=True) if len(rows) % 1 == 0 and tk in ('AAPL', 'MSFT', 'WMT') else None
E = pd.DataFrame(rows); y = E.t.dt.year; E['half'] = np.where(y.isin([2019, 2020, 2021]), 'train', 'test'); E['era'] = np.select([y <= 2019, y <= 2021, y == 2022, y <= 2024], ERAS[:4], ERAS[4]); E['day'] = E.t.dt.normalize()
E.to_pickle('/home/claude/data918/out/events918.pkl')
print('\nREJECTIONS vs FLIPS (buy the close, sell at the vector exit): n | WIN | PEAK mean / median | RETURN mean / median')
for tf in ('D', '4h'):
    for nm, g in (('flips', E[(E.tf == tf) & (E.kind == 'flip')]), ('rejections (all)', E[(E.tf == tf) & (E.kind == 'rej')]), ('rejections (first in phase)', E[(E.tf == tf) & E['first']])):
        print(f"  {tf:2s} {nm:28s} n {len(g):5d} | WIN {g.win.mean():.1%} | PEAK {g.peak.mean():+.2%} / {g.peak.median():+.2%} | RET {g.ret.mean():+.2%} / {g.ret.median():+.2%} | train WIN {g[g.half == 'train'].win.mean():.1%} test {g[g.half == 'test'].win.mean():.1%} | eras " + ' '.join(f"{e} {g[g.era == e].win.mean():.0%}" for e in ERAS))
    R = E[(E.tf == tf) & (E.kind.isin(['rej', 'flip']))].copy(); R['D'] = (R.kind == 'rej').astype(float)
    for yv in ('win', 'peak', 'ret'):
        r = sm.OLS(R[yv], sm.add_constant(R.D)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(R.day)[0]}); print(f"     rejection minus flip {yv}: {r.params['D']:+.4f} (t {r.tvalues['D']:.2f})")
READS = [('IVZONE', 'implied 1-sigma low at the vector'), ('IVTAG', 'bar tagged the implied 1-sigma low'), ('GPOS', 'positive net gamma'), ('PUTWALL', 'put wall at the vector'),
         ('VWAP_Y', 'YTD VWAP at the vector'), ('VWAP_Q', 'quarter VWAP at the vector'), ('VWAP_M', 'month VWAP at the vector'), ('VWAP_W', 'week VWAP at the vector'),
         ('VWAP_F', 'VWAP from last daily flip at the vector'), ('ANYVWAP', 'any HTF VWAP at the vector'), ('PIVOT', 'daily pivot low at the vector'), ('PRIORLVL', 'prior vector level at the vector')]
E['ANYVWAP'] = E[['VWAP_Y', 'VWAP_Q', 'VWAP_M', 'VWAP_W', 'VWAP_F']].max(axis=1)
for c, lab in (('IVR', 'IV rank'), ('VRP', 'IV minus realized'), ('RR25', 'skew (low = put-skewed)')):
    q = E.groupby(['tf'])[c].transform(lambda s: pd.qcut(s.rank(method='first'), 3, labels=False) if s.notna().sum() > 30 else np.nan)
    E[c + '_HI'] = np.where(q.isna(), np.nan, np.where(q == 2, 1.0, np.where(q == 0, 0.0, np.nan)))
E['RR25_HI'] = 1 - E['RR25_HI']   # put-skewed (low RR25) = 1
READS += [('IVR_HI', 'IV rank top vs bottom third'), ('VRP_HI', 'IV rich vs cheap (top vs bottom third)'), ('RR25_HI', 'put-skewed vs call-skewed third')]
print('\nREADS on REJECTIONS (yes minus no): WIN pts [t] (train / test) | PEAK | RETURN   n yes / no')
for tf in ('D', '4h'):
    Rj = E[(E.tf == tf) & (E.kind == 'rej')]; print(f"  -- {tf} rejections, n {len(Rj)}")
    for c, lab in READS:
        Z = Rj.dropna(subset=[c]); 
        if Z[c].nunique() < 2 or Z[c].sum() < 20: print(f"  {lab:40s} too few"); continue
        out = []
        for yv in ('win', 'peak', 'ret'):
            r = sm.OLS(Z[yv], sm.add_constant(Z[c])).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(Z.day)[0]}); out.append((r.params[c], r.tvalues[c]))
        d = lambda g: g[g[c] == 1].win.mean() - g[g[c] == 0].win.mean(); tr, te = d(Z[Z.half == 'train']), d(Z[Z.half == 'test'])
        ok = out[0][1] >= 2 and tr > 0 and te > 0
        print(f"  {lab:40s} WIN {out[0][0] * 100:+5.1f} [{out[0][1]:+5.2f}] ({tr * 100:+.1f} / {te * 100:+.1f}) | PEAK {out[1][0]:+.2%} [{out[1][1]:+.2f}] | RET {out[2][0]:+.2%} [{out[2][1]:+.2f}]"
              f"  n {int(Z[c].sum())}/{int((1 - Z[c]).sum())} {'PASS' if ok else ''} | WIN eras " + ' '.join(f"{e} {d(Z[Z.era == e]) * 100:+.0f}" for e in ERAS))
