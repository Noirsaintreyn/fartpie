"""949 (declared in IDEOLOGY before results): name-level trend-friendliness: trailing name XR, 12-1 momentum, 3-month relative strength. Run from the repo root."""
import sys, glob, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
import report_943_remodel as R9
RAW = '/home/claude/data938/raw/'
def daily_lse():
    out = {}
    for f in sorted(glob.glob(R9.LSE + '*_15m_*.parquet')):
        tk = f.split('/')[-1].split('_')[0]; b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
        b = b.drop_duplicates('t').set_index('t').sort_index(); m = b.index.hour * 60 + b.index.minute; b = b[(m >= 570) & (m < 960)]; out[tk] = b.close.groupby(b.index.normalize()).last()
    return pd.DataFrame(out).sort_index()
def daily_yahoo(names):
    out = {}
    for tk in names:
        try:
            r = json.load(open(f'{RAW}{tk}_1d.json'))['chart']['result'][0]; s = pd.Series(r['indicators']['quote'][0]['close'], index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna()
            out[tk] = s[~s.index.duplicated(keep='last')]
        except Exception: pass
    return pd.DataFrame(out).sort_index()
def add_reads(E, P, mkt):
    P = P.ffill(); lp = np.log(P); mom = (lp.shift(21) - lp.shift(252)); rs = (lp - lp.shift(63)).sub(np.log(mkt).reindex(P.index).ffill().diff(63), axis=0)
    days = E.t.dt.normalize()
    def prior(df, tk, d):
        if tk not in df: return np.nan
        k = df.index.searchsorted(d) - 1; return df[tk].iat[k] if k >= 0 else np.nan
    E['MOM12'] = [s * prior(mom, tk, d) for tk, s, d in zip(E.tk, E.side, days)]; E['RS3'] = [s * prior(rs, tk, d) for tk, s, d in zip(E.tk, E.side, days)]
    E = E.sort_values('t'); vals = np.full(len(E), np.nan)
    for (tk, tf), g in E.groupby(['tk', 'tf']):
        te = g.texit.values; tt = g.t.values; xr = g.XR.values
        for n, (k, t) in enumerate(zip(g.index, tt)):
            m = (te < t) & (tt >= t - np.timedelta64(730, 'D'))
            if m.sum() >= 10: vals[E.index.get_loc(k)] = xr[m].mean()
    E['NAME_XR'] = vals; return E
def fifths(G, m, label):
    tr = G[G.half == 'train'] if 'half' in G else G; qs = tr[m].dropna().quantile([.2, .4, .6, .8]).values
    if len(np.unique(qs)) < 4: return None
    g = G[G[m].notna()].assign(q=lambda d: np.digitize(d[m], qs)); t = g.groupby('q').agg(xr=('XR', 'mean'), r=('R', 'mean'), w=('WIN', 'mean'), n=('R', 'size'))
    return qs, g, t
if __name__ == '__main__':
    STEP = {'15m': 1 / 26, '1h': 1 / 7, '4h': 1 / 2, 'D': 1.0}
    E = pd.read_pickle('/home/claude/data938/events943e.pkl').reset_index(drop=True)
    E['texit'] = E.t + pd.to_timedelta(np.ceil(E.bars * E.tf.map(STEP) * 7 / 5) + 1, unit='D')     # 943 table has no exit time; conservative business-day estimate
    P = daily_lse(); spy = P.pop('SPY') if 'SPY' in P else None; E = add_reads(E, P, spy)
    O = pd.read_pickle('/home/claude/data938/oos946_scored.pkl').reset_index(drop=True); O['texit'] = pd.to_datetime(O.texit) if 'texit' in O else O.t
    PO = daily_yahoo(sorted(O.tk.unique())); g = json.load(open(RAW + 'IDX_GSPC_1d.json'))['chart']['result'][0]
    spx = pd.Series(g['indicators']['quote'][0]['close'], index=pd.to_datetime(g['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna(); spx = spx[~spx.index.duplicated(keep='last')]
    O = add_reads(O, PO, spx)
    print('949 WHICH NAMES. cells: XR / R / WIN, lowest -> highest fifth (cuts from 2019-21 on the 54 names; from the full sample on the 946 names).')
    res = {}
    for m in ('NAME_XR', 'MOM12', 'RS3'):
        print(f'\n  == {m}'); ok_tf = []; dirs = {}
        for tf in ('15m', '1h', '4h', 'D'):
            f = fifths(E[E.tf == tf], m, tf)
            if f is None: continue
            qs, g, t = f; hs = [x.iloc[-1] - x.iloc[0] for x in (g[g.half == h].groupby('q').XR.mean() for h in ('train', 'test'))]
            end = 4 if hs[0] > 0 else 0; dirs[tf] = np.sign(hs[0])
            both = all(g[(g.half == h) & (g.q == end)].XR.mean() > g[g.half == h].XR.mean() and g[(g.half == h) & (g.q == end)].R.mean() > g[g.half == h].R.mean() for h in ('train', 'test'))
            ne = sum(q[q.q == end].XR.mean() > q.XR.mean() and q[q.q == end].R.mean() > q.R.mean() for _, q in g.groupby('era') if (q.q == end).sum() >= 15)
            ok = both and ne >= 4 and np.sign(hs[0]) == np.sign(hs[1]); ok_tf += [tf] if ok else []
            print(f"   54 names {tf:3s} " + ' | '.join(f"{t.xr.iat[i]:+.2f}/{t.r.iat[i]:+.2f}/{t.w.iat[i]:.0%}" for i in range(len(t))) + f"  (n {int(t.n.sum())}) top-bottom XR train {hs[0]:+.2f} test {hs[1]:+.2f} | favoured fifth eras {ne} -> {'ok' if ok else '-'}")
        oos_ok = []
        for tf in ('1h', 'D'):
            G = O[O.tf == tf]; qs = G[m].dropna().quantile([.2, .4, .6, .8]).values
            if G[m].notna().sum() < 200 or len(np.unique(qs)) < 4: print(f"   946 names {tf:2s} too few"); continue
            g = G[G[m].notna()].assign(q=lambda d: np.digitize(d[m], qs)); t = g.groupby('q').agg(xr=('XR', 'mean'), r=('R', 'mean'), w=('WIN', 'mean'), n=('R', 'size'))
            d = np.sign(t.xr.iat[-1] - t.xr.iat[0]); oos_ok.append(d == dirs.get(tf, 0) and d != 0)
            print(f"   946 names {tf:2s} " + ' | '.join(f"{t.xr.iat[i]:+.2f}/{t.r.iat[i]:+.2f}/{t.w.iat[i]:.0%}" for i in range(len(t))) + f"  (n {int(t.n.sum())}) same direction as the 54 names: {d == dirs.get(tf, 0)}")
        p = len(ok_tf) >= 3 and len(oos_ok) == 2 and all(oos_ok); res[m] = p
        print(f"   -> 54 names ok on {len(ok_tf)}/4 ({', '.join(ok_tf) or 'none'}); out of sample same way {sum(oos_ok)}/{len(oos_ok)} -> {'COUNTS' if p else 'no'}")
    E.to_pickle('/home/claude/data938/events949.pkl'); O.to_pickle('/home/claude/data938/oos949.pkl')
