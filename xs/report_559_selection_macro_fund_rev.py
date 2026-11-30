"""Nov 30 2026 (Rey): can macro + fundamentals + earnings + revisions PICK better flips (rank and take the top) instead of taking every flip?
Books: (S) sub-$5 daily flips, flip_history.csv (1,504, 2019-26, outcomes PEAK, r at vector exit); (L) large-cap flips, b302 (12,360, 54 names, ret at vector exit).
Not new theory: 316/327 (earnings), 319/326/555 (fundamentals), 328/331/332 (macro), 329 (ratings) tested these as filters/monthly/event studies; here they are flip-level tags
combined into ONE fixed-direction score (no fitting), so selection = take score tercile top vs all.
Declared tags (direction fixed BEFORE running; ON = thesis says better flip); all lagged: info dated <= flip date minus 1 day:
 M1 VIX 5d change <= 0 (stress not rising -> fewer fakes)           M2 breadth (market_state) above train median (participation -> follow-through)
 M3 HY OAS 20d change <= 0 (credit easing)                          M4 index regime up (market_state idx_reg == +1)
 E1 last reported EPS surprise > 0, report within prior 90d (beat -> drift)   E2 no report in next 7 calendar days (event risk off)
 R1 net analyst up minus down in prior 30d > 0 (revisions lead; 329 found reversal on small caps, direction kept as the thesis)
 F1 >=2 of NI>0, CFO>0, EQ>0 at latest annual filed <= flip date (solvency)
SCORE = share of AVAILABLE tags that are ON (needs >=4 available). Terciles cut on train 2019-21, frozen.
Trials: 8 tags x 2 books = 16 (Bonferroni alpha .003); composite = 2 books x 2 outcomes = 4 (alpha .0125). Era reporting 2019-21 | 2022-23 | 2024-26. Test = 2022+ (flip data starts 2019, so no 2018 here).
Outcomes S: reach +50% (PEAK>=.5), median r, 5/95-winsorized mean r, deep loser (r<=-20%). L: mean ret, median ret, hit (ret>0)."""
import sys, glob, os, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); from sec_panel import one
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
FR = pickle.load(open(S + 'ext/fred.pkl', 'rb')); FR['date'] = pd.to_datetime(FR.date); FR = FR.set_index('date').sort_index().ffill()
MS = pickle.load(open(S + 'ext/market_state.pkl', 'rb')); MS.index = pd.to_datetime(MS.index)
tr_med_breadth = MS.breadth[(MS.index >= '2019-01-01') & (MS.index < '2022-01-01')].median()
vix5 = FR.VIX.diff(5); oas20 = FR.HY_OAS.diff(20)
def lag(s, d):  # last value dated strictly before d
    s = s.dropna(); i = s.index.searchsorted(d) - 1
    return s.iloc[i] if i >= 0 else np.nan
# ---- fundamentals (annual) for small (sec_small + sec_annual, as 555) and large (data/fund/sec json via sec_panel.one)
x = pd.read_parquet(S + 'sec_small.parquet'); x = x[(x.fp == 'FY') & x.kind.isin(['ni', 'cfo', 'eq'])].copy(); x['end'] = pd.to_datetime(x.end); x['filed'] = pd.to_datetime(x.filed)
x = x.sort_values('filed').drop_duplicates(['tk', 'kind', 'end']).rename(columns={'val': 'v'})[['tk', 'kind', 'end', 'filed', 'v']]
A = pd.read_parquet(S + 'sec_annual.parquet'); A['end'] = pd.to_datetime(A.end); A['filed'] = pd.to_datetime(A.filed)
L = pd.DataFrame([r for f in glob.glob('data/fund/sec/*.json') for r in one(f)]); L['end'] = pd.to_datetime(L.end); L['filed'] = pd.to_datetime(L.filed)
def melt(df, k): return df.melt(id_vars=[k, 'end', 'filed'], value_vars=['ni', 'cfo', 'eq'], var_name='kind', value_name='v').dropna(subset=['v']).rename(columns={k: 'tk'})
X = pd.concat([x, melt(A, 'ticker'), melt(L, 'ticker')]).sort_values('filed').drop_duplicates(['tk', 'kind', 'end'])
XG = {tk: g for tk, g in X.groupby('tk')}
def f1(tk, d):
    g = XG.get(tk)
    if g is None: return np.nan
    g = g[(g.filed <= d) & (g.end >= d - pd.Timedelta(days=548))]; v = []
    for k in ('ni', 'cfo', 'eq'):
        h = g[g.kind == k].sort_values('end')
        if len(h): v.append(h.v.iloc[-1] > 0)
    return np.nan if len(v) < 2 else float(sum(v) >= 2)
# ---- earnings and ratings
EC = {}
def earn(tk):
    if tk in EC: return EC[tk]
    for p, tz in ((f'data/fund/yf_small/{tk}_earn.parquet', 1), (f'data/fund/earn/{tk}.parquet', 0)):
        if os.path.exists(p):
            e = pd.read_parquet(p)
            if tz: e = e.reset_index().rename(columns={'Earnings Date': 'when', 'Reported EPS': 'rep', 'Surprise(%)': 'surp'})
            e['when'] = pd.to_datetime(e['when'], utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None).dt.normalize()
            EC[tk] = e.sort_values('when'); return EC[tk]
    EC[tk] = None; return None
def e12(tk, d):
    e = earn(tk)
    if e is None: return np.nan, np.nan
    past = e[(e.when <= d - pd.Timedelta(days=1)) & e.rep.notna()]; e1 = np.nan
    if len(past) and past.when.iloc[-1] >= d - pd.Timedelta(days=90) and pd.notna(past.surp.iloc[-1]): e1 = float(past.surp.iloc[-1] > 0)
    e2 = float(not ((e.when > d) & (e.when <= d + pd.Timedelta(days=7))).any())
    return e1, e2
UD = {}
def ud(tk):
    if tk in UD: return UD[tk]
    p = f'data/fund/yf_small/{tk}_ud.parquet'; q = f'{S}ud_cache/{tk}.parquet'
    if os.path.exists(p): u = pd.read_parquet(p)
    elif os.path.exists(q): u = pd.read_parquet(q)
    else: UD[tk] = None; return None
    u = u.copy(); ix = pd.to_datetime(u.index, utc=True).tz_convert('America/New_York').tz_localize(None) if getattr(u.index, 'tz', None) is not None else pd.to_datetime(u.index)
    u.index = ix; UD[tk] = u.sort_index(); return UD[tk]
def r1(tk, d):
    u = ud(tk)
    if u is None or len(u) == 0 or u.index.min() > d - pd.Timedelta(days=30): return np.nan   # no history that early
    w = u[(u.index >= d - pd.Timedelta(days=30)) & (u.index < d)]
    return float(((w.Action == 'up').sum() - (w.Action == 'down').sum()) > 0)
def tags(tk, d):
    d = pd.Timestamp(d).normalize(); v = lag(vix5, d); b = lag(MS.breadth, d); o = lag(oas20, d); rg = lag(MS.idx_reg, d); e1, e2 = e12(tk, d)
    return dict(M1=np.nan if pd.isna(v) else float(v <= 0), M2=np.nan if pd.isna(b) else float(b > tr_med_breadth), M3=np.nan if pd.isna(o) else float(o <= 0),
                M4=np.nan if pd.isna(rg) else float(rg == 1), E1=e1, E2=e2, R1=r1(tk, d), F1=f1(tk, d))
TG = ['M1', 'M2', 'M3', 'M4', 'E1', 'E2', 'R1', 'F1']
def build(df, tkc, dc):
    T = pd.DataFrame([tags(a, b) for a, b in zip(df[tkc], df[dc])], index=df.index); df = pd.concat([df, T], axis=1)
    df['nav'] = df[TG].notna().sum(1); df['score'] = df[TG].sum(1, skipna=True) / df.nav.where(df.nav > 0); df.loc[df.nav < 4, 'score'] = np.nan
    yr = pd.to_datetime(df[dc]).dt.year; df['era'] = np.select([yr <= 2021, yr <= 2023], ['2019-21', '2022-23'], '2024-26'); return df
rng = np.random.default_rng(7)
def perm_p(v, mask, f, n=500):
    if mask.sum() < 8 or (~mask).sum() < 8: return np.nan, np.nan
    v = v.values; m0 = mask.values; d = f(v[m0]) - f(v[~m0]); ns = []
    for _ in range(n):
        m = rng.permutation(m0); ns.append(f(v[m]) - f(v[~m]))
    return d, (np.abs(np.array(ns)) >= abs(d)).mean()
def report(name, D, outs):
    print(f'\n===== {name}: {len(D)} flips; tag availability (all eras): ' + ', '.join(f'{t} {D[t].notna().mean():.0%}' for t in TG))
    tr = D[D.era == '2019-21']; cut = tr.score.quantile([1 / 3, 2 / 3]).values; print(f'score tercile cuts (train): {cut.round(3)}; n scored {D.score.notna().sum()}')
    for t in TG:
        for per, sel in (('train 2019-21', D.era == '2019-21'), ('test 2022+', D.era != '2019-21')):
            g = D[sel & D[t].notna()]; on = g[t] == 1
            if on.sum() < 8 or (~on).sum() < 8: print(f'  {t} {per:<14} n/a (on {on.sum()}/off {(~on).sum()})'); continue
            s = f'  {t} {per:<14} on {on.sum():4d} off {(~on).sum():4d} | '
            for nm, col, f in outs:
                d, p = perm_p(g[col], on, f); s += f'{nm} on-off {d:+.3f} (p {p:.3f}) | '
            print(s)
    D = D[D.score.notna()].copy(); D['bk'] = np.where(D.score >= cut[1], 'top', np.where(D.score <= cut[0], 'bottom', 'mid'))
    print('\n  Composite by score tercile (cuts frozen on train):')
    for era in ('2019-21', '2022-23', '2024-26', 'test 2022+'):
        sel = (D.era != '2019-21') if era == 'test 2022+' else (D.era == era); b = D[sel]
        for bk in ('top', 'mid', 'bottom', 'ALL'):
            g = b if bk == 'ALL' else b[b.bk == bk]
            if len(g) < 5: continue
            print(f'   {era:<10} {bk:<6} n={len(g):5d} ' + ' '.join(f'{nm}={f(g[col]):+.3f}' for nm, col, f in outs))
        top, bot = b[b.bk == 'top'], b[b.bk == 'bottom']
        if len(top) > 8 and len(bot) > 8:
            for nm, col, f in outs[:2]:
                dd = f(top[col]) - f(bot[col]); v = b[col].values; pool = np.concatenate([top[col].values, bot[col].values]); ns = []
                for _ in range(500): q = rng.permutation(len(pool)); ns.append(f(pool[q[:len(top)]]) - f(pool[q[len(top):]]))
                print(f'      top-bottom {nm} {dd:+.3f} (perm p {(np.abs(np.array(ns)) >= abs(dd)).mean():.3f})')
    print('  Score bucket monotonicity, test 2022+:'); b = D[D.era != '2019-21'].copy(); b['sb'] = pd.cut(b.score, [0, .34, .5, .67, 1.01])
    for k, g in b.groupby('sb'):
        if len(g) >= 5: print(f'     score {k}: n={len(g):5d} ' + ' '.join(f'{nm}={f(g[col]):+.3f}' for nm, col, f in outs))
    return D
if __name__ == '__main__':
    F = pd.read_csv('flip_history.csv', parse_dates=['d']); F['r50'] = (F.PEAK >= .5).astype(float); F['deep'] = (F.r <= -.2).astype(float); F['rw'] = F.r.clip(F.r.quantile(.05), F.r.quantile(.95))
    DS = build(F, 'tk', 'd')
    report('SMALL sub-$5 daily flips', DS, [('r50', 'r50', np.mean), ('med r', 'r', np.median), ('wins mean r', 'rw', np.mean), ('deep', 'deep', np.mean)])
    B = pd.read_parquet(S + 'b302.parquet'); B['entry'] = pd.to_datetime(B.entry); B['d'] = B.entry.dt.normalize(); B['win'] = (B.ret > 0).astype(float)
    os.makedirs(S + 'ud_cache', exist_ok=True)
    import yfinance as yf
    for tk in sorted(B.tk.unique()):
        p = f'{S}ud_cache/{tk}.parquet'
        if os.path.exists(p): continue
        try:
            u = yf.Ticker(tk).upgrades_downgrades
            if u is not None and len(u): u.to_parquet(p)
        except Exception as ex: print('ud fetch fail', tk, ex)
    UD.clear(); DL = build(B, 'tk', 'd')
    report('LARGE-cap flips (54 names)', DL, [('mean ret', 'ret', np.mean), ('median ret', 'ret', np.median), ('hit', 'win', np.mean)])
