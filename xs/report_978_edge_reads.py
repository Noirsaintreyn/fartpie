"""978 (declared): earlier reads with edge, on the tree."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M, report_957_stock_5m as SM, report_971_audit as A71, report_970_ml_selectors as R70
BIG = -.0644; lr = lambda x: np.log1p(np.clip(x, -.95, None))
T = pd.read_pickle('/home/claude/data938/t974c.pkl').reset_index(drop=True)
def turtle(D, n_in, n_out):
    c = D.close; hi = D.high.rolling(n_in).max().shift(1); lo = D.low.rolling(n_out).min().shift(1); st = np.zeros(len(D)); s = 0
    for i in range(len(D)):
        if s == 0 and c.iat[i] > hi.iat[i]: s = 1
        elif s == 1 and c.iat[i] < lo.iat[i]: s = 0
        st[i] = s
    return pd.Series(st, index=D.index)
REG, MOM, TU55, TU20 = {}, {}, {}, {}
for f in sorted(glob.glob(SM.LSE + '*_5m_2018-01-01_2026-09-*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk == 'HON' or tk not in set(T.tk): continue
    D = M.htf_frames(SM.load(f), ('D',))['D']; rg, *_ = M.vec(D); REG[tk] = pd.Series(rg, index=D.index); MOM[tk] = D.close.shift(21) / D.close.shift(252) - 1
    TU55[tk] = turtle(D, 55, 20); TU20[tk] = turtle(D, 20, 10)
REG, MOM = pd.DataFrame(REG), pd.DataFrame(MOM); bear = (REG == -1).sum(1) / REG.notna().sum(1); momr = MOM.rank(axis=1, pct=True)
sp = SM.load(glob.glob(SM.LSE + 'SPY_15m_*.parquet')[0]); SD = sp.groupby(sp.index.normalize()).agg(M.AGG)
def cta_pos(c, h, l):
    atr = (h - l).rolling(14).mean(); out = []
    for w in (21, 63, 126):
        tr = np.sign(c - c.shift(w)); pk = c.rolling(w).max(); tg = c.rolling(w).min()
        for k in (3, 4, 5, 6): out.append(((tr > 0) & (c > pk - k * atr)).astype(float) - ((tr < 0) & (c < tg + k * atr)).astype(float))
    return pd.concat(out, axis=1).mean(axis=1).where(atr.notna() & c.shift(126).notna())
CTA = cta_pos(SD.close, SD.high, SD.low)
def prior(s, t):                                               # value at the last daily close BEFORE the entry day
    i = s.index.searchsorted(t.normalize()) - 1; return s.iat[i] if i >= 0 else np.nan
T['TURTLE55'] = [prior(TU55[r.tk], r.t) for r in T.itertuples()]; T['TURTLE20'] = [prior(TU20[r.tk], r.t) for r in T.itertuples()]
T['MOM_TOP'] = [float(v >= 2 / 3) if v == v else np.nan for v in (prior(momr[r.tk], r.t) for r in T.itertuples())]
T['BROAD_WEAK'] = [float(v >= .5) if v == v else np.nan for v in (prior(bear, r.t) for r in T.itertuples())]
T['CTA_ADD'] = [float(v > 0) if v == v else np.nan for v in (prior(CTA, r.t) for r in T.itertuples())]
S70 = R70.base()[['tk', 't', 'PRATE']]; T = T.merge(S70, on=['tk', 't'], how='left'); TR = T.yr.between(2019, 2021)
T['PRATE_TOP'] = np.where(T.PRATE.notna(), (T.PRATE >= T.loc[TR, 'PRATE'].quantile(2 / 3)).astype(float), np.nan); T['TAG_D'] = T.tag_D.astype(float); T['TAG_W'] = T.tag_W.astype(float)
def st(g): return ((g.ret_X1 > 0).mean(), g.peak_X1.median(), lr(g.ret_X1).mean(), (g.ret_X1 <= BIG).mean(), len(g))
def fs(s): return f"win {s[0]:4.0%} peak {s[1]:+6.2%} log {s[2]:+6.2%} big {s[3]:5.1%} (n {s[4]:5d})"
better = lambda a, b: a[0] > b[0] and a[1] > b[1] and a[2] > b[2]
qb = np.quantile(T.dl_4h.dropna(), [0, .2, .4, .6, .8, 1]); READS = ['TURTLE55', 'TURTLE20', 'MOM_TOP', 'BROAD_WEAK', 'CTA_ADD', 'PRATE_TOP', 'TAG_D', 'TAG_W']; MKT = {'BROAD_WEAK', 'CTA_ADD'}
print(f"978 EARLIER EDGE READS on {len(T):,} tree trades (X1). Base {fs(st(T))}")
K = T.copy(); fl = np.column_stack([(K[c] == 1).values for c in READS]); kn = np.column_stack([K[c].notna().values for c in READS]); fam = {}
for nm, v in (('ret', K.ret_X1.values.astype(float)), ('win', (K.ret_X1 > 0).values.astype(float))): fam[nm] = A71.maxT_std(v, K.wk.values, fl, kn, np.ones(len(READS)), nperm=500)
for j, c in enumerate(READS):
    G = T[T[c].notna()]; f = G[c] == 1
    per = [better(st(G[f & (G.per == p)]), st(G[~f & (G.per == p)])) for p in ('2018-21', '2022+')]
    es = [(e, better(st(g[g[c] == 1]), st(g[g[c] == 0]))) for e, g in G.groupby('era', observed=True) if (g[c] == 1).sum() >= 30 and (g[c] == 0).sum() >= 30]; ne = sum(q for _, q in es)
    nb = sum(better(st(G[f & (G.dl_4h >= qb[i]) & (G.dl_4h <= qb[i + 1])]), st(G[~f & (G.dl_4h >= qb[i]) & (G.dl_4h <= qb[i + 1])])) for i in range(5))
    pr, pw = fam['ret'][3][j], fam['win'][3][j]; mood_ok = c in MKT or (pr < .05 and pw < .05)
    v = all(per) and ne >= 4 and nb >= 4 and mood_ok
    print(f"\n  {c:10s} flags {f.mean():4.0%} -> {'PASS' if v else 'fail'} (periods {sum(per)}/2, eras {ne}/{len(es)}, stop buckets {nb}/5, mood-neutral p ret {pr:.3f} win {pw:.3f}{' [market-level, n/a]' if c in MKT else ''}; family p ret {fam['ret'][4][j]:.3f} win {fam['win'][4][j]:.3f})\n"
          + '\n'.join(f"      {p}: flagged {fs(st(G[f & (G.per == p)]))} | rest {fs(st(G[~f & (G.per == p)]))}" for p in ('2018-21', '2022+'))
          + "\n      eras (win/log): " + ' ; '.join(f"{e} {st(g[g[c] == 1])[0]:.0%}/{st(g[g[c] == 1])[2]:+.1%} vs {st(g[g[c] == 0])[0]:.0%}/{st(g[g[c] == 0])[2]:+.1%}" for e, g in G.groupby('era', observed=True) if (g[c] == 1).sum() >= 30 and (g[c] == 0).sum() >= 30))
