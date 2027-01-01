"""979 (declared): the new exit by tier; market washout regime by tier."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M, report_957_stock_5m as SM
BIG = -.0644; lr = lambda x: np.log1p(np.clip(x, -.95, None))
T = pd.read_pickle('/home/claude/data938/t974c.pkl').reset_index(drop=True); T['TIER'] = np.where(T.tier.astype(str).str.startswith('A'), 'A', 'B')
src = open('xs/report_978_edge_reads.py').read(); a = src.index('REG, MOM, TU55, TU20 = {}, {}, {}, {}'); b = src.index("T['TURTLE55']")
exec(src[a:b].replace("TU55[tk] = turtle(D, 55, 20); TU20[tk] = turtle(D, 20, 10)", "pass"))
srg = pd.Series(M.vec(SD)[0], index=SD.index)
T['SPYD'] = [float(v == -1) if v == v else np.nan for v in (prior(srg, r.t) for r in T.itertuples())]
T['BW'] = [float(v >= .5) if v == v else np.nan for v in (prior(bear, r.t) for r in T.itertuples())]
T['CTAOFF'] = [float(v <= 0) if v == v else np.nan for v in (prior(CTA, r.t) for r in T.itertuples())]
T['NWASH'] = T[['SPYD', 'BW', 'CTAOFF']].sum(1, min_count=3); T['WASH'] = np.where(T.NWASH.notna(), (T.NWASH >= 2).astype(float), np.nan)
T['r_new'], T['p_new'] = T.r_h2, T.pk_h2
def st(r, p): return ((r > 0).mean(), np.median(p), lr(r).mean(), (r <= BIG).mean(), len(r))
def fs(s): return f"win {s[0]:4.0%} peak {s[1]:+6.2%} log {s[2]:+6.2%} big {s[3]:5.1%} (n {s[4]:5d})"
print("979 A. NEW EXIT (X1 + SPY daily) vs X1, by tier")
for tier in ('A', 'B'):
    G = T[T.TIER == tier]
    for p in ('2018-21', '2022+'):
        g = G[G.per == p]; print(f"  tier {tier} {p}: X1 {fs(st(g.ret_X1.values, g.peak_X1.values))} | NEW {fs(st(g.r_new.values, g.p_new.values))} | SPY exit fires on {g.h2_hit.mean():.0%}")
    print(f"  tier {tier} eras (big / log, NEW vs X1): " + ' ; '.join(f"{e} {st(g.r_new.values, g.p_new.values)[3]:.1%}/{st(g.r_new.values, g.p_new.values)[2]:+.2%} vs {st(g.ret_X1.values, g.peak_X1.values)[3]:.1%}/{st(g.ret_X1.values, g.peak_X1.values)[2]:+.2%}" for e, g in G.groupby('era', observed=True)))
print("\n979 B. MARKET WASHOUT at entry (SPY daily bear, BEARSHARE >= 50%, SPY CTA <= 0; WASH = 2+ of 3), exit = NEW")
print("  WASH share by year: " + ' ; '.join(f"{y} {g.WASH.mean():.0%}" for y, g in T.groupby('yr')))
qb = np.quantile(T.dl_4h.dropna(), [0, .2, .4, .6, .8, 1]); better = lambda a, b: a[0] > b[0] and a[1] > b[1] and a[2] > b[2]
def judge(G, c, lab, r='r_new', pk='p_new'):
    G = G[G[c].notna()]; f = G[c] == 1; s = lambda x: st(x[r].values, x[pk].values)
    per = [better(s(G[f & (G.per == p)]), s(G[~f & (G.per == p)])) for p in ('2018-21', '2022+')]
    es = [(e, g) for e, g in G.groupby('era', observed=True) if (g[c] == 1).sum() >= 30 and (g[c] == 0).sum() >= 30]; ne = sum(better(s(g[g[c] == 1]), s(g[g[c] == 0])) for e, g in es)
    nb = sum(better(s(G[f & (G.dl_4h >= qb[i]) & (G.dl_4h <= qb[i + 1])]), s(G[~f & (G.dl_4h >= qb[i]) & (G.dl_4h <= qb[i + 1])])) for i in range(5) if (f & (G.dl_4h >= qb[i]) & (G.dl_4h <= qb[i + 1])).sum() >= 30)
    if es:
        d = [(e, s(g[g[c] == 1])[2] - s(g[g[c] == 0])[2]) for e, g in es]; best = max(d, key=lambda z: z[1])[0]; H = G[G.era != best]; lb = better(s(H[H[c] == 1]), s(H[H[c] == 0]))
    else: best, lb = None, False
    v = all(per) and ne >= 4 and nb >= 4 and lb
    print(f"\n  {lab}: flags {f.mean():4.0%} -> {'PASS' if v else 'fail'} (periods {sum(per)}/2, eras {ne}/{len(es)}, stop buckets {nb}/5, leave-best-era-out ({best}) {'holds' if lb else 'fails'})\n"
          + '\n'.join(f"      {p}: flagged {fs(s(G[f & (G.per == p)]))} | rest {fs(s(G[~f & (G.per == p)]))}" for p in ('2018-21', '2022+'))
          + "\n      eras (win/log): " + ' ; '.join(f"{e} {s(g[g[c] == 1])[0]:.0%}/{s(g[g[c] == 1])[2]:+.1%} vs {s(g[g[c] == 0])[0]:.0%}/{s(g[g[c] == 0])[2]:+.1%}" for e, g in es)); return v
for scope, G in (('UNION', T), ('tier A', T[T.TIER == 'A']), ('tier B', T[T.TIER == 'B'])):
    judge(G, 'WASH', f"{scope} WASH (2+ of 3)")
    for c in ('SPYD', 'BW', 'CTAOFF'): judge(G, c, f"{scope} {c} alone")
print("\n  by washout count (union, NEW exit): " + ' ; '.join(f"{int(k)}: {fs(st(g.r_new.values, g.p_new.values))}" for k, g in T.groupby('NWASH')))
for tier in ('A', 'B'):
    G = T[T.TIER == tier]; print(f"  by count, tier {tier}: " + ' ; '.join(f"{int(k)}: win {st(g.r_new.values, g.p_new.values)[0]:.0%} log {st(g.r_new.values, g.p_new.values)[2]:+.2%} n {len(g)}" for k, g in G.groupby('NWASH')))
T.to_pickle('/home/claude/data938/t979.pkl')
