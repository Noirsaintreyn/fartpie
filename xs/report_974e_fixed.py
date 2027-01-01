"""974e CORRECTED: extended-hours 4h exit on the RTH tree's trades, with NO look-ahead.
The first build (build_974d_eth a) mapped an extended-hours 4h flip to the last RTH bar BEFORE it (an exit before the move that caused it). Here the exit fills
(i) at the close of the extended-hours 4h bar that flips (an after-hours / pre-market fill), or (ii) at the first RTH 5m close after that bar ends (conservative)."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M, report_957_stock_5m as SM, build_974d_eth as E4
BIG = -.0644; lr = lambda x: np.log1p(np.clip(x, -.95, None))
B = pd.read_pickle('/home/claude/data938/b967.pkl'); PB = (B.rg_W == 1) & (B.rg_D == -1) & (B.rg_4h == 1) & (B.rg_1h == 1); RU = (B.dl_4h > .34) & (B.since_D > 3.38) & (B.since_D <= 4.48)
T = B[PB | RU].copy().reset_index(drop=True); out = []
for tk, g in T.groupby('tk'):
    f = glob.glob(f'{SM.LSE}{tk}_5m_2018-01-01_2026-09-*.parquet')[0]; Ex = E4.load_eth(f); R = SM.load(f); SM._cache.clear(); X4 = E4.eth_frames(Ex)['4h']; rg4, lv4, at4, _ = M.vec(X4)
    rgL, _, _, flL = M.vec(R); fi = np.array([i for i, _ in flL]); rc, ri = R.close.values, R.index; x4i = X4.index; x4c = X4.close.values
    eh, ei = Ex.high.values, Ex.index
    for idx, r in g.iterrows():
        j = ri.get_loc(r.t); q0 = x4i.searchsorted(r.t, side='right') - 1
        nxt = fi[fi > j]; j2 = nxt[0] if len(nxt) else len(R) - 1
        if q0 >= 1 and rg4[q0 - 1] == 1: qa = q0 - 1; t_al = r.t
        else:
            qq = np.where(rg4[q0:] == 1)[0]; qa = q0 + qq[0] if len(qq) else None; t_al = (x4i[qa + 1] if qa is not None and qa + 1 < len(x4i) else None)
        if qa is None or (t_al is not None and ri[j2] < t_al and j2 > j):   # ladder: the RTH 5m flip-back comes before the ext-hours 4h aligns
            out.append(dict(idx=idx, r_eth=rc[j2] / r.c - 1, r_rth=rc[j2] / r.c - 1, pk=R.high.values[j + 1:j2 + 1].max() / r.c - 1 if j2 > j else 0, kind='5m flip-back', fill_ext=False)); continue
        q2s = np.where(rg4[qa + 1:] != 1)[0]
        if not len(q2s): out.append(dict(idx=idx, r_eth=rc[-1] / r.c - 1, r_rth=rc[-1] / r.c - 1, pk=R.high.values[j + 1:].max() / r.c - 1, kind='open', fill_ext=False)); continue
        q2 = qa + 1 + q2s[0]; t_end = x4i[q2 + 1] if q2 + 1 < len(x4i) else ei[-1]
        px_eth = x4c[q2]; k = ri.searchsorted(t_end - pd.Timedelta('5min'), side='left'); k = min(k, len(R) - 1); px_rth = rc[k]      # first RTH 5m bar starting at/after the 4h bar's last 5m slot
        e_last = ei.searchsorted(t_end, side='left') - 1; je = ei.searchsorted(r.t, side='right')
        m = x4i[q2].hour * 60 + x4i[q2].minute; ext = not (m == 570)                                                     # only the 09:30 bar closes inside RTH
        out.append(dict(idx=idx, r_eth=px_eth / r.c - 1, r_rth=px_rth / r.c - 1, pk=eh[je:e_last + 1].max() / r.c - 1 if e_last >= je else 0, kind='ext 4h flip', fill_ext=ext))
O = pd.DataFrame(out).set_index('idx'); T = T.join(O)
T['yr'] = T.t.dt.year; T['per'] = np.where(T.yr <= 2021, '2018-21', '2022+'); T['era'] = pd.cut(T.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
def st(r, p): return dict(win=(r > 0).mean(), pk=np.nanmedian(p), mean=np.nanmean(r), lr=lr(r).mean(), w5=np.nanquantile(r, .05), big=(r <= BIG).mean())
def fs(d): return f"win {d['win']:4.0%} peak {d['pk']:+6.2%} mean {d['mean']:+6.2%} log {d['lr']:+6.2%} worst5% {d['w5']:+6.1%} big {d['big']:5.1%}"
print(f"974e CORRECTED (no look-ahead): {len(T):,} RTH-tree trades. Exit kinds: " + ', '.join(f"{k} {v:.0%}" for k, v in T.kind.value_counts(normalize=True).items()) + f"; ext-hours 4h exits that flip on a bar closing outside RTH: {T[T.kind == 'ext 4h flip'].fill_ext.mean():.0%}")
V = {'RTH X1 (current)': ('ret_X1', 'peak_X1'), 'ETH 4h exit, fill at the ext-hours bar close': ('r_eth', 'pk'), 'ETH 4h exit, fill at the next RTH bar': ('r_rth', 'pk')}
res = {}
for k, (r, p) in V.items():
    res[k] = {pp: st(T[T.per == pp][r].values, T[T.per == pp][p].values) for pp in ('2018-21', '2022+')}
    print(f"  {k:46s} all {fs(st(T[r].values, T[p].values))}\n" + '\n'.join(f"  {'':46s} {pp:7s} {fs(res[k][pp])}" for pp in ('2018-21', '2022+'))
          + f"\n  {'':46s} eras: " + ' ; '.join(f"{e} big {st(g[r].values, g[p].values)['big']:.1%} log {st(g[r].values, g[p].values)['lr']:+.2%}" for e, g in T.groupby('era', observed=True)))
for k in list(V)[1:]:
    r, p = V[k]; ok = all(res[k][pp]['big'] < res['RTH X1 (current)'][pp]['big'] and res[k][pp]['lr'] >= res['RTH X1 (current)'][pp]['lr'] for pp in res[k])
    ne = sum(st(g[r].values, g[p].values)['big'] < st(g.ret_X1.values, g.peak_X1.values)['big'] and st(g[r].values, g[p].values)['lr'] >= st(g.ret_X1.values, g.peak_X1.values)['lr'] for e, g in T.groupby('era', observed=True))
    print(f"  {k} vs RTH X1: {'PASS' if ok and ne >= 4 else 'fail'} (eras {ne}/5)")
T.drop(columns=['stair']).to_pickle('/home/claude/data938/t974e.pkl')
