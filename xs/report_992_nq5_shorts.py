"""992 (declared): NQ 5m bear-flip shorts under weekly bear vs bull, vector cover vs k x ATR target covers; daily-vector alignment cut. python -I."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M
Nq = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet').sort_values('dt').set_index('dt')[['open', 'high', 'low', 'close', 'volume']]
tod = Nq.index.hour * 60 + Nq.index.minute; Nq = Nq[(tod < 1020) | (tod >= 1080)]
fday = (Nq.index + pd.Timedelta(hours=6)).normalize()
D = Nq.groupby(fday).agg(M.AGG); W = D.groupby(D.index - pd.to_timedelta(D.index.weekday, unit='D')).agg(M.AGG)
drg, *_ = M.vec(D); wrg, *_ = M.vec(W)
rg, lv, at, fl = M.vec(Nq); o, h, l, c = (Nq[k].values for k in ('open', 'high', 'low', 'close'))
wkey = (fday - pd.to_timedelta(fday.weekday, unit='D')).values; wpos = np.searchsorted(W.index.values, wkey) - 1
dpos = np.searchsorted(D.index.values, fday.values) - 1                       # last completed futures day
rows = []
for k, s in fl:
    if k < 60 or s != -1 or not np.isfinite(at[k]): continue
    nx = np.where(rg[k + 1:] != -1)[0]
    if not len(nx): continue
    e = k + 1 + nx[0]; wp, dp = wpos[k], dpos[k]
    if wp < 30 or dp < 30: continue
    entry, A = c[k], at[k]; seg_l = l[k + 1:e + 1]; r = dict(t=Nq.index[k], yr=Nq.index[k].year, wk='bear' if wrg[wp] == -1 else 'bull', dbear=drg[dp] == -1,
                                                          V0=entry - c[e] - 1.0, pk=(entry - seg_l.min()) / A, hold=e - k)
    for kk in (1, 2, 3):
        tgt = entry - kk * A; hit = np.flatnonzero(seg_l <= tgt)
        if len(hit) and hit[0] < len(seg_l) - 1: px = min(tgt, o[k + 1 + hit[0]]) if o[k + 1 + hit[0]] <= tgt else tgt; r[f'T{kk}'] = entry - px - 1.0   # gap below target fills at the open (better)
        else: r[f'T{kk}'] = entry - c[e] - 1.0
    rows.append(r)
F = pd.DataFrame(rows); V = ['V0', 'T1', 'T2', 'T3']
print(f"992 NQ 5m BEAR-FLIP SHORTS ({F.t.min():%Y-%m-%d} .. {F.t.max():%Y-%m-%d}), pts per contract after 1 pt cost; 5m ATR at the flip median {np.median(at[[k for k, s in fl if s == -1 and k >= 60]]):.1f} pts")
def row(g): return ' | '.join(f"{v} {g[v].mean():+5.1f} (win {(g[v] > 0).mean():3.0%})" for v in V) + f" | median peak {g.pk.median():.2f} ATR, n {len(g)}"
for wk in ('bear', 'bull'):
    g = F[F.wk == wk]; print(f"\n  weekly {wk}: {row(g)}")
    for db, gg in g.groupby('dbear'): print(f"     daily {'bear (aligned)' if db else 'bull          '}: {row(gg)}")
    for y in (2020, 2022, 2023):
        gy = g[g.yr == y]
        if len(gy): print(f"     {y}: {row(gy)}")
print()
for v in V:
    ok = True
    for y in (2020, 2022, 2023):
        b, u = F[(F.wk == 'bear') & (F.yr == y)], F[(F.wk == 'bull') & (F.yr == y)]
        if y == 2020 and len(b) < 20: continue
        ok &= len(b) > 0 and b[v].mean() > 0 and b[v].mean() > u[v].mean()
    print(f"  {v}: PASS {'YES' if ok else 'NO'}")
F.to_pickle('/home/claude/fartpie/xs/s992.pkl')
