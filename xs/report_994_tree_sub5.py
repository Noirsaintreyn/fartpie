"""994 (declared): the tree on sub-$5 names with 1h entries (h1.pkl), exit X1 (4h ladder) + SPY daily bear-flip exit. python -I."""
import sys, json, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M
H = pickle.load(open('/home/claude/data833/h1.pkl', 'rb')); D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl')
r = json.load(open('/home/claude/data986/raw/SPY_1d.json'))['chart']['result'][0]; q = r['indicators']['quote'][0]
SPY = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna()
srg, *_ = M.vec(SPY); srg = pd.Series(srg, index=SPY.index)
def states(B):
    rg, lv, at, fl = M.vec(B); since = np.zeros(len(rg)); last = 0
    for i in range(len(rg)):
        if i > 0 and rg[i] != rg[i - 1]: last = i
        since[i] = i - last
    return rg, lv, at, since
rows = []
for tk, b in H.items():
    if b is None or len(b) < 400: continue
    d = FR.get(tk) if tk in FR else D7.get(tk)
    if d is None or len(d) < 300: continue
    b = b.copy(); b.index = pd.to_datetime(b.index); b.index = b.index.tz_localize(None) if b.index.tz is not None else b.index
    b = b[(b.index.hour * 60 + b.index.minute >= 570) & (b.index.hour * 60 + b.index.minute < 960)].dropna(); b['volume'] = b.volume.fillna(0)
    if len(b) < 400: continue
    d = d.copy(); d.index = pd.to_datetime(d.index).normalize(); d = d[~d.index.duplicated(keep='last')].dropna(subset=['open', 'high', 'low', 'close'])
    if 'volume' not in d: d['volume'] = 0.0
    d['volume'] = d.volume.fillna(0)
    m = b.index.hour * 60 + b.index.minute; k4 = b.index.normalize() + pd.to_timedelta(np.where(m < 810, 570, 810), unit='m')
    B4 = b.groupby(k4).agg(M.AGG); end4 = B4.index + pd.to_timedelta(np.where(B4.index.hour * 60 + B4.index.minute == 570, 240, 150), unit='m')
    W = d.groupby(d.index - pd.to_timedelta(d.index.weekday, unit='D')).agg(M.AGG)
    r1, l1, a1, s1 = states(b); r4, l4, a4, s4 = states(B4); rD, lD, aD, sD = states(d); rW, *_ = states(W)
    c, h, l = b.close.values, b.high.values, b.low.values
    end1 = b.index + pd.to_timedelta(np.minimum(60, 960 - (b.index.hour * 60 + b.index.minute)), unit='m')
    p4 = np.searchsorted(end4.values, end1.values, side='right') - 1                      # last 4h bar complete at each 1h close
    bd = b.index.normalize(); pD = np.searchsorted(d.index.values, bd.values, side='left') - 1   # previous day
    wk = bd - pd.to_timedelta(bd.weekday, unit='D'); pW = np.searchsorted(W.index.values, wk.values, side='left') - 1
    dv = (d.close * d.volume).rolling(20).mean().shift(1); dvv = dv.reindex(bd).values
    _, _, fl1 = M.vec(b)[0], None, M.vec(b)[3]
    for j, sgn in fl1:
        if sgn != 1 or j < 60 or pD[j] < 60 or pW[j] < 30 or p4[j] < 30: continue
        px = c[j]
        if not (0.5 <= px <= 5.0) or not (dvv[j] >= 5e5): continue
        w_, d_, f_ = rW[pW[j]], rD[pD[j]], r4[p4[j]]
        at4 = a4[p4[j]]; dl4 = (px - (l4[p4[j]] - f_ * .35 * at4)) / at4 if at4 > 0 else np.nan; sinceD = np.log1p(sD[pD[j]])
        tierA = (w_ == 1) and (d_ == -1) and (f_ == 1); tierB = (not tierA) and dl4 > .34 and 3.38 < sinceD <= 4.48
        # exit X1: while 4h not bull -> 1h flip-back; once 4h bull (completed) -> first 4h bear flip (at its completion)
        e = None
        for k in range(j + 1, len(c)):
            f4 = r4[p4[k]]
            if f4 == 1:
                if p4[k] > p4[k - 1] and r4[p4[k - 1]] == 1 and False: pass
            if f4 == -1 and r4[p4[k - 1]] == 1 and p4[k] != p4[k - 1]: e = k; break      # 4h flipped bear at this 1h close
            if f4 != 1 and r4[p4[k - 1]] != 1 and r1[k] == -1: e = k; break                # not aligned: 1h flip-back
        if e is None: continue
        # SPY daily bear-flip exit (only if SPY daily was bull at the prior close)
        s0 = srg.index.searchsorted(bd[j]) - 1
        if s0 >= 0 and srg.iat[s0] == 1:
            fb = srg.iloc[s0 + 1:]; fb = fb[(fb.index <= bd[e]) & (fb == -1)]
            if len(fb):
                dd_ = fb.index[0]; kk = np.flatnonzero(bd == dd_)
                if len(kk) and kk[-1] < e: e = kk[-1]
        ret = c[e] / px - 1; pk = h[j + 1:e + 1].max() / px - 1 if e > j else 0
        rows.append(dict(tk=tk, t=b.index[j], yr=b.index[j].year, tier='A' if tierA else ('B' if tierB else '-'), ret=ret, pk=pk, hold=e - j, px=px))
F = pd.DataFrame(rows); F.to_pickle('/home/claude/fartpie/xs/s994.pkl')
lr = lambda x: np.log1p(np.clip(x, -.95, None))
def st(g): return f"n {len(g):5d} ({g.tk.nunique():3d} names) win {(g.ret > 0).mean():4.0%} peak {g.pk.median():+6.1%} log {lr(g.ret).mean():+6.2%} mean {g.ret.mean():+6.1%} big6 {(g.ret <= -.0644).mean():4.0%} big20 {(g.ret <= -.2).mean():4.0%} hold {g.hold.median():3.0f}h"
print(f"994 THE TREE ON SUB-$5 (1h entries, $0.50-$5, $500k/day; exit X1 4h ladder + SPY daily), {F.t.min():%Y-%m-%d} .. {F.t.max():%Y-%m-%d}")
G = {'ALL 1h flips (baseline)': F, 'tier A': F[F.tier == 'A'], 'tier B': F[F.tier == 'B'], 'tier A+B': F[F.tier != '-'], 'not tree': F[F.tier == '-']}
for k, g in G.items(): print(f"  {k:24s} {st(g)}")
print("\n  by year (win / mean log / n):")
ok = {'A': True, 'A+B': True}
for y in sorted(F.yr.unique()):
    base = F[F.yr == y]; line = f"    {y}: baseline {(base.ret > 0).mean():.0%} / {lr(base.ret).mean():+.2%} / {len(base)}"
    for k, g in (('A', F[(F.tier == 'A') & (F.yr == y)]), ('A+B', F[(F.tier != '-') & (F.yr == y)]), ('B', F[(F.tier == 'B') & (F.yr == y)])):
        line += f" | {k} {(g.ret > 0).mean():.0%} / {lr(g.ret).mean():+.2%} / {len(g)}"
        if k in ok: ok[k] &= len(g) > 0 and (g.ret > 0).mean() > (base.ret > 0).mean() and lr(g.ret).mean() > lr(base.ret).mean()
    print(line)
print(f"\nPASS: tier A {'YES' if ok['A'] else 'NO'} | tier A+B {'YES' if ok['A+B'] else 'NO'}")
