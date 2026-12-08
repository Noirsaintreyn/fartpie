"""Report 649: literature tests (declared in IDEOLOGY.md 649)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
P = pd.concat([pd.read_parquet(SP + 'lse_daily_pool.parquet'), pd.read_parquet(SP + 'lse_daily_54.parquet')]); P['ts'] = pd.to_datetime(P.ts); P['ts'] = P.ts.dt.tz_localize(None) if P.ts.dt.tz is not None else P.ts
P = P.drop_duplicates(['symbol', 'ts']).sort_values(['symbol', 'ts']); C = P.pivot(index='ts', columns='symbol', values='close'); C = C[C.index.dayofweek < 5]
MR = C.pct_change().mean(axis=1)  # EW universe daily return
CM = (1 + MR.fillna(0)).cumprod()
rows = []
for tk, q in P.groupby('symbol'):
    q = q.set_index('ts')[['open', 'high', 'low', 'close', 'volume']].dropna(subset=['close'])
    if len(q) < 400 or q.close.iat[-1] < 3: continue
    reg, lv, a, _ = run_state_machine(q[['high', 'low', 'close']]); reg = np.asarray(reg); lv = np.asarray(lv); a = np.asarray(a); op = q.open.values; cl = q.close.values; hi = q.high.values; n = len(q); idx = q.index
    r1 = pd.Series(cl, index=idx).pct_change(); mx21 = r1.rolling(21).max().values; atrp = pd.Series(a / cl, index=idx); atrpct = atrp.rolling(504, min_periods=120).rank(pct=True).values
    vr = (q.volume / q.volume.rolling(20).mean()).values; h60 = pd.Series(hi, index=idx).shift(1).rolling(60).max().values
    for side in (1, -1):
        for i in np.where((reg[1:] == side) & (reg[:-1] != side))[0] + 1:
            if i < 260 or i + 2 >= n: continue
            e = op[i + 1]; x = None; xj = None
            for j in range(i + 1, n):
                if reg[j] != side: x = op[j + 1] if j + 1 < n else None; xj = j + 1; break
            if x is None: continue
            ar = a[i] / cl[i]; mk = CM.get(idx[min(xj, n - 1)], np.nan) / CM.get(idx[i + 1], np.nan) - 1
            L = lv[i]; p = cl[i]; st = 10 ** np.floor(np.log10(p)); d = min(abs(L / (st / 2) - round(L / (st / 2))) * (st / 2), 1e9)
            rows.append(dict(tk=tk, t=idx[i], side=side, px=p, ar=ar, raw=side * (x / e - 1) - 0.0004, ret=(side * (x / e - 1) - 0.0004) / ar, mk=mk, MAX=mx21[i], VOLP=atrpct[i], VR=vr[i], rnd=d / a[i], hi60=abs(L - h60[i]) / a[i] if h60[i] == h60[i] else np.nan, held=xj - i))
E = pd.DataFrame(rows); yr = E.t.dt.year; E['split'] = np.where((yr >= 2019) & (yr <= 2021), 'train', 'test'); E['mon'] = E.t.dt.to_period('M'); E['era'] = np.select([yr <= 2018, yr <= 2021, yr <= 2023], ['18', '19-21', '22-23'], '24-26')
E = E.dropna(subset=['mk']); L_ = E[E.side == 1].copy()
print(f'events long {len(L_)} short {int((E.side==-1).sum())}, names {E.tk.nunique()}')
def tcl(A, B=None):
    A = A.dropna(subset=['v']) if 'v' in A else A
    m1 = A.v.mean(); g = A.groupby('mon').v.apply(lambda s: (s - m1).sum())
    if B is None:
        se = np.sqrt((g ** 2).sum()) / len(A); return m1 / se if se > 0 else np.nan
    m0 = B.v.mean(); g = pd.concat([A.assign(s=1), B.assign(s=-1)]).groupby('mon').apply(lambda x: pd.Series(dict(sa=(x.v[x.s == 1] - m1).sum(), sb=(x.v[x.s == -1] - m0).sum())))
    se = np.sqrt(((g.sa / len(A) - g.sb / len(B)) ** 2).sum()); return (m1 - m0) / se if se > 0 else np.nan
print('\n== A hedge/alpha (LONG flips): beta from train, alpha = raw - beta*mk, in R')
tr = L_[L_.split == 'train']; beta = np.polyfit(tr.mk, tr.raw, 1)[0]; L_['v'] = (L_.raw - beta * L_.mk) / L_.ar
print(f'beta of trade return on EW market over the hold (train) {beta:.2f}')
for sp in ('train', 'test'):
    z = L_[L_.split == sp]; print(f'  {sp}: raw R {z.ret.mean():+.2f}  alpha R {z.v.mean():+.2f} [t {tcl(z):+.1f}] n {len(z)}')
print('  alpha R by era: ' + ' | '.join(f"{e} {L_[L_.era==e].v.mean():+.2f}" for e in ('18', '19-21', '22-23', '24-26')))
# book-level
dd = {}
for _, r in L_.iterrows(): pass
print('\n== B convexity: top vs bottom tercile (train cuts) of entry regime, LONG')
for f in ('VOLP', 'VR'):
    S = L_.dropna(subset=[f]); q = S[S.split == 'train'][f].quantile([1 / 3, 2 / 3]).values; out = []
    for sp in ('train', 'test'):
        z = S[S.split == sp]; A = z[z[f] >= q[1]]; B = z[z[f] <= q[0]]; A = A.assign(v=A.ret); B = B.assign(v=B.ret)
        out.append(f'{sp}: meanR top {A.v.mean():+.2f} bot {B.v.mean():+.2f} diff {A.v.mean()-B.v.mean():+.2f}' + (f' [t {tcl(A, B):+.1f}]' if sp == 'test' else '') + f' | P(R>=3) top {(A.v>=3).mean()*100:.1f}% bot {(B.v>=3).mean()*100:.1f}%')
    print(f'  {f}: ' + ' || '.join(out))
print('\n== C MAX (LONG): top minus bottom tercile of trailing 21d max daily return (hyp: negative)')
for nm, S in (('all', L_), ('px<10', L_[L_.px < 10])):
    S = S.dropna(subset=['MAX']); 
    if len(S) < 150: print(f'  {nm}: n {len(S)} too few'); continue
    q = S[S.split == 'train'].MAX.quantile([1 / 3, 2 / 3]).values; out = []
    for sp in ('train', 'test'):
        z = S[S.split == sp]; A = z[z.MAX >= q[1]].assign(v=lambda d: d.ret); B = z[z.MAX <= q[0]].assign(v=lambda d: d.ret); out.append(f'{sp} {A.v.mean()-B.v.mean():+.2f}' + (f' [t {tcl(A, B):+.1f}]' if sp == 'test' else ''))
    print(f'  {nm} (n {len(S)}): ' + ' | '.join(out) + '   by era diff: ' + ' '.join(f"{e} {(lambda z:(z[z.MAX>=q[1]].ret.mean()-z[z.MAX<=q[0]].ret.mean()))(S[S.era==e]):+.2f}" for e in ('18', '19-21', '22-23', '24-26')))
print('\n== D Osler: near round number (<=0.25 ATR) or near 60d high (<=0.25 ATR) vs not; LONG and SHORT')
for sd, S0 in (('LONG', L_), ('SHORT', E[E.side == -1].copy())):
    for f, lab in (('rnd', 'round#'), ('hi60', '60d high')):
        S = S0.dropna(subset=[f]); S['near'] = S[f] <= 0.25; out = []
        for sp in ('train', 'test'):
            z = S[S.split == sp]; A = z[z.near].assign(v=lambda d: d.ret); B = z[~z.near].assign(v=lambda d: d.ret)
            out.append(f'{sp}: near {A.v.mean():+.2f} (n {len(A)}, {len(A)/len(z)*100:.0f}%) far {B.v.mean():+.2f} diff {A.v.mean()-B.v.mean():+.2f}' + (f' [t {tcl(A, B):+.1f}]' if len(A) > 30 and len(B) > 30 and sp == 'test' else ''))
        print(f'  {sd} {lab}: ' + ' || '.join(out))
E.to_pickle(SP + 'e649.pkl')
# ---- E Gao on NQ
print('\n== E Gao intraday on NQ 5m (points): first half-hour (prior close->10:00) vs last half-hour (15:30->16:00)')
n = pd.read_parquet('/home/claude/nqdrive/nq5_drive_et.parquet'); n['dt'] = pd.to_datetime(n.dt); n = n.set_index('dt'); n = n[(n.index.time >= pd.Timestamp('09:30').time()) & (n.index.time <= pd.Timestamp('16:00').time())]
rows = []
prev = None
for d, g in n.groupby(n.index.date):
    if g.index[0].time() != pd.Timestamp('09:30').time(): continue
    try: o930 = g.open.iloc[0]; c1000 = g.loc[g.index.time == pd.Timestamp('09:55').time(), 'close'].iloc[0]; o1530 = g.loc[g.index.time == pd.Timestamp('15:30').time(), 'open'].iloc[0]; cl = g.close.iloc[-1]
    except Exception: continue
    rows.append(dict(d=pd.Timestamp(d), o=o930, c1000=c1000, o1530=o1530, cl=cl, rng=(g.high.max() - g.low.min())))
G = pd.DataFrame(rows).set_index('d'); G['prev'] = G.cl.shift(1); G['first'] = (G.c1000 - G.prev); G['first_id'] = G.c1000 - G.o; G['last'] = G.cl - G.o1530; G = G.dropna(); G = G[(G.first.abs() < 600)]
G['yr'] = G.index.year; G['split'] = np.where((G.yr >= 2019) & (G.yr <= 2021), 'train', 'test'); G['vol'] = G.rng.rolling(20).mean().shift(1); G['mon'] = G.index.to_period('M')
def reg(z, x):
    b = np.polyfit(z[x], z['last'], 1)[0]; res = z['last'] - np.polyval(np.polyfit(z[x], z['last'], 1), z[x]); gm = (z[x] - z[x].mean()) * res; gg = gm.groupby(z.mon).sum(); se = np.sqrt((gg ** 2).sum()) / ((z[x] - z[x].mean()) ** 2).sum(); return b, b / se, np.corrcoef(z[x], z['last'])[0, 1]
for x in ('first', 'first_id'):
    for sp in ('train', 'test'):
        z = G[G.split == sp]; b, t, r = reg(z, x); print(f'  {x:8s} {sp}: n {len(z)} slope {b:+.3f} pts/pt corr {r:+.3f} [t {t:+.1f}]')
z = G[G.split == 'test'].dropna(subset=['vol']); hv = z[z.vol >= G[G.split == 'train'].vol.quantile(2 / 3)]; lvv = z[z.vol <= G[G.split == 'train'].vol.quantile(1 / 3)]
for nm, zz in (('high-vol', hv), ('low-vol', lvv)): b, t, r = reg(zz, 'first'); print(f'  test {nm}: n {len(zz)} slope {b:+.3f} corr {r:+.3f} [t {t:+.1f}]')
print('  by year corr(first,last): ' + ' '.join(f"{y} {np.corrcoef(g['first'], g['last'])[0,1]:+.2f}" for y, g in G.groupby('yr')))
# ---- F OFI on MNQ
print('\n== F order-flow imbalance on MNQ 1m (Dec 2024-Nov 2025)')
m = pd.read_parquet('/mnt/user-data/uploads/fartpie/mnq_orderflow_1min.parquet'); m['datetime'] = pd.to_datetime(m.datetime); m = m.sort_values('datetime').set_index('datetime'); m['ret'] = m.last_price.diff(); m['of'] = m.buy_vol - m.sell_vol; m['depth'] = m.mean_bid_sz + m.mean_ask_sz
m = m[(m.ret.abs() < 100)].dropna(subset=['ret', 'of', 'depth']); m['ofn'] = m.of / m.depth; m['fut5'] = m.last_price.shift(-5) - m.last_price; m['mon'] = m.index.to_period('M')
H = m.index < m.index[len(m) // 2]
for nm, z in (('H1', m[H]), ('H2', m[~H])):
    b = np.polyfit(z.of, z.ret, 1)[0]; r2 = np.corrcoef(z.of, z.ret)[0, 1] ** 2; r2n = np.corrcoef(z.ofn, z.ret)[0, 1] ** 2; zz = z.dropna(subset=['fut5']); lead = np.corrcoef(zz.of, zz.fut5)[0, 1]; print(f'  {nm}: contemp R2 raw OFI {r2:.3f}, OFI/depth {r2n:.3f}; corr(OFI, next-5m move) {lead:+.3f}')
q = m.depth.quantile([1 / 3, 2 / 3]).values; out = []
for nm, z in (('thin', m[m.depth <= q[0]]), ('mid', m[(m.depth > q[0]) & (m.depth <= q[1])]), ('deep', m[m.depth > q[1]])): out.append(f'{nm}: slope {np.polyfit(z.of, z.ret, 1)[0]*100:.2f} ticks-pts per 100 contracts')
print('  slope by depth tercile (hyp: falls with depth): ' + ' | '.join(out))
print('\nG insiders: not testable here (no Form 4 data).')
