"""Report 652 (declared in IDEOLOGY.md 652)."""
import sys, numpy as np, pandas as pd, pywt, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
P = pd.concat([pd.read_parquet(SP + 'lse_daily_pool.parquet'), pd.read_parquet(SP + 'lse_daily_54.parquet')]); P['ts'] = pd.to_datetime(P.ts); P['ts'] = P.ts.dt.tz_localize(None) if P.ts.dt.tz is not None else P.ts
P = P.drop_duplicates(['symbol', 'ts']).sort_values(['symbol', 'ts']); P = P[P.ts.dt.dayofweek < 5]
C = P.pivot(index='ts', columns='symbol', values='close'); O = P.pivot(index='ts', columns='symbol', values='open')
MRET = C.pct_change().mean(axis=1); MON = np.log(O / C.shift(1)).mean(axis=1); MID = np.log(C / O).mean(axis=1)
G = pd.read_parquet(SP + 'greeks_daily.parquet'); G['d'] = pd.to_datetime(G.d); G = G.set_index(['tk', 'd']).sort_index()
def wz(x, lev, win):
    if len(x) < win: return np.nan
    w = x[-win:]; co = pywt.wavedec(w, 'db4', level=lev, mode='symmetric'); co = [co[0]] + [np.zeros_like(d) for d in co[1:]]; ap = pywt.waverec(co, 'db4', mode='symmetric')[:win]
    r = w - ap; s = r[:-1].std(); return (w[-1] - ap[-1]) / s if s > 0 else np.nan
rows = []; days = []
for tk, q in P.groupby('symbol'):
    q = q.set_index('ts')[['open', 'high', 'low', 'close']].dropna(subset=['close'])
    if len(q) < 400 or q.close.iat[-1] < 3: continue
    reg, lv, a, _ = run_state_machine(q[['high', 'low', 'close']]); reg = np.asarray(reg); a = np.asarray(a); op = q.open.values; cl = q.close.values; n = len(q); idx = q.index; lx = np.log(cl)
    r1 = pd.Series(cl, index=idx).pct_change(); mk = MRET.reindex(idx)
    beta = (r1.rolling(252).cov(mk) / mk.rolling(252).var()).values; rv21 = (r1.rolling(21).std() * np.sqrt(252)).values
    up = (r1 > 0).astype(float).rolling(231).mean().shift(21).values; dn = (r1 < 0).astype(float).rolling(231).mean().shift(21).values
    gk = G.loc[tk] if tk in G.index.get_level_values(0) else None
    if gk is not None: grank = gk.gamma_net.rolling(252, min_periods=60).rank(pct=True)
    for side in (1, -1):
        for i in np.where((reg[1:] == side) & (reg[:-1] != side))[0] + 1:
            if i < 260 or i + 2 >= n: continue
            e = i + 1; x = None
            for j in range(i + 1, n):
                if reg[j] != side: x = j + 1 if j + 1 < n else None; break
            if x is None: continue
            ar = a[i] / cl[i]; ret = (side * (op[x] / op[e] - 1) - 0.0004) / ar
            on = np.log(op[e + 1:x + 1] / cl[e:x]).sum(); intra = np.log(cl[e:x] / op[e:x]).sum()
            mon = MON.reindex(idx[e + 1:x + 1]).sum(); mid = MID.reindex(idx[e:x]).sum()
            d = dict(tk=tk, t=idx[i], side=side, ret=ret, ON=side * on / ar, ID=side * intra / ar, ONx=side * (on - mon) / ar, IDx=side * (intra - mid) / ar,
                     CONT=side * (up[i] - dn[i]), BETA=beta[i], WZ16=wz(lx[:i + 1], 4, 128), WZ64=wz(lx[:i + 1], 6, 256))
            if gk is not None and idx[i] in gk.index:
                g = gk.loc[idx[i]]; d.update(SKEW=g['skew'], VRP=g['atm_iv'] - rv21[i], GRANK=grank.get(idx[i], np.nan))
            rows.append(d)
            if side == 1:
                for k in range(e, x):
                    days.append((idx[k], (cl[k] / (op[k] if k == e else cl[k - 1]) - 1) / ar))
E = pd.DataFrame(rows); yr = E.t.dt.year; E['split'] = np.where((yr >= 2019) & (yr <= 2021), 'train', 'test'); E['mon'] = E.t.dt.to_period('M'); E['era'] = np.select([yr <= 2018, yr <= 2021, yr <= 2023], ['18', '19-21', '22-23'], '24-26')
E.to_pickle(SP + 'e652.pkl'); print(f'events {len(E)} (long {int((E.side==1).sum())}); with options {int(E.SKEW.notna().sum())}')
def t1(z, c):
    m = z[c].mean(); g = z.groupby('mon')[c].apply(lambda s: (s - m).sum()); se = np.sqrt((g ** 2).sum()) / len(z); return m / se if se > 0 else np.nan
def tcl(A, B):
    m1, m0 = A.ret.mean(), B.ret.mean(); g = pd.concat([A.assign(s=1), B.assign(s=-1)]).groupby('mon').apply(lambda x: pd.Series(dict(sa=(x.ret[x.s == 1] - m1).sum(), sb=(x.ret[x.s == -1] - m0).sum())))
    se = np.sqrt(((g.sa / len(A) - g.sb / len(B)) ** 2).sum()); return (m1 - m0) / se if se > 0 else np.nan
print('\n== A overnight vs intraday legs of flip P&L (R per trade): train | test [t]')
for nm, sd in (('LONG', 1), ('SHORT', -1)):
    for c in ('ON', 'ID', 'ONx', 'IDx'):
        out = [f"{sp} {E[(E.side==sd)&(E.split==sp)][c].mean():+.2f}" + (f" [t {t1(E[(E.side==sd)&(E.split==sp)], c):+.1f}]") for sp in ('train', 'test')]
        print(f'  {nm} {c:4s}: ' + ' | '.join(out) + '   era ' + ' '.join(f"{e} {E[(E.side==sd)&(E.era==e)][c].mean():+.2f}" for e in ('18', '19-21', '22-23', '24-26')))
def tert(f, sg, label):
    for nm, sd in (('LONG', 1), ('SHORT', -1)):
        S = E[E.side == sd].dropna(subset=[f]).copy(); S['sc'] = S[f] * sg(sd)
        if len(S[S.split == 'train']) < 60: print(f'  {label} {nm}: n too small'); continue
        q = S[S.split == 'train'].sc.quantile([1 / 3, 2 / 3]).values; out = []
        for sp in ('train', 'test'):
            z = S[S.split == sp]; A = z[z.sc >= q[1]]; B = z[z.sc <= q[0]]; out.append(f'{sp} {A.ret.mean()-B.ret.mean():+.2f}' + (f' [t {tcl(A, B):+.1f}]' if sp == 'test' else ''))
        ers = ' '.join(f"{e} {(lambda z: z[z.sc>=q[1]].ret.mean()-z[z.sc<=q[0]].ret.mean())(S[S.era==e]):+.2f}" for e in ('18', '19-21', '22-23', '24-26'))
        print(f'  {label:6s} {nm}: ' + ' | '.join(out) + f'   n {len(S)}   era {ers}')
print('\n== B-D, F top minus bottom tercile of hypothesised-better score, mean R: train | test [t]')
tert('CONT', lambda s: 1, 'FROG')          # CONT already side-signed
tert('BETA', lambda s: -s, 'BAB')
tert('SKEW', lambda s: -s, 'SKEW'); tert('VRP', lambda s: s, 'VRP'); tert('GRANK', lambda s: -1, 'GAMMA')
tert('WZ16', lambda s: -s, 'WZ16'); tert('WZ64', lambda s: -s, 'WZ64')
print('  wavelet raw terciles (test, LONG) low/mid/high z mean R: ' + ' || '.join(f"{f}: " + ' '.join(f"{(lambda z: z.ret.mean())(S):+.2f}" for S in (lambda S, q: (S[S[f] <= q[0]], S[(S[f] > q[0]) & (S[f] < q[1])], S[S[f] >= q[1]]))(E[(E.side == 1) & (E.split == 'test')], E[(E.side == 1) & (E.split == 'train')][f].quantile([1 / 3, 2 / 3]).values)) for f in ('WZ16', 'WZ64')))
print('\n== E FOMC decision days: long-flip book daily R per open position vs other days, and EW universe')
m = pd.read_parquet('/mnt/user-data/attachments/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/31250181-US.FOMC_Minutes_macro_release_2015-01-07_2026-12-30.parquet')
dec = pd.DatetimeIndex(m.released_at.dt.tz_convert('America/New_York').dt.tz_localize(None).dt.normalize()) - pd.Timedelta(days=21); dec = set(dec[(dec >= '2017-06-01')])
D = pd.DataFrame(days, columns=['d', 'r']); D['fomc'] = D.d.isin(dec); D['yr'] = D.d.dt.year; D['split'] = np.where((D.yr >= 2019) & (D.yr <= 2021), 'train', 'test'); D['mon'] = D.d.dt.to_period('M')
B = D.groupby('d').agg(r=('r', 'mean'), fomc=('fomc', 'first'), split=('split', 'first')); B['mk'] = MRET.reindex(B.index).values
for sp in ('train', 'test'):
    z = B[B.split == sp]; f = z[z.fomc]; o = z[~z.fomc]
    tt = (f.r.mean() - o.r.mean()) / np.sqrt(f.r.var() / len(f) + o.r.var() / len(o))
    print(f'  {sp}: FOMC days n {len(f)} book {f.r.mean():+.3f}R/pos vs other {o.r.mean():+.3f} [t {tt:+.1f}] | EW market FOMC {f.mk.mean()*100:+.2f}% vs other {o.mk.mean()*100:+.2f}%')
# ---------------- NQ 15m wavelet
print('\n== F2 NQ RTH 15m vector flips: wavelet exhaustion (points per trade)')
n5 = pd.read_parquet('/home/claude/nqdrive/nq5_drive_et.parquet'); n5['dt'] = pd.to_datetime(n5.dt); n5 = n5.set_index('dt'); n5 = n5[(n5.index.time >= pd.Timestamp('09:30').time()) & (n5.index.time < pd.Timestamp('16:00').time())]
b = n5.resample('15min', label='left', closed='left', origin='start_day', offset='30min').agg(dict(open='first', high='max', low='min', close='last')).dropna()
b = b[(b.index.time >= pd.Timestamp('09:30').time()) & (b.index.time < pd.Timestamp('16:00').time())]
reg, lv, a, _ = run_state_machine(b[['high', 'low', 'close']]); reg = np.asarray(reg); a = np.asarray(a); op = b.open.values; cl = b.close.values; idx = b.index; lx = np.log(cl); nn = len(b)
dd = pd.Series(idx.date, index=idx); first = ~pd.Series(idx.date).duplicated().values
gap = np.r_[0, op[1:] / cl[:-1] - 1]; roll = first & (np.abs(gap) > 0.015) & np.isin(idx.month, [3, 6, 9, 12]) & (idx.day >= 7) & (idx.day <= 21)
rr = []
for side in (1, -1):
    for i in np.where((reg[1:] == side) & (reg[:-1] != side))[0] + 1:
        if i < 300 or i + 2 >= nn: continue
        x = None
        for j in range(i + 1, nn):
            if reg[j] != side: x = j + 1 if j + 1 < nn else None; break
        if x is None or roll[i + 1:x + 1].any(): continue
        rr.append(dict(t=idx[i], side=side, pts=side * (op[x] - op[i + 1]), ret=side * (op[x] - op[i + 1]) / a[i], WZ16=wz(lx[:i + 1], 4, 128), WZ64=wz(lx[:i + 1], 6, 256)))
N = pd.DataFrame(rr); yr = N.t.dt.year; N['split'] = np.where((yr >= 2019) & (yr <= 2021), 'train', 'test'); N['mon'] = N.t.dt.to_period('M'); N['era'] = np.select([yr <= 2018, yr <= 2021, yr <= 2023], ['18', '19-21', '22-23'], '24-26')
print(f'  NQ 15m flips {len(N)} (long {int((N.side==1).sum())}); mean pts long {N[N.side==1].pts.mean():+.1f} short {N[N.side==-1].pts.mean():+.1f}')
for f in ('WZ16', 'WZ64'):
    for nm, sd in (('LONG', 1), ('SHORT', -1)):
        S = N[N.side == sd].dropna(subset=[f]).copy(); S['sc'] = -S[f] * sd; q = S[S.split == 'train'].sc.quantile([1 / 3, 2 / 3]).values; out = []
        for sp in ('train', 'test'):
            z = S[S.split == sp]; A = z[z.sc >= q[1]]; Bq = z[z.sc <= q[0]]; out.append(f'{sp} R {A.ret.mean()-Bq.ret.mean():+.2f} pts {A.pts.mean()-Bq.pts.mean():+.1f}' + (f' [t {tcl(A, Bq):+.1f}]' if sp == 'test' else ''))
        ers = ' '.join(f"{e} {(lambda z: z[z.sc>=q[1]].pts.mean()-z[z.sc<=q[0]].pts.mean())(S[S.era==e]):+.1f}" for e in ('18', '19-21', '22-23', '24-26'))
        print(f'  {f} {nm}: ' + ' | '.join(out) + f'   era pts {ers}')
N.to_pickle(SP + 'n652.pkl')
