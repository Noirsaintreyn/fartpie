"""844: the breakout checklist stacked behind the intraday expected-move flips (IDEOLOGY 844)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
D6 = pd.read_pickle(S + 'daily660.pkl'); D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl')
E = pd.read_pickle(S + 'earn690.pkl')
def dnorm(z):
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].dropna(); z.index = pd.to_datetime(z.index)
    if getattr(z.index, 'tz', None) is not None: z.index = z.index.tz_localize(None)
    return z.sort_index()
SPY, IWM = dnorm(D6['SPY']), dnorm(D6['IWM'])
spy_bull = pd.Series(np.asarray(EM.run_state_machine(SPY[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(SPY))))[0]) == 1, index=SPY.index)
PRED = {}
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    L, P = pickle.load(open(f'/home/claude/data833/r837_{book}_{tf}.pkl', 'rb')); L = L.assign(P=P['R12']).dropna(subset=['P'])
    for r in L[['tk', 't', 'P']].itertuples(): PRED[(book, tf, r.tk, pd.Timestamp(r.t))] = r.P
def daily_tells(z, bench, tk):
    c, h, l = z.close, z.high, z.low; pc = c.shift(); tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    s50, s150, s200 = c.rolling(50).mean(), c.rolling(150).mean(), c.rolling(200).mean(); hi52, lo52 = h.rolling(252).max(), l.rolling(252).min()
    atrp = tr.ewm(alpha=1 / 14, adjust=False).mean() / c
    T = pd.DataFrame(index=z.index)
    T['T1'] = (c > s50) & (s50 > s150) & (s150 > s200) & (s200 > s200.shift(20)) & (c >= .75 * hi52) & (c >= 1.3 * lo52)
    T['T2'] = (c / c.shift(63) - 1) >= atrp * np.sqrt(63)
    b = bench.close.reindex(z.index).ffill(); T['T3'] = (c / c.shift(20)) > (b / b.shift(20))
    T['T4'] = (tr.rolling(5).mean() / tr.rolling(50).mean()).shift(5) < .8
    T['T8'] = spy_bull.reindex(z.index).ffill().fillna(False)
    e = E[E.tk == tk]; T['T7'] = False
    if len(e):
        acc = pd.to_datetime(e.acc, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
        rx = [d.normalize() if d.hour < 16 else d.normalize() + pd.Timedelta(days=1) for d in acc]
        up = set()
        for d in rx:
            k = z.index.searchsorted(d, 'left')
            if 0 < k < len(z) and z.open.iat[k] > z.close.iat[k - 1]: up.add(k)
        flag = np.zeros(len(z), bool)
        for k in up: flag[k:k + 5] = True
        T['T7'] = flag
    return T.fillna(False)
def sim(book, tf, tk, q, z, bench):
    reg = np.asarray(EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q))))[0])
    o, h, l, c, v = (q[k].values.astype(float) for k in ('open', 'high', 'low', 'close', 'volume')); pc = np.r_[np.nan, c[:-1]]
    ia = pd.Series(np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)).ewm(alpha=1 / 14, adjust=False).mean().values
    day = q.index.normalize(); first = np.r_[True, day[1:] != day[:-1]]; n = int(round(pd.Series(1, index=q.index).groupby(day).sum().median()))
    DT = daily_tells(z, bench, tk); di = DT.index; out = []
    for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
        p = PRED.get((book, tf, tk, q.index[i]))
        if p is None or i < n + 2: continue
        nx = np.where(reg[i + 1:] != 1)[0]
        if not len(nx): continue
        j = i + 1 + nx[0]; k0 = i - n; push = c[i] - c[k0]
        gaps = sum(o[k] - c[k - 1] for k in range(k0 + 1, i + 1) if first[k])
        t5 = bool(push > 0 and gaps >= .5 * push); t6 = bool(v[k0 + 1:i + 1].sum() >= 1.5 * v[max(0, k0 - n + 1):k0 + 1].sum())
        dk = di.searchsorted(q.index[i].normalize(), 'left') - 1
        if dk < 0: continue
        tl = DT.iloc[dk].to_dict(); tl.update(T5=t5, T6=t6)
        hit = np.where(c[i + 1:j] >= c[i] + .5 * ia[i])[0]; k2 = i + 1 + hit[0] if len(hit) else None
        out.append(dict(book=book, tf=tf, tk=tk, t=q.index[i], P=p, fc=np.expm1(p), run=h[i + 1:j + 1].max() / c[i] - 1, FLIP=c[j] / c[i] - 1, C2=(c[j] / c[k2] - 1) if k2 is not None else np.nan, **{k: bool(v_) for k, v_ in tl.items()}))
    return out
rows = []
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk not in D6: continue
    x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]; z = dnorm(D6[tk])
    for tf in ('15m', '1h'): rows += sim('lc', tf, tk, EM.resample(b, tf, 'pre'), z, SPY)
H = pickle.load(open('/home/claude/data833/h1.pkl', 'rb')); ALL = {**D7, **FR}
for tk, b in H.items():
    if b is None or len(b) < 200 or tk not in ALL: continue
    b = b.copy(); b.index = pd.to_datetime(b.index); b.index = b.index.tz_localize(None) if b.index.tz is not None else b.index; z = dnorm(ALL[tk])
    for tf in ('1h', '4h'): rows += sim('sc', tf, tk, EM.resample(b, tf, 'rth'), z, IWM)
A = pd.DataFrame(rows); TL = ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8']; A['SCORE'] = A[TL].sum(axis=1); A.to_pickle('/home/claude/data833/r844.pkl')
NAMES = {'T1': 'trend template', 'T2': 'prior momentum', 'T3': 'relative strength', 'T4': 'contraction (VCP)', 'T5': 'gap-built push', 'T6': 'push volume', 'T7': 'earnings gap-up', 'T8': 'SPY vector bull'}
for (book, tf), Z in A.groupby(['book', 'tf']):
    cost = .0002 if book == 'lc' else .002; Z = Z.copy()
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['q'] = Z.groupby('era').P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1); T = Z[Z.q == 5].copy(); T['NOJUMP'] = T.run < .5 * T.fc
    print(f"\n{book} {tf} top fifth: {len(T):,} | score distribution {T.SCORE.value_counts(normalize=True).sort_index().round(2).to_dict()}")
    for k, nm in NAMES.items():
        a, b_ = T[T[k]], T[~T[k]]
        if len(a) < 20: print(f"   {nm:18s} n {len(a)}"); continue
        print(f"   {nm:18s} on {T[k].mean():4.0%} | no-jump {a.NOJUMP.mean():.0%} vs {b_.NOJUMP.mean():.0%} | flip entry {(a.FLIP - cost).mean():+.2%} vs {(b_.FLIP - cost).mean():+.2%}")
    st = T.SCORE >= 4; tot0 = (T.FLIP - cost).sum()
    print(f"   STACK (>=4) on {st.mean():.0%} | no-jump {T[st].NOJUMP.mean():.0%} vs {T[~st].NOJUMP.mean():.0%}")
    for nm, sel, col in (('flip entry', slice(None), 'FLIP'), ('C2', slice(None), 'C2'), ('STACK at flip', st, 'FLIP'), ('STACK + C2', st, 'C2')):
        G = T[sel]; r = (G[col] - cost).dropna(); er = {e: (g[col] - cost).dropna().mean() for e, g in G.groupby('era')}
        print(f"   {nm:14s} trades {r.size / len(T):4.0%} | mean {r.mean():+.2%} | win {(r > 0).mean():.0%} | total {r.sum() / tot0:5.0%} | eras {' '.join(f'{e} {v:+.2%}' for e, v in er.items())}")
