"""843: structure confirmations (Wyckoff LPS, range break, session false move, sweep-reclaim, spring+SOS) vs the +0.5 ATR close (IDEOLOGY 843)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
PRED = {}
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    L, P = pickle.load(open(f'/home/claude/data833/r837_{book}_{tf}.pkl', 'rb')); L = L.assign(P=P['R12']).dropna(subset=['P'])
    for r in L[['tk', 't', 'P']].itertuples(): PRED[(book, tf, r.tk, pd.Timestamp(r.t))] = r.P
NAMES = ['FLIP', 'C2', 'W-LPS', 'RANGE BREAK', 'SESSION FALSE MOVE', 'SWEEP-RECLAIM', 'SPRING+SOS', 'SESSION FALSE MOVE+C2', 'SWEEP-RECLAIM+C2', 'SPRING+SOS+C2']
def sim(book, tf, tk, q):
    reg = np.asarray(EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q))))[0])
    o, h, l, c, v = (q[k].values.astype(float) for k in ('open', 'high', 'low', 'close', 'volume')); pc = np.r_[np.nan, c[:-1]]
    ia = pd.Series(np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)).ewm(alpha=1 / 14, adjust=False).mean().values; vm = pd.Series(v).rolling(20).median().shift(1).values
    day = q.index.normalize(); wk = q.index.to_period('W-FRI')
    dh = pd.Series(h).groupby(day).transform('max').values; dl = pd.Series(l).groupby(day).transform('min').values
    D = pd.DataFrame(dict(h=h, l=l), index=q.index).groupby(day).agg(h=('h', 'max'), l=('l', 'min')); W = pd.DataFrame(dict(h=h, l=l), index=q.index).groupby(wk).agg(h=('h', 'max'), l=('l', 'min'))
    pdh = pd.Series(day).map(D.h.shift(1)).values; pdl = pd.Series(day).map(D.l.shift(1)).values; pwh = pd.Series(wk).map(W.h.shift(1)).values; pwl = pd.Series(wk).map(W.l.shift(1)).values
    dopen = pd.Series(o).groupby(day).transform('first').values; dlow_sofar = pd.Series(l).groupby(day).cummin().values
    lo20 = pd.Series(l).rolling(20).min().shift(1).values; out = []
    for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
        p = PRED.get((book, tf, tk, q.index[i]))
        if p is None or i < 45: continue
        nx = np.where(reg[i + 1:] != 1)[0]
        if not len(nx): continue
        j = i + 1 + nx[0]; ent = {}
        def c2(start=i):
            hit = np.where(c[i + 1:j] >= c[i] + .5 * ia[i])[0]; return i + 1 + hit[0] if len(hit) else None
        ent['FLIP'] = i; ent['C2'] = c2()
        k_ = None; pull = False; hh = h[i]                                                  # Wyckoff LPS
        for k in range(i + 1, j):
            if l[k] <= l[i]: break
            if pull and c[k] > hh: k_ = k; break
            if c[k] < c[k - 1]: pull = True
            hh = max(hh, h[k])
        ent['W-LPS'] = k_
        lvl = pwh[i] if tf == '4h' else pdh[i]                                                 # higher-timeframe range break
        if lvl == lvl:
            if c[i] > lvl: ent['RANGE BREAK'] = i
            else: hit = np.where(c[i + 1:j] > lvl)[0]; ent['RANGE BREAK'] = i + 1 + hit[0] if len(hit) else None
        else: ent['RANGE BREAK'] = None
        fm = dlow_sofar[i] < dopen[i] and c[i] > dopen[i]                                     # session false move
        bs = i - 1
        while bs > 0 and reg[bs] == -1: bs -= 1
        legl = l[bs + 1:i].min() if i - 1 > bs else l[i]; ref = pwl[i] if tf == '4h' else pdl[i]
        sr = ref == ref and legl < ref and c[i] > ref                                          # sweep and reclaim
        spr = any(l[k] < lo20[k] and c[k] > lo20[k] for k in range(i - 20, i) if lo20[k] == lo20[k]) and (h[i] - l[i]) >= 1.2 * ia[i] and vm[i] > 0 and v[i] >= 1.5 * vm[i]
        for nm, ok in (('SESSION FALSE MOVE', fm), ('SWEEP-RECLAIM', sr), ('SPRING+SOS', spr)):
            ent[nm] = i if ok else None; ent[nm + '+C2'] = ent['C2'] if ok else None
        row = dict(book=book, tf=tf, tk=tk, t=q.index[i], P=p)
        for nm in NAMES:
            k = ent[nm]; row[nm] = (c[j] / c[k] - 1) if k is not None else np.nan
        out.append(row)
    return out
rows = []
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]
    for tf in ('15m', '1h'): rows += sim('lc', tf, tk, EM.resample(b, tf, 'pre'))
H = pickle.load(open('/home/claude/data833/h1.pkl', 'rb'))
for tk, b in H.items():
    if b is None or len(b) < 200: continue
    b = b.copy(); b.index = pd.to_datetime(b.index); b.index = b.index.tz_localize(None) if b.index.tz is not None else b.index
    for tf in ('1h', '4h'): rows += sim('sc', tf, tk, EM.resample(b, tf, 'rth'))
A = pd.DataFrame(rows); A.to_pickle('/home/claude/data833/r843.pkl')
for (book, tf), Z in A.groupby(['book', 'tf']):
    cost = .0002 if book == 'lc' else .002; Z = Z.copy()
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['q'] = Z.groupby('era').P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
    for grp, G in (('TOP FIFTH', Z[Z.q == 5]), ('all flips', Z)):
        print(f"\n{book} {tf} {grp}: {len(G):,} flips")
        b0 = {e: (g.C2 - cost).dropna().mean() for e, g in G.groupby('era')}; tot0 = (G.FLIP - cost).sum()
        for nm in NAMES:
            r = (G[nm] - cost).dropna()
            if not r.size: continue
            er = {e: (g[nm] - cost).dropna().mean() for e, g in G.groupby('era')}; nb = sum(er[e] > b0[e] for e in er if er[e] == er[e])
            print(f"   {nm:22s} taken {r.size / len(G):4.0%} | mean {r.mean():+.2%} | win {(r > 0).mean():.0%} | total {r.sum() / tot0:5.0%} of flip entry"
                  f" | eras {' '.join(f'{e} {v:+.2%}' for e, v in er.items())}" + ('' if nm in ('FLIP', 'C2') else f" | beats C2 in {nb}/{len(er)}"))
