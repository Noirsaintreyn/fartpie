"""841: where does the expected-move top fifth lose? (IDEOLOGY 841)"""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'; D6 = pd.read_pickle(S + 'daily660.pkl')
PRED = {}
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    L, P = pickle.load(open(f'/home/claude/data833/r837_{book}_{tf}.pkl', 'rb')); L = L.assign(P=P['R12']).dropna(subset=['P'])
    for r in L[['tk', 't', 'P']].itertuples(): PRED[(book, tf, r.tk, pd.Timestamp(r.t))] = r.P
spy = D6['SPY'].rename(columns=str.lower); spy.index = pd.to_datetime(spy.index); spy = spy.sort_index(); s50 = (spy.close > spy.close.rolling(50).mean())
vx = pd.read_pickle('/home/claude/data833/vix836.pkl')['^VIX']; vx.index = pd.to_datetime(vx.index); vrel = vx > vx.rolling(20).mean()
def prior(series, t):
    k = series.index.searchsorted(t.normalize(), 'left') - 1; return bool(series.iloc[k]) if k >= 0 else None
def sim(book, tf, tk, q):
    reg, lv, atr, _ = EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q)))); reg, lv, atr = np.asarray(reg), np.asarray(lv, float), np.asarray(atr, float)
    h, c = q.high.values.astype(float), q.close.values.astype(float); out = []
    for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
        p = PRED.get((book, tf, tk, q.index[i]))
        if p is None: continue
        nx = np.where(reg[i + 1:] != 1)[0]
        if not len(nx): continue
        j = i + 1 + nx[0]; e = c[i]; pk = i + 1 + int(np.argmax(h[i + 1:j + 1])); stop = lv[i] - 0.35 * atr[i]
        out.append(dict(book=book, tf=tf, tk=tk, t=q.index[i], P=p, fc=np.expm1(p), run=h[pk] / e - 1, ret=c[j] / e - 1, risk=(e - stop) / e, to_peak=pk - i, peak_to_exit=j - pk,
                        spy50=prior(s50, q.index[i]), vixup=prior(vrel, q.index[i])))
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
A = pd.DataFrame(rows); A.to_pickle('/home/claude/data833/r841.pkl')
for (book, tf), Z in A.groupby(['book', 'tf']):
    cost = .0002 if book == 'lc' else .002; Z = Z.copy(); Z['net'] = Z.ret - cost
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['q'] = Z.groupby('era').P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1); T = Z[Z.q == 5].copy()
    T['cat'] = np.select([T.net > 0, T.run < .5 * T.fc, T.run >= T.fc], ['WINNER', 'NO JUMP', 'JUMP THEN GIVEBACK'], 'PARTIAL')
    print(f"\n{book} {tf} top fifth: {len(T):,} trades, mean {T.net.mean():+.2%} | median forecast {T.fc.median():.1%} | median initial risk {T.risk.median():.1%} ({(T.risk / T.fc).median():.2f}x the forecast)")
    for cat in ('WINNER', 'NO JUMP', 'PARTIAL', 'JUMP THEN GIVEBACK'):
        g = T[T.cat == cat]
        if not len(g): continue
        print(f"   {cat:19s} {len(g) / len(T):4.0%} | P&L share {g.net.sum() / abs(T.net).sum():+.0%} | mean {g.net.mean():+.2%} | run {g.run.median():.1%} vs forecast {g.fc.median():.1%} | risk {g.risk.median():.1%}"
              f" | bars to peak {g.to_peak.median():.0f}, peak to exit {g.peak_to_exit.median():.0f} | gave back {(g.run - g.ret).median():.1%} from the peak")
    for nm, col in (('SPY > 50d', 'spy50'), ('VIX > its 20d avg', 'vixup')):
        x = T.dropna(subset=[col])
        print(f"   regime {nm:18s} " + ' | '.join(f"{'yes' if v else 'no '}: n {len(g)}, mean {g.net.mean():+.2%}, win {(g.net > 0).mean():.0%}, gave back after the jump {(g.cat == 'JUMP THEN GIVEBACK').mean():.0%}, no jump {(g.cat == 'NO JUMP').mean():.0%}" for v, g in x.groupby(col)))
