"""805: daily vector engine on point-in-time S&P 500 members since 2000 (no options ratio). Declared in IDEOLOGY.md before results."""
import sys, pickle, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
N_DEF, BRK, COST = 6, .08, .001
D = pickle.load(open('/home/claude/data805/px805.pkl', 'rb'))
M = pd.read_csv('/home/claude/data805/src/sp500/S&P 500 Historical Components & Changes (Updated).csv'); M['date'] = pd.to_datetime(M.date); M = M.sort_values('date')
spy = D['SPY'].close; cal = spy.index[spy.index >= '2000-01-03']
# membership per calendar day
mdates = M.date.values; msets = [set(x.split(',')) for x in M.tickers]
mem_ix = np.searchsorted(mdates, cal.values, 'right') - 1
names = sorted(t for t, v in D.items() if v is not None and len(v) > 250 and t not in ('SPY', 'QQQ'))
col = {t: i for i, t in enumerate(names)}
CLm = np.full((len(cal), len(names)), np.nan); ATRP = np.full_like(CLm, np.nan)
cands = []
for t in names:
    q = D[t]; q = q[~q.index.duplicated()].dropna(subset=['close']); q = q[(q.close > 0) & (q.high >= q.low)]
    if len(q) < 250: continue
    regs, lev, atr, fl = run_state_machine(q.assign(datetime=q.index)[['open', 'high', 'low', 'close', 'volume', 'datetime']])
    c = q.close.values; ix = q.index; j = col[t]
    pos = cal.get_indexer(ix); ok = pos >= 0; CLm[pos[ok], j] = c[ok]; ATRP[pos[ok], j] = (atr / c)[ok]
    for i in range(1, len(q)):
        if regs[i] == 1 and regs[i - 1] != 1 and ix[i] >= cal[0]:
            k = np.where(regs[i + 1:] != 1)[0]
            if not len(k): continue
            x = i + 1 + k[0]; p = cal.get_loc(ix[i]) if ix[i] in cal else -1
            if p < 0 or t not in msets[mem_ix[p]]: continue
            cands.append((p, cal.get_loc(ix[x]) if ix[x] in cal else -1, j, c[x] / c[i] - 1 - COST, atr[i] / c[i]))
F = pd.DataFrame(cands, columns=['p', 'x', 'j', 'ret', 'atrp']); F = F[F.x > F.p].reset_index(drop=True)
yrs = cal.year
cov = pd.Series({y: np.mean([sum(t in col for t in msets[mem_ix[np.where(yrs == y)[0][0]]])]) / len(msets[mem_ix[np.where(yrs == y)[0][0]]]) for y in sorted(set(yrs))})
print(f"names with data {len(names)}; member flips {len(F):,}; mean per flip {F.ret.mean():+.2%}, win {(F.ret > 0).mean():.0%}, median hold {np.median(F.x - F.p):.0f}d")
print('coverage (share of Jan-1 members with Yahoo data): ' + ' '.join(f"{y}:{v:.0%}" for y, v in cov.items() if y % 2 == 0 or y == 2026))
byp = F.groupby('p').indices
def book(N=N_DEF, order='random', seed=0):
    rng = np.random.default_rng(seed); r = np.zeros(len(cal)); held = {}; realized = 0.0; hist = []  # held: j -> (entry p, exit x, ret)
    for p in range(len(cal)):
        # mark open positions from p-1 close to p close; exits at p close
        if p:
            for j, (e, x, rr) in list(held.items()):
                c0, c1 = CLm[p - 1, j], CLm[p, j]
                if np.isfinite(c0) and np.isfinite(c1) and c0 > 0: r[p] += (c1 / c0 - 1) / N
                if x == p:
                    r[p] -= COST / N; realized += np.log1p(rr / N); hist.append((p, realized)); del held[j]
        if p in byp:
            if hist:
                t0 = cal[p] - pd.Timedelta(days=28); pre = [h for q_, h in hist if cal[q_] < t0]; pk = max([h for q_, h in hist if cal[q_] >= t0] + [pre[-1] if pre else 0.0])
                if realized - pk < np.log1p(-BRK): continue
            ids = byp[p]; rows = F.iloc[ids]
            if order == 'random': rows = rows.iloc[rng.permutation(len(rows))]
            else: rows = rows.sort_values('atrp', ascending=False)
            for _, row in rows.iterrows():
                if len(held) >= N: break
                if row.j in held: continue
                held[int(row.j)] = (p, int(row.x), row.ret)
    return pd.Series(r, index=cal)
def stats(s):
    s = s.dropna(); e = (1 + s).cumprod(); yr = (s.index[-1] - s.index[0]).days / 365.25
    return dict(sh=s.mean() / s.std() * 252 ** .5 if s.std() > 0 else np.nan, cagr=e.iloc[-1] ** (1 / yr) - 1, dd=(e / e.cummax() - 1).min())
ERAS = [('FULL 2000-26', '2000', '2026'), ('2000-02 dot-com', '2000', '2002'), ('2003-07', '2003', '2007'), ('2008-09 GFC', '2008', '2009'), ('2010-19', '2010', '2019'),
        ('2020-21', '2020', '2021'), ('2022-23', '2022', '2023'), ('2024-26', '2024', '2026'), ('2019-08 -> 2026-09 (804 window)', '2019-08-13', '2026-09-14')]
idx = {'SPY': D['SPY'].close.pct_change().reindex(cal), 'QQQ': D['QQQ'].close.pct_change().reindex(cal)}
draws = [book(seed=s) for s in range(20)]; print('random 6-slot books done', flush=True)
atr6 = book(order='atrp'); rnd20 = [book(N=20, seed=s) for s in range(10)]
pd.DataFrame({f'r{s}': d for s, d in enumerate(draws)}).assign(ATRP6=atr6, SPY=idx['SPY'], QQQ=idx['QQQ']).to_parquet('/home/claude/data805/r805.parquet')
def med(ss, a, b):
    st_ = [stats(s[a:b]) for s in ss]; return {k: np.median([x[k] for x in st_]) for k in ('sh', 'cagr', 'dd')}, (np.percentile([x['sh'] for x in st_], 10), np.percentile([x['sh'] for x in st_], 90))
print('\nSharpe (rf 0) | CAGR | maxDD, daily mark-to-market')
for nm, a, b in ERAS:
    m6, (lo, hi) = med(draws, a, b); m20, _ = med(rnd20, a, b); x = stats(atr6[a:b]); s_ = stats(idx['SPY'][a:b]); q_ = stats(idx['QQQ'][a:b])
    print(f"\n{nm}")
    print(f"  vector 6-slot random (median of 20) Sharpe {m6['sh']:5.2f} [10-90% {lo:.2f}..{hi:.2f}] | CAGR {m6['cagr']:+6.1%} | maxDD {m6['dd']:6.1%}")
    print(f"  vector 6-slot ATRP-first            Sharpe {x['sh']:5.2f} | CAGR {x['cagr']:+6.1%} | maxDD {x['dd']:6.1%}")
    print(f"  vector 20-slot random (median 10)   Sharpe {m20['sh']:5.2f} | CAGR {m20['cagr']:+6.1%} | maxDD {m20['dd']:6.1%}")
    print(f"  SPY                                 Sharpe {s_['sh']:5.2f} | CAGR {s_['cagr']:+6.1%} | maxDD {s_['dd']:6.1%}")
    print(f"  QQQ                                 Sharpe {q_['sh']:5.2f} | CAGR {q_['cagr']:+6.1%} | maxDD {q_['dd']:6.1%}")
