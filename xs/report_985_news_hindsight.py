"""985 (declared): news-hindsight principles. (a) semis lead (SOX weekly bear while NDX weekly bull); (b) first shock day map; (c) relief-gap chase on the tree. python -I."""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M
def load(path):
    r = json.load(open(path))['chart']['result'][0]; q = r['indicators']['quote'][0]
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close')}, index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize())
    d = d.dropna(); d = d[(d > 0).all(axis=1)]; d['volume'] = 0.0; return d[~d.index.duplicated(keep='last')].loc[:'2026-12-31']
def weekly(d): return d.groupby(d.index - pd.to_timedelta(d.index.weekday, unit='D')).agg(M.AGG)
rng = np.random.default_rng(985)
def cboot(vals, eps, B=2000):
    """episode-clustered bootstrap of the mean: returns (mean, lo, hi)"""
    df = pd.DataFrame(dict(v=vals, e=eps)); g = df.groupby('e').v.agg(['sum', 'count']); E = g.index.values
    bs = [(lambda s: g.loc[s, 'sum'].sum() / g.loc[s, 'count'].sum())(rng.choice(E, len(E))) for _ in range(B)]
    return df.v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
ND = load('/home/claude/data983/raw/IDX_NDX_1d.json')
print("985 NEWS-HINDSIGHT PRINCIPLES\n\n(a) SEMIS LEAD: semis weekly vector vs Nasdaq-100 weekly vector (state at each completed week; NDX outcomes over the next 8 weeks)")
res = {}
for lead, path in (('SOX', '/home/claude/data985/raw/IDX_SOX_1d.json'), ('SMH', '/home/claude/data985/raw/SMH_1d.json')):
    S = weekly(load(path)); N = weekly(ND); ix = S.index.intersection(N.index); S, N = S.loc[ix], N.loc[ix]
    rS, *_ = M.vec(S); rN, *_ = M.vec(N); c, l = N.close.values, N.low.values; H = 8; rows = []
    for w in range(30, len(ix) - H):
        rows.append(dict(t=ix[w], yr=ix[w].year, rS=rS[w], rN=rN[w], bearflip=(rN[w] == 1) and bool((rN[w + 1:w + H + 1] == -1).any()),
                         bullflip=(rN[w] == -1) and bool((rN[w + 1:w + H + 1] == 1).any()), dd=1 - l[w + 1:w + H + 1].min() / c[w], ret=c[w + H] / c[w] - 1))
    X = pd.DataFrame(rows); X['g'] = np.select([(X.rS == -1) & (X.rN == 1), (X.rS == 1) & (X.rN == 1), (X.rS == 1) & (X.rN == -1), (X.rS == -1) & (X.rN == -1)], ['DIV', 'BOTH_BULL', 'MDIV', 'BOTH_BEAR'], 'x')
    X['ep'] = (X.g != X.g.shift()).cumsum()
    X['split'] = np.where((X.yr >= 2019) & (X.yr <= 2021), 'train', np.where((X.yr == 2018) | (X.yr >= 2022), 'test', 'other'))
    X['era'] = pd.cut(X.yr, [1990, 1999, 2009, 2017, 2030], labels=['1994-99', '2000-09', '2010-17', '2018-26'])
    print(f"\n  [{lead} vs NDX, {ix[30]:%Y}-{ix[-1]:%Y}, {len(X)} weeks]")
    for gname, lab in (('DIV', f'{lead} BEAR while NDX bull (divergence)'), ('BOTH_BULL', 'both bull')):
        G = X[X.g == gname]; m1 = cboot(G.bearflip.astype(float).values, G.ep.values); m2 = cboot(G.dd.values, G.ep.values)
        print(f"    {lab:42s} weeks {len(G):4d} episodes {G.ep.nunique():3d}: NDX bear flip within 8 wk {m1[0]:.0%} [{m1[1]:.0%}, {m1[2]:.0%}] | 8-wk max drawdown {m2[0]:.1%} [{m2[1]:.1%}, {m2[2]:.1%}] | 8-wk return {G.ret.mean():+.1%} (median {G.ret.median():+.1%})")
    for gname, lab in (('MDIV', f'{lead} BULL while NDX bear (mirror)'), ('BOTH_BEAR', 'both bear')):
        G = X[X.g == gname]; m1 = cboot(G.bullflip.astype(float).values, G.ep.values)
        print(f"    {lab:42s} weeks {len(G):4d} episodes {G.ep.nunique():3d}: NDX bull flip within 8 wk {m1[0]:.0%} [{m1[1]:.0%}, {m1[2]:.0%}] | 8-wk return {G.ret.mean():+.1%} (median {G.ret.median():+.1%}) | 8-wk max drawdown {G.dd.mean():.1%}")
    def cmp(G):
        d, b = G[G.g == 'DIV'], G[G.g == 'BOTH_BULL']
        return (d.bearflip.mean() - b.bearflip.mean(), d.dd.mean() - b.dd.mean(), d.ret.mean() - b.ret.mean(), len(d), d.ep.nunique())
    for part, G in (('train 2019-21', X[X.split == 'train']), ('test 2018+2022+', X[X.split == 'test'])):
        a = cmp(G); res[(lead, part)] = a[0] > 0 and a[1] > 0
        print(f"    {part}: divergence minus both-bull: bear-flip rate {a[0]:+.0%}, drawdown {a[1]:+.1%}, 8-wk return {a[2]:+.1%} (div weeks {a[3]}, episodes {a[4]})")
    ew = 0
    for e, G in X.groupby('era', observed=True):
        a = cmp(G); ok = a[0] > 0 and a[1] > 0; ew += ok
        print(f"    era {e}: bear-flip rate {a[0]:+.0%}, drawdown {a[1]:+.1%}, 8-wk return {a[2]:+.1%} (div weeks {a[3]}, episodes {a[4]}) {'YES' if ok else 'no'}")
    res[(lead, 'eras')] = ew
    # events: semis weekly bear flip while NDX weekly bull
    ev = []
    for w in range(31, len(ix)):
        if rS[w] == -1 and rS[w - 1] == 1 and rN[w] == 1:
            nx = np.where(rN[w + 1:] == -1)[0]; lead_wk = nx[0] + 1 if len(nx) else np.nan
            nb = np.where(rS[w + 1:] == 1)[0]; sox_back = nb[0] + 1 if len(nb) else np.nan
            ev.append(dict(t=ix[w], lead=lead_wk, sox_back=sox_back, dd13=1 - l[w + 1:w + 14].min() / c[w] if w + 13 < len(ix) else np.nan))
    E = pd.DataFrame(ev)
    if len(E):
        hit = E.lead <= E.sox_back
        print(f"    events: {len(E)} {lead} weekly bear flips while NDX weekly bull; NDX flipped bear before {lead} flipped back in {hit.mean():.0%} (median lead {E.lead[hit].median():.0f} wk); NDX 13-wk max drawdown median {E.dd13.median():.1%}")
        print("      " + ', '.join(f"{r.t:%Y-%m-%d}{'*' if r.lead <= r.sox_back else ''}" for r in E.itertuples()) + "   (* = NDX followed)")
ok_a = res[('SOX', 'train 2019-21')] and res[('SOX', 'test 2018+2022+')] and res[('SOX', 'eras')] >= 3
print(f"\n  (a) PASS: {'YES' if ok_a else 'NO'} (SOX train {res[('SOX', 'train 2019-21')]}, test {res[('SOX', 'test 2018+2022+')]}, eras {res[('SOX', 'eras')]} of 4; SMH train {res[('SMH', 'train 2019-21')]}, test {res[('SMH', 'test 2018+2022+')]}, eras {res[('SMH', 'eras')]})")
# ---------------- (b) first shock day ----------------
print("\n(b) FIRST SHOCK DAY: first NDX day down >= 4% within 10% of its 252-day high (no other >= 4% down day in the prior 60 sessions)")
try: vxn = (lambda r: pd.Series(r['indicators']['quote'][0]['close'], index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna())(json.load(open('/home/claude/data983e/raw/IDX_VXN_1d.json'))['chart']['result'][0])
except Exception: vxn = pd.Series(dtype=float)
c, l = ND.close.values, ND.low.values; r = c / np.r_[np.nan, c[:-1]] - 1; hi252 = pd.Series(c).rolling(252, min_periods=200).max().shift(1).values; ev = []
for i in range(300, len(c)):
    if r[i] <= -.04 and c[i - 1] >= .9 * hi252[i] and not (r[i - 60:i] <= -.04).any():
        j1 = min(i + 61, len(c)); seg = l[i + 1:j1]
        if not len(seg): continue
        k = int(np.argmin(seg)); lo_i = i + 1 + k; second = bool((r[i + 1:lo_i + 1] <= -.04).any())
        ev.append(dict(t=ND.index[i], drop=r[i], further=1 - seg[k] / c[i], days=k + 1, second=second, vxn_shock=vxn.get(ND.index[i], np.nan), vxn_low=vxn.get(ND.index[lo_i], np.nan),
                       low_t=ND.index[lo_i], ret60=c[j1 - 1] / c[i] - 1))
B = pd.DataFrame(ev)
print(f"  {len(B)} events since {B.t.min():%Y}. Further downside to the 60-session low: median {B.further.median():.1%} (25% {B.further.quantile(.25):.1%}, 75% {B.further.quantile(.75):.1%}); days to the low median {B.days.median():.0f}; "
      f"a second >= 4% down day came before the low in {B.second.mean():.0%}; shock day was the low (within 1%) in {(B.further < .01).mean():.0%}; 60-session return median {B.ret60.median():+.1%}")
for q in B.itertuples(): print(f"    {q.t:%Y-%m-%d} {q.drop:+.1%} -> further {q.further:5.1%} in {q.days:2d} d (low {q.low_t:%Y-%m-%d}){' second shock first' if q.second else ''}; VXN {q.vxn_shock:.0f} -> {q.vxn_low:.0f}; 60d {q.ret60:+.1%}")
# ---------------- (c) relief-gap chase ----------------
print("\n(c) RELIEF-GAP CHASE on the tree (tier A+B, new exit): entries on the relief-gap day + 4 sessions (CHASE) vs the 10 sessions before it (WASHOUT)")
SPY = load('/home/claude/data980/raw/SPY_1d.json'); so, sc = SPY.open.values, SPY.close.values
h252 = pd.Series(sc).rolling(252, min_periods=200).max().values
gaps = [i for i in range(253, len(sc)) if so[i] / sc[i - 1] - 1 >= .015 and sc[i - 1] <= .92 * h252[i - 1]]
first = [g for k, g in enumerate(gaps) if k == 0 or g - gaps[k - 1] > 10]
print(f"  relief gaps: {len(gaps)} days, {len(first)} clusters: " + ', '.join(f"{SPY.index[g]:%Y-%m-%d}" for g in first))
T = pd.read_pickle('/home/claude/data938/t979.pkl'); T['d'] = T.t.dt.normalize(); T['lr'] = np.log1p(T.r_new); pos = {d: i for i, d in enumerate(SPY.index)}
T['si'] = T.d.map(pos); lab = pd.Series('', index=T.index); cl = pd.Series(-1, index=T.index)
for g in first:
    m1 = T.si.between(g, g + 4); m0 = T.si.between(g - 10, g - 1); lab[m1] = 'CHASE'; lab[m0] = 'WASHOUT'; cl[m1 | m0] = g
T['lab'] = lab; T['cl'] = cl; T['per'] = np.where(T.t.dt.year <= 2021, '2018-21', '2022+')
ok_c = True
for per, G in T.groupby('per'):
    out = []
    for L in ('WASHOUT', 'CHASE'):
        g = G[G.lab == L]
        if len(g): m = cboot(g.lr.values, g.cl.values); out.append((L, len(g), g.cl.nunique(), m, (g.r_new > 0).mean()))
    allm = G.lr.mean()
    print(f"  {per}: all entries log {allm:+.2%} (n {len(G)}) | " + ' | '.join(f"{L} n {n} ({k} gaps) log {m[0]:+.2%} [{m[1]:+.2%}, {m[2]:+.2%}] win {w:.0%}" for L, n, k, m, w in out))
    d = dict((L, m[0]) for L, n, k, m, w in out); ok_c &= d.get('CHASE', 0) < d.get('WASHOUT', 0)
    for tier in ('A', 'B'):
        gg = G[G.TIER == tier]; print(f"      tier {tier}: " + ' | '.join(f"{L} n {len(gg[gg.lab == L])} log {gg[gg.lab == L].lr.mean():+.2%}" for L in ('WASHOUT', 'CHASE')))
print(f"  (c) PASS (chasing worse in both periods): {'YES' if ok_c else 'NO'}")
