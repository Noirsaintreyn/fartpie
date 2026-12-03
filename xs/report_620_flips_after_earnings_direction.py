"""Report 620 (Dec 3 2026, Rey: 'do flips after earnings in the same direction win more'). DECLARED BEFORE RESULTS.
Reading: a long (bull) flip that comes within days of an earnings report whose price REACTION was UP (same direction as the flip) vs one that follows a DOWN reaction (opposite) vs flips with no report nearby.
Reaction R: reaction day = the next session if the report timestamp is after the close (hour >= 15 ET) else the same session; R = close(reaction day) / close(previous session) - 1 (includes the gap). Window: flip session j with 0 <= j - reaction_day <= 20 sessions, the MOST RECENT report. Groups: UP (R>=0), DOWN (R<0), plus strong UP5 (R>=+5%) and DN5 (R<=-5%); NONE = no report in the last 20 sessions but the ticker's earnings table brackets the flip (an earlier and a later date exist), so a missing report is a real absence.
Mechanism for 'same direction wins': post-earnings drift / repricing by institutions continues for weeks, a flip after an UP reaction joins a repricing, a flip after a DOWN reaction is a bounce inside a repricing that fades. Mechanism against (as 327/316 found no PEAD): the flip already requires price to have turned, so the earnings direction adds nothing, and a down reaction followed by a bull flip (recovery) can pay more.
Books: SMALL = report 608 gated daily flips (638; net per trade = gross - 1%; peak), earnings from yfinance (data/fund/yf_small/*_earn.parquet, coverage reported, history is short for many names); LARGE = b302 (12,360 flips, ret) with data/fund/earn/*.parquet (54 names). Read: group means, UP minus DOWN, by era train 2019-21 | test | 22-23 | 24-26, date-clustered (month) t; bar: same sign in train, 22-23, 24-26 and pooled test |t| >= 2.8 (UP-DOWN, UP5-DN5 and UP-NONE = 3 looks per book).
"""
import sys, glob, os, pickle, numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); import report_561_anchored_vwap_flips as R
SC = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
def etable(tk, bars, loader):
    e = loader(tk)
    if e is None or len(e) == 0: return None
    ix = bars.index; C = bars.close.values; out = []
    for ts in e:
        ts = pd.Timestamp(ts)
        d0 = ts.tz_convert('America/New_York').tz_localize(None) if ts.tzinfo is not None else ts
        day = d0.normalize(); k = ix.searchsorted(day, side='left')                       # first session >= report date
        if d0.hour >= 15 and k < len(ix) and ix[k] == day: k += 1                            # after the close -> next session
        if k <= 0 or k >= len(ix): continue
        out.append((ix[k], C[k] / C[k - 1] - 1, k))
    return out, e.min(), e.max()
def tag(D, bars_of, loader, same_day):
    cache = {}; res = []
    for tk, d in zip(D.tk, D.day):
        if tk not in cache:
            b = bars_of(tk); cache[tk] = etable(tk, b, loader) if b is not None and len(b) > 100 else None
            if cache[tk] is not None: cache[tk] = (cache[tk], b.index)
        c = cache[tk]
        if c is None: res.append((np.nan, np.nan)); continue
        (rows, emin, emax), ix = c
        j = ix.searchsorted(pd.Timestamp(d), side='right' if same_day else 'left') - 1
        if j < 0: res.append((np.nan, np.nan)); continue
        dd = ix[j]
        if not (emin.tz_localize(None) if emin.tzinfo is not None else emin) < dd - pd.Timedelta(days=100) or not (emax.tz_localize(None) if emax.tzinfo is not None else emax) > dd: res.append((np.nan, np.nan)); continue
        cand = [(j - k, r) for (rd, r, k) in rows if 0 <= j - k <= 20]
        if not cand: res.append((-1, np.nan)); continue                                       # covered, no report in the window
        res.append(min(cand, key=lambda x: x[0]))                                              # most recent: smallest 'since'
    D = D.reset_index(drop=True).copy(); D[['since', 'rx']] = pd.DataFrame(res); D = D[D.since.notna()].copy()
    D['NONE'] = D.since < 0; D['UP'] = (D.rx >= 0) & ~D.NONE; D['DOWN'] = (D.rx < 0) & ~D.NONE; D['UP5'] = D.rx >= .05; D['DN5'] = D.rx <= -.05; return D
def cl(g, y, a, b):
    g = g[g[a] | g[b]]
    if g[a].sum() < 8 or g[b].sum() < 8: return None
    f = sm.OLS(g[y], sm.add_constant(g[a].astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.m)[0]}); return f.params.iloc[1], f.tvalues.iloc[1], int(g[a].sum()), int(g[b].sum())
def report(D, y, name):
    D['era'] = R.eraof(D.day); D['m'] = D.day.dt.to_period('M'); print(f'\n===== {name}: flips with earnings coverage {len(D)}; groups ' + ' '.join(f'{c} {int(D[c].sum())}' for c in ('UP', 'DOWN', 'UP5', 'DN5', 'NONE')) + f'; coverage by year ' + str(D.groupby(D.day.dt.year).size().to_dict()))
    print('  mean y by group: ' + '  '.join(f'{c}: {D[D[c]][y].mean()*100:+7.2f}% (n {int(D[c].sum())}, win {(D[D[c]][y]>0).mean()*100:.0f}%)' for c in ('UP', 'DOWN', 'UP5', 'DN5', 'NONE')))
    for a, b, lab in (('UP', 'DOWN', 'UP minus DOWN'), ('UP5', 'DN5', 'UP5 minus DN5'), ('UP', 'NONE', 'UP minus NONE'), ('DOWN', 'NONE', 'DOWN minus NONE')):
        out = f'  {lab:<16}'; rr = {}
        for per, sel in (('train', D.era == '2019-21'), ('test', D.era != '2019-21'), ('22-23', D.era == '2022-23'), ('24-26', D.era == '2024-26')):
            r_ = cl(D[sel], y, a, b)
            if r_ is None: out += f'| {per}: n/a '; continue
            rr[per] = r_; out += f'| {per}: {r_[2]}/{r_[3]} {r_[0]*100:+7.2f}pp t{r_[1]:+5.1f} '
        print(out); te = rr.get('test')
        if lab in ('UP minus DOWN', 'UP5 minus DN5', 'UP minus NONE') and te and abs(te[1]) >= 2.8 and all(p in rr and np.sign(rr[p][0]) == np.sign(te[0]) for p in ('train', '22-23', '24-26')): print(f'   >> ADMIT {lab}: test t {te[1]:+.1f}')
    for lo, hi in ((0, 5), (6, 20)):
        g = D[(D.since >= lo) & (D.since <= hi)]; print(f'  since {lo}-{hi} sessions: UP {g[g.UP][y].mean()*100:+7.2f}% (n {int(g.UP.sum())}) | DOWN {g[g.DOWN][y].mean()*100:+7.2f}% (n {int(g.DOWN.sum())})')
# SMALL
T = pd.read_pickle(SC + 't608.pkl'); T = T[T.tf == 'D'].copy(); T['y'] = T.gross - .01; T['day'] = T.t.dt.normalize(); W = pickle.load(open(SC + 'ext/wide_daily_ohlcv.pkl', 'rb'))
def sload(tk):
    f = f'data/fund/yf_small/{tk}_earn.parquet'
    if not os.path.exists(f): return None
    e = pd.read_parquet(f); return e.index if len(e) else None
Ssm = tag(T[['tk', 'day', 'y']], lambda t: (W[t][['close']].dropna() if t in W else None), sload, True); report(Ssm, 'y', 'SMALL gated daily flips, net per trade')
# LARGE
B = pd.read_parquet(R.S + 'b302.parquet'); B['day'] = pd.to_datetime(B.entry).dt.normalize(); B['y'] = B.ret
def lload(tk):
    f = f'data/fund/earn/{tk}.parquet'
    if not os.path.exists(f): return None
    e = pd.read_parquet(f); e = e[e.rep.notna()]; return pd.DatetimeIndex(e.when) if len(e) else None
Lg = tag(B[['tk', 'day', 'y']], lambda t: R.daily_large(t)[['close']].dropna(), lload, False); report(Lg, 'y', 'LARGE b302, return per flip')
