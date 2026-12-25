"""887b: independent stock check of OPEX-Friday continuation + 15m-vector size gates for the forced-flow events (IDEOLOGY 887b)."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); sys.path.insert(0, '/home/claude/wt_main')
from clean877 import bars15c as bars15
D = pd.read_pickle('/home/claude/data883/nq_daily887.pkl'); days = D.index
Y = pd.read_pickle('/home/claude/data883/yf883_daily.pkl'); q = Y['QQQ'].Close.copy(); q.index = pd.to_datetime(q.index).tz_localize(None).normalize(); qd = q.index
mon = pd.Series(qd, index=qd).groupby(qd.to_period('M')); OPEX, TOM3 = [], []
for m, s in mon:
    fr = pd.date_range(m.start_time, m.end_time, freq='W-FRI')
    if len(fr) >= 3: c_ = s[s <= fr[2]]; OPEX.append(c_.iloc[-1])
pos = pd.Series(np.arange(len(qd)), index=qd); lds = [s.iloc[-1] for _, s in mon]; TOM3 = [qd[pos[ld] + k] for ld in lds for k in (1, 2, 3) if pos[ld] + k < len(qd)]
OPEX, TOM3 = pd.DatetimeIndex(OPEX), pd.DatetimeIndex(TOM3); r = q.pct_change(); CRASH = pd.DatetimeIndex([qd[pos[d] + 1] for d in r[r <= -.03].index if pos[d] + 1 < len(qd)])
RUS = pd.DatetimeIndex([qd[qd <= pd.date_range(f'{y}-06-01', f'{y}-06-30', freq='W-FRI')[-1]][-1] for y in range(2014, 2027)]); RUSN = pd.DatetimeIndex([qd[pos[d] + 1] for d in RUS if pos[d] + 1 < len(qd)])
# (1) stocks: OPEX Friday continuation
files = {f.split('/')[-1].split('_15m')[0]: f for f in glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')}; ROWS, AMDIR = [], {}
for tk, f in sorted(files.items()):
    H = bars15(f); H = H[(H.index.time >= pd.Timestamp('09:30').time()) & (H.index.time < pd.Timestamp('16:00').time())]; d = H.index.normalize()
    g = H.groupby(d); o = g.open.first(); c = g.close.last(); p12 = H[H.index.time == pd.Timestamp('11:45').time()].close; p12.index = p12.index.normalize()
    X = pd.DataFrame({'o': o, 'c': c, 'p12': p12}).dropna(); X = X[X.index.dayofweek == 4]; X['cont'] = np.sign(X.p12 - X.o) * (X.c / X.p12 - 1); X['opex'] = X.index.isin(OPEX); X['tk'] = tk
    ROWS.append(X.reset_index().rename(columns={'index': 'day'})); AMDIR.update({(tk, dd): np.sign(v) for dd, v in (X.p12 - X.o).items()})
S = pd.concat(ROWS); S.columns = ['day'] + list(S.columns[1:]); S['yr'] = S.day.dt.year
bk = S.groupby(['day', 'opex']).cont.mean().reset_index(); bk['yr'] = bk.day.dt.year
o_, n_ = bk[bk.opex], bk[~bk.opex]; t = o_.cont.mean() / (o_.cont.std() / np.sqrt(len(o_)))
print(f"(1) STOCKS, OPEX-Friday continuation (12:00 -> 16:00 with each name's own 09:30 -> 12:00), equal-weight basket per Friday, 55 names 2018+:")
print(f"    OPEX Fridays {o_.cont.mean() * 1e4:+.1f} bps (t {t:+.2f}, win {(o_.cont > 0).mean():.0%}, n {len(o_)}) vs other Fridays {n_.cont.mean() * 1e4:+.1f} bps (n {len(n_)}) | by year OPEX minus other: "
      + ' '.join(f"{y} {(o_[o_.yr == y].cont.mean() - n_[n_.yr == y].cont.mean()) * 1e4:+.0f}" for y in sorted(bk.yr.unique())) + f" | names positive on OPEX {S[S.opex].groupby('tk').cont.mean().gt(0).mean():.0%}")
qw = OPEX[OPEX.month.isin([3, 6, 9, 12])]; a = bk[bk.day.isin(qw)]; print(f"    quad-witching Fridays only {a.cont.mean() * 1e4:+.1f} bps (n {len(a)})")
# (2) gates
import expmove as EM
n = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet'); n = n[n.rth].copy(); n['dt'] = pd.to_datetime(n.dt)
b = n.set_index('dt'); g = b.groupby([b.index.normalize(), pd.Grouper(freq='15min', origin='start_day', offset='9h30min')])
qq = g.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), roll=('roll', 'max')).dropna(subset=['close']); qq.index = qq.index.get_level_values(1)
reg = np.asarray(EM.run_state_machine(qq[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(qq))))[0]); c = qq.close.values; dv = qq.index.normalize().values; last = np.r_[dv[1:] != dv[:-1], True]; rows = []
for i in range(201, len(qq)):
    s = 1 if (reg[i] == 1 and reg[i - 1] != 1) else -1 if (reg[i] == -1 and reg[i - 1] != -1) else 0
    if not s or last[i] or qq.roll.iat[i]: continue
    j = i + 1
    while j < len(qq) and reg[j] == reg[i] and not last[j] and dv[j] == dv[i]: j += 1
    if j >= len(qq) or dv[j] != dv[i]: continue
    rows.append(dict(tk='NQ', day=pd.Timestamp(dv[i]), end=qq.index[i] + pd.Timedelta('15min'), side=s, r=s * (c[j] - c[i]) - .75))
NQ = pd.DataFrame(rows); NQ = NQ[NQ.day >= '2014-01-01']
ST = pd.read_pickle('/home/claude/data883/r885.pkl')['F'][['tk', 'day', 'end', 'side', 'ret']].rename(columns={'ret': 'r'}); ST = ST[ST.side == 1]
nqam = np.sign(D.p1200 - D.o); rusl = np.sign(D.c - D.p1530)
def gate(F, ev):
    hm = F.end.dt.hour * 60 + F.end.dt.minute; al = np.zeros(len(F), bool); ag = np.zeros(len(F), bool)
    if ev == 'TOM': m = F.day.isin(TOM3).values; al, ag = m & (F.side.values == 1), m & (F.side.values == -1)
    if ev == 'CRASH': m = F.day.isin(CRASH).values & (hm.values > 630); al, ag = m & (F.side.values == 1), m & (F.side.values == -1)
    if ev == 'OPEX':
        m = F.day.isin(OPEX).values & (hm.values > 720)
        dirn = np.array([nqam.get(d, 0) if tk == 'NQ' else AMDIR.get((tk, d), 0) for tk, d in zip(F.tk, F.day)]); al, ag = m & (F.side.values == dirn), m & (F.side.values == -dirn) & (dirn != 0)
    if ev == 'RUS':
        m = F.day.isin(RUSN).values & (hm.values <= 630); prev = np.array([rusl.get(qd[pos[d] - 1], 0) if d in pos.index else 0 for d in F.day]); al, ag = m & (F.side.values == -prev) & (prev != 0), m & (F.side.values == prev) & (prev != 0)
    return al, ag
def stats(F, w):
    p = F.r.values * w; Dd = pd.Series(p).groupby(F.day.values).sum(); Dd = Dd.reindex(pd.bdate_range(F.day.min(), F.day.max()), fill_value=0); eq = Dd.cumsum()
    yr = F.day.dt.year.values; era = np.select([yr <= 2017, yr <= 2019, yr <= 2021, yr <= 2023], ['14-17', '18-19', '20-21', '22-23'], '24-26')
    return Dd.sum() / (len(Dd) / 252), Dd.mean() / Dd.std() * np.sqrt(252), (eq - eq.cummax()).min(), {e: p[era == e].sum() / max(1, len(set(yr[era == e]))) for e in sorted(set(era))}
for lab, F, unit in (('NQ 15m all-day book (pts per contract)', NQ, 1), ('stocks 15m intraday long-only (sum of %, 1 unit per flip)', ST, 100)):
    F = F.reset_index(drop=True); base = stats(F, np.ones(len(F))); print(f"\n(2) {lab}: BASE {unit * base[0]:+.1f}/yr, Sharpe {base[1]:.2f}, max DD {unit * base[2]:+.1f} | " + ' '.join(f"{e} {unit * v:+.1f}" for e, v in base[3].items()))
    for ev in ('TOM', 'OPEX', 'CRASH', 'RUS'):
        al, ag = gate(F, ev); w = np.where(al, 1.5, np.where(ag, .5, 1.0)); s_ = stats(F, w); yr = F.day.dt.year.values; tr = (yr >= 2019) & (yr <= 2021)
        print(f"    {ev:6s}{' (post hoc)' if ev in ('OPEX', 'CRASH') else '           '} aligned {al.sum():5d} {F.r[al].mean() * unit:+.2f} (train {F.r[al & tr].mean() * unit:+.2f} test {F.r[al & ~tr].mean() * unit:+.2f}) | against {ag.sum():5d} {F.r[ag].mean() * unit:+.2f} | "
              f"gated {unit * s_[0]:+.1f}/yr Sh {s_[1]:.2f} DD {unit * s_[2]:+.1f} | eras better {sum(s_[3][e] > base[3][e] for e in base[3])}/{len(base[3])}")
