"""885: does the month-end flow show up in the stocks? raw moves, intraday 15m vector book with size gates, live book gate (IDEOLOGY 885)."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); sys.path.insert(0, '/home/claude/wt_main')
from clean877 import bars15c as bars15
from vector_pine import run_state_machine
E = pd.read_pickle('/home/claude/data883/events883c.pkl'); E = E[E.ld < '2026-12-01'].reset_index(drop=True)
E['mag'] = [np.nan if i < 12 else int(abs(v) >= E.rel_ACWX.abs().iloc[max(0, i - 36):i].quantile(2 / 3)) for i, v in enumerate(E.rel_ACWX)]; Em = E.set_index('ld')
MEGA = {'AAPL', 'MSFT', 'NVDA', 'AMZN', 'GOOGL', 'META', 'AVGO', 'TSLA'}
files = {f.split('/')[-1].split('_15m')[0]: f for f in glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')}
RAW, FL = [], []
for tk, f in sorted(files.items()):
    H = bars15(f); H = H[(H.index.time >= pd.Timestamp('09:30').time()) & (H.index.time < pd.Timestamp('16:00').time())]
    end = H.index + pd.Timedelta('15min'); day = H.index.normalize()
    for ld, r in Em.iterrows():
        x = H[day == ld]
        if len(x) < 20: continue
        e_ = x.index + pd.Timedelta('15min'); fb = x[e_ <= r.fix]
        if not len(fb): continue
        fc = fb.close.iat[-1]; RAW.append(dict(tk=tk, ld=ld, am=fc / x.open.iat[0] - 1, pm=x.close.iat[-1] / fc - 1))
    if tk in ('SPY',): continue
    reg = np.asarray(run_state_machine(H[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(H))))[0])
    c = H.close.values; dv = day.values; last = np.r_[dv[1:] != dv[:-1], True]
    for i in range(30, len(H)):
        s = 1 if (reg[i] == 1 and reg[i - 1] != 1) else -1 if (reg[i] == -1 and reg[i - 1] != -1) else 0
        if not s or last[i]: continue
        j = i + 1
        while j < len(H) and reg[j] == reg[i] and not last[j] and dv[j] == dv[i]: j += 1
        if j >= len(H) or dv[j] != dv[i]: continue
        FL.append(dict(tk=tk, day=pd.Timestamp(dv[i]), end=end[i], side=s, ret=s * (c[j] / c[i] - 1) - .0002))
R = pd.DataFrame(RAW); R['yr'] = R.ld.dt.year; R = R.merge(E[['ld', 'spym', 'rel_ACWX', 'mag', 'qe']], on='ld')
R['pa'] = -np.sign(R.spym) * R.am; R['pp'] = -np.sign(R.rel_ACWX) * R.pm
R['era'] = np.select([R.yr <= 2019, R.yr <= 2021, R.yr <= 2023], ['18-19', '20-21', '22-23'], '24-26'); R['split'] = np.where(R.yr.between(2019, 2021), 'train', 'test')
print(f"(a) RAW month-end moves, {R.ld.nunique()} month-ends {R.ld.min():%Y-%m} .. {R.ld.max():%Y-%m}, bps per event (rule applied)")
for lab, sel in (('QQQ (NQ reference)', R.tk == 'QQQ_5m'), ('SPY', R.tk == 'SPY'), ('equal-weight 55 names', ~R.tk.isin(['SPY', 'QQQ_5m'])), ('megacaps (8)', R.tk.isin(MEGA)), ('rest (47)', ~R.tk.isin(MEGA | {'SPY', 'QQQ_5m'}))):
    X = R[sel].groupby('ld').agg(pa=('pa', 'mean'), pp=('pp', 'mean'), era=('era', 'first'), split=('split', 'first'), mag=('mag', 'first'))
    if not len(X): continue
    for col, leg in (('pp', 'afternoon fix -> close (fade REL)'), ('pa', 'morning open -> fix (fade SPY MTD)')):
        v = X[col] * 1e4; t = v.mean() / (v.std() / np.sqrt(len(v)))
        print(f"  {lab:24s} {leg:36s} {v.mean():+6.1f} bps (t {t:+.2f}, win {(v > 0).mean():.0%}, n {len(v)}) | train {v[X.split == 'train'].mean():+.1f} test {v[X.split == 'test'].mean():+.1f} | "
              + ' '.join(f"{e} {g.mean():+.1f}" for e, g in v.groupby(X.era)) + (f" | big |REL| {v[X.mag == 1].mean():+.1f} vs rest {v[X.mag == 0].mean():+.1f}" if col == 'pp' else ''))
names = R[~R.tk.isin(['SPY', 'QQQ_5m'])]; share = names.groupby('tk').pp.mean().gt(0).mean(); print(f"  share of names whose afternoon rule average is positive: {share:.0%}")
# (b) intraday 15m vector book on the stocks
F = pd.DataFrame(FL); F = F[~F.tk.isin(['QQQ_5m'])]; F['yr'] = F.day.dt.year
F['era'] = np.select([F.yr <= 2019, F.yr <= 2021, F.yr <= 2023], ['18-19', '20-21', '22-23'], '24-26'); F['split'] = np.where(F.yr.between(2019, 2021), 'train', 'test')
F['isld'] = F.day.isin(Em.index); fx = F.day.map(Em.fix); F['pm'] = F.isld & (F.end > fx)
sig = np.where(F.pm, F.day.map(Em.rel_ACWX), F.day.map(Em.spym)); F['al'] = F.isld & (F.side == -np.sign(sig)); F['ag'] = F.isld & (F.side == np.sign(sig))
print(f"\n(b) INTRADAY 15m VECTOR BOOK on the stocks (flat 16:00): {len(F):,} flips, {F.isld.sum():,} on month-ends")
for lab, sub in (('both sides', F), ('long-only (bull flips)', F[F.side == 1])):
    for st, m_ in (('LD aligned', sub.al), ('LD against', sub.ag), ('other days', ~sub.isld)):
        y = sub[m_]; print(f"  {lab:22s} {st:11s} n {len(y):7,d} {y.ret.mean():+.3%} | win {(y.ret > 0).mean():.0%} | train {y[y.split == 'train'].ret.mean():+.3%} test {y[y.split == 'test'].ret.mean():+.3%} | "
                           + ' '.join(f"{e} {g.ret.mean():+.3%}" for e, g in y.groupby('era')) + (f" | am {y[~y.pm].ret.mean():+.3%} pm {y[y.pm].ret.mean():+.3%}" if 'LD' in st else ''))
    for gname, (a, b) in (('BASE', (1, 1)), ('G3 x1.5 / x0.5', (1.5, .5)), ('G4 x2 / skip', (2, 0))):
        m = np.where(sub.al, a, np.where(sub.ag, b, 1.0)); D = (sub.ret * m).groupby(sub.day).sum(); D = D.reindex(pd.bdate_range(sub.day.min(), sub.day.max()), fill_value=0); eq = D.cumsum()
        print(f"    gate {gname:15s} sum/yr {D.sum() / (len(D) / 252):+.1%} (1 unit per flip) | daily Sharpe {D.mean() / D.std() * np.sqrt(252):.2f} | max DD {(eq - eq.cummax()).min():.1%} | "
              + ' '.join(f"{e} {(sub.ret * m)[(sub.era == e).values].sum() / max(1, sub[sub.era == e].yr.nunique()):+.1%}" for e in ['18-19', '20-21', '22-23', '24-26']))
pd.to_pickle(dict(R=R, F=F), '/home/claude/data883/r885.pkl')
