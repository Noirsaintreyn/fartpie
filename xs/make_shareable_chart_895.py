"""Shareable chart for report 895 (8 models + 3 calendar-flow models on 15m vector flips): the 8-model prop algo with proper stats (every start day, distributions, funded outcomes), fixed-point vs volatility-scaled rules."""
import pickle, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt; from matplotlib.patches import FancyBboxPatch
Z = pickle.load(open('/home/claude/data833/r892b.pkl', 'rb')); S5 = pickle.load(open('/home/claude/data833/r895.pkl', 'rb'))
BLUE, GRAY, INK, MUT, LINE, CARD = '#257de0', '#a3a3a3', '#191919', '#666666', '#e3e3e3', '#f6f7f9'
plt.rcParams.update({'text.parse_math': False, 'font.family': 'DejaVu Sans', 'text.color': INK, 'axes.edgecolor': LINE, 'axes.labelcolor': MUT, 'xtick.color': MUT, 'ytick.color': MUT})
pc = lambda x: f'{x * 100:.0f}%'
def usd(x): return f'-${-x:,.0f}' if x < 0 else f'${x:,.0f}'
FEE, MONTH = 90.0, 100.0; END_EV = pd.Timestamp('2025-10-31')
def evst(e, c): return e.ev if e.ev in ('pass', 'fail') and (e.ev_end - e.start).days <= c else 'running'
def fust(e, c):
    f0 = e.ev_end + pd.Timedelta(days=1)
    if any((d - f0).days <= c for d, _ in e.pays): return 'paid'
    if e.fu == 'lost' and (e.fu_end - f0).days <= c: return 'blown'
    return 'running'
ST = {}
for v in ('OLD', 'VOL', 'NOW'):
    R = S5[v]['R'].copy(); E = R[R.start <= END_EV].copy(); E['yr'] = E.start.dt.year; tr = E.yr.between(2019, 2021)
    d = {}
    for c in (30, 60, 90): vc = E.apply(lambda e: evst(e, c), axis=1); d[f'ev{c}'] = vc.value_counts(normalize=True); d[f'ev{c}_tr'] = (vc[tr] == 'pass').mean(); d[f'ev{c}_te'] = (vc[~tr] == 'pass').mean(); d[f'ev{c}_yr'] = (vc == 'pass').groupby(E.yr).mean()
    P = R[R.ev == 'pass'].copy(); P['f0'] = P.ev_end + pd.Timedelta(days=1); P90 = P[P.f0 <= END_EV]
    d['fu90'] = P90.apply(lambda e: fust(e, 90), axis=1).value_counts(normalize=True)
    P12 = P[P.f0 <= '2024-12-31'].copy(); P12['n12'] = P12.apply(lambda e: sum((x - e.f0).days <= 365 for x, _ in e.pays), axis=1); P12['u12'] = P12.apply(lambda e: sum(y for x, y in e.pays if (x - e.f0).days <= 365), axis=1); d['P12'] = P12
    Q = R[R.start <= '2024-06-30'].copy(); Q['yr'] = Q.start.dt.year; qt = Q.yr.between(2019, 2021); d['Q'] = Q
    rate = lambda q: q.rew.sum() / q.mo.sum() * 12; d['ren'], d['ren_tr'], d['ren_te'] = rate(Q), rate(Q[qt]), rate(Q[~qt])
    d['CH'] = S5[v]['CH']; d['ts'] = S5[v]['topstep90']; d['n'] = len(E); ST[v] = d
NOW, OLD = ST['NOW'], ST['OLD']
fig = plt.figure(figsize=(12, 18.6), dpi=200, facecolor='white')
fig.text(.05, .970, 'Prop algo backtest: NQ futures, 11 models', fontsize=25, fontweight='bold', ha='left')
fig.text(.05, .954, f"Lucid 50K rules, Feb 2018 - Jan 2026. An evaluation started on every trading day ({NOW['n']:,} starts), so these are rates, not one lucky path.", fontsize=11.2, color=MUT, ha='left')
fig.text(.05, .941, 'Volatility-scaled rules (exits in ATR units, equal dollar risk per trade) plus three calendar-flow models entered on 15m vector flips.', fontsize=11.2, color=MUT, ha='left')
Q = NOW['Q']; fu = NOW['fu90']
tiles = [('Passed within 30 days', pc(NOW['ev30'].get('pass', 0)), 'one evaluation bought'), ('Passed within 60 days', pc(NOW['ev60'].get('pass', 0)), 'one evaluation bought'),
         ('Passed within 90 days', pc(NOW['ev90'].get('pass', 0)), f"{pc(NOW['ev90'].get('running', 0))} still running, {pc(NOW['ev90'].get('fail', 0))} failed"),
         ('Failed within 90 days', pc(NOW['ev90'].get('fail', 0)), 'hit the max loss'),
         ('Paid within 90 days', pc(fu.get('paid', 0)), 'of funded accounts, from funding'), ('Blown before any payout', pc(fu.get('blown', 0)), 'of funded accounts'),
         ('Net per eval bought', usd(float(np.median(Q.net))), f'median; P10 {usd(np.percentile(Q.net, 10))}, P90 {usd(np.percentile(Q.net, 90))}'),
         ('Per account slot, per year', usd(NOW['ren']), 'long run, after $90 evals + $100/month')]
fig.text(.05, .923, 'EVALUATION', fontsize=9.5, color=MUT, fontweight='bold'); fig.text(.05, .848, 'FUNDED ACCOUNT', fontsize=9.5, color=MUT, fontweight='bold')
for i, (a_, b_, c_) in enumerate(tiles):
    r, cc = divmod(i, 4); x = .05 + cc * .2325; y = .857 - r * .075
    ax = fig.add_axes([x, y, .2175, .062]); ax.axis('off'); ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle='round,pad=0,rounding_size=.06', fc=CARD, ec=LINE, transform=ax.transAxes))
    ax.text(.06, .74, a_, fontsize=10.3, color=MUT, transform=ax.transAxes); ax.text(.06, .33, b_, fontsize=21, fontweight='bold', transform=ax.transAxes); ax.text(.06, .09, c_, fontsize=7.8, color=MUT, transform=ax.transAxes)
# ---- top-left: 90-day pass by single start year
YRS = list(range(2018, 2026)); ax = fig.add_axes([.075, .575, .45, .15]); xx = np.arange(len(YRS)); w = .38
for j, (k, col, lab) in enumerate((('OLD', GRAY, 'Fixed points (old)'), ('NOW', BLUE, 'Now'))):
    v = [float(ST[k]['ev90_yr'].get(y, np.nan)) for y in YRS]; ax.bar(xx + (j - .5) * w, v, w * .94, color=col, label=lab)
    for xi, vi in zip(xx, v): ax.text(xi + (j - .5) * w, vi + .015, f'{vi * 100:.0f}', ha='center', fontsize=7.2, color=INK)
ax.set_xticks(xx); ax.set_xticklabels([str(y) for y in YRS], fontsize=8.6); ax.set_ylim(0, 1.0); ax.yaxis.set_major_formatter(lambda v, p: pc(v)); ax.tick_params(labelsize=8.4, length=0)
ax.spines[['top', 'right', 'left']].set_visible(False); ax.grid(axis='y', color=LINE, lw=.6); ax.set_axisbelow(True)
ax.set_title('Evaluations passed within 90 days, by start year', loc='left', fontsize=12.5, fontweight='bold', pad=22); ax.legend(frameon=False, fontsize=8.6, loc='upper left', ncol=2, bbox_to_anchor=(0, 1.13))
fig.text(.075, .557, '2025 starts: evaluations bought Jan - Oct 2025 (each needs 90 days of data).', fontsize=7.8, color=MUT)
# ---- right: points per day by year (all 11 models, 1 contract each)
A8 = Z['ALL_CORRECT'][['day', 'model', 'pts', 'pa', 'usd']].copy(); NT = S5['NEWT'].copy(); NT['day'] = pd.to_datetime(NT.day)
ALL = pd.concat([A8, NT[['day', 'model', 'pts', 'pa', 'usd']]]); ALL['day'] = pd.to_datetime(ALL.day)
t0_, t1_ = pd.Timestamp('2018-02-01'), pd.Timestamp('2026-01-30'); ALL = ALL[(ALL.day >= t0_) & (ALL.day <= t1_)]
bdn = {y: len(pd.bdate_range(max(pd.Timestamp(f'{y}-01-01'), t0_), min(pd.Timestamp(f'{y}-12-31'), t1_))) for y in YRS}
pts_day = pd.Series({y: ALL[ALL.day.dt.year == y].pts.sum() / bdn[y] for y in YRS}); atr_day = pd.Series({y: ALL[ALL.day.dt.year == y].pa.sum() / bdn[y] for y in YRS}); yrs = [str(y) for y in YRS]
axb = fig.add_axes([.6, .672, .355, .053]); axb.bar(yrs, pts_day.values, color=BLUE, width=.62); axb.set_title('Points per day (all 11 models, 1 contract each)', loc='left', fontsize=11, fontweight='bold')
for i, v in enumerate(pts_day.values): axb.text(i, v + pts_day.max() * .04, f'{v:.0f}', ha='center', fontsize=7.4)
axb.set_ylim(0, pts_day.max() * 1.3); axb.set_yticks([]); axb.spines[['top', 'right', 'left']].set_visible(False); axb.tick_params(labelsize=8, length=0)
axc = fig.add_axes([.6, .575, .355, .053]); axc.bar(yrs, atr_day.values, color=BLUE, width=.62); axc.set_title('Same, in units of daily ATR', loc='left', fontsize=11, fontweight='bold')
for i, v in enumerate(atr_day.values): axc.text(i, v + atr_day.max() * .04, f'{v:.2f}', ha='center', fontsize=7.4)
axc.set_ylim(0, atr_day.max() * 1.3); axc.set_yticks([]); axc.spines[['top', 'right', 'left']].set_visible(False); axc.tick_params(labelsize=8, length=0)
fig.text(.6, .557, f'Best / worst year: {pts_day.max() / pts_day.min():.0f}x in points, {atr_day.max() / atr_day.min():.1f}x in ATR units.', fontsize=8.2, color=MUT)
def table(x, y, w, h, title, cols, rows, widths, aligns, fs=9.2, sub=None):
    ax = fig.add_axes([x, y, w, h]); ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0, 1.02, title, fontsize=12.5, fontweight='bold', transform=ax.transAxes, va='bottom')
    if sub: ax.text(1, 1.02, sub, fontsize=8.2, color=MUT, transform=ax.transAxes, va='bottom', ha='right')
    n = len(rows) + 1; rh = 1 / n; xs = np.r_[0, np.cumsum(widths)] / sum(widths)
    for j, c in enumerate(cols): ax.text(xs[j + 1] - .008 if aligns[j] == 'r' else xs[j] + .008, 1 - rh * .5, c, fontsize=fs - .6, fontweight='bold', color=MUT, ha='right' if aligns[j] == 'r' else 'left', va='center')
    ax.plot([0, 1], [1 - rh, 1 - rh], color=INK, lw=.9)
    for i, r in enumerate(rows):
        yy = 1 - rh * (i + 1.5)
        if i % 2 == 1: ax.add_patch(plt.Rectangle((0, 1 - rh * (i + 2)), 1, rh, fc=CARD, ec='none'))
        for j, v in enumerate(r): ax.text(xs[j + 1] - .008 if aligns[j] == 'r' else xs[j] + .008, yy, v, fontsize=fs, ha='right' if aligns[j] == 'r' else 'left', va='center')
def pq(s): return f'{usd(np.percentile(s, 10))} / {usd(np.median(s))} / {usd(np.percentile(s, 90))}'
def col(k):
    d = ST[k]; P = d['P12']; Qk = d['Q']; C = d['CH']
    return [f"{pc(d['ev30'].get('pass', 0))} / {pc(d['ev60'].get('pass', 0))} / {pc(d['ev90'].get('pass', 0))}", f"{pc(d['ev90_tr'])} / {pc(d['ev90_te'])}", pc(d['ev90'].get('fail', 0)),
            pc(d['fu90'].get('paid', 0)), pc(d['fu90'].get('blown', 0)), pc(float((P.n12 == 0).mean())), pq(Qk.net), pc(float((Qk.net > 0).mean())),
            f"{usd(d['ren'])}", f"{usd(d['ren_tr'])} / {usd(d['ren_te'])}", f"{usd(np.median(C.net_yr))}", f"{np.median(C.maxgap):.0f} days", pc(d['ts'])]
lab = ['Eval passed within 30 / 60 / 90 days', 'Passed within 90 days: 2019-21 / other starts', 'Eval failed within 90 days', 'Funded: paid within 90 days', 'Funded: blown before any payout',
       'Funded: no payout in the first 12 months', 'Net per eval bought (P10 / median / P90)', 'Evals that end in profit', 'Per account slot per year (long run)', '   2019-21 starts / other starts',
       'One account at a time from 2018: net per year', 'One account at a time: longest wait for a payout', 'Topstep 50K: eval passed within 90 days']
co, cv, cn = col('OLD'), col('VOL'), col('NOW'); rows = [[a_, b_, c_, d_] for a_, b_, c_, d_ in zip(lab, co, cv, cn)]
table(.05, .298, .9, .215, 'Old rules vs volatility-scaled vs now', ['', 'Fixed points (old)', 'Volatility-scaled', 'Now (+ flow models)'], rows, [3.0, 1.65, 1.65, 1.65], ['l', 'r', 'r', 'r'], fs=8.8,
      sub='same trades and entries for the first 8 models')
# per model
rng = np.random.default_rng(895); mr = []
for mname, g in ALL.groupby('model'):
    p = g.pts.values; bs = rng.choice(p, (5000, len(p))).mean(1); w_, lo_ = p[p > 0].sum(), -p[p < 0].sum(); top = np.sort(p)[::-1][:max(1, int(round(.1 * len(p))))].sum()
    cum = np.cumsum(p); dd = (cum - np.maximum.accumulate(cum)).min(); yr = g.day.dt.year.values; trm = (yr >= 2019) & (yr <= 2021)
    mr.append(dict(usd=g.usd.sum(), r=[f'{len(p) / ((t1_ - t0_).days / 365.25):.0f}', pc((p > 0).mean()), f'{p.mean():+.1f}', f'{np.median(p):+.1f}', f'{p.mean() / (p.std(ddof=1) / np.sqrt(len(p))):.1f}',
                                    f'{np.percentile(bs, 2.5):+.0f} to {np.percentile(bs, 97.5):+.0f}', f'{w_ / lo_:.2f}', pc(top / p.sum()), f'{dd:,.0f}', f'{np.nanmean(g.pa):+.3f}', f'{p[trm].mean():+.1f} / {p[~trm].mean():+.1f}']))
mr = sorted(mr, key=lambda z: -z['usd']); mrows = [[f'Model {i + 1}'] + z['r'] for i, z in enumerate(mr)]
table(.05, .077, .9, .192, 'Per model (1 contract, NQ points after costs)', ['Model', 'Trades/yr', 'Win', 'Mean', 'Median', 't', '95% CI of mean', 'PF', 'Top 10% share', 'Max DD', 'Per ATR', 'Train / test'],
      mrows, [1.05, .85, .65, .7, .75, .5, 1.3, .55, 1.05, .8, .8, 1.15], ['l'] + ['r'] * 11, fs=8.3)
fig.text(.05, .060, 'Top 10% share = share of total points from the best 10% of trades (above 100% means the rest net lose). Per ATR = mean points per trade / prior-day ATR(14). Train = 2019-21.', fontsize=8.0, color=MUT)
fig.text(.05, .048, 'Funded: 5 qualifying days, 50% / $2,000 payout cap, 90% split. Per account slot per year = all payouts minus $90 per eval and $100 a month, over all starts to Jun 2024.', fontsize=8.0, color=MUT)
fig.text(.05, .036, 'Three of the 11 models trade calendar-flow days and enter on 15m vector flips. Topstep row: same trades through a separate rule engine without the eval de-risk step.', fontsize=8.0, color=MUT)
fig.text(.05, .024, 'Simulation of a rule-based algorithm on historical data; past results do not guarantee future results. Not financial advice.', fontsize=8.0, color=MUT)
fig.savefig('/home/claude/fartpie/xs/algo_stats_shareable_892.png', dpi=200, facecolor='white'); print('saved')
