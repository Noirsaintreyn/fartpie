"""Shareable chart for report 892b: the 8-model prop algo with proper stats (every start day, distributions, funded outcomes), fixed-point vs volatility-scaled rules."""
import pickle, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt; from matplotlib.patches import FancyBboxPatch
Z = pickle.load(open('/home/claude/data833/r892b.pkl', 'rb'))
NEW, OLD = 'CORRECT', 'OLD'
BLUE, GRAY, INK, MUT, LINE, CARD = '#257de0', '#a3a3a3', '#191919', '#666666', '#e3e3e3', '#f6f7f9'
plt.rcParams.update({'text.parse_math': False, 'font.family': 'DejaVu Sans', 'text.color': INK, 'axes.edgecolor': LINE, 'axes.labelcolor': MUT, 'xtick.color': MUT, 'ytick.color': MUT})
pc = lambda x: f'{x * 100:.0f}%'
def usd(x): return f'-${-x:,.0f}' if x < 0 else f'${x:,.0f}'
ev = {k: Z[f'ev_{k}'] for k in (OLD, NEW)}; fu = {k: Z[f'fu_{k}'] for k in (OLD, NEW)}; net = {k: Z[f'net_{k}'] for k in (OLD, NEW)}; ch = {k: Z[f'chain_{k}'] for k in (OLD, NEW)}
g = lambda k, grp, c, s: float(ev[k][grp][c].get(s, 0.0))
n_starts = len(Z['RES'][NEW][Z['RES'][NEW].start <= '2025-10-31'])
fig = plt.figure(figsize=(12, 17.6), dpi=200, facecolor='white')
fig.text(.05, .968, 'Prop algo backtest: NQ futures, 8 models', fontsize=25, fontweight='bold', ha='left')
fig.text(.05, .951, f'Lucid 50K rules, Feb 2018 - Jan 2026. An evaluation started on every trading day ({n_starts:,} starts), so these are rates, not one lucky path.', fontsize=11.2, color=MUT, ha='left')
fig.text(.05, .937, 'Volatility-scaled rules: exits in ATR units, contracts sized for equal dollar risk. A fixed point move is not the same trade in 2019 and 2025.', fontsize=11.2, color=MUT, ha='left')
# ---- tiles
P12 = fu[NEW]['P12']; Q = net[NEW]
tiles = [('Passed within 30 days', pc(g(NEW, 'all', 30, 'pass')), 'one evaluation bought'), ('Passed within 60 days', pc(g(NEW, 'all', 60, 'pass')), 'one evaluation bought'),
         ('Passed within 90 days', pc(g(NEW, 'all', 90, 'pass')), f"{pc(g(NEW, 'all', 90, 'running'))} still running, {pc(g(NEW, 'all', 90, 'fail'))} failed"),
         ('Failed within 90 days', pc(g(NEW, 'all', 90, 'fail')), 'hit the max loss'),
         ('Paid within 90 days', pc(float(fu[NEW]['ft'][90].get('paid', 0))), 'of funded accounts, from funding'),
         ('Blown before any payout', pc(float(fu[NEW]['ft'][90].get('blown', 0))), 'of funded accounts'),
         ('Net per eval bought', usd(float(np.median(Q.net))), f'median; P10 {usd(np.percentile(Q.net, 10))}, P90 {usd(np.percentile(Q.net, 90))}'),
         ('Evals that end in profit', pc(float((Q.net > 0).mean())), f'payouts minus the $90 fee; mean {usd(Q.net.mean())}')]
fig.text(.05, .918, 'EVALUATION', fontsize=9.5, color=MUT, fontweight='bold'); fig.text(.05, .838, 'FUNDED ACCOUNT', fontsize=9.5, color=MUT, fontweight='bold')
for i, (a, b, c) in enumerate(tiles):
    r, cc = divmod(i, 4); x = .05 + cc * .2325; y = .848 - r * .08
    ax = fig.add_axes([x, y, .2175, .066]); ax.axis('off'); ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle='round,pad=0,rounding_size=.06', fc=CARD, ec=LINE, transform=ax.transAxes))
    ax.text(.06, .74, a, fontsize=10.3, color=MUT, transform=ax.transAxes); ax.text(.06, .33, b, fontsize=21, fontweight='bold', transform=ax.transAxes); ax.text(.06, .09, c, fontsize=7.8, color=MUT, transform=ax.transAxes)
# ---- panel A: 90-day pass by start era, fixed vs scaled
ERAS = ['2018-19', '2020-21', '2022', '2023', '2024-26']
ax = fig.add_axes([.075, .548, .43, .148]); xx = np.arange(len(ERAS)); w = .36
for j, (k, col, lab) in enumerate(((OLD, GRAY, 'Fixed points (old)'), (NEW, BLUE, 'Volatility-scaled'))):
    v = [g(k, e, 90, 'pass') for e in ERAS]; ax.bar(xx + (j - .5) * w, v, w * .94, color=col, label=lab)
    for xi, vi in zip(xx, v): ax.text(xi + (j - .5) * w, vi + .015, pc(vi), ha='center', fontsize=7.6, color=INK)
ax.set_xticks(xx); ax.set_xticklabels(ERAS, fontsize=9); ax.set_ylim(0, .95); ax.yaxis.set_major_formatter(lambda v, p: pc(v)); ax.tick_params(labelsize=8.5, length=0)
ax.spines[['top', 'right', 'left']].set_visible(False); ax.grid(axis='y', color=LINE, lw=.6); ax.set_axisbelow(True)
ax.set_title('Evaluations passed within 90 days, by start year', loc='left', fontsize=12.5, fontweight='bold', pad=22); ax.legend(frameon=False, fontsize=8.6, loc='upper left', ncol=2, bbox_to_anchor=(0, 1.13))
# ---- panel B: pts/day by year, raw vs per ATR (two panels, one axis each)
Y = Z['Yr_' + NEW].loc[2018:2025]; yrs = [str(y) for y in Y.index]
axb = fig.add_axes([.585, .642, .37, .054]); axb.bar(yrs, Y.pts_day, color=BLUE, width=.62); axb.set_title('Points per day (all 8 models, 1 contract each)', loc='left', fontsize=11, fontweight='bold')
for i, v in enumerate(Y.pts_day): axb.text(i, v + .8, f'{v:.0f}', ha='center', fontsize=7.4)
axb.set_ylim(0, Y.pts_day.max() * 1.3); axb.set_yticks([]); axb.spines[['top', 'right', 'left']].set_visible(False); axb.tick_params(labelsize=8, length=0)
axc = fig.add_axes([.585, .548, .37, .054]); axc.bar(yrs, Y.atr_day, color=BLUE, width=.62); axc.set_title('Same, in units of daily ATR', loc='left', fontsize=11, fontweight='bold')
for i, v in enumerate(Y.atr_day): axc.text(i, v + .004, f'{v:.2f}', ha='center', fontsize=7.4)
axc.set_ylim(0, Y.atr_day.max() * 1.3); axc.set_yticks([]); axc.spines[['top', 'right', 'left']].set_visible(False); axc.tick_params(labelsize=8, length=0)
rr, ra = Y.pts_day.max() / Y.pts_day.min(), Y.atr_day.max() / Y.atr_day.min()
fig.text(.585, .530, f'Best / worst year: {rr:.0f}x in points, {ra:.1f}x in ATR units.', fontsize=8.2, color=MUT); fig.text(.585, .519, 'Most of the yearly skew is volatility, not edge.', fontsize=8.2, color=MUT)
# ---- table helper
def table(x, y, w, h, title, cols, rows, widths, aligns, fs=9.2, bold_last=False, sub=None):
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
# ---- comparison table
def pq(s): return f'{usd(np.percentile(s, 10))} / {usd(np.median(s))} / {usd(np.percentile(s, 90))}'
O6 = Z['O6']; tp = lambda k: (O6[(k, 'Topstep Combine 1-step, TopstepX (no DLL)')].s90 == 'pass').mean()
def col(k):
    F = fu[k]; P = F['P12']; Qk = net[k]; C = ch[k]
    return [pc(g(k, 'all', 30, 'pass')) + ' / ' + pc(g(k, 'all', 60, 'pass')) + ' / ' + pc(g(k, 'all', 90, 'pass')), pc(g(k, 'train', 90, 'pass')) + ' / ' + pc(g(k, 'test', 90, 'pass')),
            pc(g(k, 'all', 90, 'fail')), pc(float(F['ft'][90].get('paid', 0))), pc(float(F['ft'][90].get('blown', 0))), pc(float((P.n12 == 0).mean())), pq(P.usd12),
            pq(Qk.net), pc(float((Qk.net > 0).mean())), pq(C.net_yr), f"{np.median(C.maxgap):.0f} days", pc(tp(k))]
lab = ['Eval passed within 30 / 60 / 90 days', 'Passed within 90 days: 2019-21 / 2018 + 2022-25 starts', 'Eval failed within 90 days', 'Funded: paid within 90 days',
       'Funded: blown before any payout', 'Funded: no payout in the first 12 months', 'Funded: paid in first 12 months (P10 / median / P90)', 'Net per eval bought (P10 / median / P90)',
       'Evals that end in profit', 'One account at a time: net per year (P10 / med / P90)', 'One account at a time: longest wait for a payout', 'Topstep 50K: eval passed within 90 days']
co, cn = col(OLD), col(NEW); rows = [[a, b, c] for a, b, c in zip(lab, co, cn)]
table(.05, .282, .9, .2, 'Fixed points vs volatility-scaled rules', ['', 'Fixed points (old)', 'Volatility-scaled'], rows, [3.3, 1.9, 1.9], ['l', 'r', 'r'], fs=9.0,
      sub='same trades and entries; only exits in ATR units and contract counts change')
# ---- per model table (volatility-scaled exits, 1 contract)
M = Z['M_' + NEW].sort_values('usd', ascending=False).reset_index(drop=True)
mr = [[f'Model {i + 1}', f'{r.per_yr:.0f}', pc(r.win), f'{r["mean"]:+.1f}', f'{r["median"]:+.1f}', f'{r.t:.1f}', f'{r.ci_lo:+.0f} to {r.ci_hi:+.0f}', f'{r.pf:.2f}', pc(r.top10),
       f'{r.maxdd:,.0f}', f'{r.pa:+.3f}', f'{r.m_train:+.1f} / {r.m_test:+.1f}'] for i, r in M.iterrows()]
table(.05, .078, .9, .168, 'Per model (1 contract, NQ points after costs)', ['Model', 'Trades/yr', 'Win', 'Mean', 'Median', 't', '95% CI of mean', 'PF', 'Top 10% share', 'Max DD', 'Per ATR', 'Train / test'],
      mr, [1.05, .85, .65, .7, .75, .5, 1.3, .55, 1.05, .8, .8, 1.15], ['l', 'r', 'r', 'r', 'r', 'r', 'r', 'r', 'r', 'r', 'r', 'r'], fs=8.6,
      sub=f'models correlate {Z["corr_" + NEW].values[np.triu_indices(8, 1)].mean():+.2f} on average (daily points)')
fig.text(.05, .060, 'Top 10% share = share of the model\'s total points made by its best 10% of trades (above 100% means the other 90% net lose). Per ATR = mean points per trade / prior-day ATR(14).', fontsize=8.1, color=MUT)
fig.text(.05, .047, 'Train = 2019-21, test = 2018 and 2022-26. Funded: 5 qualifying days, 50% / $2,000 payout cap, 90% split. One account at a time: re-run from every 2018 start day,', fontsize=8.1, color=MUT); fig.text(.05, .036, 'fees $90 per eval + $100 a month. Volatility-scaled: stops and targets fixed in points now scale with the 20-day range; contracts scale with ATR (equal dollar risk).', fontsize=8.1, color=MUT)
fig.text(.05, .024, 'Simulation of a rule-based algorithm on historical data; past results do not guarantee future results. Not financial advice.', fontsize=8.1, color=MUT)
fig.savefig('/home/claude/fartpie/xs/algo_stats_shareable_892.png', dpi=200, facecolor='white'); print('saved')
