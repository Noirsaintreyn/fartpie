"""Shareable chart for report 904: fast-pass evaluation (one bracket trade a day, coin-flip direction, WORST fills) + the 11-model algo on the funded account, LucidFlex 50K (DLL off, 40%), no monthly fee.
Compared with the algo passing the evaluation itself. No vector wording (Rey, Dec 26)."""
import pickle, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker; from matplotlib.patches import FancyBboxPatch
CH = pickle.load(open('/home/claude/data833/r904_stop_chart.pkl', 'rb')); CT = pickle.load(open('/home/claude/data833/r904_tv_chart.pkl', 'rb'))
R0, R1, R2, RTV = CH['NOW OFF-40'], CH['NOW OFF-50 lock x1.5'], CH['BRACKET-coin OFF-40'], CT['BRACKET-coin OFF-40']
PRICE = {id(R0): 115, id(R1): 130, id(R2): 115, id(RTV): 115}
Z = pickle.load(open('/home/claude/data833/r892b.pkl', 'rb')); S5 = pickle.load(open('/home/claude/data833/r895.pkl', 'rb'))
BLUE, GRAY, INK, MUT, LINE, CARD = '#257de0', '#a3a3a3', '#191919', '#666666', '#e3e3e3', '#f6f7f9'
plt.rcParams.update({'text.parse_math': False, 'font.family': 'DejaVu Sans', 'text.color': INK, 'axes.edgecolor': LINE, 'axes.labelcolor': MUT, 'xtick.color': MUT, 'ytick.color': MUT})
pc = lambda x: f'{x * 100:.0f}%'
def usd(x): return f'-${-x:,.0f}' if x < 0 else f'${x:,.0f}'
YRS = list(range(2018, 2026)); DEND = pd.Timestamp('2026-01-30')
def cal(R, price):
    # calendar accounting over the full history: every fee and payout on its own date, slot time counted in the year it passes
    cash, tim = {}, {}
    for r in R.itertuples():
        for d in r.tdays: cash[d.year] = cash.get(d.year, 0.0) - price
        for d, x in r.pays: cash[d.year] = cash.get(d.year, 0.0) + x
        s0, e0 = r.start, max(r.end, r.start + pd.Timedelta(days=1))
        for y in range(s0.year, e0.year + 1):
            a_, b_ = max(s0, pd.Timestamp(f'{y}-01-01')), min(e0, pd.Timestamp(f'{y + 1}-01-01'))
            if b_ > a_: tim[y] = tim.get(y, 0.0) + (b_ - a_).days
    rate = lambda ys: sum(cash.get(y, 0) for y in ys) / max(sum(tim.get(y, 0) for y in ys), 1) * 365.25
    allys = sorted(tim)
    return dict(all=rate(allys), tr=rate([2019, 2020, 2021]), te=rate([y for y in allys if not 2019 <= y <= 2021]), yr={y: rate([y]) for y in allys})
def stats(R, price):
    C = cal(R, price); E = R[R.start <= '2025-10-31']; Q = R[R.start <= '2024-06-30']; F = R[R.funded & ((R.npay > 0) | (R.fr == 'lost'))]
    E30 = R[R.start <= '2025-12-31']
    return dict(R=R, n=len(R), f14=(E.dtf <= 14).mean(), f30=(E.dtf <= 30).mean(), f60=(E.dtf <= 60).mean(), f90=(E.dtf <= 90).mean(), tries=E.tries.mean(), fees=E[E.funded].fees.mean(),
                blown=(F.npay == 0).mean(), npay=Q.npay.mean(), paid=Q.paid.mean(), net=Q.net, pos=(Q.net > 0).mean(), fp=E.first_pay.median(), fp60=(E.first_pay <= 60).mean(),
                rate=C['all'], rtr=C['tr'], rte=C['te'], ryr={y: C['yr'].get(y, np.nan) for y in YRS}, f30yr={y: (E30[E30.yr == y].dtf <= 30).mean() for y in YRS},
                blyr={y: (F[F.kp.dt.year == y].npay == 0).mean() for y in YRS}, era={y: C['yr'][y] for y in range(2019, 2026)})
S0, S1, S2, STV = stats(R0, 115), stats(R1, 130), stats(R2, 115), stats(RTV, 115)
fig = plt.figure(figsize=(12, 19.4), dpi=200, facecolor='white')
fig.text(.05, .972, 'Prop algo backtest: fast-pass eval + 11-model funded algo', fontsize=22, fontweight='bold', ha='left')
fig.text(.05, .958, f"NQ futures, LucidFlex 50K (no daily loss limit, 40% consistency), full history Feb 2018 - Jan 30 2026. An account bought on every trading day ({S2['n']:,} starts),", fontsize=10.4, color=MUT, ha='left')
fig.text(.05, .947, 'reset after every failed evaluation until funded, then the 11-model algo trades the funded account.', fontsize=10.4, color=MUT, ha='left')
fig.text(.05, .936, 'WORST FILLS: whenever a 5-minute bar touches both the target and the stop, the stop is counted.', fontsize=10.4, color=INK, fontweight='bold', ha='left')
tiles = [('Funded within 14 days', pc(S2['f14']), 'of accounts bought, resets included'), ('Funded within 30 days', pc(S2['f30']), f"vs {pc(S0['f30'])} when the algo passes the eval"),
         ('Evaluations until funded', f"{S2['tries']:.1f}", f"average; fees until funded {usd(S2['fees'])}"), ('First payout', f"{S2['fp']:.0f} days", f"median, from purchase (algo eval: {S0['fp']:.0f})"),
         ('Blown before any payout', pc(S2['blown']), f"of funded accounts (algo eval: {pc(S0['blown'])})"), ('Payouts per account', f"{S2['npay']:.2f}", f"average {usd(S2['paid'])} paid out (bought to Jun 2024)"),
         ('Net per account bought', usd(float(np.median(S2['net']))), f"median; P10 {usd(np.percentile(S2['net'], 10))}, P90 {usd(np.percentile(S2['net'], 90))}"),
         ('Per account slot, per year', usd(S2['rate']), f"vs {usd(S0['rate'])} with the algo passing the eval")]
fig.text(.05, .922, 'GETTING FUNDED', fontsize=9.5, color=MUT, fontweight='bold'); fig.text(.05, .851, 'FUNDED ACCOUNT', fontsize=9.5, color=MUT, fontweight='bold')
for i, (a_, b_, c_) in enumerate(tiles):
    r, cc = divmod(i, 4); x = .05 + cc * .2325; y = .860 - r * .075
    ax = fig.add_axes([x, y, .2175, .062]); ax.axis('off'); ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle='round,pad=0,rounding_size=.06', fc=CARD, ec=LINE, transform=ax.transAxes))
    ax.text(.06, .74, a_, fontsize=10.3, color=MUT, transform=ax.transAxes); ax.text(.06, .33, b_, fontsize=21, fontweight='bold', transform=ax.transAxes); ax.text(.06, .09, c_, fontsize=7.6, color=MUT, transform=ax.transAxes)
# ---- top-left: $ per slot per year, by single start year
ax = fig.add_axes([.075, .585, .45, .15]); xx = np.arange(len(YRS)); w = .38
for j, (S, col, lab) in enumerate(((S0, GRAY, 'Algo passes the eval'), (S2, BLUE, 'Fast-pass eval (worst fills)'))):
    v = [S['ryr'][y] for y in YRS]; ax.bar(xx + (j - .5) * w, v, w * .94, color=col, label=lab)
    for xi, vi in zip(xx, v): ax.text(xi + (j - .5) * w, vi + 300, f'{vi / 1000:.1f}k', ha='center', fontsize=6.8, color=INK)
ax.set_xticks(xx); ax.set_xticklabels([str(y) for y in YRS], fontsize=8.6); ax.set_ylim(0, max(max(S2['ryr'].values()), max(S0['ryr'].values())) * 1.28)
ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(4000)); ax.yaxis.set_major_formatter(lambda v, p: f'${v / 1000:.0f}k'); ax.tick_params(labelsize=8.4, length=0)
ax.spines[['top', 'right', 'left']].set_visible(False); ax.grid(axis='y', color=LINE, lw=.6); ax.set_axisbelow(True)
ax.set_title('Per account slot per year, by calendar year', loc='left', fontsize=12.5, fontweight='bold', pad=10); ax.legend(frameon=False, fontsize=8.6, loc='upper left', ncol=2)
fig.text(.075, .567, 'Fees and payouts counted on their own dates. 2018 includes the warm-up (first accounts bought Feb 2018).', fontsize=7.6, color=MUT)
# ---- right: funded within 30 days, and blown before any payout, by start year
def small(axpos, key, title, fmt):
    a = fig.add_axes(axpos); w2 = .4
    for j, (S, col) in enumerate(((S0, GRAY), (S2, BLUE))):
        v = [S[key][y] for y in YRS]; a.bar(xx + (j - .5) * w2, v, w2 * .94, color=col)
        for xi, vi in zip(xx, v): a.text(xi + (j - .5) * w2, vi + .03, fmt(vi), ha='center', fontsize=6.0, color=INK)
    a.set_xticks(xx); a.set_xticklabels([str(y)[2:] for y in YRS], fontsize=7.8); a.set_ylim(0, 1.25); a.set_yticks([]); a.spines[['top', 'right', 'left']].set_visible(False); a.tick_params(length=0)
    a.set_title(title, loc='left', fontsize=11, fontweight='bold')
small([.6, .682, .355, .053], 'f30yr', 'Funded within 30 days, by start year', lambda v: f'{v * 100:.0f}')
small([.6, .585, .355, .053], 'blyr', 'Blown before any payout, by year funded', lambda v: f'{v * 100:.0f}')
fig.text(.6, .567, 'Gray = the algo passes the eval; blue = fast-pass eval. Percent.', fontsize=7.8, color=MUT)
# ---- how the evaluation is passed
axr = fig.add_axes([.05, .468, .9, .072]); axr.axis('off'); axr.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle='round,pad=0,rounding_size=.03', fc=CARD, ec=LINE, transform=axr.transAxes))
axr.text(.018, .80, 'How the evaluation is passed', fontsize=12, fontweight='bold', transform=axr.transAxes)
for i, t in enumerate(['One trade a day, 4 NQ minis, entered at the 09:30 open, direction by coin flip (no edge assumed). Profit target $3,000, max loss $2,000 end of day, 40% consistency.',
                       'Day 1 and 2: target $1,200 (15.25 points), stop at the max loss (24.75 points). Day 3: target $600 (7.75 points), stop at the locked floor (28.5 points).',
                       f"A stop = failed: reset ($115, Lucid Oct 2026) and start again. Passes in 3 trading days {pc(1 / S2['tries'])} of the time with worst fills; the funded account then trades the 11-model algo."]):
    axr.text(.018, .56 - i * .21, t, fontsize=8.6, color=INK, transform=axr.transAxes)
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
def col(S):
    e = S['era']
    return [f"{pc(S['f14'])} / {pc(S['f30'])} / {pc(S['f60'])} / {pc(S['f90'])}", f"{S['tries']:.1f}", usd(S['fees']), f"{S['fp']:.0f} days", pc(S['fp60']), pc(S['blown']),
            f"{S['npay']:.2f} / {usd(S['paid'])}", f"{usd(np.percentile(S['net'], 10))} / {usd(np.median(S['net']))} / {usd(np.percentile(S['net'], 90))}", pc(S['pos']),
            usd(S['rate']), f"{usd(S['rtr'])} / {usd(S['rte'])}", f"{usd(min(e.values()))} / {usd(max(e.values()))}"]
lab = ['Funded within 14 / 30 / 60 / 90 days', 'Evaluations bought until funded', 'Fees until funded', 'First payout (median, from purchase)', 'First payout within 60 days',
       'Funded: blown before any payout', 'Payouts per account bought (count / $)', 'Net per account bought (P10 / median / P90)', 'Accounts that end in profit',
       'Per account slot per year (long run)', '   2019-21 / other years', '   Worst year / best year (2019-2025)']
c0, c1, c2 = col(S0), col(S1), col(S2); rows = [[a_, b_, c_, d_] for a_, b_, c_, d_ in zip(lab, c0, c1, c2)]
table(.05, .235, .9, .2, 'Three ways to get funded, same funded algo', ['', 'Algo passes the eval', 'Algo eval, 1.5x size + day stop', 'Fast-pass eval (worst fills)'], rows,
      [2.9, 1.6, 1.75, 1.75], ['l', 'r', 'r', 'r'], fs=8.7, sub='middle column: 50% consistency account, stop for the day at +$1,500')
# ---- per model (funded algo, 1 contract)
A8 = Z['ALL_CORRECT'][['day', 'model', 'pts', 'pa', 'usd']].copy(); NT = S5['NEWT'].copy(); NT['day'] = pd.to_datetime(NT.day)
ALL = pd.concat([A8, NT[['day', 'model', 'pts', 'pa', 'usd']]]); ALL['day'] = pd.to_datetime(ALL.day)
t0_, t1_ = pd.Timestamp('2018-02-01'), pd.Timestamp('2026-01-30'); ALL = ALL[(ALL.day >= t0_) & (ALL.day <= t1_)]
rng = np.random.default_rng(895); mr = []
for mname, g in ALL.groupby('model'):
    p = g.pts.values; bs = rng.choice(p, (5000, len(p))).mean(1); w_, lo_ = p[p > 0].sum(), -p[p < 0].sum(); top = np.sort(p)[::-1][:max(1, int(round(.1 * len(p))))].sum()
    cum = np.cumsum(p); dd = (cum - np.maximum.accumulate(cum)).min(); yr = g.day.dt.year.values; trm = (yr >= 2019) & (yr <= 2021)
    mr.append(dict(usd=g.usd.sum(), r=[f'{len(p) / ((t1_ - t0_).days / 365.25):.0f}', pc((p > 0).mean()), f'{p.mean():+.1f}', f'{np.median(p):+.1f}', f'{p.mean() / (p.std(ddof=1) / np.sqrt(len(p))):.1f}',
                                    f'{np.percentile(bs, 2.5):+.0f} to {np.percentile(bs, 97.5):+.0f}', f'{w_ / lo_:.2f}', pc(top / p.sum()), f'{dd:,.0f}', f'{np.nanmean(g.pa):+.3f}', f'{p[trm].mean():+.1f} / {p[~trm].mean():+.1f}']))
mr = sorted(mr, key=lambda z: -z['usd']); mrows = [[f'Model {i + 1}'] + z['r'] for i, z in enumerate(mr)]
table(.05, .052, .9, .152, 'Funded algo, per model (1 contract, NQ points after costs)', ['Model', 'Trades/yr', 'Win', 'Mean', 'Median', 't', '95% CI of mean', 'PF', 'Top 10% share', 'Max DD', 'Per ATR', 'Train / test'],
      mrows, [1.05, .85, .65, .7, .75, .5, 1.3, .55, 1.05, .8, .8, 1.15], ['l'] + ['r'] * 11, fs=7.9)
fig.text(.05, .041, "Per account slot per year = all payouts minus every evaluation and reset fee, over all account time, Feb 2018 - Jan 30 2026 (LucidFlex is a one-time fee). Per-account rows: bought to Jun 2024 (all finished).", fontsize=7.6, color=MUT)
fig.text(.05, .032, f"With normal fills (TradingView bar path) the fast-pass eval gives {usd(STV['rate'])} per slot-year and {pc(STV['f30'])} funded within 30 days. Train = calendar 2019-21. Blown: accounts with an outcome.", fontsize=7.6, color=MUT)
fig.text(.05, .023, 'Funded: 5 qualifying days of $150, payout 50% of profit up to $2,000, 90% split, live after 5 payouts.', fontsize=7.6, color=MUT)
fig.text(.05, .014, 'Simulation of a rule-based algorithm on historical data; past results do not guarantee future results. Not financial advice.', fontsize=7.6, color=MUT)
fig.savefig('/home/claude/fartpie/xs/algo_stats_shareable_904.png', dpi=200, facecolor='white'); print('saved')
print({k: (round(S['rate']), round(S['rtr']), round(S['rte']), round(S['blown'], 3), round(S['f30'], 3)) for k, S in (('old', S0), ('x1.5', S1), ('fast', S2), ('tv', STV))})
