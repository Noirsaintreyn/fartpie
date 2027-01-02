"""996: tier A (4 slots, 86 names, 15m entries, exit 4h vector + SPY daily) backtest outputs for the live channel and the site:
JSON (stats, curves, monthly matrix, trades) + two PNG cards (growth of $1 vs SPY/QQQ; monthly heatmap). Run with python -I."""
import json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import matplotlib, matplotlib.ticker; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
OUT = '/home/claude/data996/'; COST, N = .0002, 4
LO, HI = pd.Timestamp('2019-01-02'), pd.Timestamp('2026-09-14 23:59')
def yd(p):
    r = json.load(open(p))['chart']['result'][0]; q = r['indicators']['quote'][0]
    return pd.Series(q['close'], index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna()
PX = {tk: yd(f'/home/claude/data980/raw/{tk}_1d.json') for tk in open('/home/claude/data980/names.txt').read().split()}
QQQ = yd('/home/claude/data986/raw/QQQ_1d.json'); SPY = PX['SPY']
T = pd.read_pickle('/home/claude/data938/t981.pkl'); A = T[T.TIER == 'A'].copy()
B = pd.DataFrame(dict(tk=A.tk, t_in=A.t, px_in=A.c, t_out=A.exit_new, px_out=A.c * (1 + A.r_new))).sort_values('t_in').reset_index(drop=True)
B = B[(B.t_in >= LO) & (B.t_in <= HI)].reset_index(drop=True); B['t_out'] = B.t_out.clip(upper=HI)
days = SPY[(SPY.index >= LO.normalize()) & (SPY.index <= HI)].index
cash, opn, eq, done, last = 1.0, {}, [], [], {}; bi = 0
for d in days:
    de = d + pd.Timedelta('16h'); evs = []
    while bi < len(B) and B.t_in.iat[bi] <= de: evs.append(('in', B.t_in.iat[bi], bi)); bi += 1
    for tk, p in list(opn.items()):
        if p['t_out'] <= de: evs.append(('out', p['t_out'], tk))
    evs.sort(key=lambda e: (e[1], 0 if e[0] == 'out' else 1))
    for kind, t, x in evs:
        if kind == 'out':
            if x in opn:
                p = opn.pop(x); cash += p['sh'] * p['px_out'] * (1 - COST); done.append(dict(tk=x, t_in=p['t_in'], t_out=p['t_out'], px_in=p['px_in'], px_out=p['px_out'], ret=p['px_out'] / p['px_in'] - 1 - COST))
        else:
            r = B.iloc[x]
            if r.tk in opn or len(opn) >= N or not (r.t_out > r.t_in): continue
            mtm = cash + sum(p['sh'] * last.get(tk, p['px_in']) for tk, p in opn.items()); alloc = min(mtm / N, cash)
            if alloc <= 0: continue
            cash -= alloc; opn[r.tk] = dict(sh=alloc / r.px_in, px_in=r.px_in, px_out=r.px_out, t_in=r.t_in, t_out=r.t_out)
    val = cash
    for tk, p in opn.items():
        s = PX.get(tk); c = s.get(d) if s is not None else None
        if c is None or not np.isfinite(c): c = last.get(tk, p['px_in'])
        last[tk] = c; val += p['sh'] * c
    eq.append((d, val, len(opn)))
E = pd.DataFrame(eq, columns=['d', 'equity', 'n']).set_index('d'); R = pd.DataFrame(done)
def stats(e):
    yrs = (e.index[-1] - e.index[0]).days / 365.25; dr = e.pct_change().dropna()
    return dict(cagr=e.iat[-1] ** (1 / yrs) - 1 if e.iat[0] == 1 else (e.iat[-1] / e.iat[0]) ** (1 / yrs) - 1, dd=(e / e.cummax() - 1).min(), sharpe=dr.mean() / dr.std() * np.sqrt(252))
spy = SPY.reindex(E.index).ffill(); qqq = QQQ.reindex(E.index).ffill(); spy, qqq = spy / spy.iat[0], qqq / qqq.iat[0]
full = stats(E.equity); S_ = stats(spy); Q_ = stats(qqq)
per = {}
for lab, a, b in (('2019-21', '2019-01-01', '2021-12-31'), ('2022-26', '2022-01-01', '2026-12-31'), ('2019-26', '2019-01-01', '2026-12-31')):
    per[lab] = {k: stats(v.loc[a:b] / v.loc[a:b].iat[0]) for k, v in (('book', E.equity), ('spy', spy), ('qqq', qqq))}
M = E.equity.resample('ME').last(); mret = M.pct_change(); mret.iloc[0] = M.iat[0] - 1
Y = E.equity.resample('YE').last(); yret = Y.pct_change(); yret.iloc[0] = Y.iat[0] - 1
mat = {int(y): [None] * 12 for y in sorted(set(mret.index.year))}
for d, v in mret.items(): mat[d.year][d.month - 1] = round(float(v) * 100, 1)
wins, losses = R[R.ret > 0], R[R.ret <= 0]; yrs = (E.index[-1] - E.index[0]).days / 365.25
hold = (pd.to_datetime(R.t_out) - pd.to_datetime(R.t_in)).dt.days
st = dict(cagr=full['cagr'], dd=full['dd'], sharpe=full['sharpe'], trades_per_year=len(R) / yrs, win=len(wins) / len(R), avg_win=wins.ret.mean(), avg_loss=losses.ret.mean(),
          payoff=wins.ret.mean() / -losses.ret.mean(), hold_days=float(hold.median()), invested=float((E.n > 0).mean()), slots_used=float(E.n.mean()), n_trades=len(R),
          months_up=float((mret > 0).mean()), best_month=float(mret.max()), worst_month=float(mret.min()), spy=S_, qqq=Q_,
          worst_streak=int(max((sum(1 for _ in g) for k, g in __import__('itertools').groupby(R.ret <= 0) if k), default=0)))
k = np.unique(np.r_[np.linspace(0, len(E) - 1, 500).astype(int), len(E) - 1])
curve = dict(t=[int(pd.Timestamp(E.index[i]).timestamp() * 1000) for i in k], book=[round(float(E.equity.iat[i]), 4) for i in k], spy=[round(float(spy.iat[i]), 4) for i in k], qqq=[round(float(qqq.iat[i]), 4) for i in k])
fmt = lambda x: round(float(x), 4)
J = dict(name='Tier A tree', asof=str(E.index[-1].date()), start=str(E.index[0].date()), slots=N, universe=int(T.tk.nunique()),
         stats={k_: (fmt(v) if isinstance(v, (float, np.floating)) else ({kk: fmt(vv) for kk, vv in v.items()} if isinstance(v, dict) else v)) for k_, v in st.items()},
         periods={lab: {k_: {kk: fmt(vv) for kk, vv in v.items()} for k_, v in d_.items()} for lab, d_ in per.items()},
         monthly=mat, yearly={int(d.year): round(float(v) * 100, 1) for d, v in yret.items()}, curve=curve,
         trades=[dict(tk=r.tk, t_in=str(pd.Timestamp(r.t_in))[:16], t_out=str(pd.Timestamp(r.t_out))[:16], ret=round(r.ret * 100, 2)) for r in R.itertuples()][-60:])
Me = pd.DataFrame(dict(b=E.equity, s=spy, q=qqq)).resample('ME').last(); Me = pd.concat([pd.DataFrame(dict(b=[1.0], s=[1.0], q=[1.0]), index=[E.index[0] - pd.Timedelta(days=1)]), Me])
J['mcurve'] = dict(d=[f"{d:%Y-%m}" for d in Me.index], b=[round(float(x), 4) for x in Me.b], spy=[round(float(x), 4) for x in Me.s], qqq=[round(float(x), 4) for x in Me.q])
json.dump(J, open(OUT + 'tree_backtest.json', 'w'))
print(json.dumps({k_: J['stats'][k_] for k_ in ('cagr', 'dd', 'sharpe', 'trades_per_year', 'win', 'avg_win', 'avg_loss', 'payoff', 'hold_days', 'invested', 'months_up', 'worst_month', 'worst_streak')}, indent=0))
print('periods', json.dumps(J['periods'])); print('yearly', J['yearly'])
# ---------------- cards
BG, EMB, PANEL, T1, T2, MUT, GRID, BLUE, CRIT, GOLD = '#05080f', '#05080f', '#0a1322', '#dfe7f1', '#b8c4d4', '#7d8ca0', '#1a2638', '#3d93ff', '#ff4d5e', '#d4a84b'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': T1, 'xtick.color': MUT, 'ytick.color': MUT, 'font.size': 9})
def frame(fig, accent):
    fig.patches.append(FancyBboxPatch((0.015, 0.02), 0.97, 0.96, boxstyle='round,pad=0,rounding_size=0.01', transform=fig.transFigure, fc=EMB, ec='none', zorder=-10))
    fig.patches.append(FancyBboxPatch((0.015, 0.02), 0.006, 0.96, boxstyle='square,pad=0', transform=fig.transFigure, fc=accent, ec='none', zorder=-9))
fig = plt.figure(figsize=(10, 6.4), facecolor=BG); frame(fig, GOLD)
fig.text(.05, .92, 'TIER A TREE  ·  BACKTEST', fontsize=15, weight='bold', color=T1)
fig.text(.05, .875, f"86 large caps · 4 slots (25% each) · {J['start'][:4]} – Sep 2026 · growth of $1, log scale · 2 bp per trade", fontsize=9.5, color=MUT)
tiles = [('Return / yr', f"{st['cagr']:+.1%}", f"SPY {S_['cagr']:+.1%} · QQQ {Q_['cagr']:+.1%}"), ('Max drawdown', f"{st['dd']:.1%}", f"SPY {S_['dd']:.0%} · QQQ {Q_['dd']:.0%}"),
         ('Sharpe', f"{st['sharpe']:.2f}", f"SPY {S_['sharpe']:.2f} · QQQ {Q_['sharpe']:.2f}"), ('Win rate', f"{st['win']:.0%}", f"avg win {st['avg_win']:+.1%} · loss {st['avg_loss']:+.1%}")]
for i, (k_, v, s_) in enumerate(tiles):
    x = .05 + i * .235; fig.patches.append(FancyBboxPatch((x, .70), .215, .135, boxstyle='round,pad=0,rounding_size=0.008', transform=fig.transFigure, fc=PANEL, ec='none'))
    fig.text(x + .012, .805, k_.upper(), fontsize=8, color=MUT); fig.text(x + .012, .745, v, fontsize=17, weight='bold', color=GOLD if i == 0 else T1); fig.text(x + .012, .715, s_, fontsize=7.6, color=T2)
ax = fig.add_axes([.07, .1, .9, .55], facecolor=PANEL)
ax.plot(E.index, E.equity, color=GOLD, lw=2, label=f"Tier A  x{E.equity.iat[-1]:.1f}"); ax.plot(E.index, qqq, color='#5fb3a1', lw=1.3, label=f"QQQ  x{qqq.iat[-1]:.1f}"); ax.plot(E.index, spy, color='#8d96a8', lw=1.3, label=f"SPY  x{spy.iat[-1]:.1f}")
ax.set_yscale('log'); ax.grid(color=GRID, lw=.6); [s.set_visible(False) for s in ax.spines.values()]
ax.set_yticks([1, 2, 4, 8]); ax.set_yticklabels(['$1', '$2', '$4', '$8']); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.legend(frameon=False, loc='upper left', labelcolor=T2, fontsize=9)
fig.savefig(OUT + 'tree_backtest.png', dpi=140, facecolor=BG); plt.close(fig)
years = sorted(mat); MM = np.array([[np.nan if v is None else v for v in mat[y]] for y in years])
fig = plt.figure(figsize=(10, 1.6 + .42 * len(years)), facecolor=BG); frame(fig, GOLD)
H = fig.get_size_inches()[1]
fig.text(.05, 1 - .45 / H, 'TIER A TREE  ·  MONTHLY RETURNS (%)', fontsize=13, weight='bold', color=T1)
fig.text(.05, 1 - .75 / H, f"Backtest, book return per month, 4 slots. {st['months_up']:.0%} of months up · best {st['best_month']:+.1%} · worst {st['worst_month']:+.1%}", fontsize=8.8, color=MUT)
ax = fig.add_axes([.09, .35 / H, .8, 1 - 1.35 / H], facecolor=BG)
cm = LinearSegmentedColormap.from_list('rb', ['#c2344a', '#3a2230', '#1b2433', '#1f3a5c', '#3d93ff']); nv = TwoSlopeNorm(vmin=-12, vcenter=0, vmax=12)
ax.imshow(np.clip(MM, -12, 12), cmap=cm, norm=nv, aspect='auto')
for i in range(len(years)):
    for j in range(12):
        v = MM[i, j]
        if v == v: ax.text(j, i, f"{v:+.1f}", ha='center', va='center', fontsize=8.2, color=T1)
ax.set_xticks(range(12)); ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'], color=T2); ax.set_yticks(range(len(years))); ax.set_yticklabels(years, color=T2)
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]; ax.set_xticks(np.arange(-.5, 12, 1), minor=True); ax.set_yticks(np.arange(-.5, len(years), 1), minor=True); ax.grid(which='minor', color=BG, lw=2.5); ax.tick_params(which='minor', length=0)
for i, y in enumerate(years):
    yv = J['yearly'].get(y); fig.text(.905, 1 - (.35 + (1 - 1.35 / H) * 0) / H, '', fontsize=1)
    ax.text(12.15, i, f"{yv:+.0f}%" if yv is not None else '', ha='left', va='center', fontsize=9, weight='bold', color=GOLD if (yv or 0) > 0 else CRIT)
ax.text(12.15, -.9, 'YEAR', ha='left', va='center', fontsize=7.5, color=MUT); ax.set_xlim(-.5, 11.5)
fig.savefig(OUT + 'tree_heatmap.png', dpi=140, facecolor=BG); plt.close(fig)
print('cards saved')
