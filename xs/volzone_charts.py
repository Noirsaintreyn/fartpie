"""Dec 9 2026 (Rey): 1 month of 1h candles with daily / weekly VOLATILITY LEVELS, kept on the chart from the day they were set, to eyeball them as S/R.
Levels from report 685's ATRP model (log realized vol over the next h days = a + b log ATRP, fit 2019-21 on AAPL/AMD/MSFT/NVDA/QQQ 15m RV):
  daily  = prior close +- 1 sigma of the 1-day forecast (set at the open of each day)
  weekly = last week's close +- 1 sigma of the 5-day forecast (set at the first bar of each week)
Each level runs right from where it was set until a 1h bar CLOSES through it (x = broken). A touch that closes back on the original side = held (dot).
Levels set in the 10 sessions before the window are carried in, so the chart starts with the earlier levels on it."""
import sys, numpy as np, pandas as pd, yfinance as yf, warnings, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
MAIN = '/home/claude/wt_main/live_data/'; OUT = sys.argv[1]; NAMES = sys.argv[2].split(',')
BG, INK, MUTED, GRID = '#ffffff', '#1f2328', '#59636e', '#e6e8eb'; UP, DN = '#1a7f37', '#cf222e'; DCOL, WCOL = '#0969da', '#bc4c00'

# ---- the ATRP -> realized vol model, fit exactly as in report 685
rows = []
for tk in ['AAPL', 'AMD', 'MSFT', 'NVDA', 'QQQ']:
    q = pd.read_parquet(f'{MAIN}qr_bars/{tk}_15m.parquet'); q.index = pd.to_datetime(q.datetime).dt.tz_localize('UTC').dt.tz_convert('America/New_York').dt.tz_localize(None)
    m = q.index.hour * 60 + q.index.minute; q = q[(m >= 570) & (m < 960) & (q.index.dayofweek < 5)]; q = q[~q.index.duplicated()].sort_index(); g = q.groupby(q.index.normalize())
    D = pd.DataFrame(dict(o=g.open.first(), h=g.high.max(), l=g.low.min(), c=g.close.last(), n=g.close.size())); D = D[D.n >= 20]
    ri = g.apply(lambda x: float(np.sum(np.diff(np.log(np.r_[x.open.values[0], x.close.values])) ** 2))).reindex(D.index)
    RV = ri + np.log(D.o / D.c.shift()).fillna(0) ** 2
    tr = np.maximum(D.h - D.l, np.maximum((D.h - D.c.shift()).abs(), (D.l - D.c.shift()).abs())); atrp = np.log(tr.ewm(alpha=1 / 14, adjust=False).mean() / D.c)
    rows.append(pd.DataFrame(dict(x=atrp, y1=np.log(np.sqrt(RV.shift(-1) * 252)), y5=np.log(np.sqrt(RV[::-1].rolling(5).sum()[::-1].shift(-1) * 252 / 5))), index=D.index))
X = pd.concat(rows).replace([np.inf, -np.inf], np.nan).dropna(); X = X[(X.index.year >= 2019) & (X.index.year <= 2021)]
CO = {h: np.polyfit(X.x, X[f'y{h}'], 1) for h in (1, 5)}
def sig(atrp_log, h): b, a = CO[h]; return np.exp(a + b * atrp_log) * np.sqrt(h / 252)

def walk(h, start_i, L, side):
    """from bar start_i on: touches that close back on the original side = held; the first close through = broken. side +1 = level above price (resistance)."""
    held, end, brk = [], len(h) - 1, None
    hi, lo, cl = h.high.values, h.low.values, h.close.values
    for j in range(start_i, len(h)):
        touched = hi[j] >= L if side > 0 else lo[j] <= L
        if not touched: continue
        if (cl[j] < L) if side > 0 else (cl[j] > L): held.append(j)
        else: brk = j; end = j; break
    return held, end, brk

Dd = yf.download(NAMES, period='9mo', interval='1d', group_by='ticker', progress=False, auto_adjust=False)
H1 = yf.download(NAMES, period='90d', interval='1h', prepost=False, group_by='ticker', progress=False, auto_adjust=False)
summary = []
for tk in NAMES:
    d = Dd[tk].dropna(subset=['Close']).rename(columns=str.lower); d.index = pd.to_datetime(d.index).tz_localize(None)
    tr = np.maximum(d.high - d.low, np.maximum((d.high - d.close.shift()).abs(), (d.low - d.close.shift()).abs())); d['atrp'] = np.log(tr.ewm(alpha=1 / 14, adjust=False).mean() / d.close)
    d['s1'] = sig(d.atrp, 1).shift(1); d['pc'] = d.close.shift(1)
    wk = d.index.to_period('W-FRI'); wl = d.groupby(wk).close.last(); ws = d.groupby(wk).atrp.last().pipe(lambda s: sig(s, 5))
    d['wc'] = wl.shift(1).reindex(wk).values; d['s5'] = ws.shift(1).reindex(wk).values
    h = H1[tk].dropna(subset=['Close']).rename(columns=str.lower); h.index = h.index.tz_convert('America/New_York').tz_localize(None); h = h[~h.index.duplicated()]
    day = h.index.normalize(); days = pd.DatetimeIndex(sorted(set(day)))
    w0 = days[days >= days.max() - pd.Timedelta('31D')].min(); carry0 = days[max(0, days.get_loc(w0) - 10)]
    first_bar = {dd: int(np.flatnonzero(day == dd)[0]) for dd in days}
    # ---- levels: (kind, value, set_at_bar, side)
    LV = []
    for dd in days[days >= carry0]:
        if dd not in d.index or not d.loc[dd, 's1'] == d.loc[dd, 's1']: continue
        i0 = first_bar[dd]; ref = h.open.values[i0]
        for v in (d.loc[dd, 'pc'] * (1 + d.loc[dd, 's1']), d.loc[dd, 'pc'] * (1 - d.loc[dd, 's1'])): LV.append(('D', v, i0, 1 if v > ref else -1))
    for wkp in sorted(set(d.index[d.index >= carry0].to_period('W-FRI'))):
        wd = [dd for dd in days if dd.to_period('W-FRI') == wkp and dd >= carry0]
        if not wd: continue
        r = d.loc[d.index.to_period('W-FRI') == wkp].iloc[0]
        if not r.s5 == r.s5: continue
        i0 = first_bar[wd[0]]; ref = h.open.values[i0]
        for v in (r.wc * (1 + r.s5), r.wc * (1 - r.s5)): LV.append(('W', v, i0, 1 if v > ref else -1))
    res = []
    for k, v, i0, side in LV:
        held, end, brk = walk(h, i0, v, side); res.append(dict(kind=k, v=v, i0=i0, side=side, held=held, end=end, brk=brk))
    # ---- chart (window = last month; earlier levels enter at the left edge)
    W0 = first_bar[w0]; hv = h.iloc[W0:]; x0 = W0
    fig, ax = plt.subplots(figsize=(15, 8), dpi=150); fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    for i, r in enumerate(hv.itertuples()):
        col = UP if r.close >= r.open else DN
        ax.vlines(i, r.low, r.high, color=col, lw=0.8, zorder=3); ax.add_patch(plt.Rectangle((i - 0.32, min(r.open, r.close)), 0.64, max(abs(r.close - r.open), 1e-6), color=col, lw=0, zorder=3))
    for L in res:
        if L['end'] < W0: continue
        a, b = max(L['i0'], W0) - x0, L['end'] - x0; c = DCOL if L['kind'] == 'D' else WCOL
        ax.plot([a - 0.5, b + 0.5], [L['v'], L['v']], color=c, lw=0.7 if L['kind'] == 'D' else 1.6, alpha=0.45 if L['kind'] == 'D' else 0.8, zorder=2)
        for j in L['held']:
            if j >= W0: ax.scatter(j - x0, L['v'], s=22 if L['kind'] == 'D' else 40, facecolor=c, edgecolor='white', lw=0.6, zorder=4)
        if L['brk'] is not None and L['brk'] >= W0: ax.scatter(L['brk'] - x0, L['v'], s=34 if L['kind'] == 'D' else 55, marker='x', color=c, lw=1.6, zorder=4)
    starts = [i for i in range(len(hv)) if i == 0 or hv.index[i].normalize() != hv.index[i - 1].normalize()]
    for i in starts: ax.axvline(i - 0.5, color=GRID, lw=0.6, zorder=0)
    ax.set_xticks(starts[::2]); ax.set_xticklabels([hv.index[i].strftime('%b %d') for i in starts[::2]], color=MUTED, fontsize=9)
    ax.tick_params(axis='y', colors=MUTED, labelsize=9); ax.yaxis.tick_right(); ax.grid(axis='y', color=GRID, lw=0.6); [s.set_visible(False) for s in ax.spines.values()]
    pad = (hv.high.max() - hv.low.min()) * 0.06; ax.set_ylim(hv.low.min() - pad, hv.high.max() + pad); ax.set_xlim(-1, len(hv))
    # ---- results on the window: per level kind, touches held vs broken
    txt = []
    for k, nm in (('D', 'daily'), ('W', 'weekly')):
        R = [L for L in res if L['kind'] == k and L['end'] >= W0]; nt = sum(len(L['held']) for L in R); nb = sum(L['brk'] is not None for L in R)
        first = [L for L in R if L['held'] or L['brk'] is not None]; fh = sum(1 for L in first if L['held'] and (L['brk'] is None or L['held'][0] < L['brk']))
        txt.append(f"{nm}: {len(R)} levels, {nb} broken, {nt} held touches; first touch held {fh} of {len(first)}"); summary.append((tk, nm, len(R), nb, nt, fh, len(first)))
    ax.set_title(f"{tk}  ·  1h candles  ·  {hv.index[0]:%b %d} – {hv.index[-1]:%b %d %Y}  ·  volatility levels and how they did", loc='left', color=INK, fontsize=14, fontweight='bold', pad=26)
    ax.text(0, 1.012, '   |   '.join(txt) + '   (ATRP vol model, report 685)', transform=ax.transAxes, color=MUTED, fontsize=9.5)
    hd = [plt.Line2D([], [], color=WCOL, lw=1.6, label='weekly level: last week close ± 1σ'), plt.Line2D([], [], color=DCOL, lw=0.8, alpha=0.6, label='daily level: prior close ± 1σ'),
          plt.Line2D([], [], ls='', marker='o', color=MUTED, markeredgecolor='white', label='touch that held (1h close back on its side)'), plt.Line2D([], [], ls='', marker='x', color=MUTED, mew=1.6, label='broken (1h close through), line ends')]
    leg = ax.legend(handles=hd, loc='upper left', bbox_to_anchor=(0, -0.07), ncol=4, fontsize=9.5, frameon=False); [t.set_color(INK) for t in leg.get_texts()]
    fig.tight_layout(); fig.savefig(f'{OUT}/{tk}_vollevels_1h.png', facecolor=BG); plt.close(fig)
print('window results (levels alive in the window):')
for s in summary: print(f"  {s[0]} {s[1]:6s}: {s[2]} levels, {s[3]} broken, {s[4]} held touches, first touch held {s[5]}/{s[6]}")
