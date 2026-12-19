"""Nov 28 2026: FLIP CARD image for the sub-$5 daily buy alert (Rey: 'picture with the chart and emas, then the grade and the backtest, all trades on the signal and on that specific stock').
card(tk, q, asof=None, extra_rows=None, out=None): q = daily OHLCV (index = dates, columns open/high/low/close/volume) ending on the flip day.
Grade = count of three price tags at the flip close (report 549, cuts frozen from 2019-21 in flip_card_cuts.json): ATRP top third, flip-day volume vs 20d mean top third, candle body / ATR14 top third. A=3 B=2 C=1 D=0.
Backtest panels come from flip_history_tags.csv (all 1,504 sub-$5 daily flips 2019-Feb 2026): reach = peak before the vector exit. Not a promise. Does not post anywhere; daily_small.post(text, path) sends the PNG."""
import os, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.ticker; import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
VLINE = __import__('os').getenv('VECTOR_LINE', '0') == '1'   # Dec 19 2026 (Rey): no vector line on Discord charts, candle colours only
HERE = os.path.dirname(os.path.abspath(__file__))
BG, PANEL, GRID, T1, T2, MUT, GOOD, BAD, AMB, BLUE = '#080c16', '#0f1626', '#1b2438', '#f1f5f9', '#94a3b8', '#56627a', '#34d399', '#f87171', '#f59e0b', '#60a5fa'
GCOL = {'A': GOOD, 'B': BLUE, 'C': AMB, 'D': BAD}
def tags(q, atr_i):
    c, v = q.close.values, q.volume.values.astype(float); pc = q.close.shift(); a = pd.concat([q.high - q.low, (q.high - pc).abs(), (q.low - pc).abs()], axis=1).max(axis=1).rolling(14).mean().values
    cuts = json.load(open(os.path.join(HERE, 'flip_card_cuts.json'))); vm = pd.Series(v).rolling(20).mean().shift(1).values[-1]
    atrp = atr_i / c[-1]; volr = v[-1] / vm if vm > 0 else np.nan; body = abs(c[-1] - q.open.values[-1]) / a[-1] if a[-1] > 0 else np.nan
    t = dict(HA=atrp > cuts['ATRP'], V=volr > cuts['VOLR'], F=body > cuts['BODY']); return t, dict(ATRP=atrp, VOLR=volr, BODY=body), cuts
def card(tk, q, asof=None, extra_rows=None, out=None, hist=None):
    from vector_pine import run_state_machine
    q = q.dropna(subset=['close']).copy(); q.index = pd.DatetimeIndex(q.index); asof = pd.Timestamp(asof or q.index[-1]); q = q[q.index <= asof]
    reg, lev, atr, _ = run_state_machine(q.assign(datetime=q.index)); t, F, cuts = tags(q, atr[-1]); pts = int(sum(t.values())); grade = 'ABCD'[3 - pts]
    H = hist if hist is not None else pd.read_csv(os.path.join(HERE, 'flip_history_tags.csv'), parse_dates=['d'])
    H = H[H.d < asof]; allf = H; same = H[H.pts == pts]; me = H[H.tk == tk].sort_values('d')
    def rate(x, th): return f'{(x.PEAK >= th).mean() * 100:.0f}%' if len(x) else 'n/a'
    ema21, ema55 = q.close.ewm(span=21, adjust=False).mean(), q.close.ewm(span=55, adjust=False).mean(); N = 90; w = q.iloc[-N:]; x = np.arange(len(w))
    fig = plt.figure(figsize=(13, 7.6), dpi=150, facecolor=BG); gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], height_ratios=[3.2, 1], hspace=.08, wspace=.06, left=.04, right=.985, top=.88, bottom=.075)
    ax = fig.add_subplot(gs[0, 0], facecolor=PANEL); av = fig.add_subplot(gs[1, 0], facecolor=PANEL, sharex=ax); ap = fig.add_subplot(gs[:, 1], facecolor=PANEL)
    rgw = np.asarray(reg[-N:])
    for i, (d, r) in enumerate(w.iterrows()):
        col = ('#3b82f6' if rgw[i] == 1 else '#fb7185') if not VLINE else (GOOD if r.close >= r.open else BAD); ax.plot([i, i], [r.low, r.high], color=col, lw=.8); ax.add_patch(Rectangle((i - .32, min(r.open, r.close)), .64, max(abs(r.close - r.open), 1e-9), facecolor=col if (VLINE or r.close >= r.open) else PANEL, edgecolor=col, lw=.6))
    ax.plot(x, ema21.iloc[-N:].values, color=AMB, lw=1.4, label='EMA 21'); ax.plot(x, ema55.iloc[-N:].values, color=BLUE if VLINE else '#c084fc', lw=1.4, label='EMA 55')
    lv = pd.Series(lev[-N:]); rg = np.asarray(reg[-N:]); lv_b = np.where(rg == 1, lv, np.nan); lv_r = np.where(rg != 1, lv, np.nan)
    if VLINE: ax.step(x, lv_b, color=GOOD, lw=1.6, where='post', label='vector (bull)'); ax.step(x, lv_r, color=BAD, lw=1.6, where='post', label='vector (bear)')
    ax.scatter([len(w) - 1], [w.close.iloc[-1]], s=140, color=T1, zorder=5, marker='^'); ax.annotate(f'FLIP {w.close.iloc[-1]:.2f}', (len(w) - 1, w.close.iloc[-1]), xytext=(-70, 22), textcoords='offset points', color=T1, fontsize=10, fontweight='bold', arrowprops=dict(arrowstyle='-', color=T2))
    ax.set_ylabel('price', color=T2, fontsize=8); ax.legend(loc='upper left', fontsize=8, facecolor=PANEL, edgecolor=GRID, labelcolor=T2, ncol=4); ax.tick_params(colors=T2, labelsize=8); plt.setp(ax.get_xticklabels(), visible=False)
    vv = w.volume.values.astype(float); av.bar(x, vv, color=[GOOD if c >= o else BAD for c, o in zip(w.close, w.open)], width=.7); av.plot(x, q.volume.rolling(20).mean().iloc[-N:].values, color=AMB, lw=1); av.set_ylabel('volume (M)', color=T2, fontsize=8); av.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v/1e6:.0f}')); av.tick_params(colors=T2, labelsize=8)
    av.set_xticks(x[::15]); av.set_xticklabels([d.strftime('%b %d') for d in w.index[::15]])
    for a_ in (ax, av):
        a_.grid(color=GRID, lw=.5); [s.set_color(GRID) for s in a_.spines.values()]
    fig.text(.04, .93, f'{tk}', color=T1, fontsize=22, fontweight='bold'); fig.text(.04, .895, f'DAILY BUY · vector bull flip · {asof:%a %b %d} close {q.close.iloc[-1]:.2f} · new vector level {lev[-1]:.2f} ({(q.close.iloc[-1] - lev[-1]) / q.close.iloc[-1]:.0%} below)', color=T2, fontsize=10)
    fig.text(.985, .925, f'PRICE GRADE {grade}', color=GCOL[grade], fontsize=26, fontweight='bold', ha='right'); fig.text(.985, .893, f'{pts} of 3 price tags', color=T2, fontsize=10, ha='right')
    ap.set_xlim(0, 1); ap.set_ylim(0, 1); ap.axis('off'); y = .975
    def line(txt, col=T1, size=9.5, bold=False, dy=.036): 
        nonlocal y; ap.text(.04, y, txt, color=col, fontsize=size, fontweight='bold' if bold else 'normal', va='top', transform=ap.transAxes); y -= dy
    line('WHY THIS GRADE', T2, 8.5, True)
    for ok, name, val, cut in ((t['HA'], 'Volatility (ATR %)', f"{F['ATRP']:.1%}", f"top third > {cuts['ATRP']:.1%}"), (t['V'], 'Flip-day volume', f"{F['VOLR']:.1f}x 20d avg", f"top third > {cuts['VOLR']:.1f}x"), (t['F'], 'Candle speed (body/ATR)', f"{F['BODY']:.2f}", f"top third > {cuts['BODY']:.2f}")):
        line(('▲ ' if ok else '● ') + f'{name}: {val}', GOOD if ok else T2); line(f'   {"" if ok else "not "}{cut}', MUT, 8, dy=.032)
    for r_ in (extra_rows or []): line(r_, T2, 8.5, dy=.032)
    y -= .012; line(f'BACKTEST · every sub-$5 daily flip, 2019-Feb 2026 (n {len(allf)})', T2, 8.5, True); line(f'reached +20% {rate(allf, .2)} · +50% {rate(allf, .5)} · +100% {rate(allf, 1)}', T1, 9.5)
    line(f'Grade {grade} flips only (n {len(same)})', T2, 8.5, True); line(f'reached +20% {rate(same, .2)} · +50% {rate(same, .5)} · +100% {rate(same, 1)}', GCOL[grade], 9.5)
    y -= .012; line(f'THIS STOCK · {tk}', T2, 8.5, True)
    if len(me): 
        k50, k20 = int((me.PEAK >= .5).sum()), int((me.PEAK >= .2).sum()); line(f'{len(me)} earlier flips: reached +20% in {k20}/{len(me)} · +50% in {k50}/{len(me)}', T1, 9.5)
        for _, r in me.tail(6).iterrows(): line(f"{r.d:%b %d %Y}  peak {r.PEAK:+.0%}  at exit {r.r:+.0%}", GOOD if r.PEAK >= .5 else (T1 if r.PEAK >= .2 else MUT), 8.5, dy=.03)
    else: line('no earlier flips on file', MUT, 9)
    fig.text(.04, .014, 'Reach = peak before the vector exit; the median flip still ends below entry (exit = daily vector bear flip). Backtest, not a promise. Not investment advice.', color=MUT, fontsize=7.5)
    out = out or os.path.join(HERE, 'live', f'flipcard_{tk}_{asof:%Y%m%d}.png'); os.makedirs(os.path.dirname(out), exist_ok=True); fig.savefig(out, facecolor=BG); plt.close(fig); return out
