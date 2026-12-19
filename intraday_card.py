"""Dec 1 2026: chart card for the 1h / 4h vector cross + close alerts (Rey: 'send the charts with the ema and grade whenever the trade signals').
card(...) -> PNG path. Candles of the signal timeframe with the SMA 20/50/100/200 ribbon (his TradingView MA ribbon), the vector level (red = bear / green = bull), the signal marker, volume,
and a side panel: price grade with the three tags vs their cuts, ribbon state, the plan. Cuts are the DAILY 2019-21 cuts from flip_card_cuts.json: on 1h/4h bars they are uncalibrated and the panel says so."""
import os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
VLINE = __import__('os').getenv('VECTOR_LINE', '0') == '1'   # Dec 19 2026 (Rey): no vector line on Discord charts, candle colours only
BG, PANEL, GRID, T1, T2, MUT, GOOD, BAD, AMB, BLUE = '#080c16', '#0f1626', '#1b2438', '#f1f5f9', '#94a3b8', '#56627a', '#34d399', '#f87171', '#f59e0b', '#60a5fa'
GCOL = {'A': GOOD, 'B': BLUE, 'C': AMB, 'D': BAD}; MAC = {20: '#fbbf24', 50: '#fb923c', 100: '#c084fc', 200: '#60a5fa'}
def ribbon_state(q):
    c = q.close; m = {n: c.rolling(n).mean().iloc[-1] for n in (20, 50, 100, 200)}; p = float(c.iloc[-1]); above = [n for n in (20, 50, 100, 200) if m[n] == m[n] and p > m[n]]
    full = all(m[n] == m[n] for n in m) and p > m[20] > m[50] > m[100] > m[200]; short = m[50] == m[50] and p > m[20] > m[50]
    near = m[50] == m[50] and p > m[20] and m[20] < m[50] and m[20] / m[50] - 1 > -.03
    txt = 'FULL STACK (price > 20 > 50 > 100 > 200)' if full else 'short stack (price > 20 > 50)' if short else 'converging: 20 within 3% under the 50, price above the 20' if near else 'not aligned: price above ' + (', '.join(map(str, above)) if above else 'none') + ' of the 20/50/100/200'
    return txt, m
def card(tk, tf, kind, q, reg, lev, tags, F, cuts, level, live=None, daily=None, out=None, ladder=None):
    """q: OHLCV (last row = the signal bar; for a CROSS it is the still-forming bar). reg/lev: vector arrays for the completed bars (padded to len(q) here). level: the bear level that was crossed."""
    N = 80; n0 = len(q); reg = np.r_[np.asarray(reg), np.full(n0 - len(reg), np.asarray(reg)[-1])]; lev = np.r_[np.asarray(lev), np.full(n0 - len(lev), np.nan)]
    w = q.iloc[-N:]; x = np.arange(len(w)); pts = int(sum(tags.values())); grade = 'ABCD'[3 - pts]; rtxt, m = ribbon_state(q); px = float(live if live is not None else q.close.iloc[-1])
    fig = plt.figure(figsize=(13, 7.4), dpi=140, facecolor=BG); gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], height_ratios=[3.2, 1], hspace=.08, wspace=.06, left=.04, right=.985, top=.87, bottom=.075)
    ax = fig.add_subplot(gs[0, 0], facecolor=PANEL); av = fig.add_subplot(gs[1, 0], facecolor=PANEL, sharex=ax); ap = fig.add_subplot(gs[:, 1], facecolor=PANEL)
    rgw = np.asarray(reg[-N:])
    for i, (d, r) in enumerate(w.iterrows()):
        col = ('#3b82f6' if rgw[i] == 1 else '#fb7185') if not VLINE else (GOOD if r.close >= r.open else BAD); ax.plot([i, i], [r.low, r.high], color=col, lw=.8); ax.add_patch(Rectangle((i - .32, min(r.open, r.close)), .64, max(abs(r.close - r.open), 1e-9), color=col, lw=0, alpha=1 if (i < len(w) - 1 or kind == 'CLOSE') else .45))
    for n in (200, 100, 50, 20): ax.plot(x, q.close.rolling(n).mean().iloc[-N:].values, color=MAC[n], lw=1.3, label=f'SMA {n}')
    lw_, rw_ = np.asarray(lev[-N:]), np.asarray(reg[-N:])
    if VLINE: ax.step(x, np.where(rw_ == 1, lw_, np.nan), color=GOOD, lw=1.7, where='post', label='vector bull'); ax.step(x, np.where(rw_ != 1, lw_, np.nan), color=BAD, lw=1.7, where='post', label='vector bear')
    if VLINE: ax.axhline(level, color=BAD, lw=.8, ls=':')
    ax.scatter([len(w) - 1], [px], s=150, color=T1, zorder=5, marker='^' if kind == 'CLOSE' else 'D')
    ax.annotate(('CLOSE ' if kind == 'CLOSE' else 'CROSS ') + f'{px:.4g}', (len(w) - 1, px), xytext=(-78, 24), textcoords='offset points', color=T1, fontsize=10, fontweight='bold', arrowprops=dict(arrowstyle='-', color=T2, lw=.8))
    for (xa, tp, pr) in (ladder or []): ax.axhline(tp, color=AMB, lw=.7, ls='--', alpha=.8); ax.text(len(w) - .4, tp, f' {xa:g} ATR {tp:.4g} · {pr:.0%}', color=AMB, fontsize=7.5, va='center', ha='left')
    if ladder: ax.set_xlim(-1, len(w) + 9); ax.set_ylim(min(ax.get_ylim()[0], lev[-N:][~np.isnan(lev[-N:])].min() if VLINE and np.isfinite(lev[-N:]).any() else 1e9), max(ax.get_ylim()[1], ladder[min(3, len(ladder) - 1)][1] * 1.01))
    ax.legend(loc='upper left', fontsize=7.5, facecolor=PANEL, edgecolor=GRID, labelcolor=T2, ncol=6); ax.tick_params(colors=T2, labelsize=8); plt.setp(ax.get_xticklabels(), visible=False); ax.set_ylabel('price', color=T2, fontsize=8)
    av.bar(x, w.volume.values.astype(float), color=[GOOD if c >= o else BAD for c, o in zip(w.close, w.open)], width=.7); av.plot(x, q.volume.rolling(20).mean().iloc[-N:].values, color=AMB, lw=1); av.set_ylabel('volume', color=T2, fontsize=8); av.tick_params(colors=T2, labelsize=8)
    lab = [d.strftime('%b %d %H:%M') for d in w.index]; av.set_xticks(x[::12]); av.set_xticklabels([lab[i] for i in x[::12]], fontsize=7)
    for a_ in (ax, av): a_.grid(color=GRID, lw=.5); [s.set_color(GRID) for s in a_.spines.values()]
    head = f'{tf.upper()} vector ' + ('CLOSED ABOVE the level (flip confirmed)' if kind == 'CLOSE' else 'CROSS: trading through the level, bar still open') + f' · {q.index[-1]:%a %b %d %H:%M} ET'
    fig.text(.04, .925, tk, color=T1, fontsize=22, fontweight='bold'); fig.text(.04, .89, head, color=T2, fontsize=10)
    fig.text(.985, .925, f'PRICE GRADE {grade}' + (' (provisional)' if kind == 'CROSS' else ''), color=GCOL[grade], fontsize=20 if kind == 'CROSS' else 24, fontweight='bold', ha='right'); fig.text(.985, .893, f'{pts} of 3 price tags', color=T2, fontsize=10, ha='right')
    ap.set_xlim(0, 1); ap.set_ylim(0, 1); ap.axis('off'); y = [.975]
    def line(t, col=T1, size=9.5, bold=False, dy=.037): ap.text(.04, y[0], t, color=col, fontsize=size, fontweight='bold' if bold else 'normal', va='top', transform=ap.transAxes); y[0] -= dy
    line('THE LEVEL', T2, 8.5, True, .03); line(f'{tf} vector level {level:.4g}  ·  price {px:.4g} ({px / level - 1:+.1%})', T1, 10)
    if kind == 'CLOSE' and lev[-1] == lev[-1]: line(f'new level {lev[-1]:.4g} = exit if the {tf} vector flips back ({lev[-1] / px - 1:+.1%} from here)', T1, 9)
    y[0] -= .012; line('PRICE GRADE TAGS (daily 2019-21 cuts)', T2, 8.5, True, .03)
    for k, (nm, key, cut) in enumerate((('ATR / price', 'ATRP', cuts['ATRP']), ('volume vs 20-bar mean', 'VOLR', cuts['VOLR']), ('body / ATR', 'BODY', cuts['BODY']))):
        ok = list(tags.values())[k]; v = F[key]; line(f"{'●' if ok else '○'} {nm}: {v:.1%} vs >{cut:.1%}" if key == 'ATRP' else f"{'●' if ok else '○'} {nm}: {v:.2f} vs >{cut:.2f}", GOOD if ok else MUT, 9.5)
    line('uncalibrated on ' + tf + ' bars' + ('; volume is the part-built bar' if kind == 'CROSS' else ''), MUT, 8, False, .045)
    line('MA RIBBON (SMA 20/50/100/200)', T2, 8.5, True, .03)
    for ln in __import__('textwrap').wrap(rtxt, 46): line(ln, T1, 9.5, False, .03)
    y[0] -= .018; line('CONTEXT', T2, 8.5, True, .03)
    for ln in __import__('textwrap').wrap(daily or 'daily vector: see the daily watch list', 50): line(ln, T1, 9, False, .03)
    if ladder:
        y[0] -= .018; line('TARGETS  (chance the run reaches it)', T2, 8.5, True, .03)
        for (xa, tp, pr) in ladder: line(f'{xa:g} ATR  {tp:.4g}  ({tp / px - 1:+.0%})   {pr:.0%}', T1, 9, False, .028)
        line('daily ATR, sub-$5 flips 2022+; not conditioned on ATRP', MUT, 7.5, False, .03)
    y[0] -= .018; line('PLAN', T2, 8.5, True, .03)
    for ln in __import__('textwrap').wrap(('Confirmed: entry next bar open; exit = the ' + tf + ' vector flipping back bear.') if kind == 'CLOSE' else ('Early warning. It is a signal only if the ' + tf + ' bar CLOSES above ' + f'{level:.4g}' + '; a confirmation follows. Limit order, not market.'), 50): line(ln, T1, 9, False, .03)
    line('Not backtested as an alert; 1h/4h ribbon research (587): thin, fading edge.', MUT, 7.5, False, .03)
    out = out or f'/tmp/intraday_{tk}_{tf}_{kind}.png'; fig.savefig(out, facecolor=BG); plt.close(fig); return out
