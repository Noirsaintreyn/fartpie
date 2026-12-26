"""Shareable cards: forced-flow signals found in research 883-894 (NQ points per contract unless noted)."""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np, textwrap
plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.parse_math': False})
INK, MUT, LINE, BLUE, GRAY, CARD = '#191919', '#5f5f5f', '#e3e3e3', '#257de0', '#b5b5b5', '#f6f7f9'
def wrap(s, w): return '\n'.join(textwrap.wrap(s, w))
# ---------------------------------------------------------------- card 1: the other forced flows
fig = plt.figure(figsize=(12, 15.2), dpi=170, facecolor='white')
fig.text(.05, .965, 'Other forced-flow signals we found', fontsize=24, fontweight='bold', color=INK)
fig.text(.05, .945, 'Same idea as the month-end fix: money that has to trade on a schedule. NQ futures 2014 - Jan 2026, points per contract after costs unless noted.', fontsize=10.5, color=MUT)
fig.text(.05, .931, 'Each rule was written down before testing. Train = 2019-21, test = 2018 + 2022-26. t = t-stat of the mean per event.', fontsize=10.5, color=MUT)
# bars: signal vs the same window on normal days
ax = fig.add_axes([.07, .70, .88, .19])
lab = ['Turn of month\nlong open to close', 'Turn of month\n15m vector bull flips', 'Russell recon\nfade the close next AM', 'After a QQQ -3% day\nnext 10:30 - 16:00']
sig, base = [9.7, 26.6, 37.7, 38.1], [-0.2, 10.8, -3.3, None]
x = np.arange(len(lab)); w = .36
ax.bar(x - w / 2, sig, w * .94, color=BLUE, label='Signal days')
ax.text(3 + w / 2, 1.5, 'no normal-day\nequivalent', ha='center', fontsize=8.5, color=MUT)
ax.bar([xi + w / 2 for xi, b in zip(x, base) if b is not None], [b for b in base if b is not None], w * .94, color=GRAY, label='Same rule, normal days')
for xi, v in zip(x, sig): ax.text(xi - w / 2, v + 1, f'+{v:.1f}', ha='center', fontsize=10, color=INK, fontweight='bold')
for xi, b in zip(x, base):
    if b is not None: ax.text(xi + w / 2, max(b, 0) + 1, f'{b:+.1f}', ha='center', fontsize=10, color=MUT)
ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9.5, color=INK); ax.axhline(0, color='#999', lw=.8); ax.set_ylim(-8, 47)
ax.set_ylabel('NQ points per event', fontsize=9.5, color=MUT); ax.tick_params(length=0, labelsize=9); ax.spines[['top', 'right', 'left']].set_visible(False); ax.grid(axis='y', color=LINE, lw=.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=9.5, loc='upper left', ncol=2, bbox_to_anchor=(0, 1.12))
# table
rows = [
 ('Turn of the month', 'Payroll, 401(k) and pension money arrives in the first days of the month and gets invested.',
  'Long NQ open to close on the first 3 trading days: +9.7 pts/day (n 432, t 1.5, win 57%; train +2.4, test +12.2) vs -0.2 on other days. Only take the 15m vector bull flips on those days: +26.6 pts (n 71, t 2.1; train +21.5, test +30.6; positive in every era) vs +10.8 for the same flips on other days.', 'Solid'),
 ('Russell reconstitution', 'Index funds must trade the Russell close on the last Friday of June, which overshoots.',
  'Fade the 15:30 - 16:00 move from the next 09:30 to 10:30: +37.7 pts (n 12, t 2.4, win 75%; train +35.6, test +38.3). On normal days the same fade loses -3.3 (t -2.6): the last half hour usually continues.', 'Strong, tiny n'),
 ('Index additions (S&P 500 / 400 / 600)', 'Index funds have to buy the stock by the effective date.',
  '412 adds since 2019. Announcement gap +3.2% (S&P 500, 79% up), +2.5% (S&P 600, 91% up), +3.8% for names new to the S&P family (94% up), but it lands overnight. The run-up to the effective date made +3 to +4.5% a year in 2019-21 and has been gone since 2022. After the effective date the stock gives back -0.5% (S&P 500) to -1.9% (S&P 400) in 5 days.', 'Giveback holds'),
 ('OPEX Friday afternoon', 'Dealer hedging around monthly options expiry.',
  'NQ 12:00 - 16:00 continues the 09:30 - 12:00 move: +19.4 pts (t 3.3), growing with options volume (+35 to +37 in 2020-26). Found after the fact (the test was for a reversal). Single stocks agree but weakly: +6.1 bps (n 102, t 1.6).', 'Post hoc'),
 ('Forced deleveraging', 'Margin calls and volatility targets sell into a crash, then stop.',
  'After a QQQ close-to-close drop of 3% or more, the next session rebounds from 10:30 to 16:00: +38.1 pts (t 2.4, 4 of 5 eras). Found after the fact (the test was for continuation).', 'Post hoc'),
 ('Tested, nothing there', 'Leveraged-ETF rebalancing into the close (-0.8 pts), CTA moving-average crosses (50 / 100 / 200 day: +5.2 / -3.7 / -7.9), long the last trading day of the month (-7.2), the week after OPEX on stocks (not confirmed).', '', 'Dead'),
]
ax2 = fig.add_axes([.05, .07, .9, .57]); ax2.axis('off'); ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)
ax2.text(0, 1.0, 'What each one is', fontsize=13, fontweight='bold', color=INK, va='bottom')
y = .975; cx = [0, .2, .44, .9]
for i, (nm, mech, res, tag) in enumerate(rows):
    m_ = wrap(mech, 34); r_ = wrap(res, 64) if res else ''; nl = max(m_.count('\n') + 1, r_.count('\n') + 1 if r_ else 1, nm.count('\n') + 1)
    h = .026 * nl + .022
    if i % 2 == 0: ax2.add_patch(plt.Rectangle((0, y - h), 1, h, fc=CARD, ec='none'))
    ax2.text(cx[0] + .008, y - .012, wrap(nm, 20), fontsize=10.5, fontweight='bold', color=INK, va='top')
    ax2.text(cx[1], y - .012, m_, fontsize=9.6, color=MUT, va='top', linespacing=1.35)
    if r_: ax2.text(cx[2], y - .012, r_, fontsize=9.6, color=INK, va='top', linespacing=1.35)
    ax2.text(.995, y - .012, tag, fontsize=9.6, color=BLUE if tag in ('Solid', 'Strong, tiny n', 'Giveback holds') else MUT, va='top', ha='right', fontweight='bold')
    y -= h
fig.text(.05, .045, 'Historical backtest, not live results; past results do not guarantee future results. Costs: 1 pt per NQ trade on the vector rows, 2 bp on stocks.', fontsize=8.5, color=MUT)
fig.savefig('xs/forced_flows_share.png', dpi=170, facecolor='white'); plt.close(fig)
# ---------------------------------------------------------------- card 2: what we found on the London-fix idea
fig = plt.figure(figsize=(12, 7.2), dpi=170, facecolor='white')
fig.text(.05, .92, 'Your month-end London fix idea, on NQ futures', fontsize=21, fontweight='bold', color=INK)
fig.text(.05, .855, 'REL = S&P 500 month-to-date minus the rest of the world (ACWX), through the day before the last trading day.\n145 month-ends 2014 - 2026, NQ points per contract.', fontsize=10.2, color=MUT, va='top', linespacing=1.4)
items = [('Fix to close, trade against REL', '+31.7 pts per month-end (t 2.6, win 64%), positive in every era; 2014-26 +22.9 (t 2.7). When the US lagged the world, NQ rose +47.4 into the close; when it led, -29.3.'),
         ('Big REL months (top third)', '+59.6 pts (n 43, win 67%), growing: +7 (2014-16), +29, +30, then +124 (2022-23) and +113 (2024-26). Quarter-ends +32.5, MSCI review months +28.1, other months +8.4.'),
         ('Why it looks like rebalancing, not FX hedging', 'REL in local currency shows nothing. The EUR leg into the fix is real but small (+7.4 bps, t 2.1) and gives back -6.2 bps the next day. The NQ effect tracks how far US stocks ran vs the world.'),
         ('Morning, open to fix, against S&P month-to-date', '+19.9 pts (t 2.3); mostly outside quarter-ends.'),
         ('Only the 15m vector flips after the fix that agree with the flow', '+83.3 pts per trade (n 16, t 2.6, win 75%) vs +8.2 for the same flips on normal days. Rare: about 2 a year.')]
yy = .74
for k, (a, b) in enumerate(items):
    fig.text(.05, yy, wrap(a, 30), fontsize=11, fontweight='bold', color=INK, va='top', linespacing=1.3); fig.text(.37, yy, wrap(b, 88), fontsize=10, color=INK, va='top', linespacing=1.35); yy -= .135
fig.text(.05, .04, 'Historical backtest, not live results. Rule written down before testing; train 2019-21, test 2018 + 2022-26 both positive.', fontsize=8.5, color=MUT)
fig.savefig('xs/fix_idea_share.png', dpi=170, facecolor='white'); plt.close(fig); print('saved')
