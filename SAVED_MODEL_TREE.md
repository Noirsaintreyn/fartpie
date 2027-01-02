# Saved model: multi-timeframe TREE (tier A / tier B), long only (saved 2027-01-02, research model, NOT wired live)

## Universe
- NO options-ratio filter (Rey, Jan 2 2027; report 993). Use a broad, liquid large-cap list: currently the 86 names
  (the original 57 + the 29 added in report 981). Grow it toward the S&P 500 once intraday history is pulled.
- Not for sub-$5 names (report 994: tier A loses there, tier B only follows the small-cap tape).
- The live large-cap 15m/1h screener keeps its own options-ratio rule (>= 1.5); that rule does not apply to the tree.

## Entry
- A vector BULL flip on the 5m chart (regular hours), bought at the flip bar's close. 15m entries tested as an alternative
  (report 981; the 15m tier A book was the best tier A book).
- Timeframe states are read at the last COMPLETED bar of each timeframe (1h bins on :30, 4h at 09:30 / 13:30, daily, weekly).

## Tiers
- **Tier A (pullback in an uptrend):** weekly vector bull, daily vector bear, 4h bull, 1h bull, then a 5m bull flip.
- **Tier B (mature move with room):** not tier A; price more than 0.34 x 4h ATR above the 4h flip line (dl_4h > 0.34) and the
  daily vector's last flip 28-87 sessions ago (log1p(bars) in (3.38, 4.48]); then a 5m bull flip.
- Skip reads that held up (report 971): WEAK flips, heavy overhead volume, price below the 4h-regime AVWAP.
- Washout grade (report 979): SPY daily bear + at least half the universe on a daily bear + SPY CTA trend flow <= 0. It helps tier A only.

## Exit (adopted Jan 1 2027)
- X1: the 5m flip-back until the 4h vector is aligned bull, then the 4h vector bear flip at its close;
- PLUS: if SPY's daily vector was bull at entry, exit at the close of the day SPY's daily vector flips bear. Whichever comes first.
- Tested and rejected: volatility-target scale-outs and breakeven stops (990), ETH 4h exit (974e), QQQ / sector exits (975).

## Reference numbers (15m entries, 86 names, 6 slots, 2019 - Sep 2026; report 993)
- Tier A book: +21.6%/yr, max DD -16.0%, Sharpe 1.35. Tier A + B book: +27.7%/yr, max DD -25.0%, Sharpe 1.23.
- Per trade, new exit (report 979): tier A mean log +2.51% (2018-21) / +3.06% (2022+); tier B +1.94% / +1.23%.
