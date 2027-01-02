# Saved model: multi-timeframe TREE, TIER A ONLY, long only (saved 2027-01-02; going live in the old big-trades channel)

## Universe
- NO options-ratio filter (Rey, Jan 2 2027; report 993). Use a broad, liquid large-cap list: currently the 86 names
  (the original 57 + the 29 added in report 981). Grow it toward the S&P 500 once intraday history is pulled.
- Not for sub-$5 names (report 994: tier A loses there, tier B only follows the small-cap tape).
- The live large-cap 15m/1h screener keeps its own options-ratio rule (>= 1.5); that rule does not apply to the tree.

## Entry
- A vector BULL flip on the 15m chart (regular hours), bought at the flip bar's close (report 981/995: the 15m tier A book is the
  best tier A book; 5m entries were the original research version).
- Book: 4 slots (25% each), one position per stock, first signals first (report 995). Tier B is DROPPED (Rey, Jan 2 2027).
- Timeframe states are read at the last COMPLETED bar of each timeframe (1h bins on :30, 4h at 09:30 / 13:30, daily, weekly).

## Tiers
- **Tier A (pullback in an uptrend):** weekly vector bull, daily vector bear, 4h bull, 1h bull, then a 15m bull flip.
- Tier B (dropped Jan 2 2027, kept for reference): price more than 0.34 x 4h ATR above the 4h flip line and the daily flip 28-87 sessions ago.
- Skip reads that held up in research (report 971: WEAK, heavy overhead volume, below the 4h-regime AVWAP) are NOT applied live, so the
  live signals match the quoted backtest.
- Washout grade (report 979): SPY daily bear + at least half the universe on a daily bear + SPY CTA trend flow <= 0. It helps tier A only.

## Exit (adopted Jan 1 2027)
- X1: the 4h vector bear flip at its close (the 4h is already bull at a tier A entry);
- PLUS: if SPY's daily vector was bull at entry, exit at the close of the day SPY's daily vector flips bear. Whichever comes first.
- Tested and rejected: volatility-target scale-outs and breakeven stops (990), ETH 4h exit (974e), QQQ / sector exits (975).

## Reference numbers (15m entries, 86 names, 2019 - Sep 2026; reports 993 / 995)
- Tier A, 4 slots: +28.0%/yr, max DD -18.0%, Sharpe 1.45 (2019-21 +33.4% / -10.8%; 2022+ +26.7% / -18.0%). About 38 setups a year.
- Tier A, 6 slots: +21.6% / -16.0% / 1.35. Tier A + B, 6 slots: +27.7% / -25.0% / 1.23.
- Per trade, new exit (report 979): tier A mean log +2.51% (2018-21) / +3.06% (2022+); tier B +1.94% / +1.23%.
