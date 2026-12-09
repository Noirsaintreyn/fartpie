# Forward holdout 669 (frozen 2026-12-08; scores only flips whose signal date is on or after 2026-12-09)

Purpose: settle the weak leads without adding in-sample tests. No trading on these scores. Everything below is fixed; changing any of it voids the holdout.

Data: yfinance daily, auto-adjusted, the 1,218 names in `xs/HOLDOUT_669_frozen.json` (`panel_names`). Flips = daily vector bull flips (`xs/vector_pine.run_state_machine`), entry next open, exit next open after the bear flip, 4bp/side, R in flip-ATRP units. HV gate: ATR14/close >= 6.65% and 20d median $vol >= $500k at the flip close.
Code: features exactly as in reports 662 (XH with the frozen HAR coefficients), 668 (ID20/ID60/PRET20, RESMOM = 60-bar residual vs SPY + sector EW index, betas from the prior 252 bars, t-stat form) and 669 (Cox linear predictor, sizing). Frozen numbers in `xs/HOLDOUT_669_frozen.json`.

| # | Lead | Set | Rule (frozen) | Pass (forward only) | Minimum sample | Rough time to minimum |
|---|---|---|---|---|---|---|
| H1 | Residual momentum | ALL flips | top tercile RESMOM >= -0.0670 vs bottom <= -0.6439 | top minus bottom R > 0, month-clustered t >= 2.3 | 400 completed flips per tercile | ~5-6 months |
| H2 | Smooth grind-down loser | HV flips with PRET20 < 0.1943 | continuous ID20 <= -0.10 vs discrete ID20 >= 0 | continuous minus discrete R < 0, t <= -2.3 | 60 completed flips per group | ~2-3 years |
| H3 | Predicted duration | ALL flips | Cox lp <= -0.0246 (long) vs >= 0.0365 (short), frozen mu/sd/beta | long minus short R per 100 unit-days > 0, monthly t >= 2.3 | 12 months | 12 months |
| H4 | GJR sizing | HV book, 20 slots, 5% base, gross <= 100%, 15bp/side | m = 0.05384 / GJRF clipped .25-2 vs ATR (0.07800 / ATRP) vs equal | GJR Sharpe > ATR and > equal; paired block-bootstrap (20-day blocks) p < .05 on the daily return difference | 12 months | 12 months |

Bonferroni over 4 leads: t >= 2.3 is about one-sided p .01. A lead that fails is closed; one that passes is promoted to a live tilt and re-checked on the next 12 months.

Monthly procedure (Rey, Dec 8): `python3 xs/holdout_669_score.py` appends NEW flips with their scores AT SIGNAL TIME to `xs/holdout_669_snapshots.csv` (first-seen values never overwritten; commit hash stored), fills each outcome once when the exit exists, and prints COUNTS only. Each lead gets exactly ONE verdict, computed from the stored rows (month-clustered t), the first time its minimum is reached; it is written to `xs/holdout_669_results.json` as final and never re-evaluated. H4 is read only after 2027-12-09. Validation: on 2026 flips the scorer reproduces the pipeline exactly (ID20/ID60/PRET20/R identical, RESMOM within .09, XH within .001; 2,755 completed flips).
Legacy full rebuild: `python3 xs/holdout_669_eval.py` after refreshing the daily panel (it re-pulls yfinance for the frozen names, rebuilds features with the frozen numbers, and prints each H with its n, effect, t and PASS/WAIT/FAIL).
