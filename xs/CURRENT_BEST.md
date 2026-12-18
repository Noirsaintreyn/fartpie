# NQ prop algo: current best (saved 2026-11-10)

**System:** S6 / V2 + room rule E2 — legs RA, M1, R1, ON+, ON-, RULES, V15a; IV-jump skip + HAR sizing; mv30 skip on RA and V15a.
**New (variant I):** gap-size sizing on the non-overnight legs (RA, M1, R1, RULES, V15a only): x0.5 when |gap| / 20d mean range ranks in the bottom third of its trailing 252 days (known at 09:30). ON+/ON- untouched (their P&L is the gap: look-ahead).

Flex 50K, one account, cost 0.5 pt (xs/report_gap.py, report_gap_50K.log):
| | 2018-21 paid once | net/eval | 2022-25 paid once | net/eval |
|---|---|---|---|---|
| A. S6 + room rule | 77% | $1,907 | 51% | $2,435 |
| **I. + x0.5 bottom-third gap** | 85% | $2,094 | 51% | $2,695 |

Not adopted: skip bottom-third gap days (H, K: hurts 2022-25), x1.25 top third (J: ~0), noise leg in funded accounts (variant D: lowers paid-once), squeeze skips (noise leg / ON- only, unproven).
Evidence level: gap-size spread t = 3.1/4.0 (S6 without overnight legs), but the sim gain is ~+10% net per eval: treat as a low-risk tweak, not a new edge.
Pending: 150K and 10-account fleet runs of I; NQ 5m data after 2026-01-30 for 2026.

## Variant J (saved 2026-11-14): variant I + add-on stack + win-rate leverage + align boost (xs/report_39_addon_stack.py)
Added to I (everything that beat I in BOTH eras on net per eval when combined; singles were era-specific or flat):
- Chain strong-overnight leg, 0.25 contract, FUNDED accounts only (no leverage: its win rate does not beat the base)
- VA-B leg, 0.375 contract (0.25 x1.5 win-rate leverage: win rate 72%/68% vs base 51%/54%), EVAL accounts only
- INV-F[HIGH] leg, 0.25 contract, FUNDED accounts only (expected range above prior value)
- Align boost: RA and V15a sized x1.25 on days an add-on signal points the same way (x1.5 hurts)
50K, one account, Lucid caps, cost 0.5 pt (I -> J): pass 95% -> 95% (18-21), 79% -> 80% (22-25); paid once 85% -> 79% and 51% -> 54%; payouts/eval 1.84 -> 2.58 and 1.78 -> 1.80;
net/eval $2,094 -> $2,914 and $2,695 -> $2,767; days start->pass 60 -> 51 and 34 -> 31; start->1st payout 86 -> 72 and 44 -> 45; avg payout unchanged (cap-limited).
Not adopted: IB-B[HIGH] (cuts pass), VA-B at 0.5 eval-only (pass 70% in 22-25), month-1 cut rule (small, depends on reset price; xs/report_40), QQQ>200d tag (pooled t 1.4), TDA norm (xs/report_41, fails).
Evidence level: the gain is mostly 2018-21; 22-25 is +3% net. Treat as a low-risk stack, not a new edge. VA-B was negative in the latest regime (R5).

## Nov 14 2026: mid/small screener candidate tilt (NOT yet wired into live code)
Candidate: prefer/size-up flips with flip-bar volume >= 1.5x AND >= 1 officer/director open-market buy (Form 4 'P') in the prior 30 days. Evidence: reports 60-62 (wide daily universe, strict split, survivorship caveat). PEAD gate and financing-8-K skip were tested and dropped (report_61). Keep the existing earnings guard. The Mac live code (midsmall_screener.py) was not edited this session (device link unavailable).

## Nov 14 2026 update (mid/small screener)
- WIRED (branch after-close, needs pull on Mac/Render, Yahoo path untested from the sandbox): short_regime.py = squeeze-regime tag on every BUY, extra SQUEEZE-REGIME BUY alert (DTC>=10 while the high-short basket leads), regime on/off notice, rates context line (2y yield 60d change). Gate is OFF by default (MIDSMALL_SQUEEZE_GATE=1 to require). Evidence is from daily flips (xs/report_67b, 69, 73), not 1h.
- STILL CANDIDATE, NOT WIRED: insider buy + flip-bar volume >=1.5x tilt (reports 60-62, 74: +8.0% per flip n 413 vs +3.2% volume-only; regime-robust).
- Tested and NOT adopted: open-entry on gap above trigger (report_68, net zero), 13D, S&P adds, Russell window, biotech/8-K proxies, SI change, sector lead as a flat filter, any bottom-cut or hard stop (reports 75-76), trailing persistence gate (report_72).
- Per-flip returns on the wide daily set (net 30bp): volume rule +3.17%; skip yield-TIGHTENING months +3.57% (2022-26: +3.3% vs +1.0%); insider+volume +8.0%; squeeze-hot only +12.1% (n 729, worst year -8.2%). K=10 book compounded figures are unstable (volume-only swings +9% to -51% across runs): do not quote them.
- report_77 correction: insider+volume tilt is lumpy (top 3 winners = 62-68% of its return; -top5 +2.3% / +0.6%), so it stays a candidate, not a wired change. Squeeze-hot holds up better after removing winners but is also lumpy. Skip-tightening helps 2022-26 and hurts 2019-21: keep rates as a context line only.

## Dec 17 2026: NQ noise-band leg "NB" at 3 MNQ, eval AND funded (Rey's call; reports 790 / 793 / 793b)
**Rules (QQQ-based signals, traded on NQ / MNQ):**
- Noise band (Zarattini-Aziz-Barbon 2024): sigma(slot) = mean over the prior 14 sessions of |price at that time of day / that day's open - 1|;
  UB = max(today's open, prior close) x (1 + sigma). Checked at the half-hours 10:00 ... 15:30 on bar closes.
- ENTRY: long when price is above UB AND the completed 15m vector is bull. Long-only (no shorts).
- EXIT: when the completed 15m vector turns bear (checked at every 15m close); otherwise flat at 16:00. No VWAP or band stop.
- SIZE: 3 MNQ (0.3 contract) in both phases; inside the algo's $1,000 daily loss stop and Lucid caps.
**Evidence (QQQ 5m proxy x41, 0.75 pt round trip):** standalone 1 contract +3.5 / +15.0 / +6.7 NQ pts a day (2018-21 / 2022-23 / 2024-26), Sharpe 1.34 (the vector exit beats the paper's VWAP exit: 1.50 vs 1.22 long+short).
On its own LucidFlex 50K at 3 MNQ: EVAL passed by 30/60/90d 0/6/14% (2018-21 starts), 9/27/42% (2022-25), 5/15/25% (2024-26), median 64 days to pass in 2024-26 with 61% busting;
FUNDED alive 30/60/90d 96/91/82% | 90/65/45%, paid once 86% | 72%, $2,490 | $2,368 per funded account.
**Not yet simulated:** the leg ADDED to the algo (needs the NQ 5m file for the algo's own legs). Nov 10 prior: the older noise leg (VWAP exit, long+short) added at 0.2 contract in both phases cut the
eval pass rate 95 -> 84% (2018-21) / 80 -> 75% (2022-25) while passing faster (60 -> 49 / 32 -> 29 days). Expect the same direction here; run the combined sim before going live.
