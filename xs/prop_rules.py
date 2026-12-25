"""Versioned 50K evaluation rulebook - Topstep Trading Combine and MyFundedFutures (MFFU). Built Dec 25 2026 from dated sources (see SRC); every
version carries effective dates and a per-field confidence note. Nothing here is a current rule copied backwards without evidence: where a value
is unknown for a period it is marked LOW and the report runs the alternative as a sensitivity.

Drawdown types the engine understands:
  EOD_TRAIL_EOD_CHECK  floor trails the end-of-day balance; breach only checked at the close (equity may dip below it intraday)
  EOD_TRAIL_RT         floor trails the end-of-day balance; breach checked in real time on equity incl. open P&L
  INTRADAY_TRAIL       floor trails the running equity peak (incl. open P&L) in real time; breach in real time
  STATIC               floor fixed at start - mll
lock: the floor stops trailing once it reaches start + lock (0 = the starting balance).
dll_mode: 'hard' = breach fails the account; 'soft' = flatten and stop for the day (not a violation).
consistency: best single day must be <= pct x total profit at pass time (Topstep 'target rises' and MFFU 'best day / total' are the same test).
"""
FOMC_FILE = '/home/claude/fartpie/xs/nq_context_guards.py'

SRC = {
    'TS_rel': 'Topstep release notes (intercom.help/topstep-llc 8284100): Sep 28 2021 Consistency Target replaces Minimum Days in Step 2; Sep 4 2022 Economic Release '
              '+ Weekly Loss Limit removed from 50K/100K/150K; 2023 "1 Step. 1 Rule." (dates listed Jan 9 - Jul 21 2023; the 1-Step note sits at the top = Jul 21 2023)',
    'TS_nexus2018': 'NexusFi thread posts Feb-Sep 2018: TMD calculated at end of day in the Combine (can dip intraday); DLL $1,000 (50K); weekly loss $2,000 on 50K, '
                    'removed once TMD reaches start; scaling + news rule (flat 1 min either side) only in Step 2; Step 1 min 5 days (from 10), Step 2 min 10',
    'TS_reviews_2step': 'aeromir / fundedtrading / bullishbears (2-step era): $3,000 target, $1,000 DLL (fail), $2,000 TMD at end of day, Step 1 min 5 days, Step 2 min 10 days, '
                        'Step 2 weekly loss limit (aeromir: same as DLL)',
    'TS_elite_2022': 'EliteTrader Oct 2022 (Topstep staff): Step 1 min 5 sessions, Step 2 min 3 sessions',
    'TS_help_now': 'help.topstep.com Trading Combine Parameters + What is the MLL (read Dec 2026): $3,000 target, $2,000 MLL trailing END-OF-DAY balance, breach in real time incl. '
                   'unrealized, locks at start; DLL optional $1,000 soft (flatten, no trading until 5 PM CT); consistency best day < 55% (target rises); 5 minis / 50 micros; min 2 days',
    'TS_tx_only': 'Topstep FAQ: from July 7 2025 new Combines only on TopstepX (XFA DLL applies to all accounts except TopstepX)',
    'TS_feb2026': 'tradecovex (Topstep 2026 changes): Topstep had a 50% Combine consistency rule before Feb 5 2026; current pages show 55%',
    'MF_launch': 'Benzinga: MFFU founded Sep 2023, plans Starter / Expert (monthly) + Milestone (one-time); Starter 2.4% daily loss limit; tradingfinder: Starter 6% target, '
                 'Expert 8% target; tradingfunder: Starter / Expert EOD drawdown $2,000 (50K), min 1 day',
    'MF_jul2025': 'coincodecap / lunefi / fundedtrading: July 22 2025 Starter / Starter Plus / Expert / Milestone retired -> Core / Rapid / Pro, activation fees removed',
    'MF_help_rapid': 'help.myfundedfutures.com Rapid 50K: $3,000 target, MLL (EOD) $2,000, DLL none (optional $1,000); proptradingvibes Aug 2026: Rapid eval EOD MLL, '
                     '50% consistency, min 2 days; tanto: Rapid 5 minis',
    'MF_help_builder': 'help.myfundedfutures.com Builder 50K: $3,000 target, EOD MLL $2,000, DLL $1,000 soft pause, 4 minis, no consistency, min 1 day',
    'MF_rapid_eod': 'Finance Magnates Aug 6 2026: 50K Rapid EOD - $3,000 target, $2,000 EOD MLL both stages, no DLL, 30% consistency, min 4 days (their table lists standard '
                    'Rapid without the EOD label - conflicts with the help center; run INTRADAY as a sensitivity)',
    'MF_core_pro': 'ptv-dev / tanto (2026): Core eval 50% consistency, EOD; Pro 50K $3,000 / $2,000 EOD, 50% eval consistency (One-Day add-on excepted); one source shows Core $1,500',
}

S50 = 50000.0
def V(**k):
    d = dict(firm=None, plan=None, eff_from=None, eff_to='2099-12-31', steps=[], src=[], conf='')
    d.update(k); return d
def STEP(**k):
    d = dict(target=3000.0, mll=2000.0, dd='EOD_TRAIL_RT', lock=0.0, dll=None, dll_mode='soft', wll=None, wll_off_at_lock=True, consistency=None, min_days=0,
             max_micros=50, news_fomc=False)
    d.update(k); return d

RULEBOOK = [
    # ---------------- TOPSTEP ----------------
    V(firm='Topstep', plan='Combine 2-step (pre Sep 28 2021)', eff_from='2018-01-01', eff_to='2021-09-27', src=['TS_nexus2018', 'TS_reviews_2step', 'TS_rel'],
      conf='EOD check: MEDIUM (2018 forum + undated reviews); Step 2 target = Step 1: MEDIUM; weekly loss $2,000: LOW (aeromir says = DLL $1,000)',
      steps=[STEP(dd='EOD_TRAIL_EOD_CHECK', dll=1000.0, dll_mode='hard', min_days=5),
             STEP(dd='EOD_TRAIL_EOD_CHECK', dll=1000.0, dll_mode='hard', wll=2000.0, min_days=10, max_micros=30, news_fomc=True)]),
    V(firm='Topstep', plan='Combine 2-step + Step 2 consistency', eff_from='2021-09-28', eff_to='2022-09-03', src=['TS_rel', 'TS_nexus2018'],
      conf='consistency % in this version: LOW (50% assumed); otherwise as above',
      steps=[STEP(dd='EOD_TRAIL_EOD_CHECK', dll=1000.0, dll_mode='hard', min_days=5),
             STEP(dd='EOD_TRAIL_EOD_CHECK', dll=1000.0, dll_mode='hard', wll=2000.0, consistency=.5, min_days=0, max_micros=30, news_fomc=True)]),
    V(firm='Topstep', plan='Combine 2-step, no news / weekly rule', eff_from='2022-09-04', eff_to='2023-07-20', src=['TS_rel', 'TS_elite_2022'],
      conf='EOD-check carried from the 2-step era: MEDIUM; Step 2 min 3 sessions: MEDIUM (Oct 2022 staff post)',
      steps=[STEP(dd='EOD_TRAIL_EOD_CHECK', dll=1000.0, dll_mode='hard', min_days=5),
             STEP(dd='EOD_TRAIL_EOD_CHECK', dll=1000.0, dll_mode='hard', consistency=.5, min_days=3, max_micros=30)]),
    V(firm='Topstep', plan='Combine 1-step, DLL soft', eff_from='2023-07-21', eff_to='2025-07-06', src=['TS_rel', 'TS_help_now', 'TS_feb2026'],
      conf='start date Jul 21 2023: MEDIUM (top of the dated release list); real-time breach on EOD floor: HIGH ("immediate rule break"); 50% consistency: HIGH',
      steps=[STEP(dd='EOD_TRAIL_RT', dll=1000.0, dll_mode='soft', consistency=.5, min_days=2)]),
    V(firm='Topstep', plan='Combine 1-step, TopstepX (no DLL)', eff_from='2025-07-07', eff_to='2026-02-04', src=['TS_tx_only', 'TS_help_now', 'TS_feb2026'],
      conf='no DLL by default on TopstepX: MEDIUM (optional $1,000 soft at checkout - run as sensitivity)',
      steps=[STEP(dd='EOD_TRAIL_RT', consistency=.5, min_days=2)]),
    V(firm='Topstep', plan='Combine 1-step, 55% consistency', eff_from='2026-02-05', src=['TS_help_now', 'TS_feb2026'],
      conf='55% from the current help center: HIGH; change date Feb 5 2026: MEDIUM',
      steps=[STEP(dd='EOD_TRAIL_RT', consistency=.55, min_days=2)]),
    # ---------------- MFFU ----------------
    V(firm='MFFU', plan='Starter', eff_from='2023-09-15', eff_to='2025-07-21', src=['MF_launch', 'MF_jul2025'],
      conf='EOD $2,000 + 6% target: MEDIUM-HIGH; DLL $1,200 hard vs soft: LOW (run both); real-time breach on the EOD floor: MEDIUM; no eval consistency: MEDIUM',
      steps=[STEP(dd='EOD_TRAIL_RT', dll=1200.0, dll_mode='soft', min_days=1, max_micros=30)]),
    V(firm='MFFU', plan='Expert', eff_from='2023-09-15', eff_to='2025-07-21', src=['MF_launch', 'MF_jul2025'],
      conf='8% target, no DLL, EOD $2,000: MEDIUM-HIGH',
      steps=[STEP(target=4000.0, dd='EOD_TRAIL_RT', min_days=1)]),
    V(firm='MFFU', plan='Core', eff_from='2025-07-22', src=['MF_jul2025', 'MF_core_pro'],
      conf='EOD $2,000 (one source $1,500): MEDIUM; 50% consistency: MEDIUM; min 2 days: LOW; 3 minis: LOW',
      steps=[STEP(dd='EOD_TRAIL_RT', consistency=.5, min_days=2, max_micros=30)]),
    V(firm='MFFU', plan='Rapid', eff_from='2025-07-22', src=['MF_jul2025', 'MF_help_rapid', 'MF_rapid_eod'],
      conf='EOD MLL per help center: MEDIUM (one Aug 2026 article implies intraday - sensitivity); 50% consistency, min 2: HIGH',
      steps=[STEP(dd='EOD_TRAIL_RT', consistency=.5, min_days=2)]),
    V(firm='MFFU', plan='Pro', eff_from='2025-07-22', src=['MF_jul2025', 'MF_core_pro'],
      conf='$3,000 / $2,000 EOD: MEDIUM; 50% eval consistency: MEDIUM; min days: LOW (2 assumed)',
      steps=[STEP(dd='EOD_TRAIL_RT', consistency=.5, min_days=2)]),
    V(firm='MFFU', plan='Builder', eff_from='2026-01-01', src=['MF_help_builder'],
      conf='parameters HIGH (help center); launch date LOW (2026) - what-if only on our data',
      steps=[STEP(dd='EOD_TRAIL_RT', dll=1000.0, dll_mode='soft', min_days=1, max_micros=40)]),
    V(firm='MFFU', plan='Rapid EOD', eff_from='2026-08-06', src=['MF_rapid_eod'],
      conf='parameters MEDIUM-HIGH (Aug 2026 article); after our data ends - what-if only',
      steps=[STEP(dd='EOD_TRAIL_RT', consistency=.3, min_days=4)]),
]
SENSITIVITY = {
    'Topstep 2-step weekly loss $1,000': ('Combine 2-step (pre Sep 28 2021)', dict(step=1, wll=1000.0)),
    'Topstep 2-step breach in real time': ('Combine 2-step (pre Sep 28 2021)', dict(step='all', dd='EOD_TRAIL_RT')),
    'Topstep TopstepX + optional DLL': ('Combine 1-step, TopstepX (no DLL)', dict(step='all', dll=1000.0, dll_mode='soft')),
    'MFFU Starter DLL hard': ('Starter', dict(step='all', dll_mode='hard')),
    'MFFU Rapid intraday trailing': ('Rapid', dict(step='all', dd='INTRADAY_TRAIL')),
}
def version_at(firm, plan, day):
    import pandas as pd
    d = pd.Timestamp(day)
    for v in RULEBOOK:
        if v['firm'] == firm and v['plan'] == plan and pd.Timestamp(v['eff_from']) <= d <= pd.Timestamp(v['eff_to']): return v
    return None
def firm_version_at(firm, day, family):
    """the rule version in effect on `day` for a plan family: Topstep -> the Combine; MFFU 'monthly' -> Starter then Rapid, 'expert' -> Expert then Pro, 'core' -> Core."""
    import pandas as pd
    d = pd.Timestamp(day)
    fam = {('Topstep', 'combine'): [v['plan'] for v in RULEBOOK if v['firm'] == 'Topstep'],
           ('MFFU', 'starter->rapid'): ['Starter', 'Rapid'], ('MFFU', 'expert->pro'): ['Expert', 'Pro'], ('MFFU', 'core'): ['Core']}[(firm, family)]
    for v in RULEBOOK:
        if v['firm'] == firm and v['plan'] in fam and pd.Timestamp(v['eff_from']) <= d <= pd.Timestamp(v['eff_to']): return v
    return None
