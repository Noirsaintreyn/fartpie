"""890: historical prop-firm evaluation simulator - as-was and what-if, Topstep + MFFU 50K (IDEOLOGY 890)."""
import sys, copy, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from prop_rules import RULEBOOK, SENSITIVITY, STEP, V, firm_version_at
from prop_eval_engine import run_eval, status_at
P = pickle.load(open('/home/claude/data833/prop890_trades.pkl', 'rb')); days, trades, fomc = P['days'], P['trades'], P['fomc']
starts = [k for k in range(len(days)) if pd.Timestamp('2018-02-01') <= days[k] <= pd.Timestamp('2025-10-31')][::5]
era = lambda d: 'train 19-21' if 2019 <= d.year <= 2021 else 'test 2018+22-25'
LUCID = V(firm='LucidFlex', plan='Flex (794 sim reference)', eff_from='2018-01-01', steps=[STEP(dd='EOD_TRAIL_RT', lock=1e9, dll=1000.0, dll_mode='soft', consistency=.5, min_days=0)])
def summarize(rows, label):
    R = pd.DataFrame(rows)
    if R.empty: return None
    out = f"  {label:46s} n {len(R):3d} |"
    for cal in (30, 60, 90):
        s = R[f's{cal}']; out += f" {cal}d pass {(s == 'pass').mean():4.0%} fail {(s == 'fail').mean():4.0%} run {(s == 'running').mean():4.0%} |"
    out += f" w/ resets: pass in 90d {(R.outcome == 'pass').mean():4.0%}, resets {R.resets.mean():.2f}"
    fc = R[R.first_outcome == 'fail'].first_cause.value_counts(normalize=True)
    out += " | fails: " + ', '.join(f"{c} {v:.0%}" for c, v in fc.items()) if len(fc) else ''
    return out
def one(v, k, mic, version_fn=None):
    r = run_eval(v, trades, days, k, mic, fomc, horizon_days=90, resets=True, version_fn=version_fn)
    r.update(s30=status_at(r, days, k, 30), s60=status_at(r, days, k, 60), s90=status_at(r, days, k, 90), era=era(days[k])); return r
for mic in (3, 5, 10):
    print(f"\n==================== {mic} MNQ ({mic * 2} $/pt) ====================")
    print("AS-WAS: the rules in force on each start date (one eval bought; then with resets inside 90 days)")
    fams = [('Topstep', 'combine', '2018-02-01'), ('MFFU', 'starter->rapid', '2023-09-15'), ('MFFU', 'expert->pro', '2023-09-15'), ('MFFU', 'core', '2025-07-22')]
    for firm, fam, since in fams:
        rows = []
        for k in starts:
            if days[k] < pd.Timestamp(since): continue
            v = firm_version_at(firm, days[k], fam)
            if v is None: continue
            rows.append(one(v, k, mic, version_fn=lambda d, f=firm, fa=fam: firm_version_at(f, d, fa)) | dict(ver=v['plan']))
        if not rows: continue
        print(summarize(rows, f"{firm} {fam} (all)"))
        R = pd.DataFrame(rows)
        for ver, g in R.groupby('ver', sort=False): print(summarize(g.to_dict('records'), f"   {ver}"))
    print("WHAT-IF: every rule version on every start date (same markets), first attempt + resets")
    for v in RULEBOOK + [LUCID]:
        rows = [one(v, k, mic) for k in starts]; print(summarize(rows, f"{v['firm']} {v['plan']}"))
        if mic == 5:
            R = pd.DataFrame(rows); print('       by era, passed within 90d (one eval): ' + ' | '.join(f"{e} {(g.s90 == 'pass').mean():.0%}" for e, g in R.groupby('era')))
    if mic == 5:
        print("SENSITIVITY (LOW-confidence fields), what-if on all starts:")
        for nm, (plan, ch) in SENSITIVITY.items():
            v = copy.deepcopy([x for x in RULEBOOK if x['plan'] == plan][0]); st = ch.pop('step') if 'step' in ch else 'all'; ch2 = dict(ch); ch.update(step=st)
            for i, s in enumerate(v['steps']):
                if st == 'all' or st == i: s.update(ch2)
            print(summarize([one(v, k, mic) for k in starts], f"{nm}"))
