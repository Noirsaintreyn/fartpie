"""Dec 17 2026: stats for the signal story (story.py in the live repo): 776 weights + per-read effects, per-grade outcome stats, A+ (SPY downtrend),
sector peers re-measured on the 503 S&P names the live bot uses (cuts from 2019-21 candidates), per-sector and per-stock lines (777). -> live_data/story_stats.json"""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import clean
from report_713_dealer_learner import naive
S6 = pd.read_pickle('/home/claude/data772/s776.pkl'); s776 = json.load(open('/home/claude/data772/s776.json')); s777 = json.load(open('/home/claude/data772/s777.json'))
R7 = pd.read_pickle('/home/claude/data772/r777.pkl'); B = R7['B']; SPS = json.load(open('/home/claude/wt_main/sp500_sectors.json'))
RAW = pd.read_pickle(SP + 'daily660.pkl'); T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True)
yr = S6.entry.dt.year.values
def st(x): x = pd.Series(x).dropna(); return dict(mean=round(x.mean() * 100, 2), win=round((x > 0).mean() * 100), n=int(len(x)), avg_win=round(x[x > 0].mean() * 100, 2), avg_loss=round(x[x <= 0].mean() * 100, 2),
                                         best10=round(x[x >= x.quantile(.9)].mean() * 100, 2), med=round(x.median() * 100, 2)) if len(x) else None
out = dict(built=str(pd.Timestamp.now().date()), weights=s776['weights'], reads={}, grades={}, peers={}, aplus={}, sectors=s777['sectors'], stocks=s777['stocks'])
for c in s776['weights']:
    on, off = S6[S6[c] == 1].ret, S6[S6[c] == 0].ret; r = yr >= 2024
    on24, off24 = S6[r & (S6[c] == 1).values].ret, S6[r & (S6[c] == 0).values].ret
    out['reads'][c] = dict(on=round(on.mean() * 100, 2), off=round(off.mean() * 100, 2), diff=round((on.mean() - off.mean()) * 100, 2), diff24=round((on24.mean() - off24.mean()) * 100, 2),
                           on_win=round((on > 0).mean() * 100), off_win=round((off > 0).mean() * 100), n_on=int(len(on)), n_off=int(len(off)),
                           on24=round(on24.mean() * 100, 2), off24=round(off24.mean() * 100, 2), on24_win=round((on24 > 0).mean() * 100), off24_win=round((off24 > 0).mean() * 100))
for g in range(5):
    x = S6[S6.GRADE == g]; out['grades'][str(g)] = dict(all=st(x.ret), r24=st(x[x.entry.dt.year >= 2024].ret))
spy = clean(RAW['SPY']); spy.index = naive(spy.index).normalize(); spy = spy[~spy.index.duplicated()]
down = ((S6.SPYBULL == 0) & (S6.entry.dt.normalize().map((spy.close < spy.close.rolling(200).mean()).shift(1)).fillna(False).astype(bool))).values
out['aplus'] = dict(on=st(S6[down].ret), off=st(S6[~down].ret), on24=st(S6[down & (yr >= 2024)].ret), off24=st(S6[~down & (yr >= 2024)].ret))
print('A+ (SPY daily vector bear and under its 200-day):', out['aplus']['on'], 'vs', out['aplus']['off'])
sp = [t for t in B.columns if t in SPS]; secs = pd.Series({t: SPS[t] for t in sp}); P = {}
for tk in sorted(C.tk.unique()):
    s = SPS.get(tk) or s777['stocks'].get(tk, {}).get('sector'); pe = [t for t in secs[secs == s].index if t != tk]
    P[tk] = B[pe].mean(axis=1).where(B[pe].notna().sum(axis=1) >= 5)
def at_prior(tks, ts):
    ix = B.index.values; k = np.searchsorted(ix, pd.DatetimeIndex(ts).normalize().values, side='left') - 1
    return np.array([P[t].values[kk] if kk >= 0 and t in P else np.nan for t, kk in zip(tks, k)])
C['PS'] = at_prior(C.tk.values, C.entry.values); S6['PS'] = at_prior(S6.tk.values, S6.entry.values)
q1, q2 = C[C.entry.dt.year <= 2021].PS.quantile([1 / 3, 2 / 3])
lead, crowd = S6.PS <= q1, S6.PS >= q2
eras = {en: round((S6[crowd & (yr >= a) & (yr <= b)].ret.mean() - S6[lead & (yr >= a) & (yr <= b)].ret.mean()) * 100, 2) for en, a, b in (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))}
ce = {en: round((C[(C.PS >= q2) & (C.entry.dt.year.between(a, b))].ret.mean() - C[(C.PS <= q1) & (C.entry.dt.year.between(a, b))].ret.mean()) * 100, 2) for en, a, b in (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))}
out['peers'] = dict(cuts=[round(q1, 3), round(q2, 3)], leader=st(S6[lead].ret), crowded=st(S6[crowd].ret), mid=st(S6[~lead & ~crowd & S6.PS.notna()].ret), crowded_minus_leader_taken=eras, crowded_minus_leader_cand=ce,
                   leader24=st(S6[lead & (yr >= 2024)].ret), crowded24=st(S6[crowd & (yr >= 2024)].ret))
print('S&P-only peers: cuts', round(q1, 3), round(q2, 3), '| leader', out['peers']['leader'], '| crowded', out['peers']['crowded'], '| crowded-leader taken', eras, 'candidates', ce)
for g in range(5): print('grade', g, out['grades'][str(g)]['all'])
json.dump(out, open('/home/claude/wt_main/live_data/story_stats.json', 'w'), indent=1, default=float); print('-> live_data/story_stats.json')
