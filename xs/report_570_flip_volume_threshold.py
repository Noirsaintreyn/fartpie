"""Nov 30 2026 (Rey: 'or flips with that volume x'): vector bull flips whose FLIP BAR volume >= 1.25x / 1.5x the 20d median (vs flips below), and flips whose flip bar also closes above the prior day / week / month high on that volume. Same books/costs as 569, EV exit (vector exit, no time hold). Declared: V1.25, V1.5, V1.5+level (vs all other flips) x 2 books = 6 tests, admit |t|>=2.6 in test, same sign train, 2022-23, 2024-26."""
import sys, pickle, glob, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); import report_569_calendar_level_breakouts as B; import report_561_anchored_vwap_flips as R
def go(name, items, cost, small):
    D, evs = B.book(items, cost, small); fl = D[D.flip & D.rv.notna()].reset_index(drop=True); lv = fl[[f'{k}_1.5' for k in ('PDH', 'PWH', 'PMH')]].any(axis=1)
    fl['V125'] = fl.vx >= 1.25; fl['V15'] = fl.vx >= 1.5; fl['V15L'] = lv; print(f'\n===== {name}: flips {len(fl)}; V>=1.25 {int(fl.V125.sum())}, V>=1.5 {int(fl.V15.sum())}, V1.5+level {int(fl.V15L.sum())}'); st = []
    for c in ('V125', 'V15', 'V15L'): B.cmp(fl, ~fl[c], fl[c], 'rv', c, small, st)
    for per, sel in (('2019-21', fl.era == '2019-21'), ('2022-23', fl.era == '2022-23'), ('2024-26', fl.era == '2024-26')):
        g = fl[sel]; print(f'   {per}: all flips mean {B.win(g.rv, small).mean()*100:+.2f}% med {g.rv.median()*100:+.1f}% | V>=1.5 mean {B.win(g.rv[g.V15], small).mean()*100:+.2f}% med {g.rv[g.V15].median()*100:+.1f}% share>-20% loss {(g.rv[g.V15] < -.2).mean():.0%} vs {(g.rv[~g.V15] < -.2).mean():.0%}')
    for nm, res in st:
        te, tr, a, b = (res.get(k) for k in ('test', 'train', '2022-23', '2024-26'))
        if te is None: continue
        sg = lambda x: np.sign(x[0]); ok = abs(te[1]) >= 2.6 and tr and sg(tr) == sg(te) and a and sg(a) == sg(te) and b and sg(b) == sg(te)
        print(f'   >> {nm}: test t {te[1]:+.1f} {"ADMIT" if ok else ""}')
W = pickle.load(open(R.S + 'ext/wide_daily_ohlcv.pkl', 'rb')); go('SMALL sub-$5', list(W.items()), 0.004, True)
big = [(os.path.basename(p)[:-8], R.daily_large(os.path.basename(p)[:-8])) for p in sorted(glob.glob('data/yahoo/daily_v/*.parquet'))]; go('LARGE 54', [(a, b) for a, b in big if b is not None], 0.0004, False)
