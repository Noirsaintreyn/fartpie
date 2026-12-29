"""909d results. Run: python3 -I xs/report_909d_results.py"""
import numpy as np, pandas as pd
O = pd.read_pickle('/home/claude/data909/opt909d.pkl'); O = O[np.isfinite(O.ret_c)].copy(); y = O.te.dt.year
O['half'] = np.where(y.isin([2019, 2020, 2021]), 'train', 'test'); ERAS = ['18-19', '20-21', '22', '23-24', '25-26']; O['era'] = np.select([y <= 2019, y <= 2021, y == 2022, y <= 2024], ERAS[:4], ERAS[4])
print(f'trades {O.groupby(["var", "exit"]).size().iloc[0]} per combination (TOP fifth 15m flips), {O.tk.nunique()} names')
print(f"{'contract':6s} {'exit':11s} | {'cons mean':>9s} {'median':>7s} {'win':>4s} {'avgW':>7s} {'avgL':>6s} | {'neutral':>7s} | {'train':>6s} {'test':>6s} | eras (cons mean) | hold h med | at expiry | verdict")
for vn in ('D-ATM', 'W-ATM', 'M-ATM'):
    for xn in ('VT0.5', 'VT1.0', 'VT1.5', 'VWAP', 'HAWKES', 'VT1.0+VWAP'):
        g = O[(O['var'] == vn) & (O.exit == xn)]
        if not len(g): continue
        w = g.ret_c > 0; tr, te = g[g.half == 'train'].ret_c.mean(), g[g.half == 'test'].ret_c.mean(); er = [g[g.era == e].ret_c.mean() for e in ERAS]
        ok = tr > 0 and te > 0 and sum(v > 0 for v in er) >= 4
        print(f"{vn:6s} {xn:11s} | {g.ret_c.mean():+9.1%} {g.ret_c.median():+7.1%} {w.mean():4.0%} {g.ret_c[w].mean():+7.1%} {g.ret_c[~w].mean():+6.1%} | {g.ret_n.mean():+7.1%} | {tr:+6.1%} {te:+6.1%} | "
              + ' '.join(f"{v:+.0%}" for v in er) + f" | {g.hold_h.median():5.1f} | {g.settled.mean():4.0%} | {'PASS' if ok else 'fail'}")
    print()
g = O[(O['var'] == 'W-ATM') & (O.exit == 'VT1.0')]; print(f"stock side, VT1.0: target hit {(g.stock_ret > 0).mean():.0%}, mean stock return {g.stock_ret.mean():+.2%}")
