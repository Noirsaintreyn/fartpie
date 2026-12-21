"""Dec 20 2026 (Rey: add the Gann swings to the book): the flip grade gets a 5th part, GANN = close above the last 2-day swing top (swing trend up, prior close; 812/812b).
Rebuilds the note stats in live_data/flipgrade_stats.json for the 0-5 grade (book trades from s776, per-stock from the f782 candidates)."""
import sys, json, numpy as np, pandas as pd
src = open('xs/report_812b_flipgrade.py').read(); exec(src[:src.index('def spread')])
C['GANN'] = (C['F3 Gann swing up'] == 1).astype(float).where(C['F3 Gann swing up'].notna()); S['GANN'] = (S['F3 Gann swing up'] == 1).astype(float).where(S['F3 Gann swing up'].notna())
C['FG5'] = C.FG + C.GANN; S['FG5'] = S.FG + S.GANN
def st2(x):
    r = x.ret
    return None if not len(r) else dict(n=int(len(r)), win=round(float((r > 0).mean()) * 100), mean=round(float(r.mean()) * 100, 2), avg_win=round(float(r[r > 0].mean()) * 100, 2),
                                        avg_loss=round(float(r[r <= 0].mean()) * 100, 2), best10=round(float(r[r >= r.quantile(.9)].mean()) * 100, 2) if len(r) >= 10 else None)
F = '/home/claude/wt_main/live_data/flipgrade_stats.json'; X = json.load(open(F)); y6 = S.entry.dt.year
print('taken trades by FG5 (all | 19-21 | 22-23 | 24-26):')
for g in range(6):
    m = S.FG5 == g; print(f"  {g}: " + f"{S[m].ret.mean()*100:+.2f}% w{(S[m].ret>0).mean():.0%} n{m.sum()} | " + ' | '.join(f"{S[m & y6.between(a, b)].ret.mean()*100:+.2f}" for _, a, b in ERAS))
print('candidates by FG5:'); yc = C.entry.dt.year
for g in range(6):
    m = C.FG5 == g; print(f"  {g}: " + f"{C[m].ret.mean()*100:+.2f}% w{(C[m].ret>0).mean():.0%} n{m.sum()} | " + ' | '.join(f"{C[m & yc.between(a, b)].ret.mean()*100:+.2f}" for _, a, b in ERAS))
X['parts'] = ['ATRP15', 'RVOL15', 'HARX', 'YZ', 'GANN']; X['sides']['GANN'] = dict(median=0.5, fav='high'); X['top'] = 5
X['fg_taken'] = {str(g): dict(all=st2(S[S.FG5 == g]), r24=st2(S[(S.FG5 == g) & (y6 >= 2024)])) for g in range(6)}
on, off = S[S.GANN == 1], S[S.GANN == 0]
X['part_stats']['GANN'] = dict(on=st2(on), off=st2(off), on24=st2(on[on.entry.dt.year >= 2024]), off24=st2(off[off.entry.dt.year >= 2024]))
X['stock_fg'] = {f"{tk}|{int(g)}": st2(x) for (tk, g), x in C.dropna(subset=['FG5']).groupby(['tk', 'FG5'])}
X['note'] = 'Dec 20 2026: flip grade 0-5 = 779 parts + GANN (812b). fg_taken / stock_fg are on the 0-5 grade.'
json.dump(X, open(F, 'w'), indent=0, default=float); print('-> flipgrade_stats.json (0-5)', X['part_stats']['GANN'])
