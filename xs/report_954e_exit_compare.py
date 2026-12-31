"""954 follow-up (exploratory, after 954d): for LONG D / W rejection entries, compare the exits on return per trade, hold, and return per day held (26 regular-hours 15m bars = 1 day)."""
import numpy as np, pandas as pd
A = pd.read_pickle('/home/claude/data938/rej954A.pkl'); D = pd.read_pickle('/home/claude/data938/ladder954d.pkl')
for X in (A, D): X['yr'] = X.t.dt.year; X['half'] = np.where(X.yr.between(2019, 2021), 'train', 'test')
print('954e EXIT COMPARISON, LONGS, real trades (noise in brackets). cells per half: mean return per trade | median hold in days | mean return per day held (sum ret / sum days) | worst 5% trade')
rows = []
for hn in ('D', 'W'):
    for ent in ('E1', 'E2'):
        arms = [(f'{ent} -> 15m exit', A, f'{ent}L'), (f'{ent} -> 1h ladder', D, f'{ent}-1h'), (f'{ent} -> 4h ladder', D, f'{ent}-4h'), (f'{ent} -> {hn} vector exit', A, f'{ent}H')]
        print(f'  == HTF {hn}, entry {ent}')
        for lab, X, arm in arms:
            g = X[(X.htf == hn) & (X.arm == arm) & (X.side == 1)]; cells = []
            for hf in ('train', 'test'):
                a = g[(g.src == 'real') & (g.half == hf)]; b = g[(g.src == 'null') & (g.half == hf)]; days = a.bars / 26; bd = b.bars / 26
                cells.append(f"{hf}: {a.ret.mean():+.2%} [{b.ret.mean():+.2%}] | {days.median():.1f}d | {a.ret.sum() / max(days.sum(), 1e-9):+.3%}/day [{b.ret.sum() / max(bd.sum(), 1e-9):+.3%}] | worst5% {a.ret.quantile(.05):+.1%}")
            print(f"     {lab:22s} " + ' || '.join(cells))
