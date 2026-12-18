"""791: the paper's noise-band momentum (790 engine) on each of the 54 large caps, 15m RTH. Declared in IDEOLOGY.md before results."""
import sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
src = open('xs/report_790_noise_band_index.py').read(); exec(src[:src.index("Q = load(")])          # load(), run()
T713 = pd.read_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/t713A.pkl')['T']; NAMES = sorted(T713.tk.unique())
ALL = []
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk not in NAMES: continue
    d = load(f.split('/')[-1], 15); T, days = run(d, None)
    if len(T): ALL.append(T.assign(tk=tk))
A = pd.concat(ALL); A['day'] = pd.to_datetime(A.day)
print(f"791: {A.tk.nunique()} names, {len(A)} trades, {A.day.min():%Y-%m-%d} to {A.day.max():%Y-%m-%d}")
ERAS = (('2018', 2018, 2018), ('2019-21 train', 2019, 2021), ('2022-23', 2022, 2023), ('2024-26', 2024, 2026), ('ALL', 2018, 2026))
for cost in (0.0002, 0.0004):
    for nm, S in (('long+short', A), ('long-only', A[A.side == 1])):
        print(f"\n  {nm}, net {cost*1e4:.0f}bp round trip")
        for en, a, b in ERAS:
            X = S[S.day.dt.year.between(a, b)]; r = X.ret - cost
            day = r.groupby(X.day).mean(); sh = day.mean() / day.std() * np.sqrt(252) if day.std() > 0 else np.nan; cum = day.cumsum()
            print(f"   {en:14s} trades {len(X):6d} win {(r > 0).mean():.0%} | per trade {r.mean()*1e4:+.1f}bp | equal-weight per day {day.mean()*1e4:+.1f}bp, Sharpe {sh:+.2f}, max DD {(cum - cum.cummax()).min()*100:.1f}%")
g = A.assign(r=A.ret - 0.0004).groupby('tk').r.mean().sort_values()
print(f"\n  per name at 4bp: {int((g > 0).sum())} of {len(g)} positive; best {', '.join(f'{k} {v*1e4:+.0f}bp' for k, v in g.tail(5).items())}; worst {', '.join(f'{k} {v*1e4:+.0f}bp' for k, v in g.head(5).items())}")
A.to_pickle('/home/claude/data772/a791.pkl')
