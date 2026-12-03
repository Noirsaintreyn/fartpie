"""Report 626 (Dec 3 2026, Rey: 'should we add 4h flips to the large cap book'). DECLARED BEFORE RESULTS.
Question: do 4h long vector flips on the 54 large-cap book names (b302 universe) add a positive-expectancy stream beyond the existing 15m/1h flips? Method: RTH bars rebuilt from the LSE 15m cache (2018-2026): 15m, 1h and 4h (origin 09:30: 09:30-13:30 and 13:30-16:00, as the bot), plus 1D as control; the bot's own daily_small.run_state_machine on each; flip = reg[i]==1 & reg[i-1]!=1 at bar i close; entry next bar open; exit = vector only: first later bar closing reg!=1, exit next bar open (no stop, no time exit, positions run overnight); open trades at data end dropped. No quality gate (large caps). Cost 3bp round trip main; 0 and 10bp shown for cost sensitivity.
Hypothesis (mechanism): slower bars cut the whipsaw and cost drag that eat 15m flips on liquid names, so 4h per-trade net is larger than 15m/1h and positive; but 4h entries mostly coincide with the 1h/15m flips already in the book (same breakouts seen later), so the INCREMENTAL value (4h entries when the same name has no open 1h or 15m position) is what decides adding it.
Bar to add: 4h net per trade > 0 with month-clustered t >= 2.8 on the test (2018 + 2022+), same sign in train 2019-21, 2022-23 and 2024-26, AND the incremental subset has the same sign in every era with t >= 2. Eras: 2018 | 2019-21 train | 2022-23 | 2024-26. Looks: 4 timeframes screened for context; the 4h claim is the single declared test."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/wt_main'); sys.path.insert(0, 'xs'); import daily_small as DS, report_561_anchored_vwap_flips as R
UP = '/mnt/user-data/uploads/fartpie/'; ET = 'America/New_York'
tks = sorted(pd.read_parquet(R.S + 'b302.parquet').tk.unique())
def rth(df):
    df['dt'] = pd.to_datetime(df.datetime, utc=True).dt.tz_convert(ET).dt.tz_localize(None); m = df.dt.dt.hour * 60 + df.dt.dt.minute
    return df[(m >= 570) & (m < 960)].sort_values('dt').drop_duplicates('dt').set_index('dt')[['open', 'high', 'low', 'close', 'volume']]
AG = dict(open='first', high='max', low='min', close='last', volume='sum')
def bars(x, tf):
    if tf == '15m': return x
    if tf == '1D': return x.resample('1D').agg(AG).dropna(subset=['close'])
    return x.resample('1h' if tf == '1h' else '4h', origin='start_day', offset='9h30min', label='left', closed='left').agg(AG).dropna(subset=['close'])
def trades(tk, tf, x):
    q = bars(x, tf)
    if len(q) < 300: return []
    reg = np.asarray(DS.run_state_machine(q.assign(datetime=q.index))[0]); O = q.open.values; C = q.close.values; ix = q.index; n = len(q); out = []; i = 1
    while i < n - 1:
        if reg[i] == 1 and reg[i - 1] != 1:
            e = i + 1; j = i + 1
            while j < n and reg[j] == 1: j += 1
            if j >= n - 1: break                                                          # still open at data end
            x_ = j + 1; out.append(dict(tk=tk, tf=tf, t=ix[e], tx=ix[x_], gross=O[x_] / O[e] - 1)); i = j
        i += 1
    return out
rows = []
for tk in tks:
    f = glob.glob(UP + f'lse_ohlcv_cache/{tk}_15m_2018-01-01_*.parquet')
    if not f: continue
    x = rth(pd.read_parquet(f[0]))
    for tf in ('15m', '1h', '4h', '1D'): rows += trades(tk, tf, x)
T = pd.DataFrame(rows); T['y'] = T.t.dt.year; T['era'] = np.select([T.y == 2018, T.y <= 2021, T.y <= 2023], ['2018', '2019-21', '2022-23'], '2024-26'); T['mon'] = T.t.dt.strftime('%Y-%m'); T['hold'] = (T.tx - T.t).dt.total_seconds() / 86400
# incremental: 4h entry when the same name has no open 1h or 15m position at that timestamp
inc = np.zeros(len(T), bool); T = T.reset_index(drop=True)
for tk, g in T.groupby('tk'):
    lo = g[g.tf.isin(['1h', '15m'])]; s = lo.t.values; e = lo.tx.values; o = np.argsort(s); s = s[o]; e = e[o]
    for i in g.index[g.tf == '4h']:
        t0 = T.at[i, 't'].to_datetime64(); k = np.searchsorted(s, t0, side='right'); inc[i] = not (k > 0 and (e[:k] > t0).any())
T['inc'] = inc
def stat(g, cost):
    r = g.gross - cost; m = r.groupby(g.mon).mean(); t = m.mean() / (m.std() / np.sqrt(len(m))) if len(m) > 3 and m.std() > 0 else np.nan
    return f'n {len(g):5d} net {r.mean()*100:+6.2f}% med {r.median()*100:+5.2f}% win {(r>0).mean()*100:3.0f}% hold {g.hold.median():5.1f}d t {t:+4.1f}'
yrs = (T.t.max() - T.t.min()).days / 365.25
for cost in (.0003, 0, .001):
    print(f'\n=== cost {cost*1e4:.0f}bp round trip; {T.tk.nunique()} names, {T.t.min().date()}..{T.t.max().date()}')
    for tf in ('15m', '1h', '4h', '1D'):
        g = T[T.tf == tf]; print(f'{tf:>4s} ALL  {stat(g, cost)} | trades/name-yr {len(g)/T.tk.nunique()/yrs:5.1f} | net sum %/name-yr {(g.gross-cost).sum()*100/T.tk.nunique()/yrs:+6.1f}')
    if cost == .0003:
        for tf in ('15m', '1h', '4h', '1D'):
            g = T[T.tf == tf]; print(f'  {tf:>4s} by era: ' + ' | '.join(f'{e} {stat(g[g.era==e], cost)}' for e in ('2018', '2019-21', '2022-23', '2024-26')))
        g = T[(T.tf == '4h') & T.inc]; print(f'\n  4h INCREMENTAL (no open 1h/15m position in the name at entry): {stat(g, cost)} ({len(g)/len(T[T.tf=="4h"])*100:.0f}% of 4h entries)')
        print('  4h incremental by era: ' + ' | '.join(f'{e} {stat(g[g.era==e], cost)}' for e in ('2018', '2019-21', '2022-23', '2024-26')))
        g = T[(T.tf == '4h') & ~T.inc]; print(f'  4h OVERLAPPING with an open 1h/15m position: {stat(g, cost)}')
        g = T[(T.tf == '4h')]; te = g[g.era != '2019-21']; print(f'  4h test (2018 + 2022+): {stat(te, cost)}')
T.to_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/t626.pkl')
