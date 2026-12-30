"""932 (declared in IDEOLOGY before results): vector trades on REG vs PRE vs EXT sessions, 15m / 1h / 4h, 55 names 2018-2026. Run from repo root."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from multiprocessing import Pool
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
SESS = {'REG': (570, 960), 'PRE': (240, 960), 'EXT': (240, 1200)}
def bars(b, sess, tf):
    lo, hi = SESS[sess]; m = b.index.hour * 60 + b.index.minute; x = b[(m >= lo) & (m < hi)]
    if tf == '15m': return x
    mm = x.index.hour * 60 + x.index.minute; day = x.index.normalize()
    if tf == '1h': anchor = 30 if sess in ('REG', 'PRE') else 0; k = (mm - anchor) // 60 * 60 + anchor
    else:
        if sess == 'REG': k = np.where(mm < 810, 570, 810)
        else: k = (mm - 240) // 240 * 240 + 240
    key = day + pd.to_timedelta(k, unit='m'); X = x.groupby(key).agg(AGG); X['end'] = x.index.to_series().groupby(key).max().values + pd.Timedelta('15min'); return X
def trades(X, tk, sess, tf):
    rg, lv, at, fl = run_state_machine(X[['open', 'high', 'low', 'close', 'volume']]); c, h, l = X.close.values, X.high.values, X.low.values
    end = X['end'] if 'end' in X else pd.Series(X.index + pd.Timedelta('15min'), index=X.index)
    out = []; fl = [(i, s) for i, s in fl]
    for k, (i, s) in enumerate(fl):
        if k + 1 >= len(fl): break
        j = fl[k + 1][0]; ep, xp = c[i], c[j]
        if s == 1: ret = xp / ep - 1; peak = h[i + 1:j + 1].max() / ep - 1 if j > i else 0.0
        else: ret = ep / xp - 1; peak = ep / l[i + 1:j + 1].min() - 1 if j > i else 0.0
        te, tx = end.iloc[i], end.iloc[j]; me, mx = te.hour * 60 + te.minute, tx.hour * 60 + tx.minute
        out.append((tk, sess, tf, 'long' if s == 1 else 'short', X.index[i], ret, peak, not (585 <= me <= 960), not (585 <= mx <= 960), j - i))
    return out
def run(f):
    tk = f.split('/')[-1].split('_15m')[0]
    if tk == 'SPY': return []
    b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b['volume'] = b.volume.fillna(0)
    out = []
    for sess in SESS:
        for tf in ('15m', '1h', '4h'):
            try: out += trades(bars(b, sess, tf), tk, sess, tf)
            except Exception as e: print(tk, sess, tf, e, flush=True)
    return out
if __name__ == '__main__':
    with Pool(2) as p: R = p.map(run, sorted(glob.glob(LSE + '*_15m_*.parquet')))
    E = pd.DataFrame([r for x in R for r in x], columns=['tk', 'sess', 'tf', 'side', 't', 'ret', 'peak', 'entry_offhours', 'exit_offhours', 'bars'])
    E['yr'] = E.t.dt.year; E.to_pickle('/home/claude/data928/trades932.pkl')
    yrs = (E.t.max() - E.t.min()).days / 365.25; names = E.tk.nunique()
    def s(g): return pd.Series({'trades': len(g), 'win': g.ret.gt(0).mean(), 'peak(med)': g.peak.median(), 'ret/trade': g.ret.mean(), 'ret/name-yr': g.ret.sum() / names / yrs,
                                'off-hours entry': g.entry_offhours.mean(), 'off-hours exit': g.exit_offhours.mean()})
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
    for side in ('long', 'short'):
        print(f'\n===== {side.upper()} trades (all years) =====')
        print(E[E.side == side].groupby(['tf', 'sess']).apply(s).round(4).to_string())
        print(f'\n  by half and verdict ({side}):')
        for tf in ('15m', '1h', '4h'):
            G = E[(E.side == side) & (E.tf == tf)]; H = {}
            for hf, m in (('train 19-21', G.yr.between(2019, 2021)), ('test 18+22+', ~G.yr.between(2019, 2021))):
                for ss in SESS: g = G[m & (G.sess == ss)]; H[(hf, ss)] = (g.ret.gt(0).mean(), g.ret.mean(), len(g))
            for ss in ('PRE', 'EXT'):
                beats = all(H[(hf, ss)][0] > H[(hf, 'REG')][0] and H[(hf, ss)][1] > H[(hf, 'REG')][1] for hf in ('train 19-21', 'test 18+22+'))
                print(f"   {tf} {ss} vs REG: " + ' | '.join(f"{hf}: win {H[(hf, ss)][0]:.1%} vs {H[(hf, 'REG')][0]:.1%}, ret {H[(hf, ss)][1]:+.3%} vs {H[(hf, 'REG')][1]:+.3%}" for hf in ('train 19-21', 'test 18+22+')) + f"  -> {'BEATS' if beats else 'no'}")
        print(f'\n  {side} ret/trade by era:')
        E['era'] = pd.cut(E.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
        print(E[E.side == side].pivot_table(index=['tf', 'sess'], columns='era', values='ret', aggfunc='mean').round(4).to_string())
