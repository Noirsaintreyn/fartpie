"""853c: large-cap book, skip 15m candidates whose 1h vector is already bull (IDEOLOGY 853c)."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); sys.path.insert(0, '/home/claude/wt_main')
import expmove as EM
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'; D6 = pd.read_pickle(S + 'daily660.pkl')
C = pd.read_pickle('/home/claude/data833/c851.pkl'); C['h1reg'] = np.nan; C['dreg'] = np.nan
def sm(q):
    r = EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q)))); return np.asarray(r[0])
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]; idx = np.where(C.tk == tk)[0]
    if not len(idx): continue
    x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]
    q1 = EM.resample(b, '1h', 'pre'); r1 = sm(q1); e1 = np.minimum((q1.index + pd.Timedelta('1h')).values, (q1.index.normalize() + pd.Timedelta('16h')).values)
    if tk in D6:
        z = D6[tk].rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].dropna(); z.index = pd.to_datetime(z.index); z = z.sort_index(); rd = sm(z); ed = (z.index.normalize() + pd.Timedelta('16h')).values
    for i in idx:
        e = np.datetime64(C.at[i, 'entry']); k = np.searchsorted(e1, e, 'right') - 1
        if k >= 0: C.at[i, 'h1reg'] = r1[k]
        if tk in D6:
            kd = np.searchsorted(ed, e, 'right') - 1
            if kd >= 0: C.at[i, 'dreg'] = rd[kd]
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
src = open('xs/report_851_book.py').read(); exec(src[src.index('def book(Y, prio1h=False):'):src.index('CONF = C[')])
m15 = ~C.h1; al = m15 & (C.h1reg == 1)
print(f"15m candidates {m15.sum():,}; 1h already bull at entry {al.sum() / m15.sum():.0%} | mean ret 15m aligned {C.ret[al].mean():+.3%} vs 15m not aligned {C.ret[m15 & ~al].mean():+.3%}; 1h candidates daily bull {C.ret[C.h1 & (C.dreg == 1)].mean():+.3%} vs bear {C.ret[C.h1 & (C.dreg == -1)].mean():+.3%}")
base, nb = book(C); print(fmt('BASE', base, nb))
for nm, Y in (('B7 skip 15m when 1h already bull', C[~al]), ('B8 B7 + 1h only with daily bull', C[~al & ~(C.h1 & (C.dreg == -1))])):
    r, n = book(Y); ok, ne, p = verdict(r, base, bd); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
    print('      by year vs base: ' + ' '.join(f"{y} {r[r.index.year == y].sum():+.1%}/{base[base.index.year == y].sum():+.1%}" for y in range(2019, 2027)))
