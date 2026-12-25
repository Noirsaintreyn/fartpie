"""879 A: upgraded daily vol inputs + GJR-GARCH forecasts per name (IDEOLOGY 879)."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from multiprocessing import Pool
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
def dn(z):
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].dropna(); z.index = pd.to_datetime(z.index); z = z[~z.index.duplicated()].sort_index()
    return z[(z.close > 0) & (z.high >= z.low) & (z.low > 0)]
def one(args):
    grp, tk, z = args
    from arch import arch_model
    o, h, l, c = z.open, z.high, z.low, z.close; pc = c.shift(1); r = np.log(c / pc)
    on = np.log(o / pc) ** 2; rs = np.log(h / c) * np.log(h / o) + np.log(l / c) * np.log(l / o); v = (on + rs.clip(lower=0)).clip(lower=1e-10)
    f = pd.DataFrame(index=z.index); f['V1'] = v; f['V5'] = v.rolling(5).mean(); f['V22'] = v.rolling(22).mean(); f['V66'] = v.rolling(66).mean()
    r2 = r ** 2; f['DN22'] = (r2.where(r < 0, 0).rolling(22).sum() / r2.rolling(22).sum()); f['TR1'] = np.log(f.V5 / f.V22); f['TR2'] = np.log(f.V22 / f.V66)
    f['FV5'] = v[::-1].rolling(5).mean()[::-1].shift(-1)                                                       # mean v over the next 5 days (target only)
    f['ATRP0'] = (pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1).ewm(alpha=1 / 14, adjust=False).mean() / c); f['RVd0'] = r2; f['RVw0'] = r2.rolling(5).mean(); f['RVm0'] = r2.rolling(22).mean()
    gj = pd.Series(np.nan, index=z.index); rr = (100 * r).clip(-60, 60).dropna()
    for y in range(rr.index.year.min() + 1, rr.index.year.max() + 1):
        tr = rr[(rr.index < f'{y}-01-01') & (rr.index >= f'{y - 3}-01-01')]
        if len(tr) < 300: continue
        try:
            res = arch_model(tr, vol='GARCH', p=1, o=1, q=1, dist='t', mean='Constant').fit(disp='off', show_warning=False)
            seg = rr[rr.index < f'{y + 1}-01-01']; seg = seg[seg.index >= f'{y - 3}-01-01']
            fx = arch_model(seg, vol='GARCH', p=1, o=1, q=1, dist='t', mean='Constant').fix(res.params)
            fc = fx.forecast(horizon=5, start=seg.index[seg.index >= f'{y}-01-01'][0], reindex=False).variance.mean(axis=1) / 1e4
            gj.loc[fc.index] = fc.values
        except Exception: continue
    f['GJ5'] = gj; f['tk'] = tk; f['grp'] = grp; return f.reset_index().rename(columns={'index': 'date', 'Date': 'date', 'datetime': 'date'})
if __name__ == '__main__':
    D6 = pd.read_pickle(S + 'daily660.pkl'); D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl'); ALL = {**D7, **FR}
    jobs = []
    for grp, books in (('lc', ('15m', '1h')), ('sc', ('1h', '4h'))):
        names = set().union(*[set(pickle.load(open(f'/home/claude/data833/r857_{grp}_{tf}.pkl', 'rb')).tk) for tf in books]); src = D6 if grp == 'lc' else ALL
        jobs += [(grp, tk, dn(src[tk])) for tk in sorted(names) if tk in src]
    print(len(jobs), 'names', flush=True)
    with Pool(2) as p: out = p.map(one, jobs, chunksize=4)
    F = pd.concat(out, ignore_index=True); F.columns = ['date'] + list(F.columns[1:]); F.to_pickle('/home/claude/data867/vol879.pkl')
    print(F.groupby('grp').tk.nunique().to_dict(), F[['V22', 'DN22', 'GJ5', 'FV5']].notna().mean().round(2).to_dict())
