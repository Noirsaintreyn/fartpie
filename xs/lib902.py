import pandas as pd, numpy as np
A0 = pd.read_pickle('/home/claude/data833/flips837.pkl')['A']
def bulls():
    A = A0[A0.side == 1].copy(); A['net'] = A.pnl - .0002; A['d'] = A.t.dt.normalize(); A['yr'] = A.t.dt.year; return A
def half(r):
    if r.book == 'lc': return 'train' if 2019 <= r.yr <= 2021 else 'test'
    return 'h1' if r.yr <= 2025 else 'h2'
def tstat(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan
def overlay(B, flag, label, by_era=True, halves=None):
    """B: bull flips with net, book, tf, yr; flag: bool Series aligned to B. Prints on/off by book-tf and half; returns rows."""
    B = B.assign(f=flag.astype(bool)); out = []
    B['h'] = halves if halves is not None else np.where(B.book == 'lc', np.where(B.yr.between(2019, 2021), 'train', 'test'), np.where(B.yr <= 2025, 'h1', 'h2'))
    for (bk, tf), g in B.groupby(['book', 'tf']):
        if g.f.sum() == 0: continue
        for h, gh in [('ALL', g)] + list(g.groupby('h')):
            on, off = gh[gh.f].net, gh[~gh.f].net
            out.append(dict(flag=label, book=bk, tf=tf, half=h, n_on=len(on), on_bp=on.mean() * 1e4 if len(on) else np.nan, off_bp=off.mean() * 1e4,
                            diff_bp=(on.mean() - off.mean()) * 1e4 if len(on) else np.nan, t_on=tstat(on), win_on=(on > 0).mean() if len(on) else np.nan, win_off=(off > 0).mean()))
        if by_era:
            e = g.groupby('yr').apply(lambda z: pd.Series(dict(n=int(z.f.sum()), on=z[z.f].net.mean() * 1e4 if z.f.any() else np.nan, off=z[~z.f].net.mean() * 1e4)))
            print(f'  {label} {bk} {tf} by year (bp/flip):', ' '.join(f"{y}:{int(r.n)}|{r.on:+.0f}v{r.off:+.0f}" for y, r in e.iterrows() if r.n > 0))
    R = pd.DataFrame(out)
    if len(R): print(R.round(2).to_string(index=False))
    return R
def verdict(R, min_n=30):
    """pass = diff>0 in every non-ALL half with n_on>=min_n for at least one book-tf, all halves present."""
    res = {}
    for (bk, tf), g in R.groupby(['book', 'tf']):
        h = g[g.half != 'ALL']
        ok = len(h) >= 2 and (h.n_on >= min_n).all() and (h.diff_bp > 0).all()
        res[(bk, tf)] = ok
    return res
