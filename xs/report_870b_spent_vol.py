"""870b: skip flips taken right after a volatility burst / IV spike (trailing top-fifth cut-offs) vs a stricter cutoff."""
import pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
V = pd.read_pickle('/home/claude/data833/r870_vol.pkl'); V['t'] = pd.to_datetime(V.t)
def nb(idx): return [p for p in sorted(idx) if p not in ('2018', '2022')]
def trail_hi(T, c, q=.8):
    cut = pd.Series(np.nan, index=T.index)
    for mo in sorted(T.t.dt.to_period('M').unique()):
        ms = mo.to_timestamp(); ref = T[(T.t < ms) & (T.t >= ms - pd.DateOffset(months=12))][c].dropna(); ix = T.index[T.t.dt.to_period('M') == mo]
        if len(ref) >= 50: cut.loc[ix] = ref.quantile(q)
    return (T[c] > cut).fillna(False)
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    Z = pickle.load(open(f'/home/claude/data833/r857_{book}_{tf}.pkl', 'rb')).merge(V[V.book.eq(book) & V.tf.eq(tf)].drop(columns=['book', 'tf']), on=['tk', 't'], how='left')
    T = Z[Z.top].copy().reset_index(drop=True); T['split'] = np.where(T.t.dt.year.between(2019, 2021), 'train', 'test'); print(f"\n{book} {tf}: top fifth {len(T):,}")
    gates = {'HAWK top fifth': trail_hi(T, 'HAWK')}
    if book == 'lc':
        H = T[T.IVZ.notna()].copy(); iv = (trail_hi(H, 'IVZ') | trail_hi(H, 'IVCH5')).astype(bool); gates['IVZ or IVCH5 top fifth (IV names)'] = iv.reindex(T.index, fill_value=False).astype(bool)
        gates['HAWK or IV'] = (gates['HAWK top fifth'].astype(bool) | gates['IVZ or IVCH5 top fifth (IV names)']).astype(bool)
    for nm, bad in gates.items():
        S = T if 'IV names' not in nm else T[T.IVZ.notna()]; bad = bad.loc[S.index].astype(bool); G = S[~bad]; n_by = G.groupby('era').size()
        strict = pd.concat([g[g.BASE.rank(ascending=False, method='first') <= n_by.get(e, 0)] for e, g in S.groupby('era')]); gp, sp = G.groupby('per').net.mean(), strict.groupby('per').net.mean()
        pp = [p for p in nb(gp.index) if p in sp.index]; ts = {k: (G[G.split == k].net.mean(), strict[strict.split == k].net.mean()) for k in ('train', 'test')}
        print(f"   skip {nm:34s} skips {bad.mean():4.0%} (those {S[bad].net.mean():+.2%}) | kept {G.net.mean():+.2%} C2 {G.C2n.mean():+.2%} vs stricter {strict.net.mean():+.2%} C2 {strict.C2n.mean():+.2%}"
              f" | beats stricter {sum(gp[p] > sp[p] for p in pp)}/{len(pp)} | train {ts['train'][0]:+.2%} vs {ts['train'][1]:+.2%}, test {ts['test'][0]:+.2%} vs {ts['test'][1]:+.2%}")
