"""817 figure: HAR and GJR z-scores on the ADX(14) line, NQ 5m, last two sessions of data."""
import numpy as np, pandas as pd, warnings, matplotlib; warnings.filterwarnings('ignore'); matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from arch import arch_model
b = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet').sort_values('dt').drop_duplicates('dt').set_index('dt')
raw = b[['open', 'high', 'low', 'close']].copy(); rth = b.rth.values
sc = (b.sym != b.sym.shift()).to_numpy(copy=True); sc[0] = False; gap = np.where(sc, b.open.values - b.close.shift().values, 0.0); adj = np.cumsum(gap[::-1])[::-1] - gap
h, l, c = b.high.values + adj, b.low.values + adj, b.close.values + adj
def rma(x, n): return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().values
pc = np.r_[np.nan, c[:-1]]; tr = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1); tr[0] = h[0] - l[0]
up = np.r_[0, np.diff(h)]; dn = np.r_[0, -np.diff(l)]; pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
atr = rma(tr, 14); pdi = 100 * rma(pdm, 14) / atr; mdi = 100 * rma(mdm, 14) / atr; dx = 100 * np.abs(pdi - mdi) / np.where(pdi + mdi > 0, pdi + mdi, np.nan)
A = pd.Series(rma(np.nan_to_num(dx), 14), index=b.index); DIR = pd.Series(np.sign(pdi - mdi), index=b.index)
H, DAY = 12, 276; trm = (A.index >= '2019-01-01') & (A.index < '2022-01-01')
lag = A.shift(H); mh = A.shift(H).rolling(H).mean(); md = A.shift(2 * H).rolling(DAY).mean(); D = pd.DataFrame(dict(y=A, a=lag, b=mh, c=md)).dropna()
T = D[trm[A.index.get_indexer(D.index)]]; Xm = np.c_[np.ones(len(T)), T.a, T.b, T.c]; beta = np.linalg.lstsq(Xm, T.y.values, rcond=None)[0]; sd = (T.y.values - Xm @ beta).std()
HARZ = ((D.y - (beta[0] + beta[1] * D.a + beta[2] * D.b + beta[3] * D.c)) / sd).reindex(A.index)
dA = (A.diff() * 10).dropna(); fit = arch_model(dA[trm[A.index.get_indexer(dA.index)]], mean='AR', lags=1, vol='GARCH', p=1, o=1, q=1, rescale=False).fit(disp='off')
GJRZ = pd.Series(arch_model(dA, mean='AR', lags=1, vol='GARCH', p=1, o=1, q=1, rescale=False).fix(fit.params.values).std_resid, index=dA.index).reindex(A.index)
R = pd.read_pickle('/home/claude/data808/r817.pkl')['5m']; tr_ = R[R.split == 'train']
CUT = {k: tr_[k].quantile([.2, .8]).values for k in ('HARZ', 'GJRZ')}; print(CUT)
BG, INK, MUT, GRID, UPC, DNC, ACC, PUR = '#ffffff', '#1f2430', '#6b7280', '#e5e7eb', '#16a34a', '#dc2626', '#2563eb', '#7c3aed'
for d in ('2026-01-29', '2026-01-30'):
    m = (raw.index.normalize() == pd.Timestamp(d)) & rth; S = raw[m]; ix = S.index; n = len(S); x = np.arange(n)
    fig = plt.figure(figsize=(9, 11), dpi=150, facecolor=BG); gs = fig.add_gridspec(4, 1, height_ratios=[3.2, 1.2, 1.2, 1.2], hspace=.12, bottom=.08, top=.94)
    ax = fig.add_subplot(gs[0]); a1 = fig.add_subplot(gs[1], sharex=ax); a2 = fig.add_subplot(gs[2], sharex=ax); a3 = fig.add_subplot(gs[3], sharex=ax)
    for j, (ts, r) in enumerate(S.iterrows()):
        col = UPC if r.close >= r.open else DNC
        ax.vlines(j, r.low, r.high, color=col, lw=.8); ax.add_patch(Rectangle((j - .32, min(r.open, r.close)), .64, max(abs(r.close - r.open), .25), color=col, lw=0))
    hz, gz, dr = HARZ[ix].values, GJRZ[ix].values, DIR[ix].values; rngp = S.high.max() - S.low.min()
    for j in range(n):                                                     # signal marks: either z in its top fifth, arrow in the DI direction
        if hz[j] >= CUT['HARZ'][1] or gz[j] >= CUT['GJRZ'][1]:
            yv = S.low.iloc[j] - .03 * rngp if dr[j] > 0 else S.high.iloc[j] + .03 * rngp
            ax.scatter(j, yv, marker='^' if dr[j] > 0 else 'v', s=26, color=PUR if hz[j] >= CUT['HARZ'][1] else ACC, zorder=3, lw=0)
    ax.set_title(f"NQ 5m · {pd.Timestamp(d):%a %b %-d, %Y} · HAR and GJR z-scores on the ADX(14) line", loc='left', fontsize=12.5, color=INK, fontweight='bold', pad=8)
    ax.text(.01, .02, "Arrows: a z-score in its top fifth, pointing the +DI/−DI way (purple = HAR, blue = GJR)", transform=ax.transAxes, fontsize=8.5, color=MUT)
    ax.set_ylabel('NQ', color=MUT, fontsize=9)
    a1.plot(x, A[ix].values, color=INK, lw=1.5); a1.set_ylabel('ADX(14)', color=MUT, fontsize=9)
    for j in range(n - 1): a1.axvspan(j - .5, j + .5, color=UPC if dr[j] > 0 else DNC, alpha=.06, lw=0)
    for axz, z, nm, col in ((a2, hz, 'HAR z', PUR), (a3, gz, 'GJR z', ACC)):
        axz.plot(x, z, color=col, lw=1.4); k = 'HARZ' if nm == 'HAR z' else 'GJRZ'
        axz.axhline(CUT[k][1], color=col, lw=.9, ls='--'); axz.axhline(CUT[k][0], color=MUT, lw=.9, ls='--'); axz.axhline(0, color=GRID, lw=.8)
        axz.text(n - .5, CUT[k][1], 'top fifth', color=col, fontsize=8, ha='right', va='bottom'); axz.text(n - .5, CUT[k][0], 'bottom fifth', color=MUT, fontsize=8, ha='right', va='top')
        axz.set_ylabel(nm, color=MUT, fontsize=9)
    for a_ in (ax, a1, a2, a3):
        a_.grid(axis='y', color=GRID, lw=.6); a_.tick_params(colors=MUT, labelsize=8)
        for s_ in ('top', 'right'): a_.spines[s_].set_visible(False)
        if a_ is not a3: a_.tick_params(labelbottom=False)
    tk = [j for j, ts in enumerate(ix) if ts.minute == 0 or (ts.hour == 9 and ts.minute == 30)]; a3.set_xticks(tk); a3.set_xticklabels([f"{ix[j]:%H:%M}" for j in tk]); a3.set_xlim(-1, n)
    fig.text(.01, .02, "ADX panel shaded by direction (green = +DI above −DI). HAR z = ADX now vs what a HAR model on ADX expected an hour ago; GJR z = this bar's ADX change\n"
             "vs its GJR-GARCH volatility. Fifths set on 2019–21. Tested 2018 + 2022–Jan 2026: neither predicted the next hour's size, trend vs chop, or direction beyond plain ADX.", fontsize=8, color=MUT)
    fig.savefig(f'xs/fig816/har_gjr_adx_{d}.png', bbox_inches='tight', facecolor=BG); print('saved', d)
