"""911 (declared in IDEOLOGY before results): market-state features + target ladder per flip, rolling logistic ladder, per-flip target. Run: python3 -I xs/report_911_state_target.py"""
import glob, os, numpy as np, pandas as pd, warnings
from hmmlearn.hmm import GaussianHMM
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; OUT = '/home/claude/data911/'; K = [0.5, 1.0, 1.5, 2.0, 3.0]; ERAS = ['18-19', '20-21', '22', '23-24', '25-26']
X, P = pd.read_pickle('/home/claude/data833/r839_lc_15m.pkl'); X = X.copy(); X['f'] = P['R12']
Dd = pd.read_pickle('/home/claude/data909/opt909_D.pkl')[['tk', 'te', 'exp', 'iv', 'TOP']].drop_duplicates(['tk', 'te'])
X['te'] = X.t + pd.Timedelta('15min'); X = X.merge(Dd, on=['tk', 'te'], how='inner'); print('flips with a 2-4 day expiry', len(X), flush=True)
def rth(df):
    df = df.copy(); df['t'] = pd.to_datetime(df.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); df = df.drop_duplicates('t').set_index('t').sort_index()
    m = df.index.hour * 60 + df.index.minute; return df[(m >= 570) & (m < 960)]
def load15(tk):
    fs = sorted(glob.glob(f'{LSE}{tk}_15m_*.parquet'))
    if fs: return rth(pd.read_parquet(fs[-1]))
    b = rth(pd.read_parquet(sorted(glob.glob(f'{LSE}{tk}_5m_*.parquet'))[0])); g = b.index.floor('15min')
    return b.groupby(g).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum'))
def shannon(x, bins=10):
    lo, hi = x.min(), x.max()
    if hi <= lo: return 0.0
    c = np.bincount(np.minimum(((x - lo) / (hi - lo) * bins).astype(int), bins - 1), minlength=bins) / len(x); c = c[c > 0]; return -(c * np.log(c)).sum() / np.log(bins)
def permen(c):
    a, b, d = c[:-2], c[1:-1], c[2:]
    pat = np.select([(a < b) & (b < d), (a < d) & (d <= b), (d <= a) & (a < b), (b <= a) & (a < d), (b < d) & (d <= a)], [0, 1, 2, 3, 4], 5)
    p = np.bincount(pat, minlength=6) / len(pat); p = p[p > 0]; return -(p * np.log(p)).sum() / np.log(6)
def hurst(r):
    ms = [1, 2, 4, 8, 16]; s = []
    for m in ms:
        n = len(r) // m; s.append(np.std(r[:n * m].reshape(n, m).sum(axis=1)))
    s = np.array(s); return np.polyfit(np.log(ms), np.log(s), 1)[0] if (s > 0).all() else np.nan
def prep_bars(b):
    d = b.index.normalize(); tp = (b.high + b.low + b.close) / 3 * b.volume; b = b.copy()
    b['vwap'] = tp.groupby(d).cumsum() / b.volume.groupby(d).cumsum().replace(0, np.nan); b['r'] = np.log(b.close).diff()
    dd = b.groupby(d).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last')); pc = dd.close.shift(1)
    tr = pd.concat([dd.high - dd.low, (dd.high - pc).abs(), (dd.low - pc).abs()], axis=1).max(axis=1); dd['atr_prev'] = tr.ewm(alpha=1 / 14, adjust=False).mean().shift(1)
    o, h, l, c = np.log(dd.open), np.log(dd.high), np.log(dd.low), np.log(dd.close); co = o - c.shift(1); oc = c - o; rs = (h - c) * (h - o) + (l - c) * (l - o); kk = .34 / (1.34 + 21 / 19)
    dd['yz_prev'] = (np.sqrt(co.rolling(20).var() + kk * oc.rolling(20).var() + (1 - kk) * rs.rolling(20).mean()) * np.sqrt(252)).shift(1); dd['pc'] = pc
    return b, dd
# ---- QQQ market state: HMM filtered probabilities, entropy, Hurst, VWAP distance
Q, QD = prep_bars(load15('QQQ')); qr = (Q.r * 100).fillna(0).values; qm = Q.index.to_period('M')
PV, PC = np.full(len(Q), np.nan), np.full(len(Q), np.nan)
for m in sorted(qm.unique()):
    tr = (qm < m) & (qm >= m - 12); cur = qm == m
    if tr.sum() < 3000: continue
    hm = GaussianHMM(n_components=3, covariance_type='diag', n_iter=60, random_state=0).fit(qr[tr].reshape(-1, 1))
    var = hm.covars_.reshape(3); order = np.argsort(var); A = hm.transmat_; mu = hm.means_.reshape(3); sd = np.sqrt(var)
    seq = qr[tr | cur]; idx = np.where(tr | cur)[0]; alpha = hm.startprob_.copy(); out = np.zeros((len(seq), 3))
    for i, x in enumerate(seq):
        bpdf = np.exp(-.5 * ((x - mu) / sd) ** 2) / sd; alpha = (alpha @ A) * bpdf if i else alpha * bpdf; s_ = alpha.sum(); alpha = alpha / s_ if s_ > 0 else np.ones(3) / 3; out[i] = alpha
    sel = cur[idx]; PV[idx[sel]] = out[sel, order[2]]; PC[idx[sel]] = out[sel, order[0]]
Q['pvol'], Q['pcalm'] = PV, PC; print('HMM done: share of bars mostly in the volatile state', round(np.nanmean(PV > .5), 3), flush=True)
# ---- HAR forecast (909e) for S1
rows = []
for tk in sorted(X.tk.unique()):
    z = pd.read_parquet(f'/home/claude/data907/bars/{tk}_1d.parquet'); r2 = np.log(z.close / z.close.shift()) ** 2
    H = pd.DataFrame({'d': r2, 'w': r2.rolling(5).mean(), 'm': r2.rolling(22).mean(), 'y': r2[::-1].rolling(5).mean()[::-1].shift(-1)}); H['tk'] = tk; H['day'] = H.index; rows.append(H.reset_index(drop=True))
H = pd.concat(rows, ignore_index=True).dropna(subset=['d', 'w', 'm']); H['mon'] = H.day.dt.to_period('M'); fc = []
for m in sorted(H.mon.unique()):
    trn = H[(H.mon < m) & (H.mon >= m - 12)].dropna(subset=['y']); te = H[H.mon == m]
    if len(trn) < 1000: continue
    b_ = np.linalg.lstsq(np.c_[np.ones(len(trn)), trn[['d', 'w', 'm']].values], trn.y.values, rcond=None)[0]
    fc.append(pd.DataFrame({'tk': te.tk.values, 'day': te.day.values, 'har': np.sqrt(np.clip(np.c_[np.ones(len(te)), te[['d', 'w', 'm']].values] @ b_, 1e-8, None) * 252)}))
FC = pd.concat(fc, ignore_index=True); HAR = {(a, pd.Timestamp(b)): c for a, b, c in zip(FC.tk, FC.day, FC.har)}
# ---- per flip features + ladder outcomes
out = []
for tk, G in X.groupby('tk'):
    b, dd = prep_bars(load15(tk)); T = b.index; O_, Hh, Ll, Cc, VW, R = b.open.values, b.high.values, b.low.values, b.close.values, b.vwap.values, b.r.values; tend = T + pd.Timedelta('15min')
    for r in G.itertuples():
        a = T.searchsorted(r.t)
        if a >= len(T) or T[a] != r.t or a < 260: continue
        d0 = r.t.normalize()
        if d0 not in dd.index: continue
        atr, yz, pcl = dd.atr_prev.get(d0), dd.yz_prev.get(d0), dd.pc.get(d0)
        if not (atr and atr > 0): continue
        px = Cc[a]; rr = R[a - 255:a + 1]; f = dict(tk=tk, t=r.t, te=r.te, exp=r.exp, TOP=r.TOP, f=r.f, FVOL=r.FVOL, ATRP=atr / pcl, YZ20=yz,
              H10=shannon(R[a - 39:a + 1]), PE64=permen(Cc[a - 63:a + 1]), HURST=hurst(rr[np.isfinite(rr)]), VWAPD=(px - VW[a]) / atr,
              VWAPS=(VW[a] - VW[a - 4]) / atr if T[a - 4].normalize() == d0 else 0.0, RVR=np.nanstd(R[a - 15:a + 1]) / np.nanstd(R[a - 159:a + 1]),
              S1=HAR.get((tk, d0 - pd.Timedelta('1D')), np.nan) / r.iv if r.iv else np.nan, S2=np.expm1(r.f) / (r.iv / np.sqrt(252)) if r.iv else np.nan, stock_px=px, atr=atr)
        qa = Q.index.searchsorted(r.t)
        if qa < len(Q) and Q.index[qa] == r.t and qa >= 260:
            qrr = Q.r.values[qa - 255:qa + 1]; f.update(Q_PVOL=Q.pvol.values[qa], Q_PCALM=Q.pcalm.values[qa], Q_H10=shannon(Q.r.values[qa - 39:qa + 1]), Q_HURST=hurst(qrr[np.isfinite(qrr)]),
                                                        Q_VWAPD=(Q.close.values[qa] - Q.vwap.values[qa]) / (QD.atr_prev.get(d0, np.nan) or np.nan))
        eclose = pd.Timestamp(r.exp) + pd.Timedelta('16h'); sl = px - .5 * atr; last = a
        for k in K:
            tp = px + k * atr; res, real, rt = 0, None, None
            for j in range(a + 1, len(T)):
                if tend[j] > eclose: break
                last = j
                if O_[j] <= sl: res, real, rt = 0, (O_[j] - px) / atr, tend[j]; break
                if O_[j] >= tp: res, real, rt = 1, (O_[j] - px) / atr, tend[j]; break
                if Ll[j] <= sl: res, real, rt = 0, -.5, tend[j]; break
                if Hh[j] >= tp: res, real, rt = 1, k, tend[j]; break
            if real is None: real, rt = (Cc[last] - px) / atr, tend[last]
            f[f'y{k}'] = res; f[f'g{k}'] = real; f[f'rt{k}'] = rt
        out.append(f)
    print(tk, len(out), flush=True)
F = pd.DataFrame(out); F.to_pickle(OUT + 'feat911.pkl'); print('saved', len(F), F.columns.tolist())
