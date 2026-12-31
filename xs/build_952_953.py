"""Data for 952 (persistent homology features) and 953 (bar sequences) on the 943 regular-hours flip table. Run from the repo root."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from multiprocessing import Pool
from ripser import ripser
from vector_pine import run_state_machine
import report_943_remodel as R9
AGG = R9.AGG; SEQ = 64; OUT = '/home/claude/data938/'

def emb(y, d, tau):
    n = len(y) - (d - 1) * tau; return np.stack([y[k * tau:k * tau + n] for k in range(d)], axis=1)
def ph(cloud):
    dg = ripser(cloud, maxdim=1)['dgms']; h0 = dg[0][np.isfinite(dg[0][:, 1])]; h1 = dg[1]
    l0 = h0[:, 1] - h0[:, 0]; l1 = h1[:, 1] - h1[:, 0] if len(h1) else np.zeros(0)
    if len(l1) and l1.sum() > 0: p = l1 / l1.sum(); pent = -(p * np.log(p)).sum()
    else: pent = 0.0
    return l0.sum(), l1.sum(), (l1.max() if len(l1) else 0.0), (l1 ** 2).sum(), pent
def path_feats(r):
    r = r[np.isfinite(r)]
    if len(r) < 40 or r.std() == 0: return [np.nan] * 7
    z = (r - r.mean()) / r.std(); y = np.r_[0, np.cumsum(r)]; rg = y.max() - y.min()
    if rg <= 0: return [np.nan] * 7
    h0, h1, h1m, h1s, pe = ph(emb(y / rg, 3, 2)); _, h1r, _, _, per = ph(emb(z, 3, 1)); return [h0, h1, h1m, h1s, pe, h1r, per]

def run(args):
    tk, f, ev = args
    b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b['volume'] = b.volume.fillna(0)
    F, _ = R9.frames(b); Wk = F['D'].resample('W-FRI').agg(AGG).dropna(subset=['close'])
    rD = np.log(F['D'].close).diff(); rW = np.log(Wk.close).diff(); out = []; seqs = []
    for tf in ('15m', '1h', '4h', 'D'):
        X = F[tf]; o, h, l, c, v = (X[k].values.astype(float) for k in ('open', 'high', 'low', 'close', 'volume'))
        ra = R9.adj_returns(X, tf); rav = ra.values; at = np.asarray(run_state_machine(X[['open', 'high', 'low', 'close', 'volume']])[2], float)
        bv = (np.pi / 2) * (ra.abs() * ra.abs().shift(1)).rolling(60, min_periods=30).mean(); sig = np.sqrt(bv.shift(1)).values
        zr = np.clip(rav / sig, -6, 6); clv = np.where(h > l, (2 * c - h - l) / (h - l), 0.0); lrng = np.log(np.maximum(h - l, 1e-9))
        slot = X.index.hour * 60 + X.index.minute; vm = pd.Series(v, index=X.index).groupby(slot).transform(lambda q: q.rolling(20, min_periods=5).mean().shift(1)).values if tf != 'D' else pd.Series(v).rolling(20, min_periods=5).mean().shift(1).values
        lvol = np.clip(np.log((v + 1) / (vm + 1)), -4, 4)
        pos = pd.Series(np.arange(len(X)), index=X.index); g = ev[ev.tf == tf]
        for idx, t, s in zip(g.index, g.t, g.side):
            if t not in pos.index: continue
            i = int(pos[t]); pf = path_feats(rav[max(0, i - 60):i])
            hs = (rW[rW.index < t - pd.Timedelta(days=t.weekday())] if tf == 'D' else rD[rD.index < t.normalize()]).values[-60:]
            hf = path_feats(hs)
            out.append([idx] + pf + [hf[1]])
            if i >= SEQ - 1 and np.isfinite(at[i]) and at[i] > 0:
                w = slice(i - SEQ + 1, i + 1)
                seq = np.stack([s * np.nan_to_num(zr[w]), s * clv[w], lrng[w] - np.log(at[i]), np.nan_to_num(lvol[w])], axis=1).astype(np.float32)
                seqs.append((idx, seq))
    return out, seqs

def build():
    E = pd.read_pickle('/home/claude/data938/events949.pkl'); jobs = []
    for f in sorted(glob.glob(R9.LSE + '*_15m_*.parquet')):
        tk = f.split('/')[-1].split('_')[0]
        if tk == 'SPY': continue
        jobs.append((tk, f, E[E.tk == tk][['tf', 't', 'side']]))
    with Pool(2) as p: res = p.map(run, jobs)
    T = pd.DataFrame([r for x in res for r in x[0]], columns=['idx', 'H0_TOT', 'H1_TOT', 'H1_MAX', 'H1_SQ', 'PENT1', 'H1_TOT_R', 'PENT1_R', 'HTF_H1_TOT']).set_index('idx')
    T.to_pickle(OUT + 'tda952.pkl')
    ids = np.array([k for x in res for k, _ in x[1]]); S = np.stack([q for x in res for _, q in x[1]]); np.savez_compressed(OUT + 'seq953.npz', ids=ids, S=S)
    print(len(T), 'TDA rows;', T.notna().mean().round(3).to_dict(), '| sequences', S.shape)

if __name__ == '__main__':
    build()
