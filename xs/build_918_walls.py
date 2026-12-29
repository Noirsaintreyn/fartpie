"""918 helper: per name per day, the largest put / call open-interest strikes (<= 45 DTE, strikes within 15% of spot) from the ThetaData chains. Unadjusted strikes + parity spot."""
import glob, os, numpy as np, pandas as pd, pyarrow.parquet as pq
from multiprocessing import Pool
TH = '/home/claude/data906/theta/theta/'; SK = pd.read_pickle('/home/claude/data867/skew872.pkl')[['tk', 'day', 'S']]
def one(tk):
    sp = SK[SK.tk == tk].set_index('day').S; out = []
    for f in sorted(glob.glob(f'{TH}{tk}/*.parquet')):
        x = pq.read_table(f, columns=['expiration', 'strike', 'right', 'open_interest', 'report_date', 'kind']).to_pandas(); x = x[x.kind == 'oi']
        if not len(x): continue
        x['report_date'] = pd.to_datetime(x.report_date).dt.normalize(); x['expiration'] = pd.to_datetime(x.expiration)
        x = x[(x.expiration >= x.report_date) & (x.expiration <= x.report_date + pd.Timedelta(days=45))]
        for d, g in x.groupby('report_date'):
            s = sp.get(d, np.nan)
            if not np.isfinite(s): continue
            g = g[(g.strike >= .85 * s) & (g.strike <= 1.15 * s)]; p = g[g.right == 'PUT'].groupby('strike').open_interest.sum(); c = g[g.right == 'CALL'].groupby('strike').open_interest.sum()
            out.append((tk, d, s, p.idxmax() if len(p) else np.nan, c.idxmax() if len(c) else np.nan, p.sum(), c.sum()))
    return pd.DataFrame(out, columns=['tk', 'day', 'S', 'PUTWALL', 'CALLWALL', 'POI', 'COI'])
if __name__ == '__main__':
    names = sorted(os.listdir(TH)); 
    with Pool(min(8, os.cpu_count())) as P: R = P.map(one, names)
    W = pd.concat(R, ignore_index=True); W.to_pickle('/home/claude/data918/out/walls918.pkl'); print(W.shape, W.tk.nunique(), W.day.min(), W.day.max())
