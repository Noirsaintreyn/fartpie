"""933c (declared before results): 933's entries on names outside the 55, Yahoo RTH 1h/4h (730d) and daily (5y), P = 5 / 8, long, clipped R. Usage: python3 -I report_933c_confirm.py <raw dir> <universe>"""
import sys, glob, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_933_hh_hl as M
R, UF = sys.argv[1:3]; AGG = M.AGG
lse = {f.split('/')[-1].split('_15m')[0] for f in glob.glob(M.LSE + '*_15m_*.parquet')}
def load(f, daily=False):
    r = json.load(open(f))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t.normalize() if daily else t).dropna(subset=['close']); d['volume'] = d.volume.fillna(0); return d[~d.index.duplicated(keep='last')]
rows = []; names = 0
for s in open(UF).read().split():
    if s in lse or s in ('SPY', 'QQQ', 'IWM', 'SMH', 'SOXX', 'XLK', 'GLD', 'SLV', 'TLT'): continue
    try: H = load(f'{R}/{s}_60m.json'); D = load(f'{R}/{s}_1d.json', True)
    except Exception: continue
    m = H.index.hour * 60 + H.index.minute; H = H[(m >= 570) & (m < 960) & (H.index.minute == 30)]; H = H[H.index.normalize() < pd.Timestamp('2026-12-30')]
    D = D[D.index < pd.Timestamp('2026-12-30')]
    if len(H) < 1000: continue
    mm = H.index.hour * 60 + H.index.minute; H4 = H.groupby(H.index.normalize() + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(AGG)
    names += 1
    for tf, X in (('1h', H), ('4h', H4), ('D', D)):
        try: rows += [r for r in M.analyse(X[['open', 'high', 'low', 'close', 'volume']], s, tf) if r['side'] == 'long' and r['P'] in (5, 8)]
        except Exception as e: print(s, tf, e)
E = pd.DataFrame(rows); E.to_pickle('/home/claude/data928/hhhl933c.pkl'); print(f'{names} names outside the 55')
for tf in ('1h', '4h', 'D'):
    for P in (5, 8):
        G = E[(E.tf == tf) & (E.P == P)]; b = G[G.E0_R.notna()]; bw, bc = b.E0_ret.gt(0).mean(), b.E0_R.clip(-10, 10).mean()
        print(f'\n {tf} P={P}: flips {len(G)} | HH {G.HH.mean():.1%} | HL given HH {G[G.HH].HL_any.mean():.1%} vs no HH {G[~G.HH].HL_any.mean():.1%} | ratchet {G.ratchet_at_HL.mean():.1%}')
        for v in ('E0', 'E1', 'E2', 'E3', 'X1'):
            g = G[G[v + '_R'].notna()]; w, cr = g[v + '_ret'].gt(0).mean(), g[v + '_R'].clip(-10, 10).mean()
            tag = '' if v == 'E0' else (' -> beats E0' if (w > bw and cr > bc) else ' -> no')
            print(f'   {v}: n {len(g):5d} win {w:5.1%} peak {g[v + "_peak"].median():6.2%} ret {g[v + "_ret"].mean():+6.2%} clipR {cr:+.2f} medR {g[v + "_R"].median():+.2f}{tag}')
