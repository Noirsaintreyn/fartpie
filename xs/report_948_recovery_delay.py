"""948 (declared in IDEOLOGY before results): (a) recovery flips by internal bear breadth and SPY weekly regime, (b) entry-delay decay of the edge over noise. Run from the repo root:  python xs/report_948_recovery_delay.py a|b"""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from multiprocessing import Pool
import report_943_remodel as R9, report_943d_mc_null as MC
AGG = R9.AGG; TFS = ['15m', '1h', '4h', 'D']
def rth(f):
    b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b['volume'] = b.volume.fillna(0); m = b.index.hour * 60 + b.index.minute; return b[(m >= 570) & (m < 960)]
def part_a():
    E = pd.read_pickle('/home/claude/data938/events943g.pkl'); regs = {}
    for f in sorted(glob.glob(R9.LSE + '*_15m_*.parquet')):
        tk = f.split('/')[-1].split('_')[0]
        if tk == 'SPY': continue
        b = rth(f); D = b.groupby(b.index.normalize()).agg(AGG); regs[tk] = pd.Series(np.asarray(run_state_machine(D)[0]), index=D.index)
    R = pd.DataFrame(regs).sort_index(); bs = (R == -1).sum(axis=1) / R.notna().sum(axis=1); bs_prior = bs.shift(1)
    days = E.t.dt.normalize(); E['BEARSHARE'] = bs_prior.reindex(days.unique()).reindex(days).values
    E['BB'] = pd.cut(E.BEARSHARE, [-.01, .3, .5, .7, 1.01], labels=['<30%', '30-50%', '50-70%', '>=70%'])
    print('948a RECOVERY FLIPS. BEARSHARE = share of the 54 names with a bear daily vector at the prior close.')
    print('Days per bucket by year (share of trading days with BEARSHARE >= 50%): ' + ', '.join(f"{y} {(g >= .5).mean():.0%}" for y, g in bs.groupby(bs.index.year)))
    ok_tf = []
    for tf in TFS:
        G = E[E.tf == tf]; print(f'  -- {tf}')
        for sd in (1, -1):
            g = G[G.side == sd]; t = g.groupby('BB').agg(n=('R', 'size'), w=('WIN', 'mean'), r=('R', 'mean'), xr=('XR', 'mean'))
            print(f"     {'long ' if sd == 1 else 'short'} by bear breadth: " + ' | '.join(f"{i} {int(r.n)}/{r.w:.0%}/{r.r:+.2f}R/XR {r.xr:+.2f}" for i, r in t.iterrows()))
            print(f"     {'long ' if sd == 1 else 'short'} by SPY weekly:    " + ' | '.join(f"{lab} {len(q)}/{q.WIN.mean():.0%}/{q.R.mean():+.2f}R/XR {q.XR.mean():+.2f}" for k, lab in ((1, 'bull'), (-1, 'bear')) for q in [g[g.MKT_W == k]]))
        L = G[G.side == 1]; hi, lo = L[L.BEARSHARE >= .5], L[L.BEARSHARE < .3]; good = True; hv = []
        for hf in ('train', 'test'):
            a, b = hi[hi.half == hf], lo[lo.half == hf]; good &= len(a) > 0 and a.R.mean() > b.R.mean() and a.XR.mean() > b.XR.mean(); hv.append(f"{hf} {len(a)}/{a.WIN.mean():.0%}/{a.R.mean():+.2f}R vs {b.WIN.mean():.0%}/{b.R.mean():+.2f}R")
        ys = []; ny = 0
        for y in sorted(L.yr.unique()):
            a, b = hi[hi.yr == y], lo[lo.yr == y]
            if len(a) < 30 or len(b) < 30: continue
            q = a.R.mean() > b.R.mean() and a.XR.mean() > b.XR.mean(); ny += q; ys.append(f"{y} {len(a)} {a.R.mean():+.2f} vs {b.R.mean():+.2f}")
        p = good and ny >= 3 and len(ys) >= 3; ok_tf += [tf] if p else []
        print(f"     long, breadth >= 50% vs < 30%: " + ' || '.join(hv) + f" | years ({ny}/{len(ys)}): " + ' ; '.join(ys) + f" -> {'OK' if p else 'no'}")
    print(f"  PASS(a): {len(ok_tf)}/4 ({', '.join(ok_tf) or 'none'}) -> {'PASS' if len(ok_tf) >= 3 else 'FAIL'}")
    E.to_pickle('/home/claude/data938/events948a.pkl')

KS = (0, 1, 2, 3, 4)
def delays(X, tf, tk, src):
    o, h, l, c = (X[k].values for k in ('open', 'high', 'low', 'close'))
    rg, lv, at, fl = run_state_machine(X[['open', 'high', 'low', 'close', 'volume']]); lv = np.asarray(lv, float); at = np.asarray(at, float); fl = [(i, s) for i, s in fl]; out = []
    for k, (i, s) in enumerate(fl):
        if k + 1 >= len(fl) or i < 65: continue
        j = fl[k + 1][0]; A = at[i]
        if not np.isfinite(A) or A <= 0 or not np.isfinite(lv[i]): continue
        stop = lv[i] - s * 0.35 * A; row = dict(tf=tf, tk=tk, src=src, side=s, yr=X.index[i].year)
        for d in KS:
            if i + d >= j: row[f'R{d}'] = np.nan; row[f'W{d}'] = np.nan; continue
            e = c[i + d]; dist = s * (e - stop) / e
            row[f'W{d}'] = float(s * (c[j] - e) > 0); row[f'R{d}'] = np.clip(s * (c[j] / e - 1) / dist, -10, 10) if dist > 0 else np.nan
        out.append(row)
    return out
def run_b(f):
    tk = f.split('/')[-1].split('_')[0]; b = rth(f); F, _ = R9.frames(b); rng = np.random.default_rng(sum(ord(ch) * 43 ** k for k, ch in enumerate(tk)) % 2**32); out = []
    for tf in TFS:
        X = F[tf]; X = X[(X[['open', 'high', 'low', 'close']] > 0).all(axis=1)]; out += delays(X, tf, tk, 'real')
        for _ in range(2): out += delays(MC.mirror(X, rng), tf, tk, 'null')
    return out
def part_b():
    files = [f for f in sorted(glob.glob(R9.LSE + '*_15m_*.parquet')) if not f.split('/')[-1].startswith('SPY')]
    with Pool(2) as p: res = p.map(run_b, files)
    E = pd.DataFrame([r for x in res for r in x]); E.to_pickle('/home/claude/data938/delay948.pkl'); E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test')
    print('948b ENTRY DELAY: enter k bars after the flip bar (trade still open), exit at the vector exit; R vs the original vector stop. Real vs mirror noise (2 seeds).')
    print('cells per k: real R / noise R (real-minus-noise) | real WIN vs noise WIN')
    for tf in TFS:
        print(f'  -- {tf}')
        dn = {}
        for sd in (1, -1):
            G = E[(E.tf == tf) & (E.side == sd)]; r_, n_ = G[G.src == 'real'], G[G.src == 'null']
            print(f"     {'long ' if sd == 1 else 'short'}: " + ' | '.join(f"k{d} {r_[f'R{d}'].mean():+.2f}/{n_[f'R{d}'].mean():+.2f} ({r_[f'R{d}'].mean() - n_[f'R{d}'].mean():+.2f}) {r_[f'W{d}'].mean():.0%}v{n_[f'W{d}'].mean():.0%}" for d in KS))
            for hf in ('train', 'test', 'all'):
                rr = r_ if hf == 'all' else r_[r_.half == hf]; nn = n_ if hf == 'all' else n_[n_.half == hf]
                dn.setdefault(hf, []).append([rr[f'R{d}'].mean() - nn[f'R{d}'].mean() for d in KS])
        line = []
        for hf in ('train', 'test', 'all'):
            v = np.mean(dn[hf], axis=0); line.append(f"{hf}: " + ' '.join(f"k{d} {v[d]:+.3f}" for d in KS))
        keep = [d for d in KS[1:] if all(np.mean(dn[h], axis=0)[d] >= .5 * np.mean(dn[h], axis=0)[0] > 0 for h in ('train', 'test'))]
        print(f"     drift-neutral real-minus-noise R  " + ' || '.join(line) + f"\n     late entry keeps >= half the k0 edge in both halves at k = {keep or 'none'}")
if __name__ == '__main__':
    {'a': part_a, 'b': part_b}[sys.argv[1]]()
