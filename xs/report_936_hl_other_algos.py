"""936 (declared in IDEOLOGY before results): HH -> HL entries on (A) the high-prob W_O300 book (daily) and (B) the expected-move top-fifth large-cap 15m flips. Run from repo root."""
import sys, glob, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_697_highprob_book import book as hp_book, metrics, COST
from vector_pine import run_state_machine
import report_933_hh_hl as M
exec(open('/home/claude/data928/signals_fn.py').read())   # signals(X, i, j, p0): identical structure rules to report 935
VARS = ('E2p5', 'E4', 'S5', 'S3')
def naive(ix):
    ix = pd.to_datetime(ix); return ix.tz_localize(None) if getattr(ix, 'tz', None) is not None else ix
# ===== (A) high-prob W_O300 book on daily bars
S = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); S['t'] = naive(S.t); S['exit'] = naive(S.exit)
tt = S.t.values; v = S.W_O300.values; cut = np.full(len(S), np.nan)
for d in np.unique(tt):
    a, b = np.searchsorted(tt, d - np.timedelta64(365, 'D')), np.searchsorted(tt, d)
    if b - a >= 100: cut[tt == d] = np.quantile(v[a:b], .8)
S['top'] = (v >= cut) & ~np.isnan(cut)
RAW = pd.read_pickle(SP + 'daily660.pkl')
r = json.load(open('/home/claude/data924/raw/VIX_1d.json'))['chart']['result'][0]
vx = pd.Series(r['indicators']['quote'][0]['close'], index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna()
vx = vx[~vx.index.duplicated()]
C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk)) if t in RAW}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
SEL = S[S.top & S.GATE].copy(); print(f'(A) high-prob W_O300: {len(S):,} scored daily flips, {len(SEL):,} selected (top 20% + VIX relief)')
alt = {vn: [] for vn in VARS}
for tk, g in SEL.groupby('tk'):
    if tk not in RAW: continue
    X = RAW[tk][['open', 'high', 'low', 'close', 'volume']].copy(); X.index = naive(X.index); X = X[~X.index.duplicated()].sort_index(); X['volume'] = X.volume.fillna(0)
    rg, lv, at, fl = run_state_machine(X); flips = [(i, s) for i, s in fl]; pos = pd.Series(np.arange(len(X)), index=X.index)
    for _, row in g.iterrows():
        if row.t not in pos.index or row.exit not in pos.index: continue
        i, j = int(pos[row.t]), int(pos[row.exit])
        if j <= i + 2: continue
        pr = [k for k, s in flips if k < i and s == -1]; p0 = pr[-1] if pr else i - 40
        sig = signals(X, i, j, p0)
        for vn in VARS:
            if vn in sig and sig[vn] < j:
                e = sig[vn]; alt[vn].append(dict(row.drop(['t', 'net']).to_dict(), t=X.index[e], net=X.close.iat[j] / X.close.iat[e] - 1 - 2 * COST))
idx = C_.index; st = S.t.min(); eras = {'2018': (idx >= '2018-01-01') & (idx < '2019-01-01'), '19-21': (idx >= '2019-01-01') & (idx < '2022-01-01'), '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}
def show(nm, D):
    eq, tk_, _ = hp_book(D.assign(score=D.W_O300), C_, 6, 'score'); f = metrics(eq, idx >= st); er = {k: metrics(eq, m & (idx >= st))['CAGR'] for k, m in eras.items()}
    print(f"  {nm:22s} trades {len(tk_):4d} win {np.mean(tk_ > 0):.0%} | CAGR {f['CAGR']:+.1%} Sharpe {f['Sharpe']:.2f} maxDD {f['MDD']:.1%} | eras " + ' '.join(f"{k} {v_:+.1%}" for k, v_ in er.items()))
    return f, er, np.mean(tk_ > 0)
bf, ber, bw = show('flip entry (live rule)', SEL)
for vn in VARS:
    D = pd.DataFrame(alt[vn])
    if not len(D): continue
    f, er, w = show(f'{vn} entry', D); ne = sum(er[k] > ber[k] for k in er)
    print(f"      covers {len(D) / len(SEL):.0%} of selected flips | eras better {ne}/4 -> {'HELPS' if (w > bw and f['CAGR'] > bf['CAGR'] and f['Sharpe'] > bf['Sharpe'] and ne >= 3) else 'no'}")
# ===== (B) expected-move top fifth, large-cap 15m flips
X0, P = pd.read_pickle('/home/claude/data833/r839_lc_15m.pkl'); X0 = X0.copy(); X0['F'] = P['R12']; X0 = X0.sort_values('t').reset_index(drop=True)
tt = X0.t.values; fv = X0.F.values; top = np.zeros(len(X0), bool)
for d in np.unique(tt.astype('datetime64[D]')):
    m = tt.astype('datetime64[D]') == d; a = np.searchsorted(tt, d - np.timedelta64(365, 'D')); b = np.searchsorted(tt, np.datetime64(d))
    w = fv[a:b]; w = w[np.isfinite(w)]
    if len(w) >= 200: top[m] = fv[m] >= np.quantile(w, .8)
TOP = X0[top & np.isfinite(X0.F) & (X0.side == 1)].copy(); print(f'\n(B) big moves (expected-move R12 top fifth, large-cap 15m long flips): {len(TOP):,} of {len(X0):,}')
rows = []
for tk, g in TOP.groupby('tk'):
    fs = sorted(glob.glob(f'{M.LSE}{tk}_15m_*.parquet'))
    if not fs: continue
    x = pd.read_parquet(fs[-1]); x['t'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    x = x.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; x['volume'] = x.volume.fillna(0)
    mm = x.index.hour * 60 + x.index.minute; x = x[(mm >= 240) & (mm < 960)]
    rg, lv, at, fl = run_state_machine(x); flips = [(i, s) for i, s in fl]
    endpos = pd.Series(np.arange(len(x)), index=x.index + pd.Timedelta('15min')); endpos = endpos[~endpos.index.duplicated(keep='last')]
    spos = pd.Series(np.arange(len(x)), index=x.index); spos = spos[~spos.index.duplicated(keep='last')]; he = x.high.values
    for _, row in g.iterrows():
        # r839's t / exit are bar START times (the flip bar and the exit bar)
        if row.t not in spos.index or row.exit not in spos.index: continue
        i, j = int(spos[row.t]), int(spos[row.exit])
        if j <= i + 2: continue
        en, ex = x.close.iat[i], x.close.iat[j]
        rec = dict(tk=tk, t=row.t, yr=row.t.year, E0_ret=ex / en - 1, E0_peak=he[i + 1:j + 1].max() / en - 1)
        pr = [k for k, s in flips if k < i and s == -1]; p0 = pr[-1] if pr else i - 40
        sig = signals(x, i, j, p0)
        for vn in VARS:
            if vn in sig and sig[vn] < j:
                e = sig[vn]; rec[vn + '_ret'] = ex / x.close.iat[e] - 1; rec[vn + '_peak'] = he[e + 1:j + 1].max() / x.close.iat[e] - 1
        rows.append(rec)
B = pd.DataFrame(rows); mm_ = B.merge(X0[['tk', 't', 'pnl']], on=['tk', 't'], how='left'); print(f'  check vs table pnl: corr {mm_[["E0_ret", "pnl"]].corr().iloc[0, 1]:.3f}, my mean {mm_.E0_ret.mean():+.4f} vs table {mm_.pnl.mean():+.4f}')
B['half'] = np.where(B.yr.between(2019, 2021), 'train', 'test')
def st_(g, v): return f"win {g[v + '_ret'].gt(0).mean():5.1%} peak {g[v + '_peak'].median():6.2%} hit+2% {g[v + '_peak'].ge(.02).mean():5.1%} ret {g[v + '_ret'].mean():+6.2%}"
print(f"  flip entry   n {len(B):5d} {st_(B, 'E0')}")
for vn in VARS:
    g = B[B[vn + '_ret'].notna()]; same = g
    ok = all((g[g.half == h][vn + '_ret'].gt(0).mean() > B[B.half == h].E0_ret.gt(0).mean()) and (g[g.half == h][vn + '_ret'].mean() > B[B.half == h].E0_ret.mean()) for h in ('train', 'test'))
    print(f"  {vn:11s}  n {len(g):5d} {st_(g, vn)} | same flips at flip entry: {st_(same, 'E0')} -> {'HELPS' if ok else 'no'}")
    print('      ' + ' | '.join(f"{h}: win {g[g.half == h][vn + '_ret'].gt(0).mean():.1%} ret {g[g.half == h][vn + '_ret'].mean():+.2%} vs flip {B[B.half == h].E0_ret.gt(0).mean():.1%} {B[B.half == h].E0_ret.mean():+.2%}" for h in ('train', 'test')))
B.to_pickle('/home/claude/data928/bigmove936.pkl')
