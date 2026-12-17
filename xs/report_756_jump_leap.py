"""Report 756 (IDEOLOGY 756): jump (LTF flip bar breaks into a new value area) + leap (daily + weekly vector bull). Declared before results."""
import os, sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, COST, UP, clean
from report_718_intraday_learner import mstats
from report_735_rank_iv_vol_news import stats, verdict as live_verdict, ERA
from report_736_vector_stories import load15, agg
from report_740_afml_lc import wbook, verdict, ec, E3
from vector_pine import run_state_machine

TFS = ('15m', '1h', '4h'); HALF = {'train 19-21': lambda y: (y >= 2019) & (y <= 2021), 'test 18+22+': lambda y: (y == 2018) | (y >= 2022)}
ERAS = [('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)]


def vah(hi, lo, vol, nb=50, va=0.70):
    a, b = lo.min(), hi.max()
    if not b > a: return np.nan
    edges = np.linspace(a, b, nb + 1); prof = np.zeros(nb)
    for h, l, v in zip(hi, lo, vol):
        if not v > 0: continue
        i0, i1 = np.searchsorted(edges, l, 'right') - 1, np.searchsorted(edges, h, 'left') - 1
        i0, i1 = min(max(i0, 0), nb - 1), min(max(i1, 0), nb - 1)
        prof[i0:i1 + 1] += v / (i1 - i0 + 1)
    tot = prof.sum()
    if tot <= 0: return np.nan
    p = int(np.argmax(prof)); lo_i, hi_i, acc = p, p, prof[p]
    while acc < va * tot and (lo_i > 0 or hi_i < nb - 1):
        up = prof[hi_i + 1] if hi_i < nb - 1 else -1; dn = prof[lo_i - 1] if lo_i > 0 else -1
        if up >= dn: hi_i += 1; acc += up
        else: lo_i -= 1; acc += dn
    return edges[hi_i + 1]


def jumps(B, ts):
    """J_VA / J_HI for flips whose flip bar ends at ts (B has tend); NaN when the bar is not found or < 20 prior bars"""
    end = B.tend.values.astype('datetime64[ns]'); k = np.searchsorted(end, ts, side='right') - 1
    hi, lo, c, v = B.high.values, B.low.values, B.close.values, B.volume.values
    jva, jhi = np.full(len(ts), np.nan), np.full(len(ts), np.nan)
    for n, (kk, t) in enumerate(zip(k, ts)):
        if kk < 20 or end[kk] != t: continue
        w = slice(kk - 20, kk); x = vah(hi[w], lo[w], v[w])
        jhi[n] = float(c[kk] > hi[w].max()); jva[n] = float(c[kk] > x) if not np.isnan(x) else np.nan
    return jva, jhi


def leap_arrays(q):
    D = q[['open', 'high', 'low', 'close']].copy(); ix = pd.DatetimeIndex(pd.to_datetime(D.index)); D.index = (ix.tz_localize(None) if ix.tz is not None else ix).normalize()
    rd = np.asarray(run_state_machine(D.assign(datetime=D.index))[0]); de = (D.index + pd.Timedelta(hours=16)).values.astype('datetime64[ns]')
    W = D.resample('W-FRI').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}).dropna()
    rw = np.asarray(run_state_machine(W.assign(datetime=W.index))[0]); we = (W.index + pd.Timedelta(hours=16)).values.astype('datetime64[ns]')
    return rd, de, rw, we


def leap(L, ts):
    rd, de, rw, we = L; kd = np.searchsorted(de, ts, side='left') - 1; kw = np.searchsorted(we, ts, side='left') - 1
    return ((kd >= 0) & (rd[np.clip(kd, 0, None)] == 1) & (kw >= 0) & (rw[np.clip(kw, 0, None)] == 1)).astype(float)


def label(tab, tcol, tfcol, files, RAW, cache):
    if os.path.exists(cache): return pd.read_pickle(cache)
    tab = tab.copy()
    for c in ('J_VA', 'J_HI', 'LEAP'): tab[c] = np.nan
    for tk, g in tab.groupby('tk'):
        if tk not in files or tk not in RAW: continue
        H = load15(files[tk]); m = H.index.hour * 60 + H.index.minute; R = H[(m >= 570) & (m < 960)]
        L = leap_arrays(clean(RAW[tk]))
        for tf, gg in g.groupby(tfcol):
            ts = gg[tcol].values.astype('datetime64[ns]'); B = agg(R, tf)
            jva, jhi = jumps(B, ts); tab.loc[gg.index, 'J_VA'] = jva; tab.loc[gg.index, 'J_HI'] = jhi; tab.loc[gg.index, 'LEAP'] = leap(L, ts)
        print(f'  {tk} {len(g)}', flush=True)
    tab.to_pickle(cache); return tab


if __name__ == '__main__':
    files = {os.path.basename(f).split('_15m_')[0]: f for f in sorted(glob.glob(UP + 'lse_ohlcv_cache/*_15m_*.parquet'))}
    RAW = pd.read_pickle(SP + 'daily660.pkl')
    A = pd.read_pickle(SP + 's749.pkl')[['tk', 'tf', 't', 'exit', 'net']].copy(); A['t'] = pd.to_datetime(A.t); A['exit'] = pd.to_datetime(A.exit)
    A = label(A, 't', 'tf', files, RAW, SP + 's756A.pkl')
    print(f"\n756 A: {len(A)} flips; labelled J_VA {A.J_VA.notna().mean():.0%}, LEAP {A.LEAP.notna().mean():.0%}")
    PASSES = []
    for tf in TFS:
        Q = A[(A.tf == tf) & A.LEAP.notna()].copy(); yr = Q.t.dt.year; lp = Q.LEAP == 1
        bd = pd.bdate_range(Q.t.min().normalize(), Q.exit.max().normalize())
        r_all, n_all = wbook(Q, 'net', bd, rng=np.random.default_rng(1)); c = mstats(r_all)
        print(f"\n===== {tf}: {len(Q)} flips, LEAP {lp.mean():.0%} =====")
        print(f"  ALL      trades {n_all:5d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r_all, a, b):+.1%}" for e, (a, b) in E3))
        for jd in ('J_VA', 'J_HI'):
            Z = Q[Q[jd].notna()]; zy = Z.t.dt.year; j, l = Z[jd] == 1, Z.LEAP == 1
            print(f"  {jd}: jump share {j.mean():.0%} | per trade mean (n) by era:   JL / J-only / L-only / neither")
            for en, a, b in ERAS:
                e = (zy >= a) & (zy <= b)
                print(f"     {en}: " + ' / '.join(f"{Z[e & m].net.mean():+.2%} ({int((e & m).sum())})" for m in (j & l, j & ~l, ~j & l, ~j & ~l)))
            comb = True; hs = []
            for hn, f in HALF.items():
                h = f(zy); a1, a2, a3 = Z[h & j & l].net.mean(), Z[h & j & ~l].net.mean(), Z[h & ~j & l].net.mean()
                comb &= bool(a1 > a2 and a1 > a3); hs.append(f"{hn} JL {a1:+.2%} vs J {a2:+.2%} / L {a3:+.2%}")
            r, n = wbook(Z[j & l], 'net', bd, rng=np.random.default_rng(1)); c = mstats(r); ok, ne, p = verdict(r, r_all, bd)
            ps = ok and comb
            if ps: PASSES.append(('A', tf, jd))
            print(f"     combination ({'; '.join(hs)}) -> {'yes' if comb else 'no'}")
            print(f"  JL_{jd[2:]:2s}    trades {n:5d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
                  + f" | eras {ne}/3, P {p:.0%} -> {'PASS' if ps else 'fail'}", flush=True)
    # ---- B: live screener
    D = pd.read_pickle(SP + 't713A.pkl'); T, OP, CL = D['T'].copy(), D['OP'], D['CL']
    S = T[T.entry >= '2019-08-13'].copy().reset_index(drop=True); S['trk'] = np.where(S.h1.astype(bool), '1h', '15m')
    S = label(S, 'entry', 'trk', files, RAW, SP + 's756B.pkl')
    m930 = (S.entry.dt.hour * 60 + S.entry.dt.minute) == 570
    for c in ('J_VA', 'J_HI'): S.loc[m930, c] = np.nan
    print(f"\n756 B: {len(S)} live candidates; labelled J_VA {S.J_VA.notna().mean():.0%} (09:30 entries unlabelled {m930.mean():.0%}); LEAP {S.LEAP.mean():.0%}")
    yr = S.entry.dt.year
    for jd in ('J_VA', 'J_HI'):
        j, l = S[jd] == 1, S.LEAP == 1; lab = S[jd].notna()
        print(f"  {jd} per candidate (JL / J-only / L-only / neither): " + ' | '.join(
            f"{en} " + ' / '.join(f"{S[e & lab & m].ret.mean():+.2%}" for m in (j & l, j & ~l, ~j & l, ~j & ~l))
            for en, a, b in [('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)] for e in [(yr >= a) & (yr <= b)]))
        S[f'K_{jd}'] = (j & l).astype(int) * 1000 + S.RATIO

    def taken(Dd, key):
        Dd = Dd.sort_values(['entry', key, 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; out = []
        for e, x, r, tk in zip(Dd.entry.values, Dd.exit.values, Dd.ret.values, Dd.tk.values):
            op = [o for o in op if o > e]
            if len(op) >= N: continue
            op.append(x); out.append((tk, pd.Timestamp(e), pd.Timestamp(x), r))
        return out
    allc = pd.DataFrame(CL).sort_index(); Dx = allc.index[allc.index >= S.entry.min()]

    def book(TK):
        Rr = pd.Series(0.0, index=Dx)
        for tk, e, x, r in TK:
            p0, p1 = OP[tk].get(e), OP[tk].get(x)
            if p0 is None or p1 is None or not p0 > 0: p0, p1 = 1.0, 1.0 + r
            d0, d1 = e.normalize(), x.normalize(); c = CL[tk]; mid = c[(c.index >= d0) & (c.index < d1)]
            path = pd.concat([pd.Series([p0], index=[d0 - pd.Timedelta(seconds=1)]), mid, pd.Series([p1 * (1 - COST)], index=[d1])])
            rr = path.pct_change().dropna(); rr.index = rr.index.normalize(); rr = rr.groupby(level=0).apply(lambda z: (1 + z).prod() - 1)
            Rr = Rr.add(rr.reindex(Dx).fillna(0) / N, fill_value=0)
        return Rr
    V = {'LIVE': (S, 'RATIO')}
    for jd in ('J_VA', 'J_HI'):
        keep = S[jd].isna() | ((S[jd] == 1) & (S.LEAP == 1))
        V[f'LIVE_JL_{jd[2:]}'] = (S[keep], 'RATIO'); V[f'LIVE_PRI_{jd[2:]}'] = (S, f'K_{jd}')
    R = {}
    for nm, (Dd, key) in V.items():
        TK = taken(Dd, key); s = book(TK); R[nm] = s; c_, dd, sh = stats(s.values)
        print(f"  {nm:12s} cands {len(Dd):5d} trades {len(TK):5d} win {np.mean([t[3] > 0 for t in TK]):.0%} avg {np.mean([t[3] for t in TK]):+.2%} | CAGR {c_:+.1%} Sharpe {sh:.2f} maxDD {dd:.1%} | "
              + ' '.join(f"{n} {stats(s[str(a):str(b)].values)[0]:+.1%}" for n, (a, b) in ERA if len(s[str(a):str(b)]) > 20), flush=True)
    live_verdict(R, 'LIVE', [k for k in V if k != 'LIVE'])
    print('\n756 A PASSES:', PASSES or 'none')
    pd.to_pickle(R, SP + 'r756.pkl')
