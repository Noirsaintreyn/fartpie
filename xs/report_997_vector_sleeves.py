"""997: other vector sleeves next to tier A (aligned, aligned-early, 1h pullback, 4h pullback; 15m and 1h entries). Run with python -I."""
import sys, glob, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/fartpie/xs'); sys.path.insert(0, '/home/claude/wt_main')
import tree_live as TL
from check_996c_live_engine import l15
from multiprocessing import Pool
OUT = '/home/claude/data996/'
def yd(p):
    r = json.load(open(p))['chart']['result'][0]; q = r['indicators']['quote'][0]
    return pd.Series(q['close'], index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna()
def nxt_not(rg, s):
    """index of the first bar >= m whose state is not s"""
    K = len(rg); a = np.full(K + 1, K, int)
    for m in range(K - 1, -1, -1): a[m] = m if rg[m] != s else a[m + 1]
    return a
SPYF = None
def spy_tables():
    F = TL.frames(l15('SPY')); X, v = F['D']; return X.index.values, v['rg']
def job(tk):
    try:
        L = l15(tk); F = TL.frames(L); X15, v15 = F['15m']; X1, v1 = F['1h']; X4, v4 = F['4h']; XD, vD = F['D']; XW, vW = F['W']
        sd, srg = SPY; n4 = nxt_not(v4['rg'], 1); c4 = X4.close.values; s4 = X4.index.values; e4 = np.array([TL.end4h(pd.Timestamp(t)) for t in X4.index], dtype='datetime64[ns]')
        Dclose = XD.close.values; Dix = XD.index.values
        out = []
        for ltf, (X, v) in (('15m', (X15, v15)), ('1h', (X1, v1))):
            ln = pd.Timedelta('15min') if ltf == '15m' else None
            ends = (X.index + pd.Timedelta('15min')).values if ltf == '15m' else np.minimum((X.index + pd.Timedelta('1h')).values, (X.index.normalize() + pd.Timedelta('16h')).values)
            fl = v['fl']; fi = [i for i, _ in fl]; nb = {fi[k]: fi[k + 1] for k in range(len(fi) - 1)}      # next flip (bear after a bull)
            minj = TL.MIN15 if ltf == '15m' else 150
            for j, s in fl:
                if s != 1 or j < minj: continue
                a = v['at'][j]; c = v['c'][j]
                if not np.isfinite(a) or a <= 0 or c - v['lv'][j] + .35 * a <= 0: continue
                t = X.index[j]; te = ends[j]; ix = pd.DatetimeIndex([t])
                st = {}
                for tf, key in (('1h', TL.bin1h(ix)[0]), ('4h', TL.bin4h(ix)[0]), ('D', t.normalize()), ('W', TL.monday(ix)[0])):
                    if ltf == '1h' and tf == '1h': continue
                    st[tf] = TL.prev_state(F, tf, key)
                p4 = st['4h'][1]
                if p4 < 0 or st['W'][1] < 0: continue
                dl4 = (c - (v4['lv'][p4] - v4['rg'][p4] * .35 * v4['at'][p4])) / v4['at'][p4] if v4['at'][p4] > 0 else np.nan
                # exit: 4h rule (from the entry's own 4h bin); if 4h not bull at entry: the entry tf's bear flip until the 4h turns bull
                q0 = np.searchsorted(s4, np.datetime64(TL.bin4h(ix)[0]), 'left')
                if st['4h'][0] == 1:
                    q = n4[q0] if q0 < len(n4) - 1 else len(c4)
                    x_t, x_p = (e4[q], c4[q]) if q < len(c4) else (None, None)
                else:
                    qa = next((q for q in range(q0, len(c4)) if v4['rg'][q] == 1), None)              # first 4h bar closing bull at / after entry
                    jb = nb.get(j)
                    tb = ends[jb] if jb is not None else None
                    if qa is not None and (tb is None or e4[qa] < tb):
                        q = n4[qa + 1] if qa + 1 < len(n4) - 1 else len(c4); x_t, x_p = (e4[q], c4[q]) if q < len(c4) else (None, None)
                    else: x_t, x_p = (tb, v['c'][jb]) if jb is not None else (None, None)
                if x_t is not None and x_t <= te: continue                                             # zero-length: skipped as in research
                # SPY daily exit
                d0 = np.datetime64(t.normalize()); ps = np.searchsorted(sd, d0, 'left') - 1; why = '4h'
                if ps >= 0 and srg[ps] == 1:
                    k = np.where(srg[ps + 1:] == -1)[0]
                    if len(k):
                        qd = ps + 1 + k[0]; ts = sd[qd] + np.timedelta64(16, 'h')
                        if (x_t is None or ts < x_t) and ts > te:
                            kk = np.searchsorted(Dix, sd[qd]); 
                            if kk < len(Dix) and Dix[kk] == sd[qd]: x_t, x_p, why = ts, Dclose[kk], 'spy'
                if x_t is None: x_t, x_p, why = X15.index[-1] + pd.Timedelta('15min'), X15.close.iat[-1], 'open'
                out.append(dict(tk=tk, ltf=ltf, t=t, te=pd.Timestamp(te), c=c, rW=st['W'][0], rD=st['D'][0], r4=st['4h'][0], r1=st.get('1h', (np.nan,))[0], dl4=dl4,
                                t_out=pd.Timestamp(x_t), px_out=float(x_p), why=why))
        return out
    except Exception:
        import traceback; print(tk, traceback.format_exc()[-300:], flush=True); return []
def init():
    global SPY; SPY = spy_tables()
if __name__ == '__main__':
    names = open('/home/claude/wt_main/live_data/tree_universe.txt').read().split()
    try: R = pd.read_pickle(OUT + 'e997.pkl')
    except Exception:
        with Pool(2, initializer=init, maxtasksperchild=8) as p: R = pd.DataFrame([r for rr in p.map(job, names, chunksize=2) for r in rr])
        R.to_pickle(OUT + 'e997.pkl')
    R['ret'] = R.px_out / R.c - 1
    print('997 entries', len(R), R.groupby('ltf').size().to_dict())
    R = R[(R.t >= '2019-01-01') & (R.t <= '2026-09-14 23:59')].copy()
    sA = (R.ltf == '15m') & (R.rW == 1) & (R.rD == -1) & (R.r4 == 1) & (R.r1 == 1)
    T = pd.read_pickle('/home/claude/data938/t981.pkl'); TA = T[(T.TIER == 'A') & (T.t >= '2019-01-01') & (T.t <= '2026-09-14 23:59')]
    k1, k2 = set(zip(R[sA].tk, R[sA].t)), set(zip(TA.tk, TA.t)); m = R[sA].merge(TA[['tk', 't', 'r_new', 'exit_new']], on=['tk', 't'])
    print(f"  check S_A vs research tier A: {len(k1)} vs {len(k2)}, both {len(k1 & k2)}; same return {np.mean(np.isclose(m.ret, m.r_new, atol=1e-6)):.0%}; mean {m.ret.mean():+.2%} vs {m.r_new.mean():+.2%}")
    # ---------------- sleeves and books
    PX = {tk: yd(f'/home/claude/data980/raw/{tk}_1d.json') for tk in open('/home/claude/data980/names.txt').read().split()}
    QQQ = yd('/home/claude/data986/raw/QQQ_1d.json'); SPYc = PX['SPY']; LO, HI = pd.Timestamp('2019-01-02'), pd.Timestamp('2026-09-14 23:59')
    days = SPYc[(SPYc.index >= LO) & (SPYc.index <= HI)].index; COST, N = .0002, 4
    def book(G):
        B = pd.DataFrame(dict(tk=G.tk, t_in=G.t, px_in=G.c, t_out=G.t_out.clip(upper=HI), px_out=G.px_out)).sort_values(['t_in', 'tk']).reset_index(drop=True)
        cash, opn, eq, last, bi, done = 1.0, {}, [], {}, 0, []
        for d in days:
            de = d + pd.Timedelta('16h'); evs = []
            while bi < len(B) and B.t_in.iat[bi] <= de: evs.append(('in', B.t_in.iat[bi], bi)); bi += 1
            for tk, p in list(opn.items()):
                if p['t_out'] <= de: evs.append(('out', p['t_out'], tk))
            evs.sort(key=lambda e: (e[1], 0 if e[0] == 'out' else 1))
            for kind, t, x in evs:
                if kind == 'out':
                    if x in opn: p = opn.pop(x); cash += p['sh'] * p['px_out'] * (1 - COST); done.append(p['px_out'] / p['px_in'] - 1 - COST)
                else:
                    r = B.iloc[x]
                    if r.tk in opn or len(opn) >= N or not (r.t_out > r.t_in): continue
                    mtm = cash + sum(p['sh'] * last.get(tk, p['px_in']) for tk, p in opn.items()); al = min(mtm / N, cash)
                    if al <= 0: continue
                    cash -= al; opn[r.tk] = dict(sh=al / r.px_in, px_in=r.px_in, px_out=r.px_out, t_out=r.t_out)
            val = cash
            for tk, p in opn.items():
                c = PX[tk].get(d) if tk in PX else None
                if c is None or not np.isfinite(c): c = last.get(tk, p['px_in'])
                last[tk] = c; val += p['sh'] * c
            eq.append((d, val))
        return pd.Series(dict(eq)), np.array(done)
    def st(e):
        e = e / e.iat[0]; yrs = max((e.index[-1] - e.index[0]).days / 365.25, .1); dr = e.pct_change().dropna()
        return e.iat[-1] ** (1 / yrs) - 1, (e / e.cummax() - 1).min(), dr.mean() / dr.std() * np.sqrt(252) if dr.std() > 0 else np.nan
    ERAS = (('19-21', '2019-01-01', '2021-12-31'), ('22-24', '2022-01-01', '2024-12-31'), ('25-26', '2025-01-01', '2026-12-31'), ('all', '2019-01-01', '2026-12-31'))
    e15, e1 = R.ltf == '15m', R.ltf == '1h'; W, Dp, Dm, H4p, H4m, H1p, H1m = R.rW == 1, R.rD == 1, R.rD == -1, R.r4 == 1, R.r4 == -1, R.r1 == 1, R.r1 == -1; near = R.dl4 <= 1.0
    SL = {'S_A  tier A 15m': e15 & W & Dm & H4p & H1p, 'S_A1 tier A 1h': e1 & W & Dm & H4p, 'S_C  aligned 15m': e15 & W & Dp & H4p & H1p, 'S_C1 aligned 1h': e1 & W & Dp & H4p,
          'S_Ce aligned 15m early': e15 & W & Dp & H4p & H1p & near, 'S_C1e aligned 1h early': e1 & W & Dp & H4p & near, 'S_P  1h pullback 15m': e15 & W & Dp & H4p & H1m,
          'S_4P 4h pullback 15m': e15 & W & Dp & H4m & H1p}
    yrs = (HI - LO).days / 365.25; EQ = {}
    print(f"\n  {'sleeve':24s} {'n/yr':>5s} {'win':>4s} {'avgW':>6s} {'avgL':>6s} {'log':>6s} | book CAGR / DD / Sharpe by era: " + ' | '.join(e for e, _, _ in ERAS) + " | corr S_A")
    for name, m in SL.items():
        G = R[m]; e, d = book(G); EQ[name] = e; lr = np.log1p(G.ret.clip(lower=-.95))
        eras = ' | '.join("%+5.1f%% %4.0f%% %4.2f" % (st(e.loc[a:b])[0] * 100, st(e.loc[a:b])[1] * 100, st(e.loc[a:b])[2]) for _, a, b in ERAS)
        cr = e.pct_change().corr(EQ['S_A  tier A 15m'].pct_change()) if 'S_A  tier A 15m' in EQ else 1.0
        print(f"  {name:24s} {len(G) / yrs:5.0f} {(G.ret > 0).mean():4.0%} {G.ret[G.ret > 0].mean():+6.1%} {G.ret[G.ret <= 0].mean():+6.1%} {lr.mean():+6.2%} | {eras} | {cr:+.2f}")
    q = QQQ.reindex(EQ['S_A  tier A 15m'].index).ffill()
    print('  QQQ                      ' + ' ' * 31 + '| ' + ' | '.join("%+5.1f%% %4.0f%% %4.2f" % (st(q.loc[a:b])[0] * 100, st(q.loc[a:b])[1] * 100, st(q.loc[a:b])[2]) for _, a, b in ERAS))
    print("\n  50/50 books (separate capital, rebalanced daily) vs S_A alone:")
    A_ = EQ['S_A  tier A 15m'].pct_change().fillna(0)
    for name, e in EQ.items():
        if name.startswith('S_A  '): continue
        mix = (1 + .5 * A_ + .5 * e.pct_change().fillna(0)).cumprod()
        cells = []; wins = 0
        for lab, a, b in ERAS[:3]:
            sm, sa = st(mix.loc[a:b]), st(EQ['S_A  tier A 15m'].loc[a:b]); w = sm[2] > sa[2] and sm[0] > sa[0]; wins += w
            cells.append("%s %+5.1f%%/%4.2f%s" % (lab, sm[0] * 100, sm[2], '*' if w else ' '))
        sm = st(mix); print(f"  A + {name:22s} " + ' | '.join(cells) + f" | all {sm[0]:+.1%} / {sm[1]:.0%} / {sm[2]:.2f} | eras won {wins}/3")
    sa = st(EQ['S_A  tier A 15m']); print(f"  S_A alone: " + ' | '.join("%s %+5.1f%%/%4.2f" % (lab, st(EQ['S_A  tier A 15m'].loc[a:b])[0] * 100, st(EQ['S_A  tier A 15m'].loc[a:b])[2]) for lab, a, b in ERAS[:3]) + f" | all {sa[0]:+.1%} / {sa[1]:.0%} / {sa[2]:.2f}")
    pd.to_pickle(EQ, OUT + 'eq997.pkl')
