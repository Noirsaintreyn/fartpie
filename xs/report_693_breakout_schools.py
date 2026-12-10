"""Report 693 (declared in IDEOLOGY.md 693): T1 auction-market acceptance (gap held vs filled), T2 Wyckoff/VCP supply absorption (volume dry-up then expansion),
T3 full episodic pivot (2 ATR gap + 2x volume + catalyst 8-K + not extended). Flips / R / risk from 692 (panel e692, holdout e692h)."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_691_followups import contrast, wilder
from report_692_risk_residual_holdout import holdout
NEWS = {'1.01', '1.02', '2.01', '2.02', '7.01', '8.01'}

def news_sessions(E8, idx, tk):
    e = E8[E8.tk == tk]
    if not len(e): return set()
    a = e.acc; day = a.dt.normalize().values; late = ((a.dt.hour * 60 + a.dt.minute) >= 960).values
    rx = np.where(late, np.searchsorted(idx.values, day, side='right'), np.searchsorted(idx.values, day, side='left')); return set(rx[rx < len(idx)].tolist())

def features(Z, RAW, E8):
    rows = []
    for tk, z in Z.groupby('tk'):
        q = RAW[tk].dropna(subset=['open', 'high', 'low', 'close']); q = q[(q.close > 0) & (q.high >= q.low)]
        q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
        o, h, l, c, v = (q[k].values.astype(float) for k in ('open', 'high', 'low', 'close', 'volume')); aw = wilder(o, h, l, c)
        g = np.r_[np.nan, (o[1:] - c[:-1]) / aw[:-1]]; pos = {d: k for k, d in enumerate(q.index)}; rx = news_sessions(E8, q.index, tk)
        for k, t in z.t.items():
            i = pos.get(t)
            if i is None or i < 80: continue
            r = dict(k=k, NEWSDATA=float(len(rx) >= 8))
            w = [j for j in range(i - 4, i + 1) if g[j] >= 0.5]
            if w:
                j = max(w, key=lambda m: g[m]); r.update(G05=1.0, HELD=float(l[j:i + 1].min() > c[j - 1]), OUT=float(o[j] > h[j - 20:j].max()))
            else: r['G05'] = 0.0
            vb = v[i - 64:i - 14].mean()
            if vb > 0: r.update(DRY=float(v[i - 14:i - 4].mean() < vb), EXP=float(v[i - 4:i + 1].mean() > vb))
            ep = epx = 0.0
            for j in range(i - 4, i + 1):
                base = g[j] >= 2.0 and v[j] >= 2 * v[j - 50:j].mean() and (c[j - 1] - c[j - 21]) / aw[j - 1] <= 2.0
                if base: epx = 1.0
                if base and j in rx: ep = 1.0
            r.update(EP=ep, EPX=epx); rows.append(r)
    Z = Z.join(pd.DataFrame(rows).set_index('k'), how='inner')
    Z['ABS'] = ((Z.DRY == 1) & (Z.EXP == 1)).astype(float); return Z

def load8k():
    E8 = pd.read_pickle(SP + 'all8k693.pkl'); E8 = E8[E8['items'].apply(lambda s: bool(NEWS & set(x.strip() for x in s.split(','))))].copy()
    E8['acc'] = pd.to_datetime(E8.acc, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); return E8

if __name__ == '__main__':
    E8 = load8k(); print(f"693: news 8-Ks (items {sorted(NEWS)}): {len(E8):,} filings, {E8.tk.nunique()} names")
    Z = features(pd.read_pickle(SP + 'e692.pkl'), pd.read_pickle(SP + 'daily660.pkl'), E8)
    H = features(pd.read_pickle(SP + 'e692h.pkl'), pd.read_pickle(SP + 'hold692_daily.pkl'), E8)
    gall = Z[Z.y.between(2019, 2021)].GAPSHARE.quantile(2 / 3)
    for nm, D in (('panel', Z), ('holdout', H)):
        print(f"  {nm}: {len(D)} flips; up gap >= 0.5 ATR in push {D.G05.mean():.1%} (held {D[D.G05 == 1].HELD.mean():.0%}, out-of-range open {D[D.G05 == 1].OUT.mean():.0%}); "
              f"DRY {D.DRY.mean():.0%}, EXP {D.EXP.mean():.0%}, DRY&EXP {D.ABS.mean():.1%}; EP {D.EP.mean():.2%} (n {int(D.EP.sum())}), EPX {D.EPX.mean():.2%} (n {int(D.EPX.sum())}); names with news data {D[D.NEWSDATA == 1].tk.nunique()}")
    res = {}
    print('\nT1 ACCEPTANCE (flips with an up gap >= 0.5 ATR in the push)')
    G = Z[Z.G05 == 1]; res['T1 HELD vs FILLED'] = contrast(G, G.HELD, 'R', 'T1 held vs filled', +1); contrast(G, G.HELD, 'RET_Rc', 'T1 per unit of risk', +1)
    res['T1b OUT&HELD vs rest'] = contrast(G, ((G.OUT == 1) & (G.HELD == 1)).astype(float), 'R', 'T1b out-of-range & held vs rest', +1)
    print('\nT2 SUPPLY ABSORPTION (volume dry-up, then expansion)')
    res['T2 DRY&EXP vs rest'] = contrast(Z, Z.ABS, 'R', 'T2 dry&exp vs rest', +1); contrast(Z, Z.ABS, 'RET_Rc', 'T2 per unit of risk', +1)
    X = Z[Z.EXP == 1]; res['T2b DRY&EXP vs EXP only'] = contrast(X, X.DRY, 'R', 'T2b dry&exp vs exp only', +1)
    print('\nT3 FULL EPISODIC PIVOT (names with news-8-K data)')
    N = Z[Z.NEWSDATA == 1]; res['T3 EP vs rest'] = contrast(N, N.EP, 'R', 'T3 EP vs rest', +1); contrast(N, N.EP, 'RET_Rc', 'T3 per unit of risk', +1)
    gb = N[(N.EP == 1) | ((N.GAPSHARE >= gall) & (N.EP == 0))]; res['T3b EP vs plain gap-built'] = contrast(gb, gb.EP, 'R', 'T3b EP vs plain gap-built', +1)
    contrast(Z, Z.EPX, 'R', 'T3 descr. EPX (no catalyst) vs rest', +1)
    print('\nHOLDOUT (276 fresh names; one-sided t >= 1.65 and >= 3 of 4 eras)')
    G = H[H.G05 == 1]; hd = {}
    hd['T1'] = holdout(G, G.HELD, 'R', 'T1 held vs filled', +1); holdout(G, ((G.OUT == 1) & (G.HELD == 1)).astype(float), 'R', 'T1b out-of-range & held', +1)
    hd['T2'] = holdout(H, H.ABS, 'R', 'T2 dry&exp vs rest', +1); X = H[H.EXP == 1]; holdout(X, X.DRY, 'R', 'T2b dry&exp vs exp only', +1)
    N = H[H.NEWSDATA == 1]; hd['T3'] = holdout(N, N.EP, 'R', 'T3 EP vs rest', +1); holdout(H, H.EPX, 'R', 'T3 descr. EPX vs rest', +1)
    print('\nVERDICT 693: panel ' + ', '.join(f"{k} {'PASS' if v else 'fail'}" for k, v in res.items()) + ' | holdout ' + ', '.join(f"{k} {'PASS' if v else 'fail'}" for k, v in hd.items()))
    Z.to_pickle(SP + 'e693.pkl'); H.to_pickle(SP + 'e693h.pkl')
