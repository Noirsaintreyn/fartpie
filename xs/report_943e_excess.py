"""943e (declared in IDEOLOGY before results): judge flips by EXCESS over their noise twin.
Noise twin = boosting fit on the 943d null flips: geometry (stop ATR, flip-bar size, ATR %, side, time of day) -> P(WIN), E(R).
XW = WIN - P_null, XR = R - E_null. Reads include HTF agreement and SPY agreement. Run from the repo root."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR, HistGradientBoostingClassifier as HGBC
from vector_pine import run_state_machine
import report_943_remodel as R9
TFS = ['15m', '1h', '4h', 'D']; AGG = R9.AGG
E = pd.read_pickle('/home/claude/data938/events943c.pkl'); NUL, _ = pd.read_pickle('/home/claude/data938/mc943d.pkl'); NUL = NUL[NUL.src == 'null'].copy()
NUL['WIN'] = (NUL.ret > 0).astype(float); NUL['R'] = (NUL.ret / (NUL.stop_atr * NUL.atrp)).clip(-10, 10); NUL['TODm'] = (NUL.t.dt.hour * 60 + NUL.t.dt.minute).astype(float)
E['TODm'] = (E.t.dt.hour * 60 + E.t.dt.minute).astype(float)

# ---- noise twin
GEO = {'15m': ['stop_atr', 'FLIPBAR', 'atrp', 'side', 'TODm'], '1h': ['stop_atr', 'FLIPBAR', 'atrp', 'side', 'TODm'], '4h': ['stop_atr', 'FLIPBAR', 'atrp', 'side', 'TODm'], 'D': ['stop_atr', 'FLIPBAR', 'atrp', 'side']}
for tf in TFS:
    n = NUL[NUL.tf == tf]; g = GEO[tf]; m = E.tf == tf
    cw = HGBC(max_depth=3, learning_rate=.05, max_iter=300, min_samples_leaf=200, random_state=0).fit(n[g], n.WIN)
    cr = HGBR(max_depth=3, learning_rate=.05, max_iter=300, min_samples_leaf=200, random_state=0).fit(n[g], n.R)
    E.loc[m, 'PW0'] = cw.predict_proba(E.loc[m, g])[:, 1]; E.loc[m, 'ER0'] = cr.predict(E.loc[m, g])
E['XW'] = E.WIN - E.PW0; E['XR'] = E.R - E.ER0

# ---- HTF and market regimes
def bars(f):
    b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b['volume'] = b.volume.fillna(0)
    m = b.index.hour * 60 + b.index.minute; b = b[(m >= 570) & (m < 960)]; return b
def regimes(b):
    D = b.groupby(b.index.normalize()).agg(AGG); rg = np.asarray(run_state_machine(D)[0]); d = pd.Series(rg, index=D.index)
    Wk = D.resample('W-FRI').agg(AGG).dropna(subset=['close']); w = pd.Series(np.asarray(run_state_machine(Wk)[0]), index=Wk.index); return d, w
spy_d, _ = regimes(bars(R9.LSE + 'SPY_15m_2018-01-01_2026-08-15.parquet'))
rows = []
for f in sorted(glob.glob(R9.LSE + '*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk == 'SPY': continue
    d, w = regimes(bars(f)); rows.append((tk, d, w))
REG = {tk: (d, w) for tk, d, w in rows}
def prior(s, day):     # value at the last index strictly before day
    k = s.index.searchsorted(day) - 1; return s.iat[k] if k >= 0 else np.nan
htf = []; mkt = []
for tk, tf, side, t in zip(E.tk, E.tf, E.side, E.t):
    d, w = REG[tk]; day = t.normalize()
    if tf == 'D': wk_end = day - pd.Timedelta(days=(day.weekday() - 4) % 7 or 7); h = prior(w, wk_end + pd.Timedelta(days=1))   # weekly bar that closed before this week
    else: h = prior(d, day)
    htf.append(side * h if np.isfinite(h) else np.nan); sp = prior(spy_d, day) if day <= spy_d.index[-1] + pd.Timedelta(days=1) else np.nan; mkt.append(side * sp if np.isfinite(sp) else np.nan)
E['HTF_AGREE'] = htf; E['MKT_AGREE'] = mkt

OLD = ['ENT40', 'HARR', 'DIST', 'FLIPBAR', 'PUSH12', 'EXT_EMA20', 'RANGE_POS']; NEW = ['VR4', 'AC1', 'PERM', 'JSHARE', 'SEMI', 'JZ', 'HAWK', 'CP10', 'DRIFT', 'FPP']
OUTS = ['BRE', 'BRE_OPP', 'RVOL']; CTX = ['HTF_AGREE', 'MKT_AGREE']
print(f"943e EXCESS OVER THE NOISE TWIN on {len(E):,} real flips. XW = WIN - P_noise(WIN | geometry), XR = R - E_noise(R | geometry); geometry = stop ATR, flip-bar size, ATR %, side, time of day.")
print('Check: mean XW / XR by timeframe and side (should match 943d real-minus-null): ' + ' | '.join(f"{tf} {'L' if s == 1 else 'S'} {g.XW.mean():+.3f}/{g.XR.mean():+.3f}" for (tf, s), g in E.groupby(['tf', 'side'])))

print('\n(a) READS ON EXCESS. Fifths (cuts from 2019-21) or the agree buckets (-1 = against, +1 = with). cells: XW / XR / raw WIN / n. "same way" = top-minus-bottom XR has one sign in both halves.')
keep = {}
for tf in TFS:
    G = E[E.tf == tf]; tr = G[G.half == 'train']; print(f'  -- {tf}')
    for rd in OLD + NEW + OUTS + CTX + (['TODm'] if tf in ('15m', '1h') else []):
        if rd in CTX: g = G[G[rd].notna()].assign(q=lambda d: (d[rd] > 0).astype(int))
        else:
            qs = [630, 720, 840] if rd == 'TODm' else tr[rd].dropna().quantile([.2, .4, .6, .8]).values
            if len(np.unique(qs)) < len(qs): continue
            g = G[G[rd].notna()].assign(q=lambda d: np.digitize(d[rd], qs))
        t = g.groupby('q').agg(xw=('XW', 'mean'), xr=('XR', 'mean'), w=('WIN', 'mean'), n=('XR', 'size'))
        hs = [x.iloc[-1] - x.iloc[0] for x in (g[g.half == h].groupby('q').XR.mean() for h in ('train', 'test'))]
        sw = np.sign(hs[0]) == np.sign(hs[1]) != 0; keep[(tf, rd)] = (sw, hs)
        print(f"     {rd:10s} " + ' | '.join(f"{t.xw.iat[i]:+.3f}/{t.xr.iat[i]:+.2f}/{t.w.iat[i]:.0%}/{int(t.n.iat[i])}" for i in range(len(t))) + f"   XR top-bottom train {hs[0]:+.2f} test {hs[1]:+.2f} {'same way' if sw else 'FLIPS'}")

FEATS = OLD + NEW + OUTS + CTX + ['side', 'stop_atr', 'atrp', 'TODm']
hp = dict(max_depth=3, learning_rate=.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=80, random_state=0)
STEPDAYS = {'15m': 1 / 26, '1h': 1 / 7, '4h': 1 / 2, 'D': 1.0}
def evaluate(G, label):
    ok = True; txt = []
    for hf in ('train', 'test'):
        g = G[(G.half == hf) & G.score.notna()]; tp = g[g.top]
        if len(tp) < 20: ok = False; txt.append(f"{hf}: too few"); continue
        ok &= (tp.R.mean() > g.R.mean()) and (tp.XR.mean() > g.XR.mean())
        txt.append(f"{hf}: top win {tp.WIN.mean():.1%} R {tp.R.mean():+.2f} XR {tp.XR.mean():+.2f} peak {tp.mfe.median():.2f} ret {tp.ret.mean():+.2%} (n {len(tp)}) vs all {g.WIN.mean():.1%} / {g.R.mean():+.2f} / {g.XR.mean():+.2f} / {g.mfe.median():.2f} / {g.ret.mean():+.2%}")
    ne = 0; es = []
    for e, g in G[G.score.notna()].groupby('era'):
        tp = g[g.top]
        if len(tp) < 15: continue
        good = (tp.R.mean() > g.R.mean()) and (tp.XR.mean() > g.XR.mean()); ne += good; es.append(f"{e} {tp.WIN.mean():.0%}/{tp.R.mean():+.2f}R vs {g.WIN.mean():.0%}/{g.R.mean():+.2f}R")
    p = ok and ne >= 4
    print(f"  {label} " + ' | '.join(txt) + f"\n        eras {ne}: " + ' ; '.join(es) + f" -> {'OK' if p else 'no'}")
    return p

print('\n(b) MODEL ON XR. Top fifth = above the 80th percentile of the model\'s own training predictions.')
res = {'M1': [], 'M2': []}
for tf in TFS:
    G = E[E.tf == tf].copy().sort_values('t'); FS = [f for f in FEATS if not (tf == 'D' and f == 'TODm')]
    tr = G[G.half == 'train']; m = HGBR(**hp).fit(tr[FS], tr.XR); G['score'] = m.predict(G[FS]); cut = np.quantile(m.predict(tr[FS]), .8); G['top'] = G.score >= cut
    if evaluate(G, f'M1 {tf:3s}'): res['M1'].append(tf)
    # M2: monthly refit on the latest N flips whose exit is known before the month starts
    N = 1000 if tf == 'D' else 3000; G['t_exit'] = G.t + pd.to_timedelta(np.ceil(G.bars * STEPDAYS[tf] * 7 / 5) + 1, unit='D'); G['score'] = np.nan; G['top'] = False
    for ms in pd.date_range(G.t.min().normalize().replace(day=1), G.t.max(), freq='MS'):
        known = G[G.t_exit < ms]
        if len(known) < N: continue
        k = known.tail(N); mm = HGBR(**hp).fit(k[FS], k.XR); cutm = np.quantile(mm.predict(k[FS]), .8)
        idx = G.index[(G.t >= ms) & (G.t < ms + pd.offsets.MonthBegin(1))]
        if len(idx): sc = mm.predict(G.loc[idx, FS]); G.loc[idx, 'score'] = sc; G.loc[idx, 'top'] = sc >= cutm
    if evaluate(G, f'M2 {tf:3s}'): res['M2'].append(tf)
    E.loc[G.index, 'score_' + tf] = G.score
for k, v in res.items(): print(f"  PASS {k}: {len(v)}/4 ({', '.join(v) or 'none'}) -> {'PASS' if len(v) >= 3 else 'FAIL'}")
E.to_pickle('/home/claude/data938/events943e.pkl')
