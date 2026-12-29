"""919 part 3: today's bar order flow for the daily rejections, and each listed stock's own daily-rejection history by market condition (Yahoo 10y daily)."""
import json, sys, math, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/fartpie/xs')
from vector_pine import run_state_machine
B = '/home/claude/data919/'; C = json.load(open('/home/claude/data918/out/cuts919.json'))
def load(f, daily=True):
    r = json.load(open(f))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
    return pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t.normalize() if daily else t).dropna(subset=['close'])
print("TODAY'S ORDER FLOW on the rejection bar (bulk volume over Dec 29's 15m bars; top-third cut >= %.3f):" % C['D_OF'][1])
for s in ('CEG', 'HD', 'UAL', 'AAPL', 'AFRM', 'RIVN', 'F'):
    try: b = load(f'{B}raw15/{s}.json', False)
    except Exception as e: print(' ', s, 'no 15m data'); continue
    m = b.index.hour * 60 + b.index.minute; b = b[(m >= 570) & (m < 960)]; dp = b.close.diff(); sd = dp.rolling(96, min_periods=60).std().shift(1)
    buy = np.array([0.5 * (1 + math.erf(z / math.sqrt(2))) for z in (dp / sd).fillna(0).values]); sv = (2 * buy - 1) * b.volume.values
    td = b.index.normalize() == b.index.normalize().max(); of = sv[td].sum() / b.volume.values[td].sum()
    print(f"  {s:5s} order flow {of:+.3f} -> {'MET' if of >= C['D_OF'][1] else 'not met'}")
Q = load(B + 'raw/QQQ_1d.json'); qr, _, _, _ = run_state_machine(Q); QB = pd.Series(qr == -1, index=Q.index)
V = load(B + 'raw/VIX_1d.json').close; VREL = V <= V.rolling(20).mean()
SK = pd.read_pickle('/home/claude/data867/skew872.pkl')
print("\nEACH STOCK'S OWN DAILY VECTOR REJECTIONS (Yahoo 10y daily; buy the rejection close, sell at the vector exit). Today: QQQ daily bear.")
for s in ('CEG', 'HD', 'UAL', 'AAPL', 'AFRM', 'RIVN', 'F', 'WMT', 'TSLA', 'SNAP'):
    try: D = load(f'{B}raw10y/{s}.json')
    except Exception: print(' ', s, 'no data'); continue
    rg, lv, at, fl = run_state_machine(D); n = len(D); ev = []
    nxt = np.full(n, -1); last = -1
    for j in range(n - 1, -1, -1):
        if j + 1 < n and rg[j + 1] == -1 and rg[j] == 1: last = j + 1
        nxt[j] = last
    piv = [(D.index[k], D.low.values[k]) for k in range(5, n - 5) if D.low.values[k] == D.low.values[k - 5:k + 6].min()]
    fb = [i for i, sg in fl if sg == 1]
    sk = SK[SK.tk == s].set_index('day').sort_index()
    rv20 = np.log(D.close).diff().rolling(20).std() * np.sqrt(252)
    for i in range(21, n):
        if not (rg[i - 1] == 1 and rg[i] == 1 and np.isfinite(lv[i - 1])): continue
        L, a = lv[i - 1], at[i - 1]
        if not (D.low.values[i] <= L + .25 * a and D.close.values[i] > L) or nxt[i] < 0: continue
        j = nxt[i]; ep = D.close.values[i]; d = D.index[i]; dprev = D.index[i - 1]
        lf = max([k for k in fb if k <= i], default=None); rngb = D.high.values[i] - D.low.values[i]
        qq = QB[QB.index < d]; vr = VREL[VREL.index < d]
        vrp = np.nan
        if len(sk):
            s0 = sk[sk.index <= dprev]
            if len(s0) and (dprev - s0.index[-1]).days <= 5: vrp = s0.ATM.iloc[-1] - rv20.iloc[i - 1]
        ev.append(dict(t=d, ret=D.close.values[j] / ep - 1, peak=D.high.values[i + 1:j + 1].max() / ep - 1 if j > i else 0, QB=bool(qq.iloc[-1]) if len(qq) else np.nan,
                       VR=bool(vr.iloc[-1]) if len(vr) else np.nan, CLV=(D.close.values[i] - D.low.values[i]) / rngb >= C['D_CLV'][1] if rngb > 0 else False,
                       RVOL=D.volume.values[i] / D.volume.values[i - 20:i].mean() >= C['D_RVOL'][1], EXT=(D.high.values[lf:i].max() - L) / a >= C['D_EXT'][1] if lf is not None and lf < i else False,
                       PIV=any(abs(p - L) <= .5 * a for t_, p in piv if d - pd.Timedelta(days=365) <= t_ <= d - pd.Timedelta(days=7)), VRP=vrp))
    E = pd.DataFrame(ev)
    if not len(E): print(f"  {s}: no rejections"); continue
    E['win'] = E.ret > 0
    def st(g): return f"n {len(g):3d} win {g.win.mean():4.0%} peak {g.peak.mean():+6.1%} ret {g.ret.mean():+6.1%}" + (' (n<10)' if len(g) < 10 else '') if len(g) else 'n   0'
    print(f"\n  {s} ({E.t.min():%Y}-{E.t.max():%Y})  ALL: {st(E)}")
    print(f"      QQQ daily BEAR: {st(E[E.QB == True])}   |  QQQ bull: {st(E[E.QB == False])}")
    print(f"      VIX above 20d mean: {st(E[E.VR == False])}   |  VIX relief: {st(E[E.VR == True])}")
    print(f"      pivot low at the vector: {st(E[E.PIV])}   |  QQQ bear + pivot: {st(E[(E.QB == True) & E.PIV])}")
    print(f"      close near high: {st(E[E.CLV])}   |  big run before pullback: {st(E[E.EXT])}   |  volume: {st(E[E.RVOL])}")
    if E.VRP.notna().sum() >= 5: print(f"      IV rich (IV - RV >= {C['D_VRP'][1]:.3f}): {st(E[E.VRP >= C['D_VRP'][1]])}   |  IV cheap: {st(E[E.VRP < C['D_VRP'][0]])}")
