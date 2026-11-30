"""Point-in-time breakout-strategy signals on daily OHLCV (Nov 30 2026). Every column at row t uses bars <= t only (callers read row j = last known bar, i.e. the PRIOR session for a flip on day d).
Strategies encoded (the standard breakout rule families a desk would run): Donchian N-day high breakout (N=20,50,250) with volume confirmation, 52w-high proximity, volatility-squeeze (Bollinger width pctile) release, NR7 range-contraction breakout, ATR (Keltner) channel breakout, gap-and-go, inside-day breakout, base-then-breakout (range of prior 60d vs price)."""
import numpy as np, pandas as pd
def feats(q):
    """q: DataFrame index date, columns open high low close volume. returns DataFrame of features, same index."""
    o, h, l, c, v = (q[x].astype(float) for x in ('open', 'high', 'low', 'close', 'volume')); F = pd.DataFrame(index=q.index); pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1); atr = tr.rolling(14).mean(); v20 = v.rolling(20).median()
    for N in (20, 50, 250):
        hhN = h.shift(1).rolling(N).max(); llN = l.shift(1).rolling(N).min(); brk = (c > hhN).astype(float)
        F[f'brk{N}'] = brk                                                       # Donchian-N breakout fired today
        F[f'brk{N}_5d'] = brk.rolling(5).max()                                   # fired within the last 5 sessions
        ds = (~(brk > 0)).astype(int).groupby((brk > 0).cumsum()).cumsum(); F[f'dsb{N}'] = ds.clip(upper=60)     # sessions since last breakout
        F[f'pos{N}'] = (c - llN) / (hhN - llN).replace(0, np.nan)                # location inside the N-day channel (1 = at the high)
        F[f'bvol{N}'] = ((v / v20) * brk).rolling(5).max()                       # volume multiple on a breakout bar in the last 5 sessions (0 if none)
    F['near_hi250'] = c / h.rolling(250, min_periods=120).max()                  # 52w-high proximity
    bw = (4 * c.rolling(20).std()) / c.rolling(20).mean(); F['sqz_pct'] = bw.rolling(120, min_periods=60).rank(pct=True)   # Bollinger width percentile (low = squeeze)
    F['sqz_rel'] = (F.sqz_pct.shift(1) < .2).astype(float) * (bw > bw.shift(1)).astype(float)                              # squeeze release (width rising after a low-percentile bar)
    rng = h - l; F['nr7'] = (rng <= rng.rolling(7).min()).astype(float); F['nr7_brk'] = ((c > h.shift(1)) & (rng.shift(1) <= rng.shift(1).rolling(7).min())).astype(float)
    F['inside_brk'] = ((c > h.shift(1)) & (h.shift(1) < h.shift(2)) & (l.shift(1) > l.shift(2))).astype(float)
    ema = c.ewm(span=20, adjust=False).mean(); F['kelt'] = (c - (ema + 2 * atr)) / atr                                        # ATR-channel breakout distance (>0 = above upper Keltner)
    F['gap'] = (o / pc - 1); F['gapgo'] = ((F.gap > .03) & (c > o)).astype(float)
    F['rng_exp'] = rng / atr; F['atr_ratio'] = tr.rolling(5).mean() / atr
    F['base60'] = (h.rolling(60).max() - l.rolling(60).min()) / c; F['dd130'] = c / h.rolling(130, min_periods=60).max() - 1; F['r60'] = c / c.shift(60) - 1
    F['dvol_x'] = v / v20; return F
BRK = ['brk20', 'brk20_5d', 'dsb20', 'pos20', 'bvol20', 'brk50', 'brk50_5d', 'dsb50', 'pos50', 'bvol50', 'brk250', 'brk250_5d', 'dsb250', 'pos250', 'bvol250', 'near_hi250', 'sqz_pct', 'sqz_rel', 'nr7', 'nr7_brk', 'inside_brk', 'kelt', 'gap', 'gapgo', 'rng_exp', 'atr_ratio', 'base60', 'dd130', 'r60', 'dvol_x']
