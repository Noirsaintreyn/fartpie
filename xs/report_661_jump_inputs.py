"""Report 661 B-C (declared in IDEOLOGY.md 661)."""
import sys, time, numpy as np, pandas as pd, yfinance as yf, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
from scipy.stats import spearmanr
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
REG, LV, ATR, CL, VO = pd.read_pickle(SP + 'panel660.pkl'); HB = pd.read_pickle(SP + 'h1_660.pkl'); R = pd.read_pickle(SP + 'cal660.pkl')
names = sorted(HB); atrp_now = (ATR / CL).iloc[-1]; rv21 = np.log(CL).diff().rolling(21).std().iloc[-1] * np.sqrt(252)
print('=== B options snapshot', flush=True); rows = []
for tk in names:
    try:
        t = yf.Ticker(tk); ex = t.options
        if not ex: rows.append(dict(tk=tk, has=False)); continue
        e = next((x for x in ex if (pd.Timestamp(x) - pd.Timestamp.today()).days >= 7), ex[-1]); ch = t.option_chain(e); s = CL[tk].dropna().iloc[-1]
        iv = [];
        for df in (ch.calls, ch.puts):
            df = df[(df.impliedVolatility > 0.01) & (df.impliedVolatility < 10)]
            if len(df): iv.append(df.iloc[(df.strike - s).abs().argsort().iloc[0]].impliedVolatility)
        rows.append(dict(tk=tk, has=True, iv=np.mean(iv) if iv else np.nan, px=s))
    except Exception as e: rows.append(dict(tk=tk, has=np.nan))
O = pd.DataFrame(rows); O['atrp_ann'] = [atrp_now.get(t, np.nan) * np.sqrt(252) for t in O.tk]; O['rv21'] = [rv21.get(t, np.nan) for t in O.tk]
z = O[(O.has == True)].dropna(subset=['iv', 'atrp_ann', 'rv21'])
print(f'  names {len(O)}; listed options {int((O.has==True).sum())} ({(O.has==True).mean():.0%}); with a usable ATM IV {len(z)}; current price < $5 among optioned {int((z.px<5).sum())}')
print(f'  Spearman IV vs annualized ATRP {spearmanr(z.iv, z.atrp_ann)[0]:+.2f}, IV vs 21d RV {spearmanr(z.iv, z.rv21)[0]:+.2f}, ATRP vs RV {spearmanr(z.atrp_ann, z.rv21)[0]:+.2f}; median IV {z.iv.median():.0%} vs ATRP-ann {z.atrp_ann.median():.0%}')
O.to_pickle(SP + 'opt661.pkl')
print('\n=== C tape after the 1h flip (5m, last 60 days)', flush=True)
R1 = R[(R.tf == '1h')]; recent = R1[R1.t >= pd.Timestamp.today().normalize() - pd.Timedelta(days=57)]; tks = sorted(recent.tk.unique()); print(f'  gated 1h flips in window {len(recent)} on {len(tks)} names')
M5 = {}
for i in range(0, len(tks), 40):
    d = yf.download(tks[i:i + 40], period='60d', interval='5m', prepost=False, auto_adjust=True, progress=False, group_by='ticker', threads=True)
    for tk in tks[i:i + 40]:
        try: x = d[tk].dropna(); x.index = x.index.tz_convert('America/New_York').tz_localize(None); M5[tk] = x
        except Exception: pass
    time.sleep(1)
out = []
for tk in tks:
    if tk not in M5: continue
    x = HB[tk]; reg, lv, a, _ = run_state_machine(x[['high', 'low', 'close']]); reg = np.asarray(reg); ix = x.index; m5 = M5[tk]
    for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
        if ix[i] < m5.index[0] + pd.Timedelta(days=7) or i + 1 >= len(ix): continue
        if not ((recent.tk == tk) & (recent.t == ix[i])).any(): continue
        T0 = ix[i + 1]; T1 = T0 + pd.Timedelta(minutes=30); w = m5[(m5.index >= T0) & (m5.index < T1)]
        if len(w) < 5: continue
        prior = m5[(m5.index < T0) & (m5.index >= T0 - pd.Timedelta(days=8))]
        dA = ATR[tk].shift(1).get(ix[i].normalize(), np.nan)
        if not dA > 0 or not len(prior): continue
        e2 = w.Close.iloc[-1]; nz = np.where(reg[i + 1:] != 1)[0]
        if not len(nz): continue
        j = i + 1 + nz[0]; after = m5[(m5.index >= T1) & (m5.index < (ix[j + 1] if j + 1 < len(ix) else m5.index[-1]))]
        if not len(after): continue
        ex = x.open.values[j + 1] if j + 1 < len(ix) else x.close.values[-1]
        out.append(dict(tk=tk, t=ix[i], TV=w.Volume.sum() / (prior.Volume.mean() * 6), TR=(e2 - w.Open.iloc[0]) / dA, pk=(after.High.max() - e2) / dA, fin=(ex - e2) / dA))
T = pd.DataFrame(out); T.to_pickle(SP + 'tape661.pkl'); print(f'  flips with 5m tape {len(T)}')
for f in ('TV', 'TR'):
    q = T[f].quantile([1 / 3, 2 / 3]).values; hi = T[T[f] >= q[1]]; lo = T[T[f] <= q[0]]
    print(f'  {f}: top tercile P(pk>=1) {(hi.pk>=1).mean():.0%} P(pk>=3) {(hi.pk>=3).mean():.0%} final {hi.fin.mean():+.2f} ATR (n {len(hi)}) | bottom {(lo.pk>=1).mean():.0%} {(lo.pk>=3).mean():.0%} {lo.fin.mean():+.2f} (n {len(lo)}) | Spearman with final {spearmanr(T[f], T.fin)[0]:+.2f}, with peak {spearmanr(T[f], T.pk)[0]:+.2f}')
print(f'  all: P(pk>=1) {(T.pk>=1).mean():.0%} P(pk>=3) {(T.pk>=3).mean():.0%} final {T.fin.mean():+.2f} ATR (median {T.fin.median():+.2f})')
