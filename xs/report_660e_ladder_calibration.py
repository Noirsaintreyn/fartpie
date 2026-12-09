"""Report 660 E (declared in IDEOLOGY.md 660): calibration of the daily ATR ladder shown on the live 1h/4h flip cards."""
import sys, os, json, time, numpy as np, pandas as pd, yfinance as yf, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
REG, LV, ATR, CL, VO = pd.read_pickle(SP + 'panel660.pkl')
LAD = {1: .66, 2: .52, 3: .435, 5: .321, 8: .238}
st = CL.index[CL.index >= CL.index[-1] - pd.Timedelta(days=728)][0]
atrp = (ATR / CL).shift(1); dv = (CL * VO).rolling(20).median().shift(1); px = CL.shift(1)
gate = (px < 5) & (dv >= 5e5) & (atrp >= 0.0665); names = [t for t in gate.columns if gate.loc[st:, t].any()]
print(f'names that met the live sub-$5 gate on any day since {st.date()}: {len(names)}', flush=True)
H = SP + 'h1_660.pkl'
if os.path.exists(H): HB = pd.read_pickle(H)
else:
    HB = {}
    for i in range(0, len(names), 40):
        b = names[i:i + 40]
        for k in range(3):
            try: d = yf.download(b, period='730d', interval='60m', prepost=False, auto_adjust=True, progress=False, group_by='ticker', threads=True); break
            except Exception: time.sleep(15); d = None
        for tk in b:
            try:
                x = d[tk][['Open', 'High', 'Low', 'Close', 'Volume']].dropna(); x.columns = ['open', 'high', 'low', 'close', 'volume']; x.index = x.index.tz_convert('America/New_York').tz_localize(None)
                if len(x) > 300: HB[tk] = x
            except Exception: pass
        time.sleep(1)
    pd.to_pickle(HB, H)
print(f'1h histories {len(HB)}', flush=True)
def four_h(x):
    g = np.where(x.index.hour * 60 + x.index.minute < 13 * 60 + 30, 0, 1); key = [x.index.normalize(), g]
    o = x.groupby(key).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'))
    o.index = [d + pd.Timedelta(hours=9, minutes=30) if s == 0 else d + pd.Timedelta(hours=13, minutes=30) for d, s in o.index]; return o
rows = []
for tk, x in HB.items():
    for tf, b in (('1h', x), ('4h', four_h(x))):
        reg, lv, a, _ = run_state_machine(b[['high', 'low', 'close']]); reg = np.asarray(reg); hi = b.high.values; cl = b.close.values; ix = b.index
        for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
            if i < 60: continue
            d = ix[i].normalize()
            if d not in gate.index or tk not in gate.columns or not gate.at[d, tk]: continue
            nz = np.where(reg[i + 1:] != 1)[0]; done = len(nz) > 0; j = i + 1 + nz[0] if done else len(reg) - 1
            dA = ATR[tk].shift(1).get(d, np.nan)
            if not dA > 0 or j <= i: continue
            pk = (hi[i + 1:j + 1].max() - cl[i]) / dA
            rows.append(dict(tk=tk, tf=tf, t=ix[i], pk=pk, done=done, bars=j - i))
R = pd.DataFrame(rows); R.to_pickle(SP + 'cal660.pkl')
print(f'gated flips: 1h {int((R.tf=="1h").sum())}, 4h {int((R.tf=="4h").sum())} ({R.tk.nunique()} names); still open at data end excluded from the table')
for tf in ('1h', '4h'):
    z = R[(R.tf == tf) & R.done]; n = len(z); mon = z.t.dt.to_period('M')
    out = []
    for k, p in LAD.items():
        hit = (z.pk >= k).astype(float); m = hit.mean(); g = (hit - m).groupby(mon.values).sum(); se = np.sqrt((g ** 2).sum()) / n
        out.append(f'{k} ATR: card {p:.0%} vs realised {m:.0%} (95% CI {max(0,m-1.96*se):.0%}-{m+1.96*se:.0%})')
    cond = ' '.join(f"{a}->{b}: {((z.pk>=b).sum()/max((z.pk>=a).sum(),1)):.0%} (card {LAD[b]/LAD[a]:.0%})" for a, b in ((1, 2), (2, 3), (3, 5), (5, 8)))
    print(f'  {tf} (n {n}, median hold {z.bars.median():.0f} bars, median peak {z.pk.median():.2f} daily ATR):\n    ' + '\n    '.join(out) + f'\n    next-rung given reached: {cond}')
    print('    by half: ' + ' | '.join(f"{lab} P>=1 {(zz.pk>=1).mean():.0%} P>=3 {(zz.pk>=3).mean():.0%} (n {len(zz)})" for lab, zz in (('first year', z[z.t < z.t.min() + pd.Timedelta(days=365)]), ('second year', z[z.t >= z.t.min() + pd.Timedelta(days=365)]))))
