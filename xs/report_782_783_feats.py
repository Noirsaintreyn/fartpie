"""782 / 783 features: EMA side + slope, EMA-touch respect events, AVWAP from 1-day / 1-week pivots, for every candidate flip. -> data772/f782.pkl, data772/resp782.pkl"""
import sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import UP, bars15
from report_713_dealer_learner import naive
from vector_pine import run_state_machine
LENS = [9, 17, 20, 21, 24, 34, 45, 50, 55, 89, 100, 180, 200, 220]
T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True)
F, RESP = [], []
for tk in sorted(C.tk.unique()):
    f = sorted(glob.glob(f'{UP}lse_ohlcv_cache/{tk}_15m_*.parquet'))
    if not f: print('no bars', tk); continue
    H = bars15(f[-1]); idx = H.index; o, h, l, c, v = (H[k].values.astype(float) for k in ('open', 'high', 'low', 'close', 'volume'))
    reg, lv, atr, _ = run_state_machine(H[['open', 'high', 'low', 'close']].assign(datetime=idx)); reg, atr = np.asarray(reg), np.asarray(atr, float)
    E = {L: pd.Series(c).ewm(span=L, adjust=False).mean().values for L in LENS}
    # ---- B: respect events (bull 15m vector, prior close above EMA, this bar's low touches it); HOLD = next 4 closes above the EMA. Null: EMA - 0.5 ATR
    yr = idx.year.values
    for L in LENS:
        e = E[L]
        for nm, line in (('ema', e), ('shift', e - 0.5 * atr)):
            k = np.arange(L + 30, len(c) - 4)
            ev = k[(reg[k] == 1) & (c[k - 1] > line[k - 1]) & (l[k] <= line[k]) & (atr[k] > 0)]
            if not len(ev): continue
            hold = np.all(np.stack([c[ev + j] > line[ev + j] for j in range(1, 5)]), axis=0)
            RESP.append(pd.DataFrame({'tk': tk, 'L': L, 'kind': nm, 'year': yr[ev], 'hold': hold}))
    # ---- pivots (26 and 130 bars each side, known w bars later) and AVWAP from the last known one
    tp = (h + l + c) / 3; cpv = np.concatenate([[0], np.cumsum(tp * v)]); cv = np.concatenate([[0], np.cumsum(v)])
    piv = {}
    for w in (26, 130):
        hh = pd.Series(h).rolling(2 * w + 1, center=True).max().values; ll = pd.Series(l).rolling(2 * w + 1, center=True).min().values
        piv[w] = (np.where(h == hh)[0], np.where(l == ll)[0])
    g = C[C.tk == tk]
    for i, e_ in zip(g.index, g.entry):
        k = idx.searchsorted(e_) - 1
        if k < 230 or not atr[k] > 0: continue
        row = dict(i=i, ATR=atr[k], C=c[k])
        for L in LENS: row[f'AB{L}'] = float(c[k] > E[L][k]); row[f'UP{L}'] = float(E[L][k] > E[L][k - 4]); row[f'D{L}'] = (c[k] - E[L][k]) / atr[k]
        for w in (26, 130):
            for nm, P in (('H', piv[w][0]), ('L', piv[w][1])):
                kn = P[P + w <= k]                                           # pivots already confirmed at the flip bar
                if not len(kn): row[f'AV{nm}{w}'] = np.nan; continue
                a = kn[-1]; row[f'AV{nm}{w}'] = (cpv[k + 1] - cpv[a]) / max(cv[k + 1] - cv[a], 1e-9); row[f'AG{nm}{w}'] = k - a
        F.append(row)
    print(tk, len(g), flush=True)
F = pd.DataFrame(F).set_index('i'); C = C.join(F, how='inner')
C.to_pickle('/home/claude/data772/f782.pkl'); pd.concat(RESP).to_pickle('/home/claude/data772/resp782.pkl')
print('saved', len(C))
