"""921 live step 2: score today's candidates with the 921 model. Usage: python3 -I score921.py"""
import json, sys, math, pickle, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/fartpie/xs')
from vector_pine import run_state_machine
M = pickle.load(open('/home/claude/data918/out/model921.pkl', 'rb')); C = pd.read_csv('/home/claude/data921/cands.csv'); B = '/home/claude/data921/'
S2SEC = {'AMD': 'SMH', 'AVGO': 'SMH', 'LRCX': 'SMH', 'MU': 'SMH', 'NVDA': 'SMH', 'QCOM': 'SMH', 'SMCI': 'SMH', 'ADBE': 'IGV', 'CRM': 'IGV', 'CRWD': 'IGV', 'MSFT': 'IGV', 'ORCL': 'IGV',
         'PANW': 'IGV', 'PLTR': 'IGV', 'APP': 'IGV', 'AAPL': 'XLK', 'IBM': 'XLK', 'ENPH': 'XLK', 'GOOGL': 'XLC', 'META': 'XLC', 'NFLX': 'XLC', 'DIS': 'XLC', 'SNAP': 'XLC',
         'AMZN': 'XLY', 'TSLA': 'XLY', 'HD': 'XLY', 'LULU': 'XLY', 'MCD': 'XLY', 'SBUX': 'XLY', 'CMG': 'XLY', 'BKNG': 'XLY', 'ABNB': 'XLY', 'CVNA': 'XLY', 'WYNN': 'XLY', 'PENN': 'XLY',
         'F': 'XLY', 'RIVN': 'XLY', 'COST': 'XLP', 'WMT': 'XLP', 'TGT': 'XLP', 'DLTR': 'XLP', 'JPM': 'XLF', 'GS': 'XLF', 'C': 'XLF', 'COIN': 'XLF', 'HOOD': 'XLF', 'PYPL': 'XLF', 'AFRM': 'XLF',
         'OXY': 'XLE', 'LLY': 'XLV', 'UNH': 'XLV', 'BA': 'XLI', 'CAT': 'XLI', 'FDX': 'XLI', 'GEV': 'XLI', 'LMT': 'XLI', 'UPS': 'XLI', 'UBER': 'XLI', 'UAL': 'XLI', 'CEG': 'XLU'}
def load(f, daily=True):
    r = json.load(open(f))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
    return pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t.normalize() if daily else t).dropna(subset=['close'])
Q = load('/home/claude/data919/raw/QQQ_1d.json'); qr, _, _, _ = run_state_machine(Q); QBEAR = float(qr[-1] == -1); print('QQQ last bar', Q.index[-1].date(), 'daily bear', bool(QBEAR))
SEC = {}
for s in set(S2SEC.values()):
    try: X = load(f'{B}raw/{s}_1d.json'); r, _, _, _ = run_state_machine(X); SEC[s] = float(r[-1] == -1)
    except Exception: pass
BREADTH = 0.444
rows = []
for _, c in C.iterrows():
    D = load(f'{B}raw10y/{c.tk}.json'); rg, lv, at, fl = run_state_machine(D); n = len(D); w = []
    for i in range(21, n - 1):
        if rg[i - 1] == 1 and rg[i] == 1 and D.low.values[i] <= lv[i - 1] + .25 * at[i - 1] and D.close.values[i] > lv[i - 1]:
            nb = [j for j in range(i + 1, n) if rg[j] == -1]
            if nb: w.append(D.close.values[nb[0]] > D.close.values[i])
    own = (sum(w) + M['base'] * M['K']) / (len(w) + M['K'])
    sec = S2SEC.get(c.tk); secbear = SEC.get(sec, M['SECBEAR_mean']) if sec else M['SECBEAR_mean']
    f = dict(PIVOT=c.PIVOT, EXTc=min(max(c.EXT, 0), 15), lPB=np.log1p(c.PBARS), SMA50AT=c.SMA50AT, QBEAR=QBEAR, BREADTH=BREADTH, SECBEAR=secbear, OWNWR=own)
    of = np.nan
    if c.status == 'REJECTED TODAY':
        b = load(f'{B}raw15/{c.tk}.json', False); m = b.index.hour * 60 + b.index.minute; b = b[(m >= 570) & (m < 960)]; dp = b.close.diff(); sd = dp.rolling(96, min_periods=60).std().shift(1)
        buy = np.array([0.5 * (1 + math.erf(z / math.sqrt(2))) for z in (dp / sd).fillna(0).values]); td = b.index.normalize() == b.index.normalize().max()
        of = ((2 * buy - 1) * b.volume.values)[td].sum() / b.volume.values[td].sum(); f.update(CLV=c.CLV, lRV=np.log(min(max(c.RVOL, .2), 5)), OF=of)
        p = M['POST'].predict_proba(pd.DataFrame([f])[M['FPOST']])[0, 1]
    else: p = M['PRE'].predict_proba(pd.DataFrame([f])[M['FPRE']])[0, 1]
    rows.append(dict(tk=c.tk, status=c.status, close=c.close, vector=round(c.vector, 2), dist_atr=round(c.dist_atr, 2), prob=p, pivot=bool(c.PIVOT), run_before_atr=round(c.EXT, 1),
                     sma50_at_vector=bool(c.SMA50AT), sector=sec or '-', sector_bear=secbear if sec else np.nan, own_rejections=len(w), own_win=np.mean(w) if w else np.nan,
                     close_loc=round(c.CLV, 2) if c.status == 'REJECTED TODAY' else np.nan, order_flow=round(of, 3) if np.isfinite(of) else np.nan, iv_rich_needs=c.rv20 + 0.0736))
R = pd.DataFrame(rows).sort_values('prob', ascending=False); R.to_csv(B + 'ranked921.csv', index=False)
E = pd.read_pickle('/home/claude/data918/out/events921.pkl'); Ed = E.dropna(subset=M['FPRE']); ph = M['PRE'].predict_proba(Ed[M['FPRE']])[:, 1]
cuts = np.quantile(ph, [.2, .4, .6, .8]); R['hist_fifth'] = [int(np.searchsorted(cuts, p)) + 1 for p in R.prob]
pd.set_option('display.width', 250); print(R.round(3).to_string(index=False)); print('historical score fifth cuts:', np.round(cuts, 3))
