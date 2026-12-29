"""912 T1 (declared in IDEOLOGY before results): index vs single-stock entropy, last 10 sessions on Yahoo 5m. Usage: python3 -I t1_912.py <raw dir>"""
import json, sys, glob, numpy as np, pandas as pd
D = sys.argv[1]
def load(f):
    r = json.load(open(f))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t).dropna(subset=['close']); m = d.index.hour * 60 + d.index.minute
    return d[(m >= 570) & (m < 960)]
def ent(r, w=40, b=10):
    out = np.full(len(r), np.nan)
    for i in range(w, len(r)):
        x = r[i - w + 1:i + 1]; lo, hi = x.min(), x.max()
        if hi <= lo: out[i] = 0; continue
        c = np.bincount(np.minimum(((x - lo) / (hi - lo) * b).astype(int), b - 1), minlength=b) / w; c = c[c > 0]; out[i] = -(c * np.log(c)).sum() / np.log(b)
    return out
B = {}
for f in sorted(glob.glob(D + '/*_5m.json')):
    s = f.split('/')[-1][:-8]
    if s == 'NQ_F': continue
    d = load(f); d['H'] = ent(np.log(d.close).diff().values)
    pc = d.close.shift(1); tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1); d['atr'] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    d['chH'] = d.high.shift(1).rolling(40).max(); d['chL'] = d.low.shift(1).rolling(40).min(); B[s] = d
IDX = B['QQQ']; days = sorted(set(IDX.index.normalize()))[-8:]; idx_names = ('QQQ', 'SPY', 'SMH'); stocks = [s for s in B if s not in idx_names]
Q = pd.DataFrame({s: [(B[s][B[s].index.normalize() == d].H < .8).mean() for d in days] for s in B}, index=[f'{d:%a %d}' for d in days])
pd.set_option('display.width', 250); print('share of 5m RTH bars with entropy < 0.8 (index columns first)')
print((Q[list(idx_names) + stocks] * 100).round(0).astype(int).to_string())
print(f"\nstock median per day: " + ' '.join(f"{d} {v:.0%}" for d, v in Q[stocks].median(axis=1).items()))
print(f"correlation across days, each stock's quiet share vs QQQ's: median {np.median([Q[s].corr(Q['QQQ']) for s in stocks]):+.2f}")
# per-bar agreement: when QQQ is LOW, how often is the stock LOW
rows = []
for s in stocks:
    j = B[s][['H']].join(IDX[['H']].rename(columns={'H': 'Hi'}), how='inner').dropna(); j = j[j.index.normalize() >= days[0]]
    rows.append((s, (j.H < .8).mean(), (j[j.Hi < .8].H < .8).mean(), (j[j.Hi >= .8].H < .8).mean(), j.H.corr(j.Hi)))
A = pd.DataFrame(rows, columns=['tk', 'stock LOW share', 'stock LOW | QQQ LOW', 'stock LOW | QQQ HIGH', 'corr H'])
print('\nbar-level: is the stock quiet when QQQ is quiet? (last 8 sessions)'); print(A.round(2).to_string(index=False))
# channel breaks, held 1 ATR before -1 ATR, split by index and stock entropy
br = []
for s in stocks:
    d = B[s]; j = d.join(IDX[['H']].rename(columns={'H': 'Hi'}), how='left'); prev = 0
    for ii in range(len(d)):
        side = 1 if d.close.iloc[ii] > d.chH.iloc[ii] else (-1 if d.close.iloc[ii] < d.chL.iloc[ii] else 0)
        fresh = side != 0 and side != prev; prev = side
        if not fresh or d.index[ii].normalize() < days[0]: continue
        ep, a, day = d.close.iloc[ii], d.atr.iloc[ii], d.index[ii].normalize(); res = None
        for k in range(ii + 1, min(ii + 40, len(d))):
            if d.index[k].normalize() != day: break
            fav = (d.high.iloc[k] - ep) if side == 1 else (ep - d.low.iloc[k]); adv = (ep - d.low.iloc[k]) if side == 1 else (d.high.iloc[k] - ep)
            if adv >= a: res = 0; break
            if fav >= a: res = 1; break
        br.append((s, day, side, res, d.H.iloc[ii], j.Hi.iloc[ii]))
R = pd.DataFrame(br, columns=['tk', 'day', 'side', 'held', 'Hs', 'Hi']).dropna()
R['S'] = np.where(R.Hs < .8, 'stock LOW', 'stock HIGH'); R['I'] = np.where(R.Hi < .8, 'QQQ LOW', 'QQQ HIGH')
print(f"\nstock channel breaks, last 8 sessions, 20 names: {len(R)} resolved, held {R.held.mean():.0%}")
print(R.pivot_table(index='I', columns='S', values='held', aggfunc=['mean', 'count']).round(2).to_string())
print('\nby day: QQQ quiet share | stock breaks held')
for d in days:
    x = R[R.day == d]; print(f"  {d:%a %b %d}  QQQ {Q.loc[f'{d:%a %d}', 'QQQ']:4.0%} | {len(x):3d} breaks held {x.held.mean():.0%} (when stock LOW {x[x.Hs < .8].held.mean():.0%} n {int((x.Hs < .8).sum())})")
