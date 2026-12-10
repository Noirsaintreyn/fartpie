"""Report 687 (declared in IDEOLOGY.md 687): inside STRONG pushes (vol-model z), which tells separate flips that run from pushes that reverse."""
import sys, glob, os, numpy as np, pandas as pd, warnings, statsmodels.api as sm, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'; MAIN = '/home/claude/wt_main/live_data/'
ERAS = (('17-18', lambda y: y <= 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))
TELLS = (('RVOL', +1), ('GAPSHARE', +1), ('CLOSELOC', +1), ('VOLSURP', -1))

def rth15(tk):
    q = pd.read_parquet(f'{MAIN}qr_bars/{tk}_15m.parquet'); q.index = pd.to_datetime(q.datetime).dt.tz_localize('UTC').dt.tz_convert('America/New_York').dt.tz_localize(None)
    m = q.index.hour * 60 + q.index.minute; q = q[(m >= 570) & (m < 960) & (q.index.dayofweek < 5)]; return q[~q.index.duplicated()].sort_index()[['open', 'high', 'low', 'close', 'volume']]
# ---- 685 ATRP vol model (fit 2019-21 on 15m RV)
rows = []
for tk in ['AAPL', 'AMD', 'MSFT', 'NVDA', 'QQQ']:
    q = rth15(tk); g = q.groupby(q.index.normalize()); D = pd.DataFrame(dict(o=g.open.first(), h=g.high.max(), l=g.low.min(), c=g.close.last(), n=g.close.size())); D = D[D.n >= 20]
    ri = g.apply(lambda x: float(np.sum(np.diff(np.log(np.r_[x.open.values[0], x.close.values])) ** 2))).reindex(D.index); RV = ri + np.log(D.o / D.c.shift()).fillna(0) ** 2
    tr = np.maximum(D.h - D.l, np.maximum((D.h - D.c.shift()).abs(), (D.l - D.c.shift()).abs())); atrp = np.log(tr.ewm(alpha=1 / 14, adjust=False).mean() / D.c)
    rows.append(pd.DataFrame(dict(x=atrp, y1=np.log(np.sqrt(RV.shift(-1) * 252)), y5=np.log(np.sqrt(RV[::-1].rolling(5).sum()[::-1].shift(-1) * 252 / 5))), index=D.index))
X = pd.concat(rows).replace([np.inf, -np.inf], np.nan).dropna(); X = X[(X.index.year >= 2019) & (X.index.year <= 2021)]
CO = {h: np.polyfit(X.x, X[f'y{h}'], 1) for h in (1, 5)}
def sig(atrp_log, h): b, a = CO[h]; return np.exp(a + b * np.asarray(atrp_log)) * np.sqrt(h / 252)
def atrp_log(o, h, l, c):
    pc = np.r_[np.nan, c[:-1]]; tr = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)
    return np.log(pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().values / c)
RAW = pd.read_pickle(SP + 'daily660.pkl')
def clean(q):
    q = q.dropna(subset=['open', 'high', 'low', 'close']).copy(); q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index); return q
SPY = clean(RAW['SPY']); spy_reg = pd.Series(np.asarray(run_state_machine(SPY[['open', 'high', 'low', 'close']].assign(datetime=SPY.index))[0]) == 1, index=SPY.index).astype(float)

def cl(z, ind, grp):
    ok = ind.notna(); z, ind = z[ok], ind[ok]
    if (ind == 1).sum() < 15 or (ind == 0).sum() < 15: return np.nan, np.nan
    m = sm.OLS(z.R.values, sm.add_constant(ind.values.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z[grp])[0]}); return m.params[1], m.tvalues[1]
def analyse(Z, lab, grp, split=True):
    tr = Z.y.between(2019, 2021) if split else Z.y == Z.y.min()
    cut = Z[tr].PUSH_Z.quantile(2 / 3); Z['STRONG'] = (Z.PUSH_Z >= cut).astype(float); S = Z[Z.STRONG == 1].copy(); St = S[tr.reindex(S.index)]
    for f, sgn in TELLS:
        c = St[f].quantile([1 / 3, 2 / 3]).values; S[f + '_g'] = np.where(S[f] >= c[1], 1.0, np.where(S[f] <= c[0], 0.0, np.nan))
    S['MKT_g'] = S.MKT
    S['GOOD'] = (S.RVOL_g == 1).astype(int) + (S.GAPSHARE_g == 1).astype(int) + (S.CLOSELOC_g == 1).astype(int) + (S.VOLSURP_g == 0).astype(int) + (S.MKT == 1).astype(int)
    S['COMP'] = np.where(S.GOOD >= 3, 1.0, np.where(S.GOOD <= 1, 0.0, np.nan))
    d = cl(Z, Z.STRONG, grp)
    print(f"\n{lab}: {len(Z)} flips; STRONG = PUSH_Z >= {cut:.2f} sigma ({len(S)} flips): mean R {S.R.mean():+.2f}, losing {np.mean(S.net <= 0):.0%} vs rest {Z[Z.STRONG == 0].R.mean():+.2f}, losing {np.mean(Z[Z.STRONG == 0].net <= 0):.0%} | strong minus rest {d[0]:+.2f} [t {d[1]:+.1f}]")
    out = {}
    for f, sgn in TELLS + (('MKT', +1), ('COMP', +1)):
        col = f + '_g' if f in dict(TELLS) else ('MKT_g' if f == 'MKT' else 'COMP')
        a1, a0 = S[S[col] == 1], S[S[col] == 0]; dd = cl(S, S[col], grp)
        hyp = (f"{'top' if sgn > 0 else 'top (bad)'} vs bottom" if f in dict(TELLS) else ('SPY bull vs not' if f == 'MKT' else 'score>=3 vs <=1'))
        line = f"  {f:9s} ({hyp}): {a1.R.mean():+.2f}R lose {np.mean(a1.net <= 0):.0%} (n {len(a1)}) vs {a0.R.mean():+.2f}R lose {np.mean(a0.net <= 0):.0%} (n {len(a0)}) | diff {dd[0]:+.2f} [t {dd[1]:+.1f}]"
        if split:
            trs = S.y.between(2019, 2021); x, yv = cl(S[trs], S[trs][col], grp), cl(S[~trs], S[~trs][col], grp); er = [cl(S[g(S.y)], S[g(S.y)][col], grp)[0] for _, g in ERAS]
            line += f" | train {x[0]:+.2f} [t {x[1]:+.1f}] | test {yv[0]:+.2f} [t {yv[1]:+.1f}] | eras " + ' '.join(f'{e:+.2f}' for e in er)
            out[f] = (x, yv, er, sgn)
        else:
            line += ' | by year ' + ' '.join(f"{y} {cl(S[S.y == y], S[S.y == y][col], grp)[0]:+.2f}" for y in sorted(S.y.unique())); out[f] = (dd, sgn)
        print(line)
    print('  composite GOOD score: ' + ' | '.join(f"{k}: {S[S.GOOD == k].R.mean():+.2f}R lose {np.mean(S[S.GOOD == k].net <= 0):.0%} n {int((S.GOOD == k).sum())}" for k in range(6) if (S.GOOD == k).sum()))
    return out

# ================================================================ A: daily
D = pd.read_pickle(SP + 'e677d.pkl'); feats = []
for tk, z in D.groupby('tk'):
    q = clean(RAW[tk]); o, h, l, c, v = (q[k].values.astype(float) for k in ('open', 'high', 'low', 'close', 'volume')); s5 = sig(atrp_log(o, h, l, c), 5); pos = {d: k for k, d in enumerate(q.index)}
    for k, t in z.t.items():
        i = pos.get(t)
        if i is None or i < 70: continue
        push = np.log(c[i] / c[i - 5]); w = slice(i - 4, i + 1); prv = v[i - 64:i - 4]
        feats.append(dict(k=k, PUSH_Z=push / s5[i - 5], RVOL=v[w].sum() / (prv.sum() / 12) if prv.sum() > 0 else np.nan,
                          GAPSHARE=np.sum(np.log(o[w] / c[i - 5:i])) / push if push > 0 else np.nan, CLOSELOC=(c[i] - l[i]) / (h[i] - l[i]) if h[i] > l[i] else np.nan,
                          VOLSURP=np.sqrt(np.sum(np.log(c[w] / c[i - 5:i]) ** 2)) / s5[i - 5], MKT=spy_reg.asof(t)))
A = D.join(pd.DataFrame(feats).set_index('k'), how='inner').replace([np.inf, -np.inf], np.nan).dropna(subset=['PUSH_Z'])
rA = analyse(A, 'A daily bull flips (677 set)', 'mon')

# ================================================================ intraday flips with tells
def intraday(q, tk, n, cost):
    q = q[~q.index.duplicated()].sort_index(); o, h, l, c, v = (q[k].values.astype(float) for k in ('open', 'high', 'low', 'close', 'volume')); day = q.index.normalize()
    g = q.groupby(day); Dd = pd.DataFrame(dict(o=g.open.first(), h=g.high.max(), l=g.low.min(), c=g.close.last(), v=g.volume.sum()))
    s1 = pd.Series(sig(atrp_log(Dd.o.values, Dd.h.values, Dd.l.values, Dd.c.values), 1), index=Dd.index).shift(1); vavg = Dd.v.rolling(20).mean().shift(1) * n / g.size().rolling(20).mean().shift(1)
    first = np.r_[True, day[1:] != day[:-1]]; pc = np.r_[np.nan, c[:-1]]
    reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg, atr = np.asarray(reg), np.asarray(atr); rows = []
    for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
        if i < 400 or not atr[i] > 0: continue
        x = next((j for j in range(i + 1, len(c)) if reg[j] != 1), None)
        if x is None: continue
        d0 = day[i]; sd = s1.get(d0, np.nan); va = vavg.get(d0, np.nan)
        if not (sd == sd and va == va and va > 0): continue
        w = slice(i - n + 1, i + 1); push = np.log(c[i] / c[i - n]); net = c[x] / c[i] - 1 - 2 * cost
        gaps = np.sum(np.log(o[w][first[w]] / pc[w][first[w]]))
        rows.append(dict(tk=tk, t=q.index[i], day=d0, y=q.index[i].year, R=float(np.clip(net / (atr[i] / c[i]), -30, 60)), net=net, PUSH_Z=push / sd, RVOL=v[w].sum() / va,
                         GAPSHARE=gaps / push if push > 0 else np.nan, CLOSELOC=(c[i] - l[i]) / (h[i] - l[i]) if h[i] > l[i] else np.nan,
                         VOLSURP=np.sqrt(np.sum(np.diff(np.log(c[i - n:i + 1])) ** 2)) / sd, MKT=spy_reg.asof(d0 - pd.Timedelta('1D'))))
    return rows
B = pd.DataFrame(sum((intraday(rth15(tk), tk, 26, 0.0003) for tk in ['AAPL', 'AMD', 'MSFT', 'NVDA', 'QQQ']), [])).replace([np.inf, -np.inf], np.nan)
rB = analyse(B, 'B 15m bull flips, AAPL AMD MSFT NVDA QQQ 2018-2026', 'day')
NM = sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{MAIN}opt_feat_seed/*.csv'))
Y = yf.download(NM, period='729d', interval='1h', prepost=False, group_by='ticker', progress=False, auto_adjust=False, threads=True); rows = []
for tk in NM:
    try:
        q = (Y[tk] if isinstance(Y.columns, pd.MultiIndex) else Y).dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]
        q.index = q.index.tz_convert('America/New_York').tz_localize(None); m = q.index.hour * 60 + q.index.minute; q = q[(m >= 570) & (m < 960)]
    except Exception: continue
    if len(q) > 800: rows += intraday(q, tk, 7, 0.0003)
C = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
rC = analyse(C, f'C 1h bull flips, {C.tk.nunique()} names, 2024-26', 'day', split=False)
print('\nPASS per tell (A rule + B/C same sign):')
for f in [t[0] for t in TELLS] + ['MKT', 'COMP']:
    (x, yv, er, sgn) = rA[f]; s = sgn
    okA = x[0] * s > 0 and yv[0] * s > 0 and abs(yv[1]) >= 3 and sum(e * s > 0 for e in er if e == e) >= 3
    okB = rB[f][1][0] * s > 0; okC = rC[f][0][0] * s > 0
    print(f"  {f}: A {okA} (test {yv[0]:+.2f} t {yv[1]:+.1f}) | B same sign {okB} | C same sign {okC} -> PASS {okA and okB and okC}")
for nm, Z in (('e687a', A), ('e687b', B), ('e687c', C)): Z.to_pickle(SP + nm + '.pkl')
