"""797: real aggressor delta (Rey's MNQ TBBO) on NQ vector flips. Declared in IDEOLOGY.md before results.
usage: python3 report_797_real_delta_flips.py <mnq_orderflow_1min.parquet> [--proxy-dry]
--proxy-dry builds a fake 'real' delta from the 5m close-location proxy (code check only, not a result)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/fartpie/xs'); from vector_pine import run_state_machine
PATH = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else '/mnt/user-data/uploads/fartpie/mnq_orderflow_1min.parquet'
DRY = '--proxy-dry' in sys.argv
COST = 1.0

b = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet').sort_values('dt').drop_duplicates('dt').set_index('dt')
_sc = (b.sym != b.sym.shift()).to_numpy(copy=True); _sc[0] = False
_gap = np.where(_sc, b.open.values - b.close.shift().values, 0.0)
_adj = np.cumsum(_gap[::-1])[::-1] - _gap      # sum of gaps at rolls AFTER each bar
for _c in ('open', 'high', 'low', 'close'): b[_c] = b[_c] + _adj
print(f'back-adjusted {int(_sc.sum())} rolls; last-5 gaps', np.round(_gap[_sc][-5:], 1))
b = b[['open', 'high', 'low', 'close', 'volume']].astype(float)
rng = (b.high - b.low).replace(0, np.nan); b['pdelta'] = (b.volume * (2 * b.close - b.high - b.low) / rng).fillna(0)

# ---- order flow -> 5m true delta, with the sign gate
if DRY:
    w = (b.index >= '2024-12-18') & (b.index < '2025-11-19'); d5 = b.pdelta[w].copy(); v5 = b.volume[w].copy(); sign_used = 'proxy-dry'
    print('DRY RUN: delta = close-location proxy (code check only)')
else:
    OF = pd.read_parquet(PATH)
    tcol = 'datetime' if 'datetime' in OF.columns else OF.columns[0]
    ts = pd.to_datetime(OF[tcol], utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    OF = OF.assign(dt=ts).drop_duplicates('dt').set_index('dt').sort_index()
    print('order-flow file:', PATH, '| rows', len(OF), '| cols', list(OF.columns), '|', OF.index.min(), '->', OF.index.max())
    raw = OF['signed_vol'] if 'signed_vol' in OF.columns else OF['buy_vol'] - OF['sell_vol']
    vol = OF['buy_vol'] + OF['sell_vol'] if {'buy_vol', 'sell_vol'} <= set(OF.columns) else raw.abs()
    k = raw.index.floor('5min'); r5 = raw.groupby(k).sum(); v5r = vol.groupby(k).sum()
    j = r5.index.intersection(b.index); chg = (b.close - b.open).loc[j]
    rc = np.corrcoef(r5.loc[j], chg)[0, 1]
    print(f'SIGN GATE: corr(raw signed_vol 5m, NQ 5m close-open) = {rc:+.2f} over {len(j)} bars')
    if abs(rc) < 0.3: sys.exit('sign gate failed: |r| < 0.3, tape does not line up with price - stop')
    sgn = 1 if rc > 0 else -1; sign_used = 'raw' if sgn == 1 else 'NEGATED (file labels swapped)'
    d5 = sgn * r5.loc[j]; v5 = v5r.loc[j]
    print(f'using {sign_used}: corr(true delta, price change) = {np.corrcoef(d5, chg)[0, 1]:+.2f}; proxy vs true delta corr {np.corrcoef(b.pdelta.loc[j], d5)[0, 1]:+.2f}')
T0, T1 = d5.index.min(), d5.index.max()
b['td'] = d5.reindex(b.index); b['tv'] = v5.reindex(b.index); b['has'] = b.td.notna()
b['td'] = b.td.fillna(0)

# Globex-session CVD (reset 18:00) and its 20-bar EMA on 5m
gs = (b.index - pd.Timedelta(hours=18)).normalize()
b['cvd'] = b.groupby(gs).td.cumsum(); b['cvd_e'] = b.groupby(gs).cvd.transform(lambda s: s.ewm(span=20, adjust=False).mean())

def flips(tf):
    g = b.resample(tf, label='right', closed='left').agg(dict(open='first', high='max', low='min', close='last', volume='sum')).dropna()
    regs, lev, atr, fl = run_state_machine(g)
    L = {'60min': 12, '30min': 6, '15min': 3}[tf]
    t5 = b.index.values; cd = np.r_[0, np.cumsum(b.td.values)]; cp = np.r_[0, np.cumsum(b.pdelta.values)]; cv = np.r_[0, np.cumsum(b.volume.values)]; ch = np.r_[0, np.cumsum(b.has.values)]
    end = g.index; tfd = pd.Timedelta(tf)
    # per-bar true delta for EXT z
    gd = b.td.resample(tf, label='right', closed='left').sum().reindex(end)
    sd = gd.rolling(100, min_periods=50).std().shift(1)
    rows = []; fi = dict(fl)
    for i, s in fl:
        te = end[i]
        if not (T0 + 7 * tfd <= te <= T1): continue
        mins = te.hour * 60 + te.minute
        if not (575 <= mins <= 930): continue
        e = np.searchsorted(t5, np.datetime64(te), 'left')   # first 5m bar starting at the flip close = index of bar AFTER flip window
        a1 = e - L; a0 = e - 7 * L
        if a0 < 0: continue
        cov_flip = (ch[e] - ch[a1]) / L; cov_pre = (ch[a1] - ch[a0]) / (6 * L)
        if cov_flip < .8 or cov_pre < .8: continue
        dflip = cd[e] - cd[a1]; dpre = cd[a1] - cd[a0]; vflip = cv[e] - cv[a1]; ppre = cp[a1] - cp[a0]
        ec = e - 1  # last 5m bar of the flip bar
        cvd_ok = np.sign(b.cvd.values[ec] - b.cvd_e.values[ec]) == s
        z = s * dflip / sd.iloc[i] if np.isfinite(sd.iloc[i]) and sd.iloc[i] > 0 else np.nan
        # exits: next flip back on the same TF; EOD = first bar close >= 16:00 same day, if earlier
        nxt = [k for k in fi if k > i]; xi = min(nxt) if nxt else None
        entry = g.close.iloc[i]
        if xi is None: continue
        vx = s * (g.close.iloc[xi] - entry) - COST
        day = te.normalize(); eod_t = day + pd.Timedelta(hours=16)
        if end[xi] <= eod_t: eodp = vx
        else:
            k = np.searchsorted(end.values, np.datetime64(eod_t), 'left'); k = min(k, len(end) - 1)
            eodp = s * (g.close.iloc[k] - entry) - COST
        rows.append(dict(t=te, s=s, VX=vx, EOD=eodp, ABSORB=np.sign(dpre) == -s, DLT=np.sign(dflip) == s, str_=s * dflip / max(vflip, 1),
                         EXT=bool(z >= 1) if np.isfinite(z) else False, CVD=bool(cvd_ok), PABSORB=np.sign(ppre) == -s))
    return pd.DataFrame(rows)

def welch(a, c):
    return np.nan if len(a) < 5 or len(c) < 5 else (a.mean() - c.mean()) / np.sqrt(a.var(ddof=1) / len(a) + c.var(ddof=1) / len(c))

pd.set_option('display.width', 220)
print(f'tape window {T0} -> {T1} | sign: {sign_used}')
ALL = {}
for tf in ('60min', '30min', '15min'):
    D = flips(tf)
    if D.empty: print(tf, 'no flips'); continue
    mid = D.t.sort_values().iloc[len(D) // 2]; D['half'] = np.where(D.t < mid, 1, 2)
    D['STRONG'] = D.str_ >= D[D.half == 1].str_.quantile(2 / 3); ALL[tf] = D
    for ex in ('VX', 'EOD'):
        print(f'\n=== {tf} flips, exit {ex}: n {len(D)} (H1 {sum(D.half==1)} / H2 {sum(D.half==2)}), all {D[ex].mean():+.1f} pts | H1 {D[D.half==1][ex].mean():+.1f} | H2 {D[D.half==2][ex].mean():+.1f}')
        for f in ('ABSORB', 'PABSORB', 'DLT', 'STRONG', 'EXT', 'CVD'):
            cells = []
            for h in (1, 2):
                x = D[D.half == h]; tr, fa = x[x[f]][ex], x[~x[f]][ex]
                cells.append(f'H{h} T {tr.mean():+7.1f} (n{len(tr):3d}) F {fa.mean():+7.1f} (n{len(fa):3d})')
            tr, fa = D[D[f]][ex], D[~D[f]][ex]
            same = all((D[(D.half == h) & D[f]][ex].mean() - D[(D.half == h) & ~D[f]][ex].mean()) > 0 for h in (1, 2))
            t = welch(tr, fa); flag = 'PASS' if (same and t >= 2 and len(tr) >= 15) else ''
            print(f'  {f:7s} ' + ' | '.join(cells) + f' | pooled T-F {tr.mean() - fa.mean():+6.1f} t{t:+5.1f} {flag}')
    agree = (D.ABSORB == D.PABSORB).mean(); print(f'  ABSORB real vs proxy agree on {agree:.0%} of {tf} flips')
pd.concat({k: v for k, v in ALL.items()}).to_pickle('/home/claude/data772/t797.pkl')
