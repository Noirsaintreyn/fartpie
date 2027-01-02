"""Dec 22 2026 (Rey: "replace the neg gamma flips and add this small caps and large cap signals"): EXPECTED-MOVE model for vector bull flips
(research 828 / 833). One ridge model per book x timeframe predicts log(1 + run), run = highest high after the flip bar up to the bar that ends
the bull state / flip close - 1. Inputs: the stock's daily set at the PRIOR close (ATR14 %, daily RV day / 5d / 22d, log distance to SMA 20 / 50 / 200,
5d / 20d return, log price, log 20d $volume) + the flip bar (range / ATR14 on that timeframe, volume vs the median of its prior 20 bars, hour,
(close - vector level) / ATR). Rolling: refit nightly on flips that EXITED in the last 12 months. TOP = the forecast is in the top fifth of the last
12 months' flips (these post to the expected-move channel, the old neg-gamma channel); TOP40 = top two fifths (the sub-$5 daily grade point).
Research (out of sample, 834): large-cap book flips top fifth ran a median 3.0% vs 0.9% (bottom fifth), +2% in 60% vs 29%; sub-$5 4h top fifth
19.9% vs 3.8%, +30% in 41% vs 15%, +100% in 16% vs 1%; 1h 9.5% vs 1.9%. Read-only: nothing here places an order."""
import json, os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, 'xs'))
from vector_pine import run_state_machine
LIVE = os.getenv('LIVE_DIR', os.path.join(HERE, 'live')); MF = os.path.join(LIVE, 'expmove_models.json')
DFEAT = ['ATRP', 'RVd', 'RVw', 'RVm', 'D20', 'D50', 'D200', 'R5', 'R20', 'LPX', 'LDV']; BFEAT = ['FRNG', 'FVOL', 'HOUR', 'DIST']
FEAT = DFEAT + BFEAT; LOGF = {'ATRP', 'RVd', 'RVw', 'RVm', 'FRNG', 'FVOL'}


def daily_feats(z):
    """z: daily OHLCV (lowercase, DatetimeIndex). -> features known at each day's close"""
    c, h, l, v = z.close, z.high, z.low, z.volume.astype(float); pc = c.shift()
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1); atr = tr.ewm(alpha=1 / 14, adjust=False).mean(); r2 = np.log(c / pc) ** 2
    return pd.DataFrame(dict(ATRP=atr / c, RVd=r2, RVw=r2.rolling(5).mean(), RVm=r2.rolling(22).mean(), D20=np.log(c / c.rolling(20).mean()), D50=np.log(c / c.rolling(50).mean()),
                             D200=np.log(c / c.rolling(200).mean()), R5=np.log(c / c.shift(5)), R20=np.log(c / c.shift(20)), LPX=np.log(c), LDV=np.log((c * v).rolling(20).median()),
                             DV=(c * v).rolling(20).median()), index=z.index)


def resample(b15, tf, session='rth'):
    """15m (or 1h) bars (DatetimeIndex ET, bar start) -> bars for tf, indexed by bar start.
    session 'rth' (sub-$5, as cross_watch): 09:30-16:00, 1h on 09:30 bins, 4h = 09:30-13:30 / 13:30-16:00.
    session 'pre' (large caps, as live_screener SESSION 'pre'): 04:00-16:00, 1h bins per day on :30 (live_screener.resample_1h)."""
    t0 = pd.Timestamp('04:00' if session == 'pre' else '09:30').time()
    b = b15[(b15.index.time >= t0) & (b15.index.time < pd.Timestamp('16:00').time()) & (b15.index.dayofweek < 5)]
    if session == 'pre': b = b[b.volume > 0]
    if tf == '15m': return b
    if tf == '1h':
        g = b.groupby([b.index.normalize(), pd.Grouper(freq='1h', origin='start_day', offset='9h30min')])
        r = g.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum')).dropna(subset=['close'])
        r.index = r.index.get_level_values(1); return r
    key = b.index.normalize() + pd.to_timedelta(np.where(b.index.time < pd.Timestamp('13:30').time(), 9.5, 13.5), unit='h')
    return b.groupby(key).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum'))


SESSION = {'lc': 'pre', 'sc': 'rth'}


def _bar_feats(q):
    reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q))))
    reg, lv, atr = np.asarray(reg), np.asarray(lv, float), np.asarray(atr, float); c, v = q.close.values, q.volume.values.astype(float)
    pc = np.r_[np.nan, c[:-1]]; tr = np.nanmax(np.c_[q.high - q.low, np.abs(q.high - pc), np.abs(q.low - pc)], axis=1); iatr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().values
    vm = pd.Series(v).rolling(20).median().shift(1).values
    B = pd.DataFrame(dict(FRNG=(q.high.values - q.low.values) / np.where(iatr > 0, iatr, np.nan), FVOL=v / np.where(vm > 0, vm, np.nan),
                          HOUR=q.index.hour + q.index.minute / 60, DIST=(c - lv) / np.where(atr > 0, atr, np.nan)), index=q.index)
    h, l = q.high.values.astype(float), q.low.values.astype(float)
    B['IATR'] = iatr; B['C'] = c
    S = np.nan_to_num(np.clip(np.c_[(c - pc) / iatr, (h - l) / iatr, np.log((v + 1) / (np.nan_to_num(vm) + 1)), (c - lv) / atr, reg.astype(float)], -20, 20)).astype(np.float32)
    return reg, B, S


SEQ = 32; SCOLS = [f'S{k}' for k in range(SEQ * 5)]                    # pre-flip sequence for the NN + BiLSTM (expmove_nn.py), 32 bars x 5 channels, flattened
def seq_at(S, i):
    return S[i - SEQ + 1:i + 1] if i >= SEQ - 1 else None


def flips(bars, DF, max_px=None, min_dv=None, seq=False):
    """bars: one timeframe's bars for one name; DF: daily_feats of that name. -> DataFrame of bull flips that have exited: t, exit, px, run + FEAT (+ SCOLS if seq)"""
    if len(bars) < 80: return pd.DataFrame()
    reg, B, S = _bar_feats(bars); c, h = bars.close.values, bars.high.values; rows = []; dfi = DF.index
    for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
        if i < 60 or (max_px and c[i] >= max_px): continue
        nx = np.where(reg[i + 1:] != 1)[0]
        if not len(nx): continue
        j = i + 1 + nx[0]; k = dfi.searchsorted(bars.index[i].normalize(), 'left') - 1         # prior close
        if k < 0: continue
        d = DF.iloc[k]
        if min_dv and not (d.DV >= min_dv): continue
        rows.append(dict(t=bars.index[i], exit=bars.index[j], px=c[i], run=h[i + 1:j + 1].max() / c[i] - 1, **d[DFEAT].to_dict(), **B.iloc[i].to_dict(),
                         **(dict(zip(SCOLS, S[i - SEQ + 1:i + 1].ravel().tolist())) if seq else {})))
    return pd.DataFrame(rows)


def _X(F):
    X = F[FEAT].astype(float).copy()
    for f in LOGF: X[f] = np.log(X[f].clip(lower=1e-8))
    return X.replace([np.inf, -np.inf], np.nan)


def fit(R, asof, months=12, minn=150):
    asof = pd.Timestamp(asof); lo = asof - pd.DateOffset(months=months); X = _X(R); y = np.log1p(R.run)
    tr = (R.exit < asof) & (R.t >= lo) & X.notna().all(axis=1) & y.notna()
    if tr.sum() < minn: return None
    A = X[tr].values; mu, sd = A.mean(0), A.std(0); sd[sd == 0] = 1; Az = np.c_[np.ones(len(A)), (A - mu) / sd]
    beta = np.linalg.solve(Az.T @ Az + np.eye(Az.shape[1]), Az.T @ y[tr].values); P = Az @ beta
    return dict(asof=f"{asof:%Y-%m-%d}", n=int(tr.sum()), mu=mu.tolist(), sd=sd.tolist(), beta=beta.tolist(), cut80=float(np.quantile(P, .8)), cut60=float(np.quantile(P, .6)))


def predict(m, x):
    """x: dict / Series with FEAT -> (run forecast, top fifth, top two fifths) or None"""
    X = _X(pd.DataFrame([x]))
    if X.isna().any(axis=None) or not m: return None
    p = float(np.r_[1.0, (X.values[0] - np.array(m['mu'])) / np.array(m['sd'])] @ np.array(m['beta']))
    return dict(run=float(np.expm1(p)), top=bool(p >= m['cut80']), top40=bool(p >= m['cut60']), cut_run=float(np.expm1(m['cut80'])), n=m['n'])


# ---------------------------------------------------------------- live: nightly build + scoring at the flip bar + the channel
LEDGER = os.path.join(LIVE, 'expmove_ledger.parquet'); SEED = os.path.join(HERE, 'live_data', 'expmove_seed.parquet'); POSTED = os.path.join(LIVE, 'expmove_posted.json')
STATS = {('lc', '15m'): 'large-cap 15m/1h flips in the top fifth ran a median 3.0% vs 0.9% (bottom fifth); 60% reached +2% vs 29% (book flips 2019-26, 834)',
         ('lc', '1h'): 'large-cap 15m/1h flips in the top fifth ran a median 3.0% vs 0.9% (bottom fifth); 60% reached +2% vs 29% (book flips 2019-26, 834)',
         ('sc', '1h'): 'sub-$5 1h flips in the top fifth ran a median 9.5% vs 1.9%; +30% in 23% vs 3% (2024-26, 833)',
         ('sc', '4h'): 'sub-$5 4h flips in the top fifth ran a median 19.9% vs 3.8%; +30% in 41% vs 15%, +100% in 16% vs 1% (2024-26, 833)',
         ('sc', 'D'): 'sub-$5 daily flips in the top fifth: +100% in 22-23% vs 3-4% unflagged in the ATR top third (2022-26, 831)'}
def log(*a): print(pd.Timestamp.now(tz='America/New_York').strftime('%H:%M:%S ET'), 'expmove', *a, flush=True)
def _now(): return pd.Timestamp.now(tz='America/New_York').tz_localize(None)


def load():
    try: return json.load(open(MF))
    except Exception: return {}


def _yahoo(names, period, interval, chunk=40):
    """{tk: OHLCV with an ET-naive DatetimeIndex (bar start)}"""
    import yfinance as yf; out = {}; names = list(names)
    for k in range(0, len(names), chunk):
        ch = names[k:k + chunk]
        try: X = yf.download(ch, period=period, interval=interval, group_by='ticker', progress=False, auto_adjust=False, threads=False, prepost=False)
        except Exception as e: log('yahoo error', str(e)[:80]); continue
        for tk in ch:
            try:
                x = (X[tk] if isinstance(X.columns, pd.MultiIndex) else X).dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]
                if getattr(x.index, 'tz', None) is not None: x.index = x.index.tz_convert('America/New_York').tz_localize(None)
                if len(x): out[tk] = x[~x.index.duplicated()].sort_index()
            except Exception: pass
        time.sleep(1)
    return out


def _disk15(tk):
    """the large-cap screener's stored 15m bars (UTC 'datetime' column) -> ET-naive index"""
    x = pd.read_parquet(os.path.join(LIVE, f'{tk}_15m.parquet')); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    return x.drop_duplicates('datetime', keep='last').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]


def _daily_ok(z):
    """drop a session still trading (Yahoo's daily row for today before ~16:30)"""
    n = _now()
    if z is None or not len(z): return z
    z = z.copy(); z.index = pd.DatetimeIndex(z.index).normalize()
    return z[z.index < n.normalize()] if n.hour * 60 + n.minute < 16 * 60 + 30 else z


def _extras(z):
    try: return daily_extras(z)
    except Exception: return {}


def build(D_sc=None, quick=False):
    """Nightly (and at start-up when the models are stale). Large caps: every name with 15m bars on disk (the screener's universe over time), premarket+RTH.
    Sub-$5: names priced < $5 with 20d median $vol >= $500k (daily_small universe), Yahoo 60m bars of the last 60 days. New exited flips join the ledger
    (seeded with the research flips, live_data/expmove_seed.parquet); each book x timeframe is refit on flips that exited in the last 12 months."""
    import glob; t0 = time.time(); asof = _now(); out = dict(built=f"{asof:%Y-%m-%d %H:%M}", models={}, daily={}); new = []
    lc = sorted({os.path.basename(f).split('_15m')[0] for f in glob.glob(os.path.join(LIVE, '*_15m.parquet'))} - {'QQQ', 'SPY'})
    try:
        import daily_small as DS
        DL = DS.get_daily(lc) if lc else {}
    except Exception as e: log('lc daily error', str(e)[:80]); DL = {}
    if not quick:                                                          # Dec 24 2026: a year of 60m bars behind the screener's 15m files for the weak-flip check's 4h regime
        try:
            H1 = _yahoo(lc, '1y', '60m')
            if H1: pd.to_pickle(H1, LC60 + '.tmp'); os.replace(LC60 + '.tmp', LC60)
        except Exception as e: log('lc60 save', str(e)[:60])
    for tk in lc:
        try:
            z = _daily_ok(DL.get(tk))
            if z is None or len(z) < 220: continue
            DF = daily_feats(z); r = DF.iloc[-1]
            if r[DFEAT].notna().all(): out['daily'][f"lc|{tk}"] = {k: float(r[k]) for k in DFEAT + ['DV']} | {'d': f"{DF.index[-1]:%Y-%m-%d}"} | _extras(z)
            if quick: continue
            b = _disk15(tk)
            for tf in ('15m', '1h'):
                f = flips(resample(b, tf, 'pre'), DF, seq=True)
                if len(f): new.append(f.assign(book='lc', tf=tf, tk=tk))
        except Exception as e: log('lc skip', tk, str(e)[:60])
    try:
        import daily_small as DS
        if D_sc is None: D_sc = DS.get_daily(DS.universe())
        sc = {}
        for tk, z in D_sc.items():
            z = _daily_ok(z)
            if z is None or len(z) < 220: continue
            DF = daily_feats(z); r = DF.iloc[-1]
            if r.LPX == r.LPX and np.exp(r.LPX) < 5.5 and r.DV >= 4e5:
                sc[tk] = DF
                if r[DFEAT].notna().all(): out['daily'][f"sc|{tk}"] = {k: float(r[k]) for k in DFEAT + ['DV']} | {'d': f"{DF.index[-1]:%Y-%m-%d}"} | _extras(z)
        if not quick:
            H = _yahoo(sorted(sc), '60d', '60m')
            try:                                                           # Dec 24 2026: a year of 60m bars for the weak-flip check's 4h regime (cross_watch holds a few weeks;
                H1 = _yahoo(sorted(sc), '1y', '60m')                           #   the state machine needs the history: 30 / 45 / 60 days agree with full history 57 / 69 / 81%)
                pd.to_pickle(H1 or H, SC60 + '.tmp'); os.replace(SC60 + '.tmp', SC60)
            except Exception as e: log('sc60 save', str(e)[:60])
            for tk, b in H.items():
                for tf in ('1h', '4h'):
                    f = flips(resample(b, tf, 'rth'), sc[tk], 5.0, 5e5)
                    if len(f): new.append(f.assign(book='sc', tf=tf, tk=tk))
    except Exception as e: log('sc build error', str(e)[:100])
    keep = ['book', 'tf', 'tk', 't', 'exit', 'px', 'run'] + FEAT + SCOLS; parts = []
    for f in (SEED, LEDGER):
        try: parts.append(pd.read_parquet(f).reindex(columns=keep))
        except Exception: pass
    if new: parts.append(pd.concat(new, ignore_index=True).reindex(columns=keep))
    L = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=keep)
    L['t'] = pd.to_datetime(L.t); L['exit'] = pd.to_datetime(L.exit)
    L = L.drop_duplicates(['book', 'tf', 'tk', 't'], keep='last'); L = L[L.exit >= pd.Series(np.where(L.book == 'lc', asof - pd.DateOffset(months=26), asof - pd.DateOffset(months=15)), index=L.index)].reset_index(drop=True)
    L[SCOLS] = L[SCOLS].astype('float32')
    os.makedirs(LIVE, exist_ok=True); L.to_parquet(LEDGER + '.tmp', index=False); os.replace(LEDGER + '.tmp', LEDGER)
    for (book, tf), g in L.groupby(['book', 'tf']):
        m = fit(g.reset_index(drop=True), asof)
        if m: out['models'][f"{book}|{tf}"] = m
        log(f"{book} {tf}: ledger {len(g):,} flips, model {'n ' + str(m['n']) + f' | top-fifth cut run +{np.expm1(m["cut80"]):.1%}' if m else 'NOT fitted'}")
    json.dump(out, open(MF + '.tmp', 'w')); os.replace(MF + '.tmp', MF)
    try:                                                                   # Dec 23 2026: the large-cap NN + BiLSTM (expmove_nn.py) trains in its own process (torch stays out of the screener)
        import subprocess
        p = subprocess.run([sys.executable, os.path.join(HERE, 'expmove_nn.py'), '--train'], capture_output=True, text=True, timeout=2400, env={**os.environ, 'LIVE_DIR': LIVE})
        out['nn'] = 'ok' if p.returncode == 0 else f"failed (exit {p.returncode}): {(p.stderr or p.stdout)[-300:]}"; log('nn train:', (p.stdout or '')[-400:].strip(), (p.stderr or '')[-300:].strip() if p.returncode else '')
    except Exception as e: out['nn'] = f'failed: {str(e)[:200]}'; log('nn train error', str(e)[:200])
    json.dump(out, open(MF + '.tmp', 'w')); os.replace(MF + '.tmp', MF)
    log(f"built {len(out['models'])} models, {len(out['daily'])} daily rows, {len(new)} new name-tf flip sets in {time.time() - t0:.0f}s")
    return out


def stale(M=None):
    M = M or load(); b = M.get('built')
    if not b or len(M.get('models', {})) < 4: return True
    b = pd.Timestamp(b); n = _now(); last_close = n.normalize() + pd.Timedelta('16h30min')
    if n < last_close: last_close -= pd.Timedelta(days=1)
    while last_close.dayofweek >= 5: last_close -= pd.Timedelta(days=1)
    return b < last_close


def score_bars(book, tf, tk, q, i=None, M=None):
    """q: bars of timeframe tf (bar-start index), i: the flip bar (default the last bar). -> dict(run, top, top40, cut_run, n, stats, t) or None"""
    M = M or load(); m = (M.get('models') or {}).get(f"{book}|{tf}"); d = (M.get('daily') or {}).get(f"{book}|{tk}")
    if not m or not d or len(q) < 30: return None
    i = len(q) - 1 if i is None else i; t = q.index[i]
    if not (pd.Timestamp(d['d']) < t.normalize() <= pd.Timestamp(d['d']) + pd.Timedelta(days=6)): return None     # daily inputs: a PRIOR, recent close
    reg, B, S = _bar_feats(q); x = {**{k: d[k] for k in DFEAT}, **B.iloc[i].to_dict()}; r = predict(m, x)
    if r: r.update(stats=STATS.get((book, tf), ''), t=str(t), book=book, tf=tf, model='ridge', close=float(B.C.iat[i]), atr_tf=float(B.IATR.iat[i]))
    if r and book == 'lc':                                                 # Dec 23 2026 (Rey): the NN + BiLSTM picks the large-cap posts (837 HYB24); the ridge is shown beside it
        try:
            import expmove_nn as NN; z = NN.score(tf, x, seq_at(S, i))
            if z:
                r.update(ridge_run=r['run'], ridge_top=r['top'], ridge_cut=r['cut_run'], run=z['run'], top=z['top'], cut_run=z['cut_run'], n=z['n'], model='NN + BiLSTM', stats=NN.STATS.get(tf, r['stats']))
                r['seq'] = seq_at(S, i).tolist()
        except Exception as e: log('nn score', tk, tf, str(e)[:80])
    if r:                                                                  # Dec 24 2026: weak-flip check (research 860), forward-logged on every scored flip
        try:
            qL = _longer(book, tf, tk, q.iloc[:i + 1]); r['weak'] = weak(book, tf, qL, len(qL) - 1, d, run=r.get('ridge_run', r['run'])); w = r['weak']; f = os.path.join(LIVE, 'expmove_weak.csv'); new = not os.path.exists(f)
            with open(f, 'a') as fh:
                if new: fh.write('scored,book,tk,tf,flip,close,run,top,n,weak,flags,unknown\n')
                fh.write(f"{_now():%Y-%m-%d %H:%M},{book},{tk},{tf},{t},{r['close']:.5g},{r['run']:.5f},{int(r['top'])},{w['n']},{int(w['weak'])},{'|'.join(w['flags'])},{'|'.join(w['unknown'])}\n")
        except Exception as e: log('weak check', tk, tf, str(e)[:80])
    if r and book == 'lc':                                                 # Dec 25 2026 (research 882): options reads, forward-logged on every large-cap scored flip
        try:
            import option_models as OM; o = OM.flags_all(tk); r['opt'] = o
            if o:
                f = os.path.join(LIVE, 'expmove_opt.csv'); new = not os.path.exists(f); b = lambda v: '' if v is None else int(v)
                with open(f, 'a') as fh:
                    if new: fh.write('scored,tk,tf,flip,close,run,top,opt_date,pc,skw,chm,skm\n')
                    fh.write(f"{_now():%Y-%m-%d %H:%M},{tk},{tf},{t},{r['close']:.5g},{r['run']:.5f},{int(r['top'])},{o['date']},{b(o['pc'])},{b(o['skw'])},{b(o['chm'])},{b(o['skm'])}\n")
        except Exception as e: log('options flags', tk, tf, str(e)[:80])
    if r and book == 'lc':
        try:
            f = os.path.join(LIVE, 'expmove_scores.csv'); new = not os.path.exists(f)
            with open(f, 'a') as fh:
                if new: fh.write('scored,tk,tf,flip,model,run,top,ridge_run,ridge_top\n')
                fh.write(f"{_now():%Y-%m-%d %H:%M},{tk},{tf},{t},{r['model']},{r['run']:.5f},{int(r['top'])},{r.get('ridge_run', r['run']):.5f},{int(r.get('ridge_top', r['top']))}\n")
        except Exception: pass
    return r


def score_latest(book, tf, tk, b15, within=3, M=None):
    """score the most recent bull-flip bar (in the last `within` bars) of tk on tf, from 15m bars (ET index); None if no recent flip / no model"""
    q = resample(b15, tf, SESSION[book])
    if len(q) < 60: return None
    reg = np.asarray(_bar_feats(q)[0]); n = len(q)
    for i in range(n - 1, max(n - 1 - within, 0), -1):
        if reg[i] == 1 and reg[i - 1] != 1:
            r = score_bars(book, tf, tk, q, i, M)
            if r: r.update(q=q.iloc[:i + 1], i=i)                        # for the NN card (in-process only)
            return r
    return None


def line(r):
    if not r: return ''
    return (f"Expected move: forecast run to the vector exit {r['run']:+.1%} " + (f"· TOP FIFTH (cut +{r['cut_run']:.1%})" if r['top'] else f"· below the top fifth (cut +{r['cut_run']:.1%})")
            + f" · model on {r['n']} flips of the last 12 months")


def caption(book, tk, tf, r, last=None, stop=None, extra='', lev=None):
    nm = {'lc': 'large cap', 'sc': 'sub-$5'}[book]; ok = lambda v: v is not None and v == v
    px = (f"Last {last:.4g}" + (f" \u00b7 vector stop {stop:.4g}" if ok(stop) else '') + (f" \u00b7 vector level {lev:.4g}" if ok(lev) else '') + ". Exit when the vector flips back bear.\n") if ok(last) else ''
    return (f"\U0001f4c8 EXPECTED MOVE \u00b7 {tk} \u00b7 {nm} {tf} vector flip\n"
            f"Forecast run to the vector exit{' (' + r['model'] + ')' if r.get('model') == 'NN + BiLSTM' else ''}: {r['run']:+.1%} (top fifth of the last 12 months: >= +{r['cut_run']:.1%}, {r['n']} flips)"
            + (f" \u00b7 ridge {r['ridge_run']:+.1%}" if r.get('ridge_run') is not None else '') + ".\n" + px
            + f"Research: {r['stats']}. The forecast ranks how far the move runs, not whether the trade makes money."
            + (f"\n{weak_line(book, tf, r)}" if weak_line(book, tf, r) else '') + (f"\n{opt_line(book, tf, r)}" if opt_line(book, tf, r) else '') + (f"\n{extra}" if extra else ''))


def chan():
    return os.getenv('EXPMOVE_CHANNEL_ID') or os.getenv('NEGGAMMA_CHANNEL_ID'), os.getenv('DISCORD_TOKEN'), os.getenv('EXPMOVE_WEBHOOK_URL') or os.getenv('NEGGAMMA_WEBHOOK_URL')


def post(text, files=(), reply_to=None):
    """post to the expected-move channel (the old neg-gamma channel). -> message id, True (webhook) or None"""
    import requests
    if os.getenv('EXPMOVE_POSTS', '0') != '1':                                  # Jan 2 2027 (Rey: "delete the big trades replace it with this"): the channel runs TIER A now (tree_live.py); EXPMOVE_POSTS=1 brings these back
        log('(expected-move posts retired: the channel runs tier A)', text.split('\n')[0]); return None
    ch, tok, hook = chan()
    if os.getenv('EXPMOVE_DRY') == '1' or not ((ch and tok) or hook): log('(not posted)', text.split('\n')[0]); return None
    files = [f for f in (files or []) if f and os.path.exists(f)]; fh = [open(f, 'rb') for f in files]
    try:
        body = {'content': text[:1990]}
        if reply_to and ch and tok and reply_to is not True: body['message_reference'] = {'message_id': str(reply_to), 'fail_if_not_exists': False}
        url, hdr = (f'https://discord.com/api/v10/channels/{ch}/messages', {'Authorization': f'Bot {tok}'}) if (ch and tok) else (hook + ('&' if '?' in hook else '?') + 'wait=true', {})
        if files: r = requests.post(url, headers=hdr, data={'payload_json': json.dumps(body)}, files={f'files[{i}]': (os.path.basename(f), h, 'image/png') for i, (f, h) in enumerate(zip(files, fh))}, timeout=60)
        else: r = requests.post(url, headers=hdr, json=body, timeout=30)
        r.raise_for_status()
        try: return r.json().get('id') or True
        except Exception: return True
    except Exception as e: log('post failed', str(e)[:120]); return None
    finally: [h.close() for h in fh]


def _posted():
    try: return json.load(open(POSTED))
    except Exception: return {}


def remember(key, mid, **kw):
    P = _posted(); P[key] = dict(mid=mid if mid is not True else None, t=f"{_now():%Y-%m-%d %H:%M}", **kw)
    P = dict(list(P.items())[-300:]); json.dump(P, open(POSTED + '.tmp', 'w')); os.replace(POSTED + '.tmp', POSTED)


def exit_post(key, text, files=()):
    """the exit of a flip this channel posted: reply under its entry post, forget it. -> True if it was ours"""
    P = _posted(); p = P.pop(key, None)
    if p is None: return False
    post(text, files, reply_to=p.get('mid')); json.dump(P, open(POSTED + '.tmp', 'w')); os.replace(POSTED + '.tmp', POSTED); return True


# ---------------------------------------------------------------- Dec 23 2026: ENTRY trigger and REAL marker on every channel post (research 842 / 846)
# ENTRY (842 C2): the first close >= flip close + 0.5 x ATR14 of the flip timeframe, vector still bull: false flips among entries fall from ~50% to ~30%,
#   mean per top-fifth trade +0.24% -> +0.34% (lc 15m), +0.91 -> +1.06% (lc 1h), +3.9 -> +5.1% (sc 1h).
# REAL (846): the first close >= flip close x (1 + 0.25 x the forecast run): only 14-16% of flips that reach it are false breaks, 38-40% end as winners.
#   Not a better entry than ENTRY (it costs what it saves); a conviction marker (add size, options).
def levels(r):
    c = r.get('close'); a = r.get('atr_tf'); run = max(r.get('run') or 0, 0)
    if not c or not a or a != a: return None
    return dict(entry=float(c + .5 * a), real=float(c * (1 + .25 * run)))


def levels_line(lv):
    return (f"ENTRY trigger: a {{tf}} close at or above {lv['entry']:.4g} (follow-through; skips most false breaks). "
            f"REAL at {lv['real']:.4g} (25% of the expected move: only ~15% of flips that get there are false). I'll reply when each one closes.") if lv else ''


def arm(key, mid, book, tf, tk, r):
    """remember a posted flip's levels so check() can reply when they close"""
    lv = levels(r)
    if not lv: return
    P = _posted(); p = P.get(key, {}); p.update(mid=(mid if mid is not True else None) if mid else p.get('mid'), book=book, tf=tf, tk=tk, flip=str(r['t']), close=r['close'], **lv, done=[])
    P[key] = p; json.dump(P, open(POSTED + '.tmp', 'w')); os.replace(POSTED + '.tmp', POSTED)


def check(book, bars):
    """bars: {tk: 15m bars (ET index)} for this book's names. Replies ENTRY / REAL when a closed bar of the flip timeframe closes through the level while the vector is
    still bull; 'not confirmed' if the vector flips back first. -> number of replies posted"""
    P = _posted(); n = 0; ch = False
    for key, p in list(P.items()):
        if p.get('book') != book or 'entry' not in p or p['tk'] not in bars or len(p.get('done', [])) >= 2: continue
        try:
            q = resample(bars[p['tk']], p['tf'], SESSION[book]); t0 = pd.Timestamp(p['flip'])
            if t0 not in q.index: continue
            i = q.index.get_loc(t0); reg = np.asarray(_bar_feats(q)[0]); last = len(q) - 1; L_ = pd.Timedelta({'15m': '15min', '1h': '60min', '4h': '240min'}[p['tf']])
            if _now() < min(q.index[-1] + L_, q.index[-1].normalize() + pd.Timedelta('16h')): last -= 1          # closed bars only
            for k in range(i + 1, last + 1):
                if reg[k] != 1:
                    if 'entry' not in p['done']: post(f"\u274c {p['tk']} {p['tf']}: the vector flipped back before the ENTRY close (false break, no trade).", reply_to=p.get('mid'))
                    p['done'] = ['entry', 'real']; ch = True; n += 1; break
                cl = float(q.close.iat[k])
                for lvl, tag, txt in (('entry', 'entry', 'ENTRY confirmed'), ('real', 'real', 'REAL: 25% of the expected move done')):
                    if tag not in p['done'] and cl >= p[lvl]:
                        post(f"\u2705 {txt} \u00b7 {p['tk']} {p['tf']} closed {cl:.4g} at {q.index[k]:%H:%M} (level {p[lvl]:.4g}, flip close {p['close']:.4g}). Exit stays the vector.", reply_to=p.get('mid'))
                        p['done'].append(tag); ch = True; n += 1
                if len(p['done']) >= 2: break
        except Exception as e: log('check', key, str(e)[:80])
    if ch: json.dump(P, open(POSTED + '.tmp', 'w')); os.replace(POSTED + '.tmp', POSTED)
    return n


# ---------------------------------------------------------------- Dec 24 2026 (Rey: "wire this"): WEAK-FLIP check on every scored flip (research 860)
# Four flags at the flip bar: (1) close below the session VWAP; (2) close below the VWAP anchored at the start of the NEXT timeframe's current vector regime
# (lc 15m -> 1h, lc 1h -> 4h, sc 1h -> 4h, sc 4h -> daily); (3) weaker than SPY since today's open (stock move since the open in daily ATRs minus SPY's
# move / the stock's ATR %, below the top fifth's 20th percentile); (4) heavy overhead supply (share of the last 60 sessions' volume-at-price above the
# close, above the top fifth's 80th percentile). Research 860: top-fifth flips with 2+ flags earned +0.20% (lc 1h), -0.04% (sc 1h), +0.7% (sc 4h) vs
# +1.21% / +7.97% / +12.5% with none; skipping them beat a stricter cutoff on lc 1h, sc 1h, sc 4h (not lc 15m: logged there, not shown).
# The VWAP side was found in the data, not declared beforehand, so every scored flip is forward-logged to live/expmove_weak.csv.
# (5) Dec 24 2026 (research 863): REACH = the forecast run / the distance up to the next timeframe's trigger (its vector level + BREAK_ATR x its ATR) when the next
# timeframe is not bull; the lowest fifth = the expected move stops short of flipping the higher timeframe (a bounce into its vector). 5 flags, 2+ = WEAK:
# kept vs a stricter cutoff lc 1h +1.34 vs +1.00% (5/7 yrs), sc 1h +6.10 vs +5.43% (4/6), sc 4h +16.2 vs +14.5% (3/5); the WEAK flips earned -0.39 / -0.33 / +2.0%.
WEAK_CUT = {('lc', '15m'): dict(rsd=.032, ovh=.871, reach=.583), ('lc', '1h'): dict(rsd=.172, ovh=.683, reach=.516), ('sc', '1h'): dict(rsd=.322, ovh=.826, reach=.532),
            ('sc', '4h'): dict(rsd=.726, ovh=.595, reach=1.81)}                     # last 12 months of the research top fifth
WEAK_TAG = {('lc', '1h'): 'top-fifth large-cap 1h flips with 2+ of these 5 flags earned -0.39% vs +1.34% for the rest (3 flags -1.06%)',
            ('sc', '1h'): 'top-fifth sub-$5 1h flips with 2+ of these 5 flags earned -0.33% vs +6.10% for the rest (3 flags -1.35%)',
            ('sc', '4h'): 'top-fifth sub-$5 4h flips with 2+ of these 5 flags earned +2.0% vs +16.2% for the rest (3 flags -9%)'}
NEXT_TF = {('lc', '15m'): ('1h', 'pre'), ('lc', '1h'): ('4h', 'rth'), ('sc', '1h'): ('4h', 'rth'), ('sc', '4h'): ('D', None)}
_TFLEN = {'15m': pd.Timedelta('15min'), '1h': pd.Timedelta('1h'), '4h': pd.Timedelta('4h')}
_SPY = {}; SC60 = os.path.join(LIVE, 'expmove_sc60m.pkl'); LC60 = os.path.join(LIVE, 'expmove_lc60m.pkl'); _H60 = {}


def _longer(book, tf, tk, q):
    """q extended back in time with stored bars (large caps: the screener's 15m file; sub-$5: the nightly 60-day 60m bars), so the next timeframe's vector
    regime has enough history (the state machine needs ~100 bars to settle)"""
    parts = [q]
    if book == 'lc':
        try: d15 = resample(_disk15(tk), tf, 'pre'); parts.insert(0, d15[d15.index < parts[0].index[0]])
        except Exception: pass
    f = LC60 if book == 'lc' else SC60
    try:
        if os.path.exists(f) and (f not in _H60 or os.path.getmtime(f) > _H60[f][1]): _H60[f] = (pd.read_pickle(f), time.time())
        b = _H60[f][0].get(tk) if f in _H60 else None
        if b is not None and len(b):
            h = resample(b, tf, 'pre' if book == 'lc' else 'rth'); parts.insert(0, h[h.index < parts[0].index[0]])
    except Exception: pass
    parts = [x for x in parts if len(x)]
    return pd.concat(parts) if len(parts) > 1 else q


def daily_extras(z):
    """daily bars up to the PRIOR close -> what the weak-flip check needs from them: 60-session volume profile, daily ATR14 (mean TR), daily regime start"""
    z = z.tail(260); h, l, c, v = (z[k].values.astype(float) for k in ('high', 'low', 'close', 'volume')); pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1); out = dict(datr=float(pd.Series(tr).rolling(14).mean().iat[-1]))
    lo, hi, vv = l[-60:], h[-60:], v[-60:]; a, b = float(np.nanmin(lo)), float(np.nanmax(hi))
    if b > a and len(lo) == 60:
        edges = np.linspace(a, b, 41); p = np.zeros(40); i0 = np.clip(np.searchsorted(edges, lo) - 1, 0, 39); i1 = np.clip(np.searchsorted(edges, hi) - 1, 0, 39)
        for x0, x1, w in zip(i0, i1, vv): p[x0:x1 + 1] += w / (x1 - x0 + 1)
        out['prof'] = [a, b] + (p / p.sum()).round(6).tolist() if p.sum() > 0 else None
    reg, lv, sa, _ = run_state_machine(z[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(z)))); reg = np.asarray(reg)
    out.update(dreg=int(reg[-1]), dlev=float(np.asarray(lv, float)[-1]), dsatr=float(np.asarray(sa, float)[-1]))
    ch = np.where(reg[1:] != reg[:-1])[0]
    out['dreg_start'] = f"{z.index[ch[-1] + 1]:%Y-%m-%d}" if len(ch) else None
    return out


def _spy15():
    """SPY 15m bars incl. premarket (ET-naive), refreshed every 10 minutes"""
    if time.time() - _SPY.get('t', 0) > 600:
        _SPY['t'] = time.time()
        try:
            import yfinance as yf
            y = yf.Ticker('SPY').history(period='5d', interval='15m', prepost=True)
            if len(y):
                y.index = y.index.tz_convert('America/New_York').tz_localize(None); _SPY['b'] = y.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]
        except Exception as e: log('spy bars', str(e)[:60])
    return _SPY.get('b')


def _vwap(q, s, i):
    x = q.iloc[s:i + 1]; v = x.volume.values.astype(float); tp = (x.high.values + x.low.values + x.close.values) / 3
    return float((tp * v).sum() / v.sum()) if v.sum() > 0 else np.nan


def _end(idx, tf):
    return np.minimum((idx + _TFLEN[tf]).values, (idx.normalize() + pd.Timedelta('16h')).values)


def weak(book, tf, q, i, d, spy=None, run=None):
    """q: flip-timeframe bars (bar-start index, with volume), i: the flip bar, d: the name's daily row from the nightly build, run: the ridge forecast run.
    -> dict(n, flags, unknown, weak)"""
    from vector_core import BREAK_ATR
    F = {}; c = float(q.close.iat[i]); t = q.index[i]; s = int(q.index.searchsorted(t.normalize(), 'left'))
    F['below session VWAP'] = bool(c < _vwap(q, s, i))
    nt, ns = NEXT_TF.get((book, tf), (None, None)); anchor = None; nx = None              # nx: (regime, level, atr) of the next timeframe at the flip
    if nt == 'D':
        anchor = pd.Timestamp(d['dreg_start']) if d.get('dreg_start') else None
        if d.get('dreg') is not None: nx = (d['dreg'], d.get('dlev'), d.get('dsatr'))
    elif nt:
        qq = resample(q.iloc[:i + 1], nt, ns); qq = qq[_end(qq.index, nt) <= _end(q.index[i:i + 1], tf)[0]]
        if len(qq) >= 20:
            reg, lv, sa, _ = run_state_machine(qq[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(qq)))); reg = np.asarray(reg); ch = np.where(reg[1:] != reg[:-1])[0]
            if len(ch): anchor = qq.index[ch[-1] + 1]; nx = (int(reg[-1]), float(np.asarray(lv, float)[-1]), float(np.asarray(sa, float)[-1]))
    F['below the next-timeframe regime AVWAP'] = bool(c < _vwap(q, int(q.index.searchsorted(anchor, 'left')), i)) if anchor is not None and anchor >= q.index[0] else None
    cut = WEAK_CUT.get((book, tf), {}); A, atrp = d.get('datr'), d.get('ATRP'); F['weaker than SPY since the open'] = None
    try:
        sp = spy if spy is not None else _spy15()
        if sp is not None and A and atrp and cut:
            sq = resample(sp, tf, SESSION[book])
            if t in sq.index:
                ss = sq[sq.index.normalize() == t.normalize()]; sret = float(sq.close.at[t]) / float(ss.open.iat[0]) - 1
                F['weaker than SPY since the open'] = bool((c - float(q.open.iat[s])) / A - sret / atrp < cut['rsd'])
    except Exception: pass
    pr = d.get('prof'); F['heavy overhead volume'] = None
    if pr and cut:
        e = np.linspace(pr[0], pr[1], 41); mid = (e[:-1] + e[1:]) / 2; p = np.array(pr[2:]); F['heavy overhead volume'] = bool(p[mid > c].sum() / p.sum() > cut['ovh'])
    F['expected move short of the next-timeframe trigger'] = None
    if nx and run is not None and cut.get('reach') and nx[1] == nx[1] and nx[2] == nx[2]:
        if nx[0] == 1: F['expected move short of the next-timeframe trigger'] = False
        else: dist = (nx[1] + BREAK_ATR * nx[2]) / c - 1; F['expected move short of the next-timeframe trigger'] = bool(dist > 0 and run / max(dist, 1e-4) < cut['reach'])
    n = sum(v is True for v in F.values())
    return dict(n=n, flags=[k for k, v in F.items() if v is True], unknown=[k for k, v in F.items() if v is None], weak=bool(n >= 2 and (book, tf) in WEAK_TAG))


def opt_line(book, tf, r):
    """Dec 25 2026 (research 882): on the big-move model's top-fifth flips only put-heavy put/call volume on large-cap 15m raised the jump rate AND the money
    (jump 53% vs 50%, 6/7 yrs; +0.29% vs +0.21% to the vector exit, 5/7). Skew, charm and skew-moving did not (lower money); on 1h every options flag did worse. Shown only where it passed;
    all four are forward-logged to live/expmove_opt.csv."""
    o = r.get('opt')
    if book != 'lc' or tf != '15m' or not o or not o.get('pc'): return ''
    return f"\U0001f7e3 OPTIONS: put/call volume put-heavy (close {o['date']}). Research 882: top-fifth 15m flips with it jumped 53% vs 50% (6/7 yrs), +0.29% vs +0.21% to the vector exit. Being forward-tested."


def weak_line(book, tf, r):
    w = r.get('weak')
    if not w or (book, tf) not in WEAK_TAG: return ''
    unk = f" (n/a: {', '.join(w['unknown'])})" if w['unknown'] else ''
    if w['weak']: return f"\u26a0\ufe0f WEAK FLIP {w['n']}/5: {', '.join(w['flags'])}{unk}. Research 860/863: {WEAK_TAG[(book, tf)]}. Being forward-tested."
    return f"Weak-flip check {w['n']}/5" + (f": {', '.join(w['flags'])}" if w['flags'] else ': clean') + unk + '.'


def site_log(base, tf, r, price):
    try:
        import site_extras as SX; SX.log_ng(LIVE, _now(), base, tf, [f"Expected move {r['run']:+.0%}"], price, [])
    except Exception as e: log('site log', str(e)[:60])


if __name__ == '__main__':
    import sys
    if '--build' in sys.argv: build(quick='--quick' in sys.argv)
