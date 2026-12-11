"""Dec 10 2026: risk gates for the Discord models (research ledger IDEOLOGY.md 402-405, 697, 699, 700). Read-only; prior-close information only.

  VIX relief   VIX close <= its own 20-day mean, read at the last close BEFORE the entry day.
               700 kept this form over the VIX vector state/level, VIX vs a week/month-anchored average and VIXY vs its VWAP.
  Name relief  (404 N2) the name's daily 15m realized vol (RTH 09:30-16:00, sqrt of the sum of squared 15m log returns, no overnight)
               5-day mean <= its 20-day mean, read at the last close before the entry day.

Where a gate BLOCKS new entries (passed its declared test):
  VIX relief  -> signal-model posts CHM / NEG / PCZ / SKW (699) and the high-prob daily bot (697 B3)
  Name relief -> the large-cap book (live_screener allocate, 404) ONLY with NAMEGATE=1: off by default since the Dec 10 re-check on the
                 current universe (ratio >= 1.5): 2019-21 DD -7.6% vs -23.4%, but 2024-26 CAGR +11.7% vs +31.5% and 2026 YTD +14.2% vs +33.5%
Where the gate is only SHOWN on the alert (failed or untested): PCV, the sub-$5 daily alert, the 5m fast-watch alerts.
Fails open: if VIX cannot be read the state is 'unknown' and nothing is blocked. RISKGATE_OFF=1 turns every block off (states still shown)."""
import json, os, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = os.getenv('LIVE_DIR', os.path.join(HERE, 'live'))
CACHE = os.path.join(LIVE, 'vix_gate.json')
VIX_GATED = {'CHM', 'NEG', 'PCZ', 'SKW'}          # signal models the VIX gate blocks (699 passes); PCV is shown only
OFF = os.getenv('RISKGATE_OFF') == '1'


def _vix_closes(max_age=1800):
    """daily VIX closes {date: close}; cached in live/vix_gate.json, refreshed every 30 min."""
    try:
        c = json.load(open(CACHE))
        if time.time() - c.get('fetched', 0) < max_age and c.get('close'):
            return pd.Series(c['close'], dtype=float).rename(index=pd.Timestamp).sort_index()
    except Exception: c = {}
    try:
        import yfinance as yf
        d = yf.Ticker('^VIX').history(period='6mo', interval='1d', auto_adjust=False)['Close'].dropna()   # Ticker.history, not download(): download shares global state across threads
        d.index = pd.DatetimeIndex(pd.to_datetime(d.index).date)
        if len(d) >= 25:
            os.makedirs(LIVE, exist_ok=True)
            json.dump(dict(fetched=time.time(), close={str(k.date()): float(v) for k, v in d.items()}), open(CACHE, 'w'))
            return d.sort_index()
    except Exception as e: print(f'  ! risk_gate: VIX download failed ({str(e)[:60]})')
    try: return pd.Series(c['close'], dtype=float).rename(index=pd.Timestamp).sort_index()      # stale cache beats nothing
    except Exception: return pd.Series(dtype=float)


def vix_gate(day=None):
    """-> dict(open True/False/None, vix, avg, asof) for entries on `day` (default today), using only closes before that day."""
    day = pd.Timestamp(day if day is not None else pd.Timestamp.now(tz='America/New_York').tz_localize(None)).normalize()
    s = _vix_closes(); s = s[s.index < day]
    if len(s) < 20: return dict(open=None, vix=np.nan, avg=np.nan, asof=None)
    v, m = float(s.iloc[-1]), float(s.iloc[-20:].mean())
    return dict(open=bool(v <= m), vix=v, avg=m, asof=s.index[-1])


def vix_line(g=None):
    g = g or vix_gate()
    if g['open'] is None: return 'VIX gate: unknown (no VIX data), not blocking'
    return f"VIX gate {'OPEN' if g['open'] else 'CLOSED'}: VIX {g['vix']:.1f} {'<=' if g['open'] else '>'} 20d avg {g['avg']:.1f} ({g['asof']:%b %d} close)"


def blocks(g):
    """True when this gate state should block a new entry."""
    return (not OFF) and g.get('open') is False


def name_rv_states(H):
    """404 N2 per day from 15m bars (DataFrame with dt naive ET and close). -> DataFrame day -> state (1.0 relief / 0.0 not / NaN unknown),
    rv5, rv20: the state AT that day's close (look it up with name_gate_at for the next day's entries)."""
    t = pd.DatetimeIndex(H.dt); mm = t.hour * 60 + t.minute; ok = np.asarray((mm >= 570) & (mm < 960))
    if ok.sum() < 30: return pd.DataFrame(columns=['state', 'rv5', 'rv20'])
    c = np.log(H.close.values[ok].astype(float)); d = t[ok].normalize()
    r = np.r_[np.nan, np.diff(c)]; r[np.r_[True, np.asarray(d[1:] != d[:-1])]] = np.nan
    rv = pd.Series(r ** 2, index=d).groupby(level=0).sum(min_count=1) ** .5; rv = rv.where(rv > 0)
    a, b = rv.rolling(5).mean(), rv.rolling(20).mean()
    return pd.DataFrame(dict(state=(a <= b).astype(float).where(a.notna() & b.notna()), rv5=a, rv20=b))


def _row_before(states, t0):
    if states is None or not len(states): return None
    s = states[states.index < pd.Timestamp(t0).normalize()]
    return s.iloc[-1] if len(s) else None


def name_gate_at(states, t0):
    """N2 state at the last close strictly before the entry bar's day: True relief / False not / None unknown (fails open)."""
    r = _row_before(states, t0)
    return None if r is None or r.state != r.state else bool(r.state == 1)


def name_line(states, t0):
    r = _row_before(states, t0)
    if r is None or r.state != r.state: return 'own-vol gate: unknown, not blocking'
    return f"own-vol gate {'OPEN' if r.state == 1 else 'CLOSED'}: 15m vol 5d avg {r.rv5:.2%} {'<=' if r.state == 1 else '>'} 20d avg {r.rv20:.2%} ({r.name:%b %d} close)"


# ---------------- SPY CTA trend-flow proxy (report 312 construction; 703: tag + -1 grade point on the sub-$5 alerts when cutting, never a block)
CTA_CACHE = os.path.join(LIVE, 'cta_spy.json')
CTA_LOG = os.path.join(LIVE, 'cta_tag_log.csv')


def _spy_daily(max_age=1800):
    try:
        c = json.load(open(CTA_CACHE))
        if time.time() - c.get('fetched', 0) < max_age and c.get('rows'): return pd.DataFrame(c['rows']).set_index('d').rename(index=pd.Timestamp).sort_index()
    except Exception: c = {}
    try:
        import yfinance as yf
        d = yf.Ticker('SPY').history(period='1y', interval='1d', auto_adjust=True)[['High', 'Low', 'Close']].dropna()   # Ticker.history: thread-safe
        d.index = pd.DatetimeIndex(pd.to_datetime(d.index).date); d.columns = ['h', 'l', 'c']
        if len(d) >= 150:
            os.makedirs(LIVE, exist_ok=True)
            json.dump(dict(fetched=time.time(), rows=[dict(d=str(k.date()), h=float(r.h), l=float(r.l), c=float(r.c)) for k, r in d.iterrows()]), open(CTA_CACHE, 'w'))
            return d
    except Exception as e: print(f'  ! risk_gate: SPY download failed ({str(e)[:60]})')
    try: return pd.DataFrame(c['rows']).set_index('d').rename(index=pd.Timestamp).sort_index()
    except Exception: return pd.DataFrame(columns=['h', 'l', 'c'])


def _cta_pos(d):
    """12 models (windows 21/63/126 x stops 3/4/5/6 x 14d mean high-low), +1 long not stopped, -1 short not stopped, 0 stopped; mean."""
    c, atr = d.c, (d.h - d.l).rolling(14).mean(); out = []
    for w in (21, 63, 126):
        tr = np.sign(c - c.shift(w)); pk = c.rolling(w).max(); tg = c.rolling(w).min()
        for k in (3, 4, 5, 6): out.append(((tr > 0) & (c > pk - k * atr)).astype(float) - ((tr < 0) & (c < tg + k * atr)).astype(float))
    return pd.concat(out, axis=1).mean(axis=1).where(atr.notna() & c.shift(126).notna())


def spy_cta(day=None, same_close=True):
    """state of the SPY CTA proxy: same_close=True -> the change ON `day`'s close (after-close daily alerts, as tested in 703);
    False -> the change on the last close before `day` (intraday alerts). -> dict(state adding/cutting/flat/unknown, pos, prev, asof)."""
    day = pd.Timestamp(day if day is not None else pd.Timestamp.now(tz='America/New_York').tz_localize(None)).normalize()
    d = _spy_daily(); d = d[d.index <= day] if same_close else d[d.index < day]
    pos = _cta_pos(d).dropna() if len(d) else pd.Series(dtype=float)
    if len(pos) < 2 or (same_close and pos.index[-1] != day): return dict(state='unknown', pos=np.nan, prev=np.nan, asof=None)
    a, b = float(pos.iloc[-1]), float(pos.iloc[-2])
    return dict(state='adding' if a > b + 1e-9 else 'cutting' if a < b - 1e-9 else 'flat', pos=a, prev=b, asof=pos.index[-1])


CTA_NOTE = {'cutting': 'report 703: sub-$5 flips on cutting days averaged -1.2% (94 flips, 20% green) vs +11% on flat days and +15% on adding days',
            'adding': 'report 703: sub-$5 flips on adding days averaged +15% vs +11% flat and -1.2% cutting',
            'flat': 'report 703: flat days (72% of days) averaged +11%; cutting days -1.2% (94 flips)'}


def cta_line(g):
    if g['state'] == 'unknown': return 'SPY CTA flow: unknown (no SPY data)'
    return (f"SPY CTA flow: {g['state'].upper()} ({g['prev']:+.2f} -> {g['pos']:+.2f}, {g['asof']:%b %d} close) \u00b7 {CTA_NOTE[g['state']]}. "
            "Cutting = -1 grade point; no skip rule until the forward log confirms it.")


def log_cta_tag(tk, day, px, g, src):
    """forward log for the 703 lead (evaluate once enough sub-$5 flips have closed)."""
    try:
        row = pd.DataFrame([dict(logged=pd.Timestamp.now(tz='America/New_York').tz_localize(None), src=src, tk=tk, day=pd.Timestamp(day).date(), px=px, state=g['state'], pos=g['pos'], prev=g['prev'])])
        row.to_csv(CTA_LOG, mode='a', header=not os.path.exists(CTA_LOG), index=False)
    except Exception as e: print(f'  ! cta log: {str(e)[:60]}')


if __name__ == '__main__':
    print(vix_line()); print(cta_line(spy_cta(same_close=True))); print(cta_line(spy_cta(same_close=False)))
