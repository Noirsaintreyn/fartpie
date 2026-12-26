"""Website entry point (gunicorn site_app:app): the existing backend + the new L'Argent Parle site.

  /              the new site (screener, mid/small book, charts, history, backtest) - login required
  /forecast      the old LSTM forecast page
  /api/site/...  data for the new site (see below); /api/site/push is called by the screener worker

Kept out of backend.py on purpose: backend.py is imported by the research pipeline, and this file only adds routes.
"""
import json, os, sys, threading, time
import numpy as np
import pandas as pd
from flask import jsonify, request, session, render_template, redirect, url_for

from backend import app, require_auth

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'discord_bot'))
SNAP_FILE = os.getenv('SITE_SNAPSHOT_FILE') or (os.path.join(os.environ['RENDER_DISK_PATH'], 'site_snapshot.json') if os.getenv('RENDER_DISK_PATH') else '/tmp/site_snapshot.json')   # Dec 17 2026: on the persistent disk, so a redeploy keeps the last snapshot
_snap = {'data': None}
_lock = threading.Lock()


def _need_login():
    err = require_auth()
    return (jsonify({'success': False, 'error': err['error']}), err['code']) if err else None


# ---------------------------------------------------------------- pages
def site_index():
    if 'username' not in session:
        return redirect(url_for('login_page'))
    return render_template('site.html', username=session.get('username', ''))


app.view_functions['index'] = site_index


@app.route('/forecast')
def forecast_page():
    if 'username' not in session:
        return redirect(url_for('login_page'))
    return render_template('index.html')


# ---------------------------------------------------------------- screener snapshot (pushed by the worker)
@app.route('/api/site/push', methods=['POST'])
def site_push():
    tok = os.getenv('SITE_TOKEN', '')
    if not tok or request.headers.get('X-Site-Token', '') != tok:
        return jsonify({'success': False, 'error': 'forbidden'}), 403
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'error': 'bad payload'}), 400
    if request.headers.get('X-Site-Source', '').lower() == 'mac':                 # Dec 17 2026 (Rey): the Mac's book is the book of record on the site
        with _lock:
            _snap['mac'] = data
            try: json.dump(data, open(SNAP_FILE_MAC, 'w'))
            except Exception: pass
        return jsonify({'success': True, 'source': 'mac'})
    with _lock:
        _snap['data'] = data
        try:
            json.dump(data, open(SNAP_FILE, 'w'))
        except Exception:
            pass
    return jsonify({'success': True})


SNAP_FILE_MAC = SNAP_FILE.replace('site_snapshot.json', 'site_snapshot_mac.json') if SNAP_FILE.endswith('site_snapshot.json') else SNAP_FILE + '.mac'
BOOK_KEYS = ('asof', 'asof_ms', 'market_open', 'slots', 'cutoff', 'positions', 'signals', 'watch', 'history')
MAC_MAX_AGE_DAYS = float(os.getenv('MAC_BOOK_MAX_AGE_DAYS', '7'))


def _with_mac(d):
    """Render's snapshot (every tab) with the BOOK taken from the Mac's push: positions, today's signals, watch list, history. Render-book-specific Lock-in parts
    (its signal feed, missed-basket list, stop levels) are replaced: the feed keeps touches and the flip reads of signals the Mac also has; stop levels come from
    the Mac's positions. A Mac push older than MAC_BOOK_MAX_AGE_DAYS is ignored (falls back to Render's book)."""
    m = _snap.get('mac')
    if m is None and os.path.exists(SNAP_FILE_MAC):
        try: m = _snap['mac'] = json.load(open(SNAP_FILE_MAC))
        except Exception: m = None
    if not m: return d
    try:
        if (time.time() * 1000 - float(m.get('asof_ms') or 0)) / 86400000 > MAC_MAX_AGE_DAYS: return d
    except Exception: return d
    out = dict(d or {})
    for k in BOOK_KEYS:
        if k in m: out[k] = m[k]
    out['book_source'] = 'mac'
    lk = dict(out.get('lockin') or {}); day = str(m.get('asof', ''))[:10]
    sig = [(s.get('ticker'), s.get('action'), pd.Timestamp(f"{day} {s.get('time')}")) for s in (m.get('signals') or []) if s.get('time')]
    def keep(z):
        if z.get('action') == 'TOUCH': return True
        try: t = pd.Timestamp(z.get('t'))
        except Exception: return False
        return any(tk == z.get('tk') and a == z.get('action') and abs((t - ts).total_seconds()) <= 1200 for tk, a, ts in sig)
    lk['feed'] = [z for z in (lk.get('feed') or []) if keep(z)]
    held = {p.get('base') for p in (m.get('positions') or [])}
    lv = [z for z in (lk.get('levels') or []) if z.get('kind') == 'trig' and z.get('base') not in held]
    for p in m.get('positions') or []:
        try: lv.append(dict(tk=p['name'], base=p['base'], kind='stop', lvl=float(p['stop']), last=float(p['last']), entry=float(p['entry']), held=True))
        except Exception: pass
    lk['levels'] = lv; lk['hm'] = []
    out['lockin'] = lk
    return out


@app.route('/api/site/snapshot')
def site_snapshot():
    e = _need_login()
    if e: return e
    with _lock:
        d = _snap['data']
        for f in (SNAP_FILE, os.path.join(ROOT, 'live_data', 'site_snapshot.json')):   # pushed copy, else the last one shipped in git
            if d is None and os.path.exists(f):
                try:
                    d = _snap['data'] = json.load(open(f))
                except Exception:
                    d = None
        d = _with_mac(d)
    return jsonify({'success': True, 'snapshot': d})


_LKPX = {'t': 0.0, 'px': {}, 'key': ''}
_LKOFF = [0.0]


@app.route('/api/site/lockin/px')
def site_lockin_px():
    """Dec 17 2026 (Rey: Lock-in wired into Webull, signal the second price touches the vector): live Webull prices for every name whose vector level the
    terminal watches (snapshot lockin.levels) + SPY / QQQ + up to 3 names the viewer opened. One batched Webull snapshot, shared by every viewer for 2.5 s."""
    e = _need_login()
    if e: return e
    import re
    with _lock: d = _snap['data']
    if d is None:
        for f in (SNAP_FILE, os.path.join(ROOT, 'live_data', 'site_snapshot.json')):
            if os.path.exists(f):
                try: d = json.load(open(f)); break
                except Exception: d = None
    d = _with_mac(d)
    lv = ((d or {}).get('lockin') or {}).get('levels') or []
    extra = [x for x in re.split(r'[ ,]+', request.args.get('extra', '').upper()) if re.fullmatch(r'[A-Z][A-Z.\-]{0,6}', x)][:3]
    names = sorted({z['base'] for z in lv if z.get('base')} | {'SPY', 'QQQ'} | set(extra) | {p.get('base') for p in (d or {}).get('positions', []) if p.get('base')})
    key = ','.join(names)
    if time.time() - _LKPX['t'] < 2.5 and set(names) <= set(_LKPX['px']):
        return jsonify({'success': True, 'src': 'webull', 't': int(_LKPX['t'] * 1000), 'px': {k: _LKPX['px'][k] for k in names if k in _LKPX['px']}})
    if not (os.getenv('WEBULL_APP_KEY') and os.getenv('WEBULL_APP_SECRET')) or time.time() < _LKOFF[0]:
        return jsonify({'success': False, 'error': 'Webull live prices are off on this service'})
    try:
        import webull_feed as WF
        sym = {n: {'BRKB': 'BRK.B', 'BFB': 'BF.B'}.get(n, n) for n in names}
        got = WF.prices(list(sym.values()))
        px = {n: round(float(got[sy]), 4) for n, sy in sym.items() if got.get(sy)}
        if not px: _LKOFF[0] = time.time() + 20
        _LKPX.update(t=time.time(), px=px, key=key)
        return jsonify({'success': bool(px), 'src': 'webull', 't': int(_LKPX['t'] * 1000), 'px': px, 'error': None if px else 'Webull returned no prices'})
    except Exception as ex:
        _LKOFF[0] = time.time() + 20
        return jsonify({'success': False, 'error': str(ex)[:120]})


@app.route('/api/site/book')
def site_book():
    """the open book the site shows, for the worker's morning report (token, no login)"""
    tok = os.getenv('SITE_TOKEN', '')
    if not tok or request.headers.get('X-Site-Token', '') != tok:
        return jsonify({'success': False, 'error': 'forbidden'}), 403
    with _lock:
        d = _snap['data']
        for f in (SNAP_FILE, os.path.join(ROOT, 'live_data', 'site_snapshot.json')):
            if d is None and os.path.exists(f):
                try:
                    d = _snap['data'] = json.load(open(f))
                except Exception:
                    d = None
        d = _with_mac(d)
    if not d:
        return jsonify({'success': False, 'error': 'no snapshot'})
    tr = [z for z in ((d.get('history') or {}).get('trades') or []) if z.get('open')]
    return jsonify({'success': True, 'asof': d.get('asof'), 'positions': d.get('positions', []), 'open_trades': tr})


@app.route('/api/site/static')
def site_static():
    e = _need_login()
    if e: return e
    out = {}
    try:
        out['series'] = json.load(open(os.path.join(ROOT, 'live_data', 'site_series.json')))
    except Exception:
        out['series'] = None
    try:                                                                           # Dec 17 2026: an outlook to show when the snapshot has none
        out['outlook'] = json.load(open(os.path.join(ROOT, 'live_data', 'outlook_latest.json')))
    except Exception:
        out['outlook'] = None
    try:
        dec = json.load(open(os.path.join(ROOT, 'live_data', 'mid_book.json')))['decisions']
        k = sorted(dec)[-1]
        out['mid'] = {'decided': k, 'holdings': dec[k], 'first': sorted(dec)[0]}
    except Exception:
        out['mid'] = None
    return jsonify({'success': True, **out})


# ---------------------------------------------------------------- chart data: bars + vector (any timeframe pair)
FUT = {'NQ', 'ES', 'YM', 'RTY', 'GC', 'SI', 'CL', 'NG', 'ZB', 'ZN'}
TF = {'5m': ('5m', '59d', None, 5), '15m': ('15m', '59d', None, 15), '1h': ('1h', '729d', None, 60),
      '4h': ('1h', '729d', '4h', 240), 'D': ('1d', '10y', None, 1440)}
_bar_cache = {}


def _sym(tk):
    tk = tk.strip().upper()
    tk = {'BRKB': 'BRK-B', 'BRK.B': 'BRK-B', 'BFB': 'BF-B'}.get(tk, tk)    # class shares: Yahoo uses a dash
    return tk + '=F' if tk in FUT else tk


def _webull_bars(tk, tf):
    """15m / 1h / 4h bars from the Webull market-data API (same read-only feed the screener uses; WEBULL_APP_KEY / WEBULL_APP_SECRET in this service's env).
    1h and 4h are built from the 15m bars. None = not available here -> the caller falls back to Yahoo."""
    if tf not in ('15m', '1h', '4h') or tk in FUT or os.getenv('SITE_WEBULL', '1') == '0':
        return None
    try:
        import webull_feed as WF
        if not WF.enabled(): return None
        d = WF.bars15([_sym(tk)], count=int(os.getenv('SITE_WEBULL_BARS', '1000'))).get(_sym(tk))
        if d is None or not len(d): return None
        return _wb_frame(d, tf)
    except Exception as ex:
        print('webull chart bars failed:', str(ex)[:120]); return None


def _wb_frame(d, tf):
    t = pd.to_datetime(d['datetime'])
    t = t.dt.tz_convert('America/New_York').dt.tz_localize(None) if getattr(t.dt, 'tz', None) is not None else t
    df = pd.DataFrame({'dt': t.values, 'open': d['open'].values, 'high': d['high'].values, 'low': d['low'].values, 'close': d['close'].values}).dropna().sort_values('dt').drop_duplicates('dt')
    mm = df.dt.dt.hour * 60 + df.dt.dt.minute; df = df[(mm >= 240) & (mm < 960) & (df.dt.dt.dayofweek < 5)]            # premarket + RTH, like the bot
    if tf == '15m' or not len(df): return df.reset_index(drop=True)
    if tf == '1h':                                                                       # premarket on the hour, RTH from 09:30 (like Yahoo's 1h bars)
        m = df.dt.dt.hour * 60 + df.dt.dt.minute; k = np.where(m < 570, (m // 60) * 60, 570 + ((m - 570) // 60) * 60)
        df = df.assign(dt=df.dt.dt.normalize() + pd.to_timedelta(k, unit='m'))
        r = df.groupby('dt').agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last')).dropna()
        return r.reset_index().sort_values('dt').reset_index(drop=True)
    x = df.set_index('dt')
    g = x.groupby([x.index.normalize(), pd.Grouper(freq='240min', origin='start_day', offset='9h30min')])
    r = g.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last')).dropna()
    r.index = r.index.get_level_values(1); return r.reset_index().rename(columns={'dt': 'dt', r.index.name or 'index': 'dt'}).sort_values('dt').drop_duplicates('dt').reset_index(drop=True)


def _bars(tk, tf):
    key = (tk, tf)
    hit = _bar_cache.get(key)
    if hit and time.time() - hit[0] < 120:
        return hit[1]
    wb = _webull_bars(tk, tf)
    if wb is not None:
        _bar_cache[key] = (time.time(), wb); return wb
    import yfinance as yf
    interval, period, resample, _ = TF[tf]
    intraday = interval != '1d'
    h = yf.Ticker(_sym(tk)).history(period=period, interval=interval, prepost=intraday and tk not in FUT, auto_adjust=False)   # same bars as the bot: 04:00-16:00
    if h is None or not len(h):
        raise RuntimeError(f'no {tf} data for {tk}')
    h = h.reset_index()
    t = pd.to_datetime(h.iloc[:, 0])
    t = t.dt.tz_convert('America/New_York').dt.tz_localize(None) if t.dt.tz is not None else t
    df = pd.DataFrame({'dt': t, 'open': h.Open.values, 'high': h.High.values, 'low': h.Low.values, 'close': h.Close.values}).dropna()
    if intraday and tk not in FUT:                                           # premarket + RTH (04:00-16:00), like live_screener.py
        mm = df.dt.dt.hour * 60 + df.dt.dt.minute; df = df[(mm >= 240) & (mm < 960) & (df.dt.dt.dayofweek < 5)]
    if resample:
        x = df.set_index('dt')
        g = x.groupby([x.index.normalize(), pd.Grouper(freq='4h', origin='start_day', offset='9h30min')])
        r = g.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last')).dropna()
        r.index = r.index.get_level_values(1)
        df = r.reset_index().rename(columns={'index': 'dt'})
        df.columns = ['dt', 'open', 'high', 'low', 'close']
    df = df.sort_values('dt').drop_duplicates('dt').reset_index(drop=True)
    _bar_cache[key] = (time.time(), df)
    return df


def _vector(df):
    from pivot_ratchet_core import run_state_machine, BREAK_ATR
    if len(df) < 80:
        z = np.zeros(len(df))
        return z.astype(int), np.full(len(df), np.nan)
    reg, lv, atr, _ = run_state_machine(df[['open', 'high', 'low', 'close']].assign(datetime=df.dt))
    reg = np.asarray(reg).astype(int); lv = np.asarray(lv, float); atr = np.asarray(atr, float)
    line = np.where(reg == 1, lv - BREAK_ATR * atr, np.where(reg == -1, lv + BREAK_ATR * atr, np.nan))
    return reg, line


@app.route('/api/site/chart')
def site_chart():
    e = _need_login()
    if e: return e
    tk = request.args.get('ticker', 'SPY').strip().upper()
    tf = request.args.get('tf', '15m'); vtf = request.args.get('vtf', tf)
    if tf not in TF or vtf not in TF:
        return jsonify({'success': False, 'error': 'bad timeframe'}), 400
    try:
        C = _bars(tk, tf)
        V = C if vtf == tf else _bars(tk, vtf)
        reg, line = _vector(V)
        # vector state known at the close of each vector bar -> carried onto every chart bar that closes after it
        known = V.dt + pd.Timedelta(minutes=TF[vtf][3])
        S = pd.DataFrame({'known': known, 'reg': reg, 'line': line}).sort_values('known')
        close_t = C.dt + pd.Timedelta(minutes=TF[tf][3])
        m = pd.merge_asof(pd.DataFrame({'t': close_t}), S, left_on='t', right_on='known', direction='backward')
        C = C.iloc[-800:]; m = m.iloc[-800:]
        bars = [{'t': int(pd.Timestamp(d).timestamp()), 'o': round(float(o), 4), 'h': round(float(h), 4), 'l': round(float(l), 4), 'c': round(float(c), 4),
                 'r': int(r) if r == r else 0, 'v': (round(float(v), 4) if v == v else None)}
                for d, o, h, l, c, r, v in zip(C.dt, C.open, C.high, C.low, C.close, m.reg.values, m.line.values)]
        return jsonify({'success': True, 'ticker': tk, 'tf': tf, 'vtf': vtf, 'bars': bars, 'last': bars[-1]['c'] if bars else None})
    except Exception as ex:
        return jsonify({'success': False, 'error': str(ex)[:200]}), 400


# ---------------------------------------------------------------- quantile-regression THOD/TLOD (1h / 4h opening windows)
_qr = {'day': None, 'data': None, 'busy': False}


@app.route('/api/site/qr')
def site_qr():
    e = _need_login()
    if e: return e
    tk = request.args.get('ticker', 'QQQ').strip().upper()
    try:
        import qr_zones as QZ
    except Exception as ex:
        return jsonify({'success': False, 'error': f'QR model unavailable ({ex})'}), 400
    if tk not in QZ.TK:
        return jsonify({'success': False, 'error': f"QR bands are fitted for {', '.join(QZ.TK)} only"}), 400
    now = pd.Timestamp.now(tz='America/New_York').tz_localize(None)
    day = now.normalize()
    if now.dayofweek >= 5 or now.hour * 60 + now.minute < 575:
        return jsonify({'success': False, 'error': 'QR bands are built from the 09:30 open - available on trading days after 09:35 ET'}), 400
    if _qr['day'] != day or _qr['data'] is None:
        try:
            QZ.update_bars()
            _qr['data'] = QZ.predict(day, refresh=False); _qr['day'] = day
        except Exception as ex:
            return jsonify({'success': False, 'error': f'QR model failed: {str(ex)[:160]}'}), 400
    d = (_qr['data'] or {}).get(tk)
    if not d:
        return jsonify({'success': False, 'error': 'no QR bands for today yet'}), 400
    return jsonify({'success': True, 'ticker': tk, 'qr': d, 'taus': QZ.TAUS})


# ---------------------------------------------------------------- neg-gamma FLOW indicator data (the inputs of the neg-gamma flip model)
_FLOW = {}


def _flow_frame(tk):
    """per-day, point-in-time (every value is the PRIOR close's): net GEX + own rolling-252d percentile rank, NEG flag (net_gex<0),
    FLOW score = mean own-252d percentile of customer-flow gamma / vanna / vega (<= .33 = FLOW), put/call volume, 25d skew.
    Same definitions as xs/report_419 (NEG, rank) and xs/report_427 (FLOW)."""
    if tk in _FLOW: return _FLOW[tk]
    f = os.path.join(ROOT, 'live_data', 'gex', tk + '.csv')
    if not os.path.exists(f): f = os.path.join(ROOT, 'xs', 'ext', 'gex', tk + '.csv')
    if not os.path.exists(f):
        _FLOW[tk] = None; return None
    g = pd.read_csv(f, parse_dates=['date']).set_index('date').sort_index()
    rk = lambda s: s.rolling(252, min_periods=126).apply(lambda w: (w[:-1] < w[-1]).mean(), raw=True)
    o = pd.DataFrame({'gex': g.net_gex, 'gex_pct': rk(g.net_gex), 'pcr': g.put_vol / g.call_vol.replace(0, np.nan)})
    try:
        G = pd.read_parquet(os.path.join(ROOT, 'live_data', 'greeks_daily.parquet')); G = G[G.tk == tk].assign(d=lambda x: pd.to_datetime(x.d)).set_index('d').sort_index()
        o['flow'] = pd.concat([rk(G.gamma_net), rk(G.vanna_net), rk(G.vega_net)], axis=1).mean(axis=1)
        o['skew'] = G['skew']
    except Exception:
        o['flow'] = np.nan; o['skew'] = np.nan
    o = o.shift(1)                                                           # known at the prior close
    o['neg'] = (g.net_gex.shift(1) < 0).astype(float).where(g.net_gex.shift(1).notna())
    _FLOW[tk] = o; return o


@app.route('/api/site/flow')
def site_flow():
    e = _need_login()
    if e: return e
    tk = request.args.get('ticker', '').strip().upper()
    o = _flow_frame(tk)
    if o is None:
        return jsonify({'success': False, 'error': f'no options-flow history for {tk} (27 names with Theta data)'}), 404
    o = o.dropna(subset=['gex']).tail(1500)
    nn = lambda v, k: None if v != v else round(float(v), k)
    rows = [{'d': str(i.date()), 'gex': float(r['gex']), 'gp': nn(r['gex_pct'], 3), 'pcr': nn(r['pcr'], 3), 'flow': nn(r['flow'], 3), 'skew': nn(r['skew'], 4), 'neg': int(r['neg']) if r['neg'] == r['neg'] else 0}
            for i, r in o.iterrows()]
    lv = None
    try:
        snap = json.load(open(os.getenv('GREEKS_FILE', '/tmp/site_greeks.json')))['symbols'].get(tk)
        if snap: lv = {k: snap.get(k) for k in ('gamma_flip', 'call_wall', 'put_wall', 'gex', 'skew', 'iv', 'spot')}
    except Exception:
        pass
    return jsonify({'success': True, 'ticker': tk, 'rows': rows, 'last': rows[-1]['d'] if rows else None, 'levels': lv})

# ---------------------------------------------------------------- GEX-by-strike profile (the Discord heatmap's data) pushed from the Mac: push_gex_profile.py
@app.route('/api/site/gexprofile', methods=['GET', 'POST'])
def site_gexprofile():
    f = os.getenv('GEXPROF_FILE', '/tmp/site_gexprofile.json')
    if request.method == 'POST':
        tok = os.getenv('SITE_TOKEN', '')
        if not tok or request.headers.get('X-Site-Token', '') != tok:
            return jsonify({'success': False, 'error': 'forbidden'}), 403
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or not isinstance(data.get('symbols'), dict):
            return jsonify({'success': False, 'error': 'bad payload'}), 400
        try:
            old = json.load(open(f))['symbols']
        except Exception:
            old = {}
        old.update(data['symbols'])                                          # a push of some names keeps the others
        json.dump({'symbols': old}, open(f, 'w'))
        return jsonify({'success': True, 'names': sorted(old)})
    e = _need_login()
    if e: return e
    tk = request.args.get('ticker', '').strip().upper()
    try:
        d = json.load(open(f))['symbols']
    except Exception:
        d = {}
    p = d.get(tk)
    fresh = p and (time.time() - p.get('_t', 0)) < (900 if _mkt_open() else 6 * 3600)   # nights/weekends: the last close is the latest there is
    if not fresh and _live_ok():                                             # pull the chain from Webull right here (read-only), in the background
        _live_start(tk, f)
        if not p:
            if _LIVE_ERR.get(tk) and time.time() - _LIVE_ERR[tk][0] < 300: return jsonify({'success': False, 'error': _LIVE_ERR[tk][1]}), 404
            return jsonify({'success': False, 'loading': True, 'error': 'loading the Webull options chain…'}), 202
    if not p:
        return jsonify({'success': False, 'error': _BLOCK_MSG if time.time() <= _LIVE_BLOCK[0] else f'no options profile for {tk} (Webull keys not set on this service)'}), 404
    return jsonify({'success': True, 'ticker': tk, **p})


# live Webull chain -> profile (same chain + math as the Discord heatmap), cached 15 min per name; read-only market data
_LIVE = {}
_LIVE_LOCK = threading.Lock()
_LIVE_ERR = {}


def _mkt_open():
    n = pd.Timestamp.now(tz='America/New_York'); m = n.hour * 60 + n.minute
    return n.weekday() < 5 and 570 <= m < 960


_LIVE_BLOCK = [0.0]                                                          # Webull 417 VERIFY_FAILURE_EXCEED_LIMIT: stop calling for hours (every retry adds to the lockout)
_BLOCK_MSG = 'Webull login on the website service is locked (verification failed 5 times). Retries are paused. Approve the pending login in the Webull app, or run /gex on the Discord bot: it pushes the chain here.'


def _live_ok():
    return bool(os.getenv('WEBULL_APP_KEY')) and bool(os.getenv('WEBULL_APP_SECRET')) and time.time() > _LIVE_BLOCK[0]


def _live_start(tk, f):
    with _LIVE_LOCK:
        t = _LIVE.get(tk)
        if t and t.is_alive(): return
        t = threading.Thread(target=_live_run, args=(tk, f), daemon=True); _LIVE[tk] = t; t.start()


def _live_run(tk, f):
    step = 'setup'
    try:
        import webull_options_log as WL, push_gex_profile as PG
        step = 'client'; dc = WL.client(); step = 'stock snapshot'; last = WL.spot(dc, tk)
        step = 'option contracts'; cs = WL.contracts(dc, tk, last, 35, 0.10)
        step = f'option snapshot ({len(cs)} contracts)'; ss = WL.snap(dc, [WL.osym(c) for c in cs if WL.osym(c)]); step = 'pack'
        by = {WL.osym(c): c for c in cs}; now = WL.now_et(); flat = []
        for s in ss:
            c = by.get(WL.osym(s), {})
            flat.append({'asof': str(now), 'underlying': tk, 'spot': last, **{'c_' + k: v for k, v in c.items() if not isinstance(v, (dict, list))}, **{k: v for k, v in s.items() if not isinstance(v, (dict, list))}})
        if not flat: raise RuntimeError(f'Webull returned no option snapshots for {tk}')
        p = PG.pack(tk, pd.DataFrame(flat), now); p['_t'] = time.time()
        if not p.get('strikes'): raise RuntimeError(f'no usable strikes for {tk}')
        p['closed'] = not _mkt_open()                                        # after hours: the last close's chain as Webull holds it
        try: old = json.load(open(f))['symbols']
        except Exception: old = {}
        old[tk] = p; json.dump({'symbols': old}, open(f, 'w'))
    except BaseException as ex:
        if 'VERIFY_FAILURE' in str(ex) or 'HTTP Status: 417' in str(ex): _LIVE_BLOCK[0] = time.time() + 6 * 3600
        _LIVE_ERR[tk] = (time.time(), f'Webull chain unavailable for {tk} at {step}: ' + (str(ex) or repr(ex))[:170]); print('live chain failed', tk, step, (str(ex) or repr(ex))[:300], flush=True)


# ---------------------------------------------------------------- NQ prop engine: signals, one-click orders (Dec 26 2026, prop_live.py)
# Bars come from a TradingView alert (pine/prop_bar_feed.pine) -> /api/prop/bar (token in the body: TradingView webhooks cannot set headers).
# Everything else is admin-only: friends with site logins can never see or place orders. Orders are dry runs unless PROP_LIVE=1 and
# TRADERSPOST_WEBHOOK_URL are set in Render (Rey sets both).
import prop_live as PL


def _admin():
    """(ok, error response). Admin = users.is_admin for the logged-in user; also requires the X-Requested-With header on POSTs (blocks cross-site form posts)."""
    err = _need_login()
    if err: return False, err
    try:
        import backend as BK, sqlite3
        con = sqlite3.connect(BK.DB_PATH); r = con.execute('SELECT is_admin FROM users WHERE id = ?', (session['user_id'],)).fetchone(); con.close()
        if not r or not r[0]: return False, (jsonify({'success': False, 'error': 'admin only'}), 403)
    except Exception as ex:
        return False, (jsonify({'success': False, 'error': f'admin check failed: {ex}'[:120]}), 500)
    if request.method == 'POST' and request.headers.get('X-Requested-With') != 'lap':
        return False, (jsonify({'success': False, 'error': 'bad request'}), 400)
    return True, None


@app.route('/api/prop/bar', methods=['POST'])
def prop_bar():
    tok = os.getenv('PROP_FEED_TOKEN', '')
    try: d = json.loads(request.get_data(as_text=True) or '{}')
    except Exception: return jsonify({'success': False, 'error': 'bad json'}), 400
    if not tok or str(d.get('token', '')) != tok: return jsonify({'success': False, 'error': 'forbidden'}), 403
    try:
        t = pd.Timestamp(int(d['time']), unit='ms', tz='UTC') if str(d.get('time', '')).isdigit() else pd.Timestamp(d['time'])
        t = (t if t.tzinfo else t.tz_localize('UTC')).tz_convert('America/New_York').tz_localize(None)
        n = PL.add_bars([dict(t=t, open=d['open'], high=d['high'], low=d['low'], close=d['close'], volume=d.get('volume', 0))])
    except Exception as ex:
        return jsonify({'success': False, 'error': f'bad bar: {ex}'[:160]}), 400
    if n: threading.Thread(target=_prop_step, daemon=True).start()
    return jsonify({'success': True, 'added': n})


def _prop_step():
    try: PL.on_bar()
    except Exception as ex: print('prop on_bar failed', repr(ex)[:300], flush=True)


@app.route('/api/prop/state')
def prop_state():
    ok, err = _admin()
    if not ok: return err
    return jsonify({'success': True, **PL.status()})


@app.route('/api/prop/act', methods=['POST'])
def prop_act():
    ok, err = _admin()
    if not ok: return err
    d = request.get_json(silent=True) or {}
    if d.get('action') not in ('confirm', 'skip'): return jsonify({'success': False, 'error': 'action must be confirm or skip'}), 400
    good, msg = PL.act(str(d.get('id', '')), d['action'], session.get('username', '?'))
    return jsonify({'success': good, 'message': msg})


@app.route('/api/prop/flatten', methods=['POST'])
def prop_flatten():
    ok, err = _admin()
    if not ok: return err
    good, msg = PL.flatten(session.get('username', '?'), 'kill switch')
    return jsonify({'success': good, 'message': msg})


@app.route('/api/prop/settings', methods=['POST'])
def prop_settings():
    ok, err = _admin()
    if not ok: return err
    d = request.get_json(silent=True) or {}
    with PL.LOCK:
        S = PL.load_state(); st = S['settings']
        if d.get('phase') in ('eval', 'funded'): st['phase'] = d['phase']
        for k in ('balance', 'floor'):
            if k in d:
                try: st[k] = float(d[k])
                except Exception: return jsonify({'success': False, 'error': f'{k} must be a number'}), 400
        if 'auto_flat' in d: st['auto_flat'] = bool(d['auto_flat'])
        if 'contract' in d:
            c = str(d['contract']).strip().upper()
            if c and not (c.startswith('MNQ') and len(c) == 8 and c[3] in 'HMUZ' and c[4:].isdigit()): return jsonify({'success': False, 'error': 'contract like MNQH2027, or blank for automatic'}), 400
            st['contract'] = c
        PL.save_state(S); PL.audit('settings', user=session.get('username', '?'), settings=st)
    return jsonify({'success': True, 'settings': st})


def _prop_house():
    """every 30 s: expire stale entries, 15:55 auto-flat; seed 60 days of NQ 15m history from Yahoo if the bar file is short (once an hour at most)."""
    last_seed = 0.0
    while True:
        try:
            PL.auto_flat_check()
            if len(PL.load_bars()) < 260 and time.time() - last_seed > 3600:
                last_seed = time.time(); print('prop seed bars:', PL.seed_bars(), flush=True)
        except Exception as ex: print('prop housekeeping failed', repr(ex)[:300], flush=True)
        time.sleep(30)


if not os.getenv('PROP_HOUSE_OFF'):
    threading.Thread(target=_prop_house, daemon=True).start()
