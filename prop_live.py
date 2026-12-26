"""Live NQ prop engine, v1 (Dec 26 2026, research 894/895): the three calendar-flow models on the NQ 15m vector, with one-click order routing
to Tradovate prop accounts (Lucid / MFFU) through a TradersPost webhook.

Models (exactly as research 894, xs/report_894_flow_vector.py; entry = the 15m flip bar's close, exit = close of the bar that flips back, flat at 16:00):
  MEPM-V15  last trading day of the month, signal bar closing after the London 16:00 fix and by 15:45 ET, flip side = against REL
            (REL = SPY month-to-date minus ACWX month-to-date, both through the prior day's close)
  MEAM-V15  last trading day, signal bar closing 09:45 .. fix, flip side = against SPY month-to-date
  TOM-V15   first 3 trading days of the month, bull flips closing 09:45 .. 15:45
Size: 0.5 NQ x clip(ATR_REF / prior-day RTH ATR, .25, 4) = MNQ count (min 1), ATR_REF 154 (2019-21 median, research 892);
eval phase de-risk x clip(cushion^2, .3, 1) like the backtest (E2), funded x1.

Safety: nothing is sent unless PROP_LIVE=1 AND TRADERSPOST_WEBHOOK_URL is set (both set by Rey on Render); otherwise every confirm is a dry run that
logs the exact JSON it would send. Every entry carries a protective broker stop at the 15m vector level minus 1 x 15m ATR (the model itself exits on the
flip-back close; on the 2018-26 trades this stop cut the worst trade from -276 to -167 pts and left the total about unchanged). Entries and exits wait for a click; the 15:55 auto-flat is the
only order sent without one (prop accounts must be flat; it can be turned off in settings).
Bars arrive from a TradingView alert (pine/prop_bar_feed.pine) on NQ1! or MNQ1! 15m, one webhook per bar close; ETH bars are ignored.
"""
import json, os, sys, threading, time, uuid
import datetime as dt
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'xs'))
from vector_pine import run_state_machine   # xs/vector_pine.py, the same state machine the research used

ET, LDN = ZoneInfo('America/New_York'), ZoneInfo('Europe/London')
ATR_REF, BASE_NQ, MLL = 154.0, 0.5, 2000.0
WINDOW = 1500                                   # 15m RTH bars handed to the state machine (about 58 sessions); converges to the full-history state
DIR = os.getenv('PROP_DIR') or (os.path.join(os.environ['RENDER_DISK_PATH'], 'prop') if os.getenv('RENDER_DISK_PATH') else '/tmp/prop')
os.makedirs(DIR, exist_ok=True)
BARS_F, STATE_F, AUDIT_F = (os.path.join(DIR, x) for x in ('nq15_rth.csv', 'state.json', 'audit.jsonl'))
LOCK = threading.RLock()
# NYSE / CME equity-index full holidays (no RTH session)
HOLIDAYS = set(pd.to_datetime([
    '2026-01-01', '2026-01-19', '2026-02-16', '2026-04-03', '2026-05-25', '2026-06-19', '2026-07-03', '2026-09-07', '2026-11-26', '2026-12-25',
    '2027-01-01', '2027-01-18', '2027-02-15', '2027-03-26', '2027-05-31', '2027-06-18', '2027-07-05', '2027-09-06', '2027-11-25', '2027-12-24',
    '2028-01-17', '2028-02-21', '2028-04-14', '2028-05-29', '2028-06-19', '2028-07-04', '2028-09-04', '2028-11-23', '2028-12-25']).date)


# ---------------------------------------------------------------- calendar
def is_session(d): return d.weekday() < 5 and d not in HOLIDAYS
def sessions(a, b):
    out, d = [], a
    while d <= b:
        if is_session(d): out.append(d)
        d += dt.timedelta(days=1)
    return out
def last_session_of_month(d):
    end = (pd.Timestamp(d) + pd.offsets.MonthEnd(0)).date()
    return sessions(d.replace(day=1), end)[-1]
def first3(d): return d in sessions(d.replace(day=1), d.replace(day=1) + dt.timedelta(days=10))[:3]
def fix_minute(d):
    f = dt.datetime(d.year, d.month, d.day, 16, 0, tzinfo=LDN).astimezone(ET); return f.hour * 60 + f.minute
def front_month(d, root='MNQ'):
    """quarterly contract; roll on the Thursday 8 days before the 3rd-Friday expiry (CME equity-index roll)"""
    y = d.year
    for m, code in ((3, 'H'), (6, 'M'), (9, 'U'), (12, 'Z')):
        fr = [x for x in pd.date_range(dt.date(y, m, 1), dt.date(y, m, 21)) if x.weekday() == 4][2].date()
        if d < fr - dt.timedelta(days=8): return f'{root}{code}{y}'
    return f'{root}H{y + 1}'


# ---------------------------------------------------------------- state / audit
def _default_state():
    return dict(signals=[], position=None, settings=dict(phase='eval', balance=0.0, floor=-MLL, auto_flat=True, contract=''),
                last_bar=None, day_info={}, model_pos={})
def load_state():
    try: return json.load(open(STATE_F))
    except Exception: return _default_state()
def save_state(S):
    tmp = STATE_F + '.tmp'; json.dump(S, open(tmp, 'w'), default=str); os.replace(tmp, STATE_F)
def audit(event, **kw):
    rec = dict(t=dt.datetime.now(ET).isoformat(timespec='seconds'), event=event, **kw); line = json.dumps(rec, default=str)
    print('PROP', line, flush=True)                                          # Render keeps stdout logs even if /tmp is wiped
    with open(AUDIT_F, 'a') as f: f.write(line + '\n')


# ---------------------------------------------------------------- bars
def load_bars():
    try: B = pd.read_csv(BARS_F, parse_dates=['t'])
    except Exception: B = pd.DataFrame(columns=['t', 'open', 'high', 'low', 'close', 'volume'])
    return B
def seed_bars():
    """first start: 60 days of NQ=F 15m from Yahoo (history only - live bars come from TradingView). Returns rows added."""
    import yfinance as yf
    d = yf.download('NQ=F', period='60d', interval='15m', auto_adjust=False, progress=False, prepost=True)
    if d is None or not len(d): return 0
    if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
    d.index = pd.to_datetime(d.index); d.index = (d.index.tz_convert(ET) if d.index.tz is not None else d.index.tz_localize('UTC').tz_convert(ET)).tz_localize(None)
    rows = [dict(t=t, open=r.Open, high=r.High, low=r.Low, close=r.Close, volume=r.Volume) for t, r in d.iterrows()]
    return add_bars(rows, source='seed')
def add_bars(rows, source='feed'):
    """rows: dicts with t (bar OPEN time, ET naive), open, high, low, close, volume. Keeps RTH 15m bars (09:30 .. 15:45 opens). Returns count added."""
    with LOCK:
        B = load_bars(); have = set(B.t.astype(str)) if len(B) else set(); new = []
        for r in rows:
            t = pd.Timestamp(r['t']); m = t.hour * 60 + t.minute
            if not (570 <= m <= 945) or m % 15 or not is_session(t.date()): continue
            if str(t) in have: continue
            new.append(dict(t=t, open=float(r['open']), high=float(r['high']), low=float(r['low']), close=float(r['close']), volume=float(r.get('volume') or 0)))
        if not new: return 0
        B = pd.concat([B, pd.DataFrame(new)]).sort_values('t').drop_duplicates('t', keep='last').tail(20000)
        B.to_csv(BARS_F, index=False)
        return len(new)


# ---------------------------------------------------------------- daily inputs
_DAILY = {'k': None, 'v': None}
def daily_inputs(d):
    """REL and SPY month-to-date through the prior session, for the month whose last session is d. Cached per day."""
    if _DAILY['k'] == d: return _DAILY['v']
    import yfinance as yf
    x = yf.download(['SPY', 'ACWX'], start=str(d - dt.timedelta(days=70)), end=str(d), auto_adjust=False, progress=False)['Close']
    x.index = pd.to_datetime(x.index).date; x = x[[i < d for i in x.index]].dropna()
    p0 = x[[i < d.replace(day=1) for i in x.index]].iloc[-1]; p1 = x.iloc[-1]
    v = dict(spym=float(p1.SPY / p0.SPY - 1), rel=float((p1.SPY / p0.SPY - 1) - (p1.ACWX / p0.ACWX - 1)), asof=str(x.index[-1]))
    _DAILY.update(k=d, v=v); return v
def day_info(d, B):
    """what today can trade: flags, directions, ATR-based size and stop width"""
    info = dict(day=str(d), ld=d == last_session_of_month(d), tom=first3(d), fix=fix_minute(d))
    R = B[B.t.dt.date < d].copy(); R['d'] = R.t.dt.date
    g = R.groupby('d').agg(h=('high', 'max'), l=('low', 'min'))
    rng = (g.h - g.l); info['atr'] = float(rng.tail(14).mean()) if len(rng) >= 14 else float('nan'); info['adr20'] = float(rng.tail(20).mean()) if len(rng) >= 20 else float('nan')
    if info['ld']:
        try: v = daily_inputs(d); info.update(pm_side=-int(np.sign(v['rel'])), am_side=-int(np.sign(v['spym'])), rel=v['rel'], spym=v['spym'], daily_asof=v['asof'])
        except Exception as ex: info.update(pm_side=0, am_side=0, daily_err=str(ex)[:120])
    return info


# ---------------------------------------------------------------- the models (shared by live and the backtest replay)
def model_trades(q, reg, info_of, live=False):
    """q: 15m RTH bars (t = bar open), reg: vector state per bar, info_of(day) -> day_info dict.
    Returns entries/exits exactly as research 894: list of dicts(model, day, i_entry, side, entry, i_exit, exit, pts_gross)."""
    t = pd.DatetimeIndex(q.t); c = q.close.values; day = t.date; endm = (t + pd.Timedelta('15min')).hour * 60 + (t + pd.Timedelta('15min')).minute
    last = np.r_[day[1:] != day[:-1], True]; out = []
    if live: last[-1] = endm[-1] >= 960                                       # newest live bar: last only if it is the 15:45 bar
    for i in range(201, len(q)):
        sd = 1 if (reg[i] == 1 and reg[i - 1] != 1) else -1 if (reg[i] == -1 and reg[i - 1] != -1) else 0
        if not sd or last[i]: continue
        inf = info_of(day[i])
        if not inf: continue
        models = []
        if inf.get('ld'):
            if endm[i] > inf['fix'] and endm[i] <= 945 and sd == inf.get('pm_side'): models.append('MEPM-V15')
            if 585 <= endm[i] <= inf['fix'] and sd == inf.get('am_side'): models.append('MEAM-V15')
        if inf.get('tom') and 585 <= endm[i] <= 945 and sd == 1: models.append('TOM-V15')
        if not models: continue
        j = i + 1
        while j < len(q) and reg[j] == reg[i] and not last[j] and day[j] == day[i]: j += 1
        done = j < len(q) and day[j] == day[i]
        for mname in models:
            out.append(dict(model=mname, day=day[i], i_entry=i, t_entry=t[i] + pd.Timedelta('15min'), side=sd, entry=float(c[i]),
                            i_exit=j if done else None, t_exit=(t[j] + pd.Timedelta('15min')) if done else None, exit=float(c[j]) if done else None,
                            pts_gross=float(sd * (c[j] - c[i])) if done else None, why=('flat 16:00' if done and last[j] else 'vector flip') if done else None))
    return out
def size_mnq(info, settings):
    a = info.get('atr')
    if not a or not np.isfinite(a): return 1
    nq = BASE_NQ * float(np.clip(ATR_REF / a, .25, 4.0))
    if settings.get('phase', 'eval') == 'eval':
        cu = (float(settings.get('balance') or 0) - float(settings.get('floor') or -MLL)) / MLL; nq *= float(np.clip(cu ** 2, .3, 1.0))
    return max(1, int(round(nq * 10)))


# ---------------------------------------------------------------- live step (called after each new bar)
def on_bar(now=None):
    """re-run the vector on the latest window; queue entry / exit signals for the newest closed bar. Returns new signals."""
    with LOCK:
        S = load_state(); B = load_bars()
        if len(B) < 260: return []
        q = B.tail(WINDOW).reset_index(drop=True); reg, lv, atr15, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=np.arange(len(q)))); reg = np.asarray(reg); lv = np.asarray(lv, float); atr15 = np.asarray(atr15, float)
        i = len(q) - 1; tb = pd.Timestamp(q.t.iat[i]); d = tb.date(); new = []
        S['last_bar'] = str(tb); S['state_now'] = int(reg[i]); S['vector_level'] = float(lv[i]) if lv[i] == lv[i] else None
        if S.get('day_info', {}).get('day') != str(d): S['day_info'] = day_info(d, B)
        inf = S['day_info']; is_last = (tb.hour * 60 + tb.minute) == 945
        # exits for open model positions: flip back or the 15:45 bar (closes 16:00)
        for mname, p in list(S.get('model_pos', {}).items()):
            if int(reg[i]) != int(p['side']) or is_last:
                ent = next((s for s in reversed(S['signals']) if s['kind'] == 'entry' and s['model'] == mname), None)
                S['model_pos'].pop(mname, None)
                if ent is not None and ent['status'] == 'pending':                  # never sent: nothing to exit
                    ent['status'] = 'expired (vector flipped back before confirm)'; continue
                if ent is not None and not str(ent['status']).startswith(('sent', 'confirmed')): continue
                sig = dict(id=uuid.uuid4().hex[:10], kind='exit', model=mname, side=-int(p['side']), qty=int(p['qty']), ref=float(q.close.iat[i]),
                           why='16:00 flat' if is_last else 'vector flipped back', created=dt.datetime.now(ET).isoformat(timespec='seconds'), bar=str(tb), status='pending')
                new.append(sig)
        # entries on a fresh flip at this bar
        sd = 1 if (reg[i] == 1 and reg[i - 1] != 1) else -1 if (reg[i] == -1 and reg[i - 1] != -1) else 0
        if sd and not is_last:
            got = [x for x in model_trades(q, reg, lambda dd: inf if str(dd) == inf['day'] else None, live=True) if x['i_entry'] == i]
            busy = bool(S.get('model_pos'))
            for x in got:
                qty = size_mnq(inf, S['settings']); adr = inf.get('adr20') or inf.get('atr') or 0
                # protective broker stop = the 15m vector level at entry minus 1 x 15m ATR (research check Dec 26: on the 105 flow trades 2018-26 it stops 13 early,
                # total +3,571 vs +3,368 pts, worst trade -167 vs -276); falls back to 1.0 x the 20-day range if the level is missing
                if np.isfinite(lv[i]) and np.isfinite(atr15[i]): stop = round((lv[i] - x['side'] * 1.0 * atr15[i]) * 4) / 4
                else: stop = round((x['entry'] - x['side'] * 1.0 * adr) * 4) / 4 if adr else None
                sig = dict(id=uuid.uuid4().hex[:10], kind='entry', model=x['model'], side=x['side'], qty=qty, ref=x['entry'], stop=stop,
                           why=f"{x['model']} {'long' if x['side'] > 0 else 'short'} on the 15m flip", created=dt.datetime.now(ET).isoformat(timespec='seconds'),
                           bar=str(tb), status='pending' if not busy else 'blocked (one position at a time)')
                new.append(sig)
                if not busy: S.setdefault('model_pos', {})[x['model']] = dict(side=x['side'], qty=qty, entry=x['entry'], since=str(tb)); busy = True
        for s in new: audit('signal', **s)
        S['signals'] = (S.get('signals', []) + new)[-200:]; save_state(S)
        return new


# ---------------------------------------------------------------- orders (TradersPost)
def live_enabled(): return os.getenv('PROP_LIVE') == '1' and bool(os.getenv('TRADERSPOST_WEBHOOK_URL'))
def payload(sig, settings):
    tk = settings.get('contract') or front_month(dt.datetime.now(ET).date())
    if sig['kind'] == 'exit' or sig['kind'] == 'flatten':
        p = dict(ticker=tk, action='exit')
        if sig.get('qty'): p['quantity'] = int(sig['qty'])
    else:
        p = dict(ticker=tk, action='buy' if sig['side'] > 0 else 'sell', quantity=int(sig['qty']), orderType='market', signalPrice=sig.get('ref'))
        if sig.get('stop'): p['stopLoss'] = dict(type='stop', stopPrice=float(sig['stop']))
    return p
def send(sig, user='?'):
    """send one signal; returns (ok, message). Dry run unless live_enabled()."""
    with LOCK:
        S = load_state(); p = payload(sig, S['settings'])
        if not live_enabled():
            audit('dry_run', user=user, id=sig.get('id'), payload=p); return True, 'dry run (PROP_LIVE is off): ' + json.dumps(p)
        import requests
        try:
            r = requests.post(os.environ['TRADERSPOST_WEBHOOK_URL'], json=p, timeout=10); ok = 200 <= r.status_code < 300
            audit('sent' if ok else 'send_failed', user=user, id=sig.get('id'), payload=p, status=r.status_code, body=r.text[:300])
            return ok, f'TradersPost {r.status_code}: {r.text[:160]}'
        except Exception as ex:
            audit('send_error', user=user, id=sig.get('id'), payload=p, err=str(ex)[:200]); return False, str(ex)[:160]
def act(sig_id, action, user='?'):
    """confirm / skip a pending signal"""
    with LOCK:
        S = load_state(); sig = next((s for s in S['signals'] if s['id'] == sig_id), None)
        if not sig: return False, 'unknown signal'
        if sig['status'] != 'pending': return False, f"signal is {sig['status']}"
        if action == 'skip':
            sig['status'] = 'skipped'
            if sig['kind'] == 'entry': S.get('model_pos', {}).pop(sig['model'], None)
            save_state(S); audit('skip', user=user, id=sig_id); return True, 'skipped'
        ok, msg = send(sig, user)
        sig['status'] = ('sent' if live_enabled() else 'confirmed (dry run)') if ok else 'failed'; sig['msg'] = msg; sig['acted'] = dt.datetime.now(ET).isoformat(timespec='seconds')
        if ok and sig['kind'] == 'entry': S['position'] = dict(model=sig['model'], side=sig['side'], qty=sig['qty'], ref=sig['ref'], stop=sig.get('stop'), at=sig['acted'])
        if ok and sig['kind'] == 'exit': S['position'] = None
        save_state(S); return ok, msg
def flatten(user='?', why='kill switch'):
    with LOCK:
        S = load_state(); ok, msg = send(dict(id='flatten-' + uuid.uuid4().hex[:6], kind='flatten'), user)
        for s in S['signals']:
            if s['status'] == 'pending': s['status'] = 'cancelled (flatten)'
        S['model_pos'] = {}; S['position'] = None if ok else S.get('position'); save_state(S); audit('flatten', user=user, why=why, ok=ok); return ok, msg
def auto_flat_check():
    """housekeeping every ~30 s: expire entries pending > 20 min (price has moved on); 15:55 ET flatten if a confirmed position is still open."""
    n = dt.datetime.now(ET)
    with LOCK:
        S = load_state(); ch = False
        for s in S['signals']:
            if s['status'] == 'pending' and s['kind'] == 'entry' and (n - dt.datetime.fromisoformat(s['created'])).total_seconds() > 1200:
                s['status'] = 'expired (not confirmed within 20 min)'; S.get('model_pos', {}).pop(s['model'], None); ch = True
        if ch: save_state(S)
    if S['settings'].get('auto_flat', True) and S.get('position') and n.weekday() < 5 and (n.hour, n.minute) >= (15, 55) and n.hour < 17:
        return flatten('auto', '15:55 auto-flat')
    return None
def status():
    S = load_state(); S['live'] = live_enabled(); S['webhook_set'] = bool(os.getenv('TRADERSPOST_WEBHOOK_URL')); S['feed_token_set'] = bool(os.getenv('PROP_FEED_TOKEN'))
    S['contract_now'] = S['settings'].get('contract') or front_month(dt.datetime.now(ET).date()); S['n_bars'] = int(len(load_bars())); return S
