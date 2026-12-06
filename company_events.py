"""Dec 6 2026 (Rey: 'this is the stuff I want in my daily report and my signal, these are reasons why the trade may work').
Scheduled company events for the held names: investor / innovation days, FDA dates, conferences, index changes you add by hand to events_calendar.json
([{tk, date 'YYYY-MM-DD', time, title, kind, note, src}]), plus the automatic ones from Yahoo (next earnings date, ex-dividend date).
upcoming(tks, now=None, days=14) -> {tk: [event dicts sorted by date]}; line(e, now) -> one fact line.  Facts only, no forecast; every call is best-effort."""
import json, os, time
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); _C = {}
def _manual():
    try: return json.load(open(os.path.join(HERE, 'events_calendar.json')))
    except Exception: return []
def _yahoo(tk):
    h = _C.get(tk)
    if h and time.time() - h[0] < 6 * 3600: return h[1]
    out = []
    try:
        import yfinance as yf
        cal = yf.Ticker(tk).calendar or {}
        for d_ in (cal.get('Earnings Date') or [])[:1]: out.append(dict(tk=tk, date=str(pd.Timestamp(d_).date()), time='', title='Earnings', kind='earnings', note='', src='yahoo'))
        if cal.get('Ex-Dividend Date'): out.append(dict(tk=tk, date=str(pd.Timestamp(cal['Ex-Dividend Date']).date()), time='', title='Ex-dividend date', kind='dividend', note='', src='yahoo'))
    except Exception: pass
    _C[tk] = (time.time(), out); return out
def upcoming(tks, now=None, days=14):
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(); lo = now.normalize(); hi = lo + pd.Timedelta(days=days); res = {}
    man = _manual()
    for tk in tks:
        ev = [e for e in man if e.get('tk') == tk] + _yahoo(tk); seen = set(); keep = []
        for e in ev:
            try: d_ = pd.Timestamp(e['date'])
            except Exception: continue
            k = (e['date'], e.get('kind'))
            if lo <= d_ <= hi and k not in seen: seen.add(k); keep.append(e)
        res[tk] = sorted(keep, key=lambda e: e['date'])
    return res
def line(e, now=None):
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(); d_ = pd.Timestamp(e['date']); n = (d_ - now.normalize()).days
    when = 'today' if n == 0 else 'tomorrow' if n == 1 else f'in {n} days'
    return f"{d_:%a %b %d}{(' ' + e['time']) if e.get('time') else ''} ({when}): {e['title']}" + (f" - {e['note']}" if e.get('note') else '')
