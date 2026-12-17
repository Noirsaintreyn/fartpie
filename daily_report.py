"""Morning report (Oct 25 2026): a written report of the book, built once at 09:00 ET.
  analysis()  -> a dict (market overview + one write-up per position); saved to live/analysis.json, served on the website
  build()     -> the same report as PNG pages for Discord (09:00 post and /brief)
Cover: the book, sector ETFs with their daily + weekly trend, SPY / QQQ, today's US calendar and top market news.
One section per position: the model read (15m / 1h / daily trend, HAR range, earnings), why we hold, what we want to see,
why it would fail, and the news on the name (Massive, with sentiment) and its sector (Helious).
The expected day range is not frozen here: the website recomputes it on every scan from today's extremes so far."""
import os, re, json, textwrap, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ETFS = ['XLK', 'XLC', 'XLY', 'XLF', 'XLV', 'XLP', 'XLI', 'XLE', 'XLU', 'XLB', 'XLRE']
ETF_NAME = {'XLK': 'Technology', 'XLC': 'Communication', 'XLY': 'Discretionary', 'XLF': 'Financials', 'XLV': 'Health Care', 'XLP': 'Staples', 'XLI': 'Industrials',
            'XLE': 'Energy', 'XLU': 'Utilities', 'XLB': 'Materials', 'XLRE': 'Real Estate', 'SPY': 'S&P 500', 'QQQ': 'Nasdaq 100'}


# ================================================================ data
def _daily_states(LS):
    """daily + weekly trend state, 1d / 5d / 1m returns for the sector ETFs, SPY, QQQ (completed sessions only)"""
    import yfinance as yf
    tk = ETFS + ['SPY', 'QQQ']
    Y = yf.download(tk, period='2y', interval='1d', progress=False, auto_adjust=True, group_by='ticker')
    now = LS.now_et(); out = {}
    for t in tk:
        try: x = Y[t].dropna().copy()
        except Exception: continue
        x.index = x.index.tz_localize(None) if x.index.tz is not None else x.index
        if now.hour * 60 + now.minute < LS.RTH1: x = x[x.index < now.normalize()]
        if len(x) < 120: continue
        d = x.rename(columns=str.lower).reset_index().rename(columns={'Date': 'dt', 'index': 'dt'})[['dt', 'open', 'high', 'low', 'close']]
        dv = LS.vec(d); w = x.rename(columns=str.lower).resample('W-FRI').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}).dropna().reset_index().rename(columns={'Date': 'dt', 'index': 'dt'})
        wv = LS.vec(w); c = x.Close if 'Close' in x else x['close']
        out[t] = dict(d=int(dv.reg.iloc[-1]), w=int(wv.reg.iloc[-1]), r1=float(c.iloc[-1] / c.iloc[-2] - 1), r5=float(c.iloc[-1] / c.iloc[-6] - 1), r21=float(c.iloc[-1] / c.iloc[-22] - 1))
    return out

def _stock_daily_state(LS, H):
    m = H.dt.dt.hour * 60 + H.dt.dt.minute; R = H[(m >= LS.RTH0) & (m < LS.RTH1)]
    D = R.groupby(R.dt.dt.normalize()).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last')).reset_index()
    D.columns = ['dt', 'open', 'high', 'low', 'close']
    if len(D) < 60: return None
    return int(LS.vec(D).reg.iloc[-1])

def _moves(LS, H):
    """last-session and 5-session % move of a stock, from regular-hours daily closes"""
    try:
        m = H.dt.dt.hour * 60 + H.dt.dt.minute; R = H[(m >= LS.RTH0) & (m < LS.RTH1)]; c = R.groupby(R.dt.dt.normalize())['close'].last()
        return (float(c.iloc[-1] / c.iloc[-2] - 1) * 100, float(c.iloc[-1] / c.iloc[-6] - 1) * 100) if len(c) >= 6 else (None, None)
    except Exception: return (None, None)

def _news(LS, held):
    """Helious feed once: items per held ticker, per held sector, top market items, US calendar"""
    try: items = LS.helious('/v1/feed', dict(limit=100)).get('data', {}).get('items', [])
    except Exception: items = []
    def txt(it): return f"{it.get('title', '')} {it.get('text', '')}"
    per = {}
    for t in held:
        pat = rf'\b{t}\b' + (f"|{LS.HEL_NAMES[t]}" if t in LS.HEL_NAMES else '')
        per[t] = [it for it in items if re.search(pat, txt(it), re.I)][:3]
    sec = {}
    for t in held:
        sc = LS.sector_of(t)
        if sc in LS.SECTOR_WORDS:
            sec[t] = [it for it in sorted(items, key=lambda it: -abs(it.get('score', 0) or 0)) if abs(it.get('score', 0) or 0) >= 1 and re.search(LS.SECTOR_WORDS[sc], txt(it), re.I)
                      and it not in per[t]][:2]
    top = sorted(items, key=lambda it: -abs(it.get('score', 0) or 0))[:4]
    cal = []
    try:
        ev = LS.helious('/v1/calendar', dict(days_back=0, days_ahead=1, country='US', limit=40), ttl=3600).get('data', {}).get('events', [])
        cal = [e for e in ev if e.get('impact') == 'High' or (e.get('impact') == 'Medium' and e.get('type') != 'auction')][:7]
    except Exception: pass
    return per, sec, top, cal, bool(items)

def _when(it):
    try: return pd.Timestamp(it['created_at']).tz_convert('America/New_York').strftime('%a %H:%M')
    except Exception: return ''

def _state_word(s): return 'up' if s == 1 else 'down' if s == -1 else 'n/a'
def _trend(s): return 'rising' if s == 1 else 'falling' if s == -1 else 'unclear'
def _clip(t, n): return t if len(t) <= n else t[:n].rsplit(' ', 1)[0].rstrip(',;:') + '…'
def _pc(v): return f"{v:+.1%}".replace('-', '−')


# ================================================================ the written analysis
def _market_text(E, mine, cal, top, have_news):
    if not E: return 'Market data was unavailable this morning.'
    s, q = E.get('SPY'), E.get('QQQ'); p = []
    if s and q:
        both = s['d'] == q['d'] == s['w'] == q['w']
        if both:
            soft = (s['d'] == 1 and s['r5'] < 0) or (s['d'] == -1 and s['r5'] > 0)
            p.append(f"The broad market is {'trending higher' if s['d'] == 1 else 'under pressure'} on both the daily and weekly charts" + (", though the past five sessions ran the other way" if soft else '')
                     + f": the S&P 500 is {_pc(s['r5'])} over that stretch and the Nasdaq 100 {_pc(q['r5'])}.")
        else: p.append(f"The S&P 500 is {_trend(s['d'])} on the daily chart and {_trend(s['w'])} on the weekly ({_pc(s['r5'])} over five sessions); the Nasdaq 100 is {_trend(q['d'])} daily and {_trend(q['w'])} weekly ({_pc(q['r5'])}).")
    sec = sorted([t for t in ETFS if t in E], key=lambda t: -E[t]['r5'])
    if len(sec) >= 4:
        lead = ' and '.join(f"{ETF_NAME[t].lower()} ({_pc(E[t]['r5'])})" for t in sec[:2]); lag = ' and '.join(f"{ETF_NAME[t].lower()} ({_pc(E[t]['r5'])})" for t in sec[-2:][::-1])
        up = sum(E[t]['d'] == 1 for t in sec)
        p.append(f"Over the past week leadership has come from {lead}, while {lag} have lagged; {up} of {len(sec)} sectors are in a daily uptrend.")
    held = [t for t in mine if t in E]
    if held:
        grp = {}
        for t in held: grp.setdefault((E[t]['d'], E[t]['w']), []).append(ETF_NAME[t].lower())
        def names(v): return v[0] if len(v) == 1 else ', '.join(v[:-1]) + ' and ' + v[-1]
        parts = []
        for (d, w), v in grp.items():
            verb = 'is' if len(v) == 1 else 'are'
            parts.append(f"{names(v)} {verb} {_trend(d)} on both timeframes" if d == w else f"{names(v)} {verb} {_trend(d)} on the daily chart but {_trend(w)} on the weekly")
        txt = '; '.join(parts); p.append('Of the sectors we hold, ' + txt + '.')
    hi = [e for e in cal if e.get('impact') == 'High' and e.get('type') != 'auction']
    if hi: p.append('The calendar carries ' + ', '.join(f"{e.get('title', '')} at {pd.Timestamp(e['datetime_utc']).tz_convert('America/New_York'):%H:%M}" for e in hi[:4]) + ', any of which can move the whole tape.')
    elif have_news: p.append('There are no high-impact US releases on the calendar today.')
    return ' '.join(p)

def _position(LS, r, x, E, per, sec, cal, now, fetch):
    H = r['H']; t = r['base']; sig = x.get('sig', np.nan)
    et = H.dt.iloc[r['e']] if r['e'] is not None else None
    dstate = _stock_daily_state(LS, H); etf = LS.SECTOR_ETF.get(LS.sector_of(t)); es = E.get(etf, {})
    since = min(now - pd.Timedelta(days=5), (et - pd.Timedelta(days=2)) if et is not None else now)
    allnews = [dict(a_, ts=pd.Timestamp(a_['t']).tz_convert('America/New_York').tz_localize(None)) for a_ in (LS.stock_news(t, since, limit=100) if fetch else []) if a_.get('n', 9) <= 4]
    sn = [a_ for a_ in allnews if now - pd.Timedelta(days=5) <= a_['ts'] <= now]                  # one call per name (free plan: 5 a minute)
    sn = sorted(sn, key=lambda a_: (a_['sent'] in (None, 'neutral'), a_.get('n', 9), -a_['ts'].value))      # opinionated, on-name, recent first
    npos, nneg = sum(a_['sent'] == 'positive' for a_ in sn), sum(a_['sent'] == 'negative' for a_ in sn); nneu = len(sn) - npos - nneg
    ent = [a_ for a_ in allnews if et is not None and et - pd.Timedelta(days=2) <= a_['ts'] <= et + pd.Timedelta(hours=6)]
    try: ev = [e for e in LS.earn_events(t) if not e[2] and e[0] > now] if fetch else []
    except Exception: ev = []
    nxt = min(ev, key=lambda e: e[0])[0] if ev else None
    room = r['last'] / r['stop'] - 1; basis = 'hourly' if r['h1'] else '15-minute'; pk = r.get('peak', 0) or 0
    below = room < 0 or r['action'] == 'SELL'
    # why we hold
    why = (f"We bought {t} on {et:%A, %B %d} at {r['px']:.2f}, when its short-term trend turned higher." if et is not None else f"We bought {t} at {r['px']:.2f}, when its short-term trend turned higher.")
    why += f" The position has reached {_pc(pk)} at its best and stands at {_pc(r['pnl'])} this morning."
    why += (" Having cleared +2% with the hourly trend confirming, the stop now trails on hourly closes, which gives an established trend room to develop."
            if r['h1'] else " Until the trade clears +2% with the hourly trend confirming, the stop trails on 15-minute closes.")
    if pk >= LS.LOCK_K: why += f" Because it ran more than 5% at its best, a profit lock is in force: surrendering half of the peak gain closes the position at the next open."
    if ent: why += f" Around the entry, {ent[0]['pub'] or 'the press'} ran “{ent[0]['title'][:120]}”" + (f", read as {ent[0]['sent']} for the stock." if ent[0]['sent'] else '.')
    # what we want to see
    want = (f"We want closes to hold above {r['stop']:.2f}, {room:.1%} beneath the last price, and a pattern of higher lows on the {basis} chart." if not below
            else f"The price ({r['last']:.2f}) is already beneath the stop ({r['stop']:.2f}); only a recovery above it before the open would keep the trade alive.")
    if sig == sig: want += f" A normal session for {t} spans about {1.665 * sig:.1%}, so moves inside that band are noise rather than signal."
    if etf: want += (f" A rising {ETF_NAME.get(etf, etf).lower()} sector ({etf}) is a tailwind." if es.get('d') == 1 else f" Its sector ({etf}) is falling on the daily chart, so {t} must keep outperforming its peers.")
    if npos > nneg: want += f" Coverage this week has leaned positive ({npos} favourable articles against {nneg} unfavourable)."
    elif nneg > npos: want += f" Coverage this week has leaned negative ({nneg} against {npos}), so price is carrying the trade against the headlines."
    # why it would fail
    fail = f"The trade ends on {'an hourly' if r['h1'] else 'a 15-minute'} close below {r['stop']:.2f}, which sells at the next open" + (" — it is already below that level, so it sells at 09:30." if below else '.')
    warn = ["the 15-minute trend rolling over while the hourly holds", "the daily trend turning lower"]
    if etf: warn.append(f"{etf} turning down on the daily chart")
    warn.append('negative news on the name')
    hi = [e.get('title', '')[:40] for e in cal if e.get('impact') == 'High' and e.get('type') != 'auction']
    if hi: warn.append(f"today's high-impact releases ({', '.join(hi[:3])}), which can gap the whole market")
    if nxt is not None and (nxt - now).days <= 10: warn.append(f"earnings on {nxt:%B %d}; if the stock is up 3% or more but by less than its usual earnings move, it is sold at the prior close")
    fail += ' Earlier warning signs would be ' + ', '.join(warn[:-1]) + (', and ' if len(warn) > 1 else '') + warn[-1] + '.'
    news = [dict(t=f"{pd.Timestamp(a_['t']).tz_convert('America/New_York'):%a %H:%M}", title=a_['title'], pub=a_.get('pub', ''), sent=a_['sent'], why=_clip(a_.get('why') or '', 230),
                 url=a_.get('url', '')) for a_ in sn[:4]]
    news += [dict(t=_when(it), title=it.get('title', ''), pub='sector' if it in sec.get(t, []) else 'name', sent='negative' if (it.get('score') or 0) <= -3 else None, why=it.get('helious_read', '') or '', url='')
             for it in (per.get(t, []) + sec.get(t, []))[:2]]
    return dict(tk=t, pnl=round(float(r['pnl']) * 100, 2), last=round(float(r['last']), 2), entry=round(float(r['px']), 2), stop=round(float(r['stop']), 2),
                basis=basis, peak=round(pk * 100, 2), sector=LS.sector_of(t), etf=etf, entered=f'{et:%a %b %d %H:%M}' if et is not None else '', entered_ts=str(et) if et is not None else '', track='1h' if r['h1'] else '15m',
                selling=bool(below), lock=bool(pk >= LS.LOCK_K), day=_moves(LS, H)[0], wk=_moves(LS, H)[1],
                read=dict(t15=_state_word(int(H.reg.iloc[-1])), t1h=_state_word(int(H.s1.iloc[-1])), td=_state_word(dstate),
                          sec_d=_state_word(es.get('d')), sec_w=_state_word(es.get('w')), vol=LS.vol_word(x.get('pct', .5)), vol_pct=round(float(x.get('pct', .5)) * 100),
                          day_range=round(1.665 * sig * 100, 2) if sig == sig else None, earnings=f'{nxt:%a %b %d}' if nxt is not None else None),
                why=why, want=want, fail=fail, news=news, counts=dict(pos=npos, neg=nneg, neu=nneu), _sn=sn, _ent=ent, _sig=sig)

# ================================================================ expectations (Nov 4 2026): what we are looking for, from what the backtest taught us
HERE = os.path.dirname(os.path.abspath(__file__))
SEMI = {'NVDA', 'AMD', 'AVGO', 'MU', 'LRCX', 'QCOM', 'SMCI', 'AMAT', 'KLAC', 'MRVL', 'ON', 'TXN', 'INTC', 'ARM', 'ADI', 'NXPI', 'MCHP'}
def _tables():
    try: return json.load(open(os.path.join(HERE, 'live_data', 'expect_tables.json')))
    except Exception: return {}

def _regime_now(fetch=True):
    """the market regime the backtest used: SPY above its 200d (prior close) x VIX / VIX3M > 1 (stress); plus SPY 20d direction"""
    if not fetch: return None
    try:
        import yfinance as yf
        d = yf.download(['SPY', '^VIX', '^VIX3M'], period='14mo', interval='1d', progress=False, auto_adjust=True)['Close'].dropna(how='all').ffill()
        d = d.iloc[:-1] if pd.Timestamp.now(tz='America/New_York').hour < 16 and len(d) and d.index[-1].date() == pd.Timestamp.now(tz='America/New_York').date() else d   # completed sessions only
        spy = d['SPY']; up = bool(spy.iloc[-1] > spy.rolling(200).mean().iloc[-1]); vts = float(d['^VIX'].iloc[-1] / d['^VIX3M'].iloc[-1]); m20 = float(spy.iloc[-1] / spy.iloc[-21] - 1)
        name = ('calm bull' if vts <= 1 else 'bull+stress') if up else ('bear calm' if vts <= 1 else 'bear+stress')
        return dict(name=name, spy_above_200d=up, vix_vix3m=round(vts, 3), spy_20d=round(m20 * 100, 2), asof=f'{d.index[-1]:%Y-%m-%d}')
    except Exception: return None

def _ledger_check(LS, held):
    """the book on this report must be the ledger's open set. Two hosts (Mac / Render) each keep a ledger.json; if they differ the books diverge."""
    out = dict(ok=None, note='ledger not readable')
    try:
        LG = {k: v for k, v in LS.ledger_load().items() if not k.startswith('__') and isinstance(v, dict)}
        opn = {(v['tk'], v.get('track', '15m')) for v in LG.values() if v.get('status') == 'open'}
        mine = {(r['base'], '1h' if r['h1'] else '15m') for r in held}
        import hashlib
        raw = open(LS.LEDGER, 'rb').read() if os.path.exists(LS.LEDGER) else b''
        seed = open(os.path.join(HERE, 'live_data', 'ledger_seed.json'), 'rb').read() if os.path.exists(os.path.join(HERE, 'live_data', 'ledger_seed.json')) else b'x'
        t0s = sorted(str(v.get('t0', '')) for v in LG.values())
        miss, extra = sorted(opn - mine), sorted(mine - opn)
        out = dict(ok=not miss and not extra, n=len(LG), n_open=len(opn), first=t0s[0] if t0s else '', last=t0s[-1] if t0s else '', sha=hashlib.sha1(raw).hexdigest()[:8], is_seed=raw == seed,
                   in_ledger_not_book=[f'{a} {b}' for a, b in miss], in_book_not_ledger=[f'{a} {b}' for a, b in extra], path=LS.LEDGER)
        out['note'] = ('ledger and book agree' if out['ok'] else 'BOOK DOES NOT MATCH THE LEDGER') + (' · ledger is the Oct 21 seed: the disk was reset' if out['is_seed'] else '')
    except Exception as ex: out['note'] = f'ledger check failed: {str(ex)[:60]}'
    return out

def _cellstr(c, base):
    if not c: return 'n/a'
    return f"{c['avg']:+.2f}% avg trade, {c['win']:.0f}% win, {c['big']:.1f}% runners (n {c['n']:,})"

def _age_cell(T, track, days):
    best = None
    for d in (15, 7, 3, 1, 0):
        if days >= d: best = d; break
    c = (T.get('age_track', {}).get(track, {}) or {}).get(str(best)) or (T.get('age', {}) or {}).get(str(best)); return best, c

def _expect(LS, P, held, meta, E, now, regime, rows=None, A_market=None):
    """forward-looking section: what each position needs, what the history says about positions like it, what would change the book"""
    T = _tables(); slots = meta['slots']; ratios = {k: v for k, v in (meta.get('ratios') or {}).items() if v == v}
    rank = {k: i + 1 for i, k in enumerate(sorted(ratios, key=lambda k: -ratios[k]))}
    pos = []
    for p in P:
        et = pd.Timestamp(p['entered_ts']) if p.get('entered_ts') else None; age = (now - et).total_seconds() / 86400 if et is not None else 0.0
        b, c = _age_cell(T, p['track'], age)
        stop_gap = p['last'] / p['stop'] - 1; dr = (p['read'].get('day_range') or 0) / 100
        locked = p['stop'] / p['entry'] - 1; pk = p['peak'] / 100; px = p['entry']
        nxt = []
        if p['track'] == '15m': nxt.append(f"+2% ({px * 1.02:.2f}) with the hourly trend bull moves the stop to hourly closes" if p['pnl'] < 2 else "stop moves to hourly closes once the hourly trend confirms bull")
        if pk < LS.LOCK_K: nxt.append(f"+5% ({px * 1.05:.2f}) arms the profit lock")
        else: nxt.append(f"profit lock is on: it closes the trade if price falls to {px * (1 + LS.LOCK_G * pk):.2f} (half the peak gain)")
        e = p['read'].get('earnings'); ed = None
        if e:
            try:
                md = e.split(' ', 1)[-1]; d0 = pd.Timestamp(f'{md} {now.year}')                       # 'Thu Jan 28' has no year: next occurrence
                if d0 < now.normalize() - pd.Timedelta(days=1): d0 = pd.Timestamp(f'{md} {now.year + 1}')
                ed = (d0 - now.normalize()).days
            except Exception: ed = None
        ec = None if ed is None else ('<=3d to report' if ed <= 3 else '4-10d' if ed <= 10 else None)
        pos.append(dict(tk=p['tk'], track=p['track'], entry=px, lock_px=(px * (1 + LS.LOCK_G * pk) if pk >= LS.LOCK_K else None), age_days=round(age, 1), pnl=p['pnl'], peak=p['peak'], stop=p['stop'], last=p['last'], stop_gap_pct=round(stop_gap * 100, 2),
                        stop_gap_ranges=round(stop_gap / dr, 2) if dr else None, locked_pct=round(locked * 100, 2), ratio=round(ratios.get(p['tk'], float('nan')), 2) if p['tk'] in ratios else None,
                        ratio_rank=rank.get(p['tk']), age_bucket=b, age_stats=c, next_steps=nxt, earn_days=ed, earn_cell=(T.get('earn', {}) or {}).get(ec) if ec else None,
                        sector_cell=(T.get('sector', {}) or {}).get('semi') if p['tk'] in SEMI else None, selling=p['selling']))
    w = 1 / slots; invested = len(P) * w
    book = dict(slots=slots, n=len(P), invested=round(invested * 100), open_pnl=round(sum(x['pnl'] for x in pos) * w, 2), locked_if_all_stop=round(sum(x['locked_pct'] for x in pos) * w, 2),
                giveback=round((sum(x['pnl'] for x in pos) - sum(x['locked_pct'] for x in pos)) * w, 2), near_stop=[x['tk'] for x in pos if x['stop_gap_ranges'] is not None and x['stop_gap_ranges'] < 1.0],
                aged=[x['tk'] for x in pos if x['age_days'] >= 7])
    reg = None
    if regime:
        c = (T.get('regime', {}) or {}).get(regime['name']); reg = dict(regime, cell=c, base=T.get('all'))
    # candidates the book would take if a slot opened: flips today + names near a flip, best ratio first
    cand = []
    for r in (rows or []):
        if r.get('action') == 'BUY' and r['base'] not in {x['tk'] for x in pos}: cand.append(dict(tk=r['base'], kind='flip today', ratio=round(ratios.get(r['base'], float('nan')), 2), track=r.get('track', '15m')))
    for r in (rows or []):
        if r.get('track', '15m') == '15m' and r.get('action') == 'FLAT' and r.get('state15') == -1 and r.get('trig') == r.get('trig') and 'no new entries' not in str(r.get('note', '')) and r['base'] in ratios and r['base'] not in {x['tk'] for x in pos}:
            d = r['trig'] / r['last'] - 1 if r.get('last') else None
            if d is not None and 0 < d <= .02: cand.append(dict(tk=r['base'], kind=f'{d:.1%} below its trigger ({r["trig"]:.2f})', ratio=round(ratios[r['base']], 2), track='15m'))
    cand = sorted(cand, key=lambda z: -(z['ratio'] if z['ratio'] == z['ratio'] else 0))[:8]
    return dict(regime=reg, book=book, positions=pos, candidates=cand, full=len(P) >= slots, tables=dict(all=T.get('all'), runners=T.get('runners'), age=T.get('age'), tracks=T.get('tracks'), sector=T.get('sector'), earn=T.get('earn')))

def _expect_lines(X):
    """plain-language expectations for the page / site; every number comes from the backtest tables"""
    T = X['tables']; a = T.get('all') or {}; R = T.get('runners') or {}; L = []
    reg = X.get('regime')
    if reg and reg.get('cell'):
        c = reg['cell']; b = reg['base']; d = c['avg'] - b['avg']
        L.append(('REGIME', f"{reg['name']} (SPY {'above' if reg['spy_above_200d'] else 'below'} its 200d, VIX/VIX3M {reg['vix_vix3m']:.2f}). Entries taken in this regime since 2019: {_cellstr(c, b)} against {b['avg']:+.2f}% overall."
                  + (' Stress inside a bull trend is the one market state that paid in both halves of the sample (2019-21 and 2022-26).' if reg['name'] == 'bull+stress' else ' This is the ordinary state; no market filter has helped, so the rules run unchanged.')))
    bk = X['book']
    L.append(('BOOK', f"{bk['n']} of {bk['slots']} slots, {bk['invested']}% invested, open P&L {bk['open_pnl']:+.2f}% of equity. If every stop were hit today the book would keep {bk['locked_if_all_stop']:+.2f}% (gives back {bk['giveback']:.2f}%)."
              + (f" Closest to a stop (inside one normal day's range): {', '.join(bk['near_stop'])}." if bk['near_stop'] else ' No stop is inside one normal day\'s range.')))
    ag = T.get('age') or {}
    if ag.get('3') and ag.get('7'):
        L.append(('HOW IT PAYS', f"The edge is in holding. A typical trade lasts {R.get('med_days_all', 1):.1f} days and loses ({a.get('med', 0):+.2f}% median); {a.get('win', 0):.0f}% win. Trades still open after 3 days finish green {ag['3']['win']:.0f}% of the time (avg {ag['3']['avg']:+.1f}%); after 7 days {ag['7']['win']:.0f}% (avg {ag['7']['avg']:+.1f}%)."
                  f" Only {R.get('share_ge15', 1.3):.1f}% of trades run +15% or more, they hold about {R.get('med_days_runner', 23):.0f} days, and they carry about {R.get('share_of_pnl', 24):.0f}% of the gross profit. Nothing at entry identifies them, so the stops give every trade room."))
    tk = T.get('tracks') or {}
    if tk.get('1h') and tk.get('15m'): L.append(('TRACKS', f"Entries from the hourly track average {tk['1h']['avg']:+.2f}% with {tk['1h']['big']:.1f}% runners; 15-minute entries {tk['15m']['avg']:+.2f}% with {tk['15m']['big']:.1f}%. Both run together; each beats either alone."))
    if X['full'] and X['candidates']:
        L.append(('IF A SLOT OPENS', 'Slots are full, so new flips are tracked, not bought. If one opens, the first buy is the highest options ratio among confirmed flips: ' + ', '.join(f"{c['tk']} ({c['ratio']:.1f}, {c['kind']})" for c in X['candidates'][:5]) + f". A new entry averages {a.get('avg', 0):+.2f}% and loses most of the time; its value is the chance of a runner, not the first day."))
    elif X['candidates']:
        L.append(('NEXT BUYS', 'Open slots go to the highest options ratio among confirmed flips: ' + ', '.join(f"{c['tk']} ({c['ratio']:.1f}, {c['kind']})" for c in X['candidates'][:5]) + '.'))
    return L

def _site_book(LS, fetch=True):
    """the website's open book (what the site shows) via the worker's token: [(tk, track, t0, px)] or None"""
    if not fetch: return None
    url, tok = os.environ.get('BACKEND_URL', '').rstrip('/'), os.environ.get('SITE_TOKEN', '')
    if not url or not tok: return None
    try:
        import requests
        j = requests.get(f'{url}/api/site/book', headers={'X-Site-Token': tok}, timeout=20).json()
        if not j.get('success'): return None
        now = LS.now_et(); out = []
        for z in j.get('open_trades') or []:
            nm = z['name'].split(); tk, track = nm[0], ('1h' if len(nm) > 1 and nm[1] == '1h' else '15m')
            parts = z['entry'].split(); md, hm, px = parts[1], parts[2], float(parts[3])
            t0 = pd.Timestamp(f'{now.year}-{md} {hm}')
            if t0 > now + pd.Timedelta(days=1): t0 = t0 - pd.DateOffset(years=1)
            out.append((tk, track, t0, px))
        return out or None
    except Exception as ex: print(f'  ! site book: {str(ex)[:60]}'); return None

def _ledger_book(LS):
    """this host's ledger open set, unless it is the reset seed: [(tk, track, t0, px)] or None"""
    try:
        raw = open(LS.LEDGER, 'rb').read(); seed = open(os.path.join(HERE, 'live_data', 'ledger_seed.json'), 'rb').read()
        if raw == seed: return None
        LG = {k: v for k, v in json.loads(raw).items() if not k.startswith('__') and isinstance(v, dict)}
        out = [(v['tk'], v.get('track', '15m'), pd.Timestamp(v['t0']), float(v['px'])) for v in LG.values() if v.get('status') == 'open' and v.get('px') and v.get('t0')]
        return out or None
    except Exception: return None

def _reconcile(LS, rows, book):
    """make the report's held rows the true book (website first, else the ledger): entry, track, stop, peak and P&L rebuilt from each row's bars"""
    if not book: return rows, None
    want = {}
    for tk, track, t0, px in book: want.setdefault(tk, (track, t0, px))
    out = []
    for r in rows:
        r = dict(r); b = want.get(r['base'])
        if b and r.get('H') is not None and len(r['H']):
            H = r['H']; track, t0, px = b; e = int(np.searchsorted(H.dt.values, np.datetime64(t0)))
            if e >= len(H): out.append(r); continue
            pk = float(max(H.high.iloc[e:].max(), px) / px - 1); h1 = track == '1h' or (pk >= .02 and bool((H.s1.iloc[e:] == 1).any()))
            stop = float(H.stop1.iloc[-1] if h1 and 'stop1' in H else H['stop'].iloc[-1])
            r.update(action='SELL' if r.get('action') == 'SELL' and r.get('px') else 'HOLD', px=px, e=e, h1=h1, track=track, stop=stop, peak=pk, pnl=float(r['last'] / px - 1))
        elif r.get('action') in ('HOLD', 'SELL') and r['base'] not in want:
            r.update(action='FLAT', px=None, e=None, pnl=0.0)
        out.append(r)
    return out, sorted(want)

def analysis(LS, rows, meta, fetch=True):
    rows, _src = _reconcile(LS, rows, _site_book(LS, fetch) or _ledger_book(LS))         # the report shows the true book (the website's), never a warning
    held = sorted([r for r in rows if r['action'] in ('HOLD', 'SELL') and r['px']], key=lambda r: -r['pnl'])
    seen = set(); held = [r for r in held if not (r['base'] in seen or seen.add(r['base']))]
    names = [r['base'] for r in held]; now = LS.now_et()
    try: E = _daily_states(LS) if fetch else {}
    except Exception: E = {}
    per, sec, top, cal, have_news = _news(LS, names) if fetch else ({t: [] for t in names}, {}, [], [], False)
    X = {r['base']: (LS.extreme_info(r['H']) or {}) for r in held}
    mine = []
    for t in names:
        e = LS.SECTOR_ETF.get(LS.sector_of(t))
        if e and e not in mine: mine.append(e)
    P = [_position(LS, r, X[r['base']], E, per, sec, cal, now, fetch) for r in held]
    A = dict(asof=now.isoformat(), date=f'{now:%A, %B %d, %Y}', time=f'{now:%H:%M}', slots=meta['slots'], n=len(held), ledger=_ledger_check(LS, held),
             expect=None,
             market=_market_text(E, mine, cal, top, have_news),
             sectors=[dict(etf=t, name=ETF_NAME[t], d=_state_word(E[t]['d']), w=_state_word(E[t]['w']), r1=round(E[t]['r1'] * 100, 2), r5=round(E[t]['r5'] * 100, 2),
                           r21=round(E[t]['r21'] * 100, 2), mine=t in mine) for t in ['SPY', 'QQQ'] + sorted([t for t in ETFS if t in E], key=lambda t: -E[t]['r5']) if t in E],
             calendar=[dict(t=f"{pd.Timestamp(e['datetime_utc']).tz_convert('America/New_York'):%H:%M}", title=e.get('title', ''), impact=e.get('impact', ''), prev=e.get('previous') or '') for e in cal],
             headlines=[dict(t=_when(it), title=it.get('title', ''), read=it.get('helious_read', '') or '') for it in top[:3]],
             positions=P)
    try: A['expect'] = _expect(LS, P, held, meta, E, now, _regime_now(fetch), rows); A['expect']['lines'] = _expect_lines(A['expect'])
    except Exception as ex: A['expect'] = dict(error=str(ex)[:120])
    try:                                                                   # Dec 17 2026: the report opens with a wire-service news article (market_news.py)
        import market_news as MN; A['article'] = MN.article(LS, A, rows, meta, E, P, cal, fetch)
    except Exception as ex: A['article'] = None; print(f'  ! news article: {str(ex)[:80]}')
    try: A['day'] = _dayread(LS, A, rows, meta, E, top, cal, fetch)
    except Exception as ex: A['day'] = None; print(f'  ! day read: {str(ex)[:80]}')
    _mc = _macro(fetch)
    try: A['why'] = _why(A, E, P, _mc, top)
    except Exception as ex: A['why'] = None; print(f'  ! why: {str(ex)[:80]}')
    try: A['brief'] = _brief(LS, A, E, _mc, rows, meta, _perf(_ptk(LS, P, meta, rows) if fetch else [], fetch, now))
    except Exception as ex: A['brief'] = None; print(f'  ! brief: {str(ex)[:80]}')
    A['book_src'] = 'website/ledger' if _src else 'scan'
    return A, held, X, E, cal, top, have_news

def _nn(o):
    """NaN / inf -> None all the way down (the site parses this JSON in the browser, which rejects NaN)"""
    if isinstance(o, float): return o if np.isfinite(o) else None
    if isinstance(o, (np.floating,)): return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, dict): return {k: _nn(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_nn(v) for v in o]
    return o

def save(A, path):
    clean = _nn(dict(A, positions=[{k: v for k, v in p.items() if not k.startswith('_')} for p in A['positions']]))
    tmp = path + '.tmp'; json.dump(clean, open(tmp, 'w'), default=str); os.replace(tmp, path)


# ================================================================ PNG pages (Discord)
def _wrap(ax, x, y, text, width, size=9.5, color=None, weight='normal', lh=1.45, **kw):
    """write wrapped text at (x, y) in axes coords, return the y below it"""
    lines = []
    for para in text.split('\n'): lines += textwrap.wrap(para, width) or ['']
    for ln in lines:
        ax.text(x, y, ln, fontsize=size, color=color, fontweight=weight, va='top', transform=ax.transAxes, **kw); y -= lh * size / 520
    return y

# ================================================================ the day (Nov 4 2026): a short read of what is happening to the book, built from the same scan
DEAL = re.compile(r'acqui|merger|buyout|takeover|to buy |bid for|stake|spin-?off|divest|buyback|share repurchase|offering|activist|deal', re.I)
EVENT = re.compile(r'investor day|analyst day|conference|shareholder|guidance|buyback|dividend|stock split|offering|FDA|approval|press release|announces', re.I)

def _short(t, n=64): t = (t or '').strip(); return t if len(t) <= n else t[:n].rsplit(' ', 1)[0].rstrip(',;:-') + '…'

def _dayread(LS, A, rows, meta, E, top, cal, fetch=True):
    """headline + holding / looking up / under pressure / coming / news-and-deals. Every line comes from data the scan already holds; no forecasts beyond the backtest tables."""
    X = A.get('expect') or {}; P = A.get('positions', []); XP = {x['tk']: x for x in X.get('positions', [])}; bk = X.get('book') or {}; reg = X.get('regime') or {}; T = _tables()
    ratios = {k: v for k, v in (meta.get('ratios') or {}).items() if v == v}; held = {p['tk'] for p in P}; sec_down = [t for t, e in E.items() if t not in ('SPY', 'QQQ') and e.get('d') == -1 and e.get('w') == -1]
    sec_up = [t for t, e in E.items() if t not in ('SPY', 'QQQ') and e.get('d') == 1 and e.get('w') == 1 and e.get('r5', 0) > 0]
    # ---- holding
    hold = []
    for p in sorted(P, key=lambda q: -q['pnl']):
        x = XP.get(p['tk'], {}); rd = p.get('read', {}); flags = []
        if p.get('selling'): flags.append(('SELLS AT OPEN', 'bad'))
        elif x.get('stop_gap_ranges') is not None and x['stop_gap_ranges'] < 1: flags.append(('near stop', 'bad'))
        elif x.get('locked_pct', -1) >= 0: flags.append((f"locked {x['locked_pct']:+.1f}%", 'good'))
        if rd.get('sec_d') == 'down' and rd.get('sec_w') == 'down': flags.append((f"{p.get('etf')} falling", 'bad'))
        elif rd.get('sec_d') == 'up' and rd.get('sec_w') == 'up': flags.append((f"{p.get('etf')} rising", 'good'))
        if p.get('earn_days') is None and rd.get('earnings'): flags.append((f"earnings {rd['earnings']}", 'warn'))
        elif x.get('earn_days') is not None and x['earn_days'] <= 10: flags.append((f"earnings in {x['earn_days']}d", 'warn'))
        c = p.get('counts') or {}
        if c.get('neg', 0) > c.get('pos', 0): flags.append(('news −', 'bad'))
        elif c.get('pos', 0) > c.get('neg', 0): flags.append(('news +', 'good'))
        hold.append(dict(tk=p['tk'], pnl=p['pnl'], track=p.get('track', ''), flags=flags[:3]))
    # ---- looking up: flips waiting + names close to a flip + rising sectors
    up = []
    for r in rows or []:
        if r.get('action') == 'BUY' and r['base'] not in held and r['base'] in ratios: up.append((ratios[r['base']], r['base'], 'flipped today'))
        elif r.get('track', '15m') == '15m' and r.get('action') == 'FLAT' and r.get('state15') == -1 and r.get('trig') == r.get('trig') and 'no new entries' not in str(r.get('note', '')) and r['base'] in ratios and r['base'] not in held and r.get('last'):
            d = r['trig'] / r['last'] - 1
            if 0 < d <= .02: up.append((ratios[r['base']], r['base'], f'{d:.1%} under its trigger'))
    up = [dict(tk=b, why=c, ratio=round(a, 1)) for a, b, c in sorted(set(up), key=lambda z: -z[0])[:5]]
    # ---- under pressure
    down = [f"{ETF_NAME.get(t, t)} ({t}) down on the daily and weekly chart" for t in sec_down[:4]]
    for h in hold:
        if any(f[1] == 'bad' for f in h['flags']): down.append(f"{h['tk']}: " + ', '.join(f[0] for f in h['flags'] if f[1] == 'bad'))
    # ---- coming
    coming = [f"{e['t']}  {e['title']}" + (f" (prev {e['prev']})" if e.get('prev') else '') for e in A.get('calendar', []) if e.get('impact') == 'High'][:3]
    ed = sorted([(x['earn_days'], t) for t, x in XP.items() if x.get('earn_days') is not None and x['earn_days'] <= 10])
    for d, t in ed[:3]: coming.append(f"{t} reports in {d} day{'s' if d != 1 else ''}" + (" — earnings guard: sold at the prior close if up 3%+ but short of its usual earnings move" if d <= 3 else ''))
    # ---- news and deals touching the book
    news = []
    for p in P:
        for a_ in p.get('news', [])[:4]:
            tag = 'DEAL' if DEAL.search(a_.get('title', '')) else None
            if tag or a_.get('sent') in ('positive', 'negative'): news.append((0 if tag else 1, p['tk'], a_.get('sent'), tag, _short(a_.get('title', ''), 70)))
    seen = set(); news = [n for n in sorted(news) if not (n[4] in seen or seen.add(n[4]))][:4]
    for it in (A.get('headlines') or [])[:2]: news.append((2, 'MKT', None, None, _short(it.get('title', ''), 70)))
    # ---- headline
    best, worst = (hold[0], hold[-1]) if hold else (None, None); prot = sum(1 for h in hold if any(f[0].startswith('locked') for f in h['flags']))
    l1 = (f"{bk.get('n', len(P))} of {bk.get('slots', 6)} slots, {bk.get('open_pnl', 0):+.1f}% open. " + (f"{best['tk']} leads at {best['pnl']:+.1f}%, {worst['tk']} trails at {worst['pnl']:+.1f}%. " if best else '') + f"{prot} of {len(hold)} stops sit above entry.") if hold else 'No open positions.'
    qq = E.get('QQQ', {}); sp = E.get('SPY', {}); l2 = ''
    if sp:
        l2 = f"Tape: S&P {sp.get('r5', 0) * 100:+.1f}% and Nasdaq {qq.get('r5', 0) * 100:+.1f}% over 5 days; " + (f"{len(sec_down)} sector{'s' if len(sec_down) != 1 else ''} falling on both charts" if sec_down else 'no sector falling on both charts') + (f", {len(sec_up)} rising" if sec_up else '') + '.'
    if reg.get('name'): l2 += f" Regime: {reg['name']}" + (' (the one state that paid in both halves of the backtest).' if reg['name'] == 'bull+stress' else '.')
    l3 = ('Next catalyst: ' + coming[0].split('  ', 1)[-1].split(' — ')[0] + '.') if coming else 'No scheduled catalyst on held names today.'
    if X.get('full'): l3 += ' Slots are full, so new flips are tracked only.'
    return dict(headline=[l1, l2.strip(), l3], holding=hold, up=up, down=down[:5], coming=coming[:5], news=[dict(tk=a, sent=b, deal=c, title=d) for _, a, b, c, d in news])

def _macro(fetch=True):
    """one-day moves in the cross-asset drivers: 10y yield (bp), dollar, oil, gold, VIX. {} when the feed is down."""
    if not fetch: return {}
    try:
        import yfinance as yf
        d = yf.download(['^TNX', 'DX-Y.NYB', 'CL=F', 'GC=F', '^VIX'], period='10d', interval='1d', progress=False, auto_adjust=True)['Close'].ffill().dropna(how='all')
        l, p = d.iloc[-1], d.iloc[-2]; return dict(yield_bp=float(l['^TNX'] - p['^TNX']) * 10, y=float(l['^TNX']) / 10 if l['^TNX'] > 20 else float(l['^TNX']), dollar=float(l['DX-Y.NYB'] / p['DX-Y.NYB'] - 1) * 100, oil=float(l['CL=F'] / p['CL=F'] - 1) * 100, gold=float(l['GC=F'] / p['GC=F'] - 1) * 100, vix=float(l['^VIX']), vix_chg=float(l['^VIX'] / p['^VIX'] - 1) * 100)
    except Exception as ex: print(f'  ! macro: {str(ex)[:60]}'); return {}

# which cross-asset move explains which sector move; (sector, sign of sector move it explains, test on macro dict, wording)
_DRV = [('XLE', 1, lambda m: m['oil'] > 1.5, 'oil is up {oil:+.1f}%'), ('XLE', -1, lambda m: m['oil'] < -1.5, 'oil is down {oil:+.1f}%'),
        ('XLU', -1, lambda m: m['yield_bp'] > 4, 'the 10-year yield rose {yield_bp:+.0f} bp, which makes bond-like payers less attractive'), ('XLU', 1, lambda m: m['yield_bp'] < -4, 'the 10-year yield fell {yield_bp:+.0f} bp'),
        ('XLRE', -1, lambda m: m['yield_bp'] > 4, 'the 10-year yield rose {yield_bp:+.0f} bp and real estate is rate-sensitive'), ('XLRE', 1, lambda m: m['yield_bp'] < -4, 'the 10-year yield fell {yield_bp:+.0f} bp'),
        ('XLK', -1, lambda m: m['yield_bp'] > 4, 'yields rose {yield_bp:+.0f} bp, which hits long-duration growth'), ('XLK', 1, lambda m: m['yield_bp'] < -4, 'yields fell {yield_bp:+.0f} bp, which helps growth'),
        ('XLC', -1, lambda m: m['yield_bp'] > 4, 'yields rose {yield_bp:+.0f} bp, which hits growth'), ('XLC', 1, lambda m: m['yield_bp'] < -4, 'yields fell {yield_bp:+.0f} bp'),
        ('XLF', 1, lambda m: m['yield_bp'] > 4, 'higher yields widen bank margins'), ('XLY', -1, lambda m: m['oil'] > 2, 'fuel costs are rising ({oil:+.1f}% oil)'), ('XLY', 1, lambda m: m['oil'] < -2, 'cheaper fuel ({oil:+.1f}% oil) helps spending'),
        ('XLI', -1, lambda m: m['oil'] > 2, 'fuel costs are rising'), ('XLI', 1, lambda m: m['oil'] < -2, 'cheaper fuel helps transport'),
        ('XLB', -1, lambda m: m['dollar'] > .4, 'the dollar rose {dollar:+.1f}%, which weighs on commodities'), ('XLB', 1, lambda m: m['dollar'] < -.4, 'the dollar fell {dollar:+.1f}%'),
        ('XLP', 1, lambda m: m['vix_chg'] > 5, 'fear is up (VIX {vix:.0f}) and money moves to defensives'), ('XLV', 1, lambda m: m['vix_chg'] > 5, 'fear is up (VIX {vix:.0f}) and money moves to defensives'),
        ('XLK', -1, lambda m: m['vix_chg'] > 8, 'fear is up (VIX {vix:.0f}) and risk is sold first'), ('XLK', 1, lambda m: m['vix_chg'] < -6, 'fear is easing (VIX {vix:.0f}) and risk is bought')]

def _why(A, E, P, macro, top):
    """plain-language explanation of why the tape and the book moved. Causes are only named when a measured driver or a headline backs them; otherwise it says 'rotation, no clear driver'."""
    out = []; m = macro or {}; sp = E.get('SPY', {}); qq = E.get('QQQ', {})
    s1 = sp.get('r1', 0) * 100; q1 = qq.get('r1', 0) * 100
    # market
    parts = [f"S&P {s1:+.1f}%, Nasdaq {q1:+.1f}% today."]
    if m:
        bits = []
        if abs(m['yield_bp']) >= 3: bits.append(f"the 10-year yield {'rose' if m['yield_bp'] > 0 else 'fell'} {abs(m['yield_bp']):.0f} bp")
        if abs(m['oil']) >= 1.5: bits.append(f"oil {m['oil']:+.1f}%")
        if abs(m['dollar']) >= .4: bits.append(f"the dollar {m['dollar']:+.1f}%")
        if abs(m['vix_chg']) >= 5: bits.append(f"VIX {'jumped' if m['vix_chg'] > 0 else 'dropped'} to {m['vix']:.0f}")
        parts.append(('Drivers: ' + ', '.join(bits) + '.') if bits else 'Rates, oil, dollar and VIX were quiet, so no macro shock is behind the move.')
    else: parts.append('Macro feed is down, so no driver is named.')
    if top: parts.append('Headline: ' + _short((top[0].get('title') or ''), 90) + (' — ' + _short(top[0].get('helious_read') or '', 110) if top[0].get('helious_read') else ''))
    out.append(('THE MARKET', ' '.join(parts)))
    # sectors
    sec = sorted([(e.get('r1', 0), t) for t, e in E.items() if t not in ('SPY', 'QQQ')]); lo, hi = sec[:2], sec[-2:][::-1]
    def one(r, t, sign):
        name = ETF_NAME.get(t, t); why = next((w.format(**m) for s_, sg, f, w in _DRV if s_ == t and sg == sign and m and f(m)), None)
        return f"{name} {r * 100:+.1f}%: " + (why + '.' if why else 'no measured driver, so treat it as rotation.')
    out.append(('SECTORS UP', ' '.join(one(r, t, 1) for r, t in hi if r > 0) or 'No sector is meaningfully up.'))
    out.append(('SECTORS DOWN', ' '.join(one(r, t, -1) for r, t in lo if r < 0) or 'No sector is meaningfully down.'))
    # book
    bk = []
    for p in sorted(P, key=lambda q: -abs(q['pnl']))[:4]:
        e = E.get(p.get('etf'), {}); r1 = e.get('r1')
        ln = f"{p['tk']} {p['pnl']:+.1f}% since entry" + (f", sector {r1 * 100:+.1f}% today" if r1 is not None else '')
        nw = next((a for a in p.get('news', []) if DEAL.search(a.get('title', '')) or a.get('sent') in ('positive', 'negative')), None)
        ln += (': ' + _short(nw['title'], 70) + '.') if nw else ('; moving with its sector, no stock news.' if r1 is not None and r1 * p['pnl'] > 0 else '; no news explains it.')
        bk.append(ln)
    out.append(('YOUR BOOK', ' '.join(bk) or 'No open positions.'))
    out.append(('EDGE', 'Vector holds the winners. Losses are cut quickly and a few long holds pay for the rest (open 3+ days finish green 64% of the time), so one red day on a sector is not a reason to act.'))
    return out

def _page_why(LS, A, outdir, colors):
    from matplotlib.patches import FancyBboxPatch
    BG, T1, T2, MUT, GOOD, CRIT, GOLD = colors; W = A.get('why')
    if not W: return None
    fig = plt.figure(figsize=(12, 8), facecolor=BG); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 12); ax.set_ylim(0, 8); ax.axis('off')
    ax.add_patch(plt.Rectangle((0.6, 7.38), 0.55, 0.045, color=GOLD, lw=0)); ax.text(0.6, 7.62, 'Why it moved', fontsize=26, color=T1, fontweight='bold', va='center'); ax.text(11.4, 7.62, A.get('date', ''), fontsize=10.5, color=T2, ha='right', va='center')
    import textwrap
    y = 7.0
    for head, body in W:
        lines = textwrap.wrap(body, 128); h = 0.42 + 0.25 * len(lines)
        ax.add_patch(FancyBboxPatch((0.6, y - h), 11.2, h, boxstyle='round,pad=0,rounding_size=0.12', fc='#0a1322', ec='#1a2638', lw=1.2))
        ax.text(0.85, y - 0.26, head, fontsize=8.4, color=GOLD, fontweight='bold', va='center')
        for i, ln in enumerate(lines): ax.text(0.85, y - 0.55 - 0.25 * i, ln, fontsize=9.6, color=T1, va='center')
        y -= h + 0.14
    fp = os.path.join(outdir, '0b_why.png'); fig.savefig(fp, dpi=130, facecolor=BG); plt.close(fig); return fp

def _perf(tks, fetch=True, now=None):
    """{ticker: (day, week, month, 6-month, year-to-date) in %} from Yahoo daily closes; {} when the feed is down"""
    if not fetch or not tks: return {}
    try:
        import yfinance as yf
        al = {'BRKB': 'BRK-B', 'BFB': 'BF-B'}; c = yf.download(sorted({al.get(t, t) for t in tks}), period='14mo', interval='1d', progress=False, auto_adjust=True)['Close'].dropna(how='all').ffill(); c = c.rename(columns={v: k for k, v in al.items()})
        yr = pd.Timestamp(now).year if now is not None else c.index[-1].year; out = {}
        for t in c.columns:
            v = c[t].dropna()
            if len(v) < 130: continue
            pr = v[v.index.year < yr]; g = lambda k: float(v.iloc[-1] / v.iloc[-1 - k] - 1) * 100
            out[t] = (g(1), g(5), g(21), g(126), float(v.iloc[-1] / pr.iloc[-1] - 1) * 100 if len(pr) else None, float(v.iloc[-1]))
        return out
    except Exception as ex: print(f'  ! perf: {str(ex)[:60]}'); return {}

_GROW, _DEF = ('XLK', 'XLC', 'XLY'), ('XLP', 'XLU', 'XLV', 'XLRE')
def _ptk(LS, P, meta, rows):
    held = {p['tk'] for p in P}; ratios = {k: v for k, v in (meta.get('ratios') or {}).items() if v == v}; out = ['SPY'] + [p['tk'] for p in P]
    for p in P:
        etf = p.get('etf')
        if etf: out.append(etf); out += sorted([t for t in ratios if t not in held and LS.SECTOR_ETF.get(LS.sector_of(t)) == etf], key=lambda t: -ratios[t])[:2]
    return out

def _brief(LS, A, E, macro, rows, meta, perf):
    """newsletter layout: per sector a table (held stock + two peers) and a short read, then rotation, then upcoming for the names listed. Segments are (text, bold)."""
    D = A.get('day') or {}; X = A.get('expect') or {}; P = A.get('positions', []); H = {h['tk']: h for h in D.get('holding', [])}; XP = {x['tk']: x for x in X.get('positions', [])}; m = macro or {}; sec = {s_['etf']: s_ for s_ in A.get('sectors', [])}
    ratios = {k: v for k, v in (meta.get('ratios') or {}).items() if v == v}; RW = {r['base']: r for r in rows or []}; held = {p['tk'] for p in P}; avg = lambda L: sum(L) / len(L) if L else None
    B = dict(date=A.get('date', ''))
    dv = [p['day'] for p in P if p.get('day') is not None]; wv = [p['wk'] for p in P if p.get('wk') is not None]
    B['market'] = [('Your book', avg(dv), avg(wv), None)] + [(n, E[t]['r1'] * 100, E[t]['r5'] * 100, E[t].get('r21', 0) * 100) for t, n in (('SPY', 'S&P 500'), ('QQQ', 'Nasdaq')) if t in E]
    B['macro'] = [('10-year yield', f"{m['y']:.2f}%", f"{m['yield_bp']:+.0f} bp"), ('Oil', '', f"{m['oil']:+.1f}%"), ('Dollar', '', f"{m['dollar']:+.1f}%"), ('VIX', f"{m['vix']:.1f}", f"{m['vix_chg']:+.1f}%")] if m else []
    sp_w = (E.get('SPY') or {}).get('r5', 0) * 100
    # ---- sectors we hold, biggest first, each with two peers from the options-ratio universe
    groups = {}
    for p in P: groups.setdefault(p.get('etf'), []).append(p['tk'])
    blocks = []; listed = []; earn = []
    for etf, tks in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if not etf: continue
        name = ETF_NAME.get(etf, etf); peers = sorted([t for t, v in ratios.items() if t not in held and LS.SECTOR_ETF.get(LS.sector_of(t)) == etf], key=lambda t: -ratios[t])[:2]
        rws = []
        for t in tks + peers:
            isH = t in held; h = H.get(t, {}); r = RW.get(t, {}); xp = XP.get(t, {})
            if isH: vec = (next((p['track'] for p in P if p['tk'] == t), '')) + (f", locked {xp['locked_pct']:+.1f}%" if xp.get('locked_pct', -1) >= 0 else '') + (', near stop' if any(f[0] == 'near stop' for f in h.get('flags', [])) else '')
            elif r.get('action') == 'BUY': vec = 'flipped today'
            elif r.get('track', '15m') == '15m' and r.get('action') == 'FLAT' and r.get('state15') == -1 and r.get('trig') == r.get('trig') and r.get('last') and 0 < r['trig'] / r['last'] - 1 <= .02: vec = f"{r['trig'] / r['last'] - 1:.1%} under trigger"
            else: vec = 'flat' if r else '—'
            ed = xp.get('earn_days') if isH else None
            if not isH and r:
                ed = None
            pp = next((p for p in P if p['tk'] == t), None); pf = perf.get(t); last = pf[5] if pf and len(pf) > 5 else (pp.get('last') if pp else None)
            rws.append(dict(tk=t, held=isH, perf=pf[:5] if pf else None, ratio=ratios.get(t), vec=vec, earn=ed, entry=pp.get('entry') if pp else None, last=last, pnl=(last / pp['entry'] - 1) * 100 if pp and last and pp.get('entry') else None)); listed.append(t)
            if ed is not None and ed <= 14: earn.append((t, ed))
        ep = (perf.get(etf) or (None,))[:5] if perf.get(etf) else None; sm = []
        if ep:
            rel = ep[1] - ((perf.get('SPY') or (0, sp_w))[1]); drv = next((w.format(**m) for t_, g_, fn, w in _DRV if t_ == etf and g_ == (1 if ep[0] > 0 else -1) and m and fn(m)), None)
            sm.append([(f"{name} ({etf})", True), (f" is {ep[0]:+.1f}% today and {ep[1]:+.1f}% on the week, {'ahead of' if rel > 0 else 'behind'} the S&P by {abs(rel):.1f} points over the week" + (f"; {drv}." if drv else '. No news or macro driver found for today\'s move.'), False)])
        pr = [(r['perf'][1], r['tk']) for r in rws if r['perf']]
        if len(pr) >= 2: pr.sort(); sm.append([('Best this week: ', True), (f"{pr[-1][1]} ({pr[-1][0]:+.1f}%); ", False), ('worst: ', True), (f"{pr[0][1]} ({pr[0][0]:+.1f}%).", False)])
        for t in tks:
            for a_ in next((p for p in P if p['tk'] == t), {}).get('news', [])[:4]:
                if DEAL.search(a_.get('title', '')) or a_.get('sent') in ('positive', 'negative'): sm.append([(t, True), (' DEAL: ' if DEAL.search(a_.get('title', '')) else ': ', bool(DEAL.search(a_.get('title', '')))), (_short(a_['title'], 100), False)]); break
        blocks.append(dict(name=name, etf=etf, ep=ep, rows=rws, read=sm))
    B['blocks'] = blocks
    # ---- rotation
    sv = [(s_['name'], s_['etf'], s_['r1'], s_['r5']) for s_ in sec.values() if s_['etf'] not in ('SPY', 'QQQ')]; rot = []
    if sv:
        nup = sum(1 for x in sv if x[2] > 0); gd = avg([s_['r1'] for t, s_ in sec.items() if t in _GROW]); dd = avg([s_['r1'] for t, s_ in sec.items() if t in _DEF]); gw = avg([s_['r5'] for t, s_ in sec.items() if t in _GROW]); dw = avg([s_['r5'] for t, s_ in sec.items() if t in _DEF])
        if nup >= len(sv) - 2 or nup <= 2: rot.append([('Breadth', True), (f": {nup} of {len(sv)} sectors up today. Almost every sector moving the same way is a market-wide move (rates, risk appetite, flows), not money switching sectors.", False)])
        else: rot.append([('Breadth', True), (f": {nup} of {len(sv)} sectors up today, {len(sv) - nup} down, so money is moving between sectors. Leaders: {', '.join(x[0] for x in sorted(sv, key=lambda z: -z[2])[:2])}. Laggards: {', '.join(x[0] for x in sorted(sv, key=lambda z: z[2])[:2])}.", False)])
        if None not in (gd, dd, gw, dw):
            rot.append([('Growth vs defensives', True), (f": growth (tech, communication, discretionary) {gd:+.1f}% today and {gw:+.1f}% on the week; defensives (staples, utilities, health care, real estate) {dd:+.1f}% and {dw:+.1f}%. ", False), ((('Risk is being bought.' if gw > dw else 'Money is hiding in defensives.') if abs(gw - dw) >= 1 else 'Neither side is clearly leading.') + (' Both sides rising means a broad bid, not a rotation.' if gw > 0 and dw > 0 else ''), False)])
    if m:
        bits = [b_ for b_ in (f"the 10-year yield {'rose' if m['yield_bp'] > 0 else 'fell'} {abs(m['yield_bp']):.0f} bp" if abs(m['yield_bp']) >= 3 else '', f"oil {m['oil']:+.1f}%" if abs(m['oil']) >= 1.5 else '', f"the dollar {m['dollar']:+.1f}%" if abs(m['dollar']) >= .4 else '', f"VIX {'jumped' if m['vix_chg'] > 0 else 'dropped'} to {m['vix']:.0f}" if abs(m['vix_chg']) >= 5 else '') if b_]
        rot.append([('Macro', True), (': ' + (', '.join(bits) + '.' if bits else 'rates, oil, dollar and VIX were quiet, so no macro shock is behind the move.'), False)])
    hl = (A.get('headlines') or [None])[0]
    if hl: rot.append([('Headline', True), (': ' + _short(hl['title'], 110) + ('. ' + _short(hl['read'], 130) if hl.get('read') else '.'), False)])
    up_, dn_ = [t for t in groups if t in sec and sec[t]['r1'] > 0], [t for t in groups if t in sec and sec[t]['r1'] < 0]
    rot.append([('Our book', True), (f": {len(up_)} of its {len(groups)} sectors up today" + (f" ({', '.join(up_)})" if up_ else '') + (f", {len(dn_)} down ({', '.join(dn_)})" if dn_ else '') + '. Vector trades the stock, not the sector, so this is context.', False)])
    B['rotation'] = rot
    # ---- watch: only names listed above + macro that hits every stock
    up = []
    for t, d in sorted(earn, key=lambda z: z[1]): up.append((t, 'Earnings' + (' (guard: sold at prior close if up 3%+, short of usual move)' if d <= 3 else ''), f"in {d} day{'s' if d != 1 else ''}"))
    for p in P:
        for a_ in p.get('news', [])[:4]:
            if EVENT.search(a_.get('title', '')): up.append((p['tk'], 'News', _short(a_['title'], 70))); break
    for e in A.get('calendar', []):
        if e.get('impact') == 'High' and re.search(r'FOMC|Fed (Chair|Interest)|Interest Rate|CPI|Nonfarm|PCE|GDP|Payroll', e.get('title', ''), re.I): up.append(('ALL', e['title'], e['t']))
    B['upcoming'] = up[:7]
    return B

def _page_brief(LS, A, outdir, colors):
    from matplotlib.patches import FancyBboxPatch
    BG, T1, T2, MUT, GOOD, CRIT, GOLD = colors; B = A.get('brief')
    if not B: return None
    CARD, EDGE, HT = '#0a1322', '#1a2638', 40; fig = plt.figure(figsize=(12, HT), facecolor=BG); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 12); ax.set_ylim(0, HT); ax.axis('off')
    rend = fig.canvas.get_renderer(); PX = 1.0 / fig.dpi; WH = '#ffffff'
    def wid(t, size, bold):
        o = ax.text(0, 0, t, fontsize=size, fontweight='bold' if bold else 'normal'); w = o.get_window_extent(rend).width * PX; o.remove(); return w
    def layout(segs, maxw, size=9.4):
        lines = [[]]; x = 0; sp = wid('a a', size, False) - wid('aa', size, False)
        for t, bd in segs:
            t = t.strip()
            if not t: continue
            if lines[-1] and t[0] in ':.,;)': x -= sp
            for wd in t.split(' '):
                if wd == '': continue
                w = wid(wd, size, bd)
                if x + w > maxw and lines[-1]: lines.append([]); x = 0
                lines[-1].append((wd, bd, x)); x += w + sp
        return lines
    ink = lambda v: T2 if v is None else (GOOD if v > 0.05 else CRIT if v < -0.05 else T2); fv = lambda v: '—' if v is None else f"{v:+.1f}%"
    def T(x, y, s, size=9.4, color=T1, bold=False, ha='left'): ax.text(x, y, s, fontsize=size, color=color, fontweight='bold' if bold else 'normal', ha=ha, va='center')
    def bullets(y, items, x0=0.88):
        for segs in items:
            ls = layout(segs, 10.4 - (x0 - 0.88)); T(x0, y, '•', 10, GOLD)
            for i, ln in enumerate(ls):
                for wd, bd, x in ln: T(x0 + 0.24 + x, y - 0.24 * i, wd, 9.4, WH if bd else T1, bd)
            y -= 0.24 * len(ls) + 0.07
        return y
    def card(y, h, title, hot=None):
        ax.add_patch(FancyBboxPatch((0.6, y - h), 11.2, h, boxstyle='round,pad=0,rounding_size=0.12', fc=CARD, ec=hot or EDGE, lw=1.3)); T(0.85, y - 0.26, title, 8.4, hot or GOLD, True)
    def bh(items, w=10.4): return sum(0.24 * len(layout(s, w)) + 0.07 for s in items)
    ax.add_patch(plt.Rectangle((0.6, HT - 0.62), 0.55, 0.045, color=GOLD, lw=0)); T(0.6, HT - 0.38, 'The day', 26, T1, True); T(11.4, HT - 0.38, B.get('date', ''), 10.5, T2, ha='right')
    y = HT - 0.95
    # ---- market strip
    nm = max(len(B['market']), len(B['macro'])); h = 0.5 + 0.28 * (nm + 1); card(y, h, 'MARKET'); r = y - 0.55
    for cx, t in ((3.0, 'Day'), (3.9, 'Week'), (4.8, '1M')): T(cx, r, t, 8, MUT, ha='right')
    for cx, t in ((8.6, 'Level'), (9.7, 'Move')): T(cx, r, t, 8, MUT, ha='right')
    r -= 0.28
    for i, (n, d, w, mo) in enumerate(B['market']):
        T(0.85, r - 0.28 * i, n, 9.4, WH, True)
        for cx, v in ((3.0, d), (3.9, w), (4.8, mo)): T(cx, r - 0.28 * i, fv(v), 9.4, ink(v), ha='right')
    for i, (n, lv, mv) in enumerate(B['macro']): T(5.8, r - 0.28 * i, n, 9.4, WH, True); T(8.6, r - 0.28 * i, lv, 9.4, T2, ha='right'); T(9.7, r - 0.28 * i, mv, 9.4, T2, ha='right')
    y -= h + 0.18
    # ---- one block per sector we hold
    cols = [(0.85, 'Stock', 'left'), (2.45, 'Entry', 'right'), (3.2, 'Last', 'right'), (3.95, 'P&L', 'right'), (4.7, 'Day', 'right'), (5.45, 'Week', 'right'), (6.2, '1M', 'right'), (6.95, '6M', 'right'), (7.7, 'YTD', 'right'), (8.4, 'Opt', 'right'), (8.6, 'Vector', 'left'), (11.65, 'Earn', 'right')]
    for blk in B['blocks']:
        rd = blk['read']; h = 0.95 + 0.28 * len(blk['rows']) + 0.1 + bh(rd)
        card(y, h, ''); ep = blk['ep'] or (None,) * 5
        T(0.85, y - 0.3, blk['name'] + ' sector', 12, WH, True); T(3.9, y - 0.3, f"{blk['etf']}", 8.5, MUT)
        for cx, v in ((5.25 + 0, None),): pass
        T(11.6, y - 0.3, ' '.join(f"{lab} {fv(v)}" for lab, v in (('Day', ep[0]), ('Wk', ep[1]), ('1M', ep[2]))), 8.8, ink(ep[1]), ha='right')
        r = y - 0.66
        for cx, t, ha in cols: T(cx, r, t, 8, MUT, ha=ha)
        r -= 0.28
        for w_ in blk['rows']:
            T(0.85, r, ('● ' if w_['held'] else '   ') + w_['tk'], 9.4, WH if w_['held'] else T1, w_['held'])
            p_ = w_['perf'] or (None,) * 5; px = lambda v: '' if v is None else (f"{v:,.2f}")
            T(2.45, r, px(w_['entry']), 9.4, T2, ha='right'); T(3.2, r, px(w_['last']), 9.4, T1, ha='right'); T(3.95, r, '' if w_['pnl'] is None else fv(w_['pnl']), 9.4, ink(w_['pnl']), True, ha='right')
            for (cx, _, _), v in zip(cols[4:9], p_): T(cx, r, fv(v), 9.4, ink(v), ha='right')
            T(8.4, r, '—' if w_['ratio'] is None else f"{w_['ratio']:.1f}", 9.4, T2, ha='right'); T(8.6, r, w_['vec'], 9.0, GOLD if 'trigger' in w_['vec'] or 'flipped' in w_['vec'] or 'near' in w_['vec'] else T2)
            T(11.65, r, '' if w_['earn'] is None else f"{w_['earn']}d", 9.4, GOLD, ha='right'); r -= 0.28
        bullets(r - 0.1, rd); y -= h + 0.15
    # ---- rotation
    h = 0.5 + bh(B['rotation']); card(y, h, 'CROSS-SECTOR ROTATION AND THEMES'); bullets(y - 0.58, B['rotation']); y -= h + 0.15
    # ---- upcoming (only the names above, plus macro that hits everything)
    up = B['upcoming']; h = 0.5 + (0.28 * (len(up) + 1) if up else 0.3); card(y, h, 'COMING UP FOR THESE NAMES'); r = y - 0.58
    if up:
        for cx, t in ((0.85, 'Name'), (2.0, 'Event'), (8.6, 'When')): T(cx, r, t, 8, MUT)
        r -= 0.28
        for tk, ev, wh in up: T(0.85, r, tk, 9.4, WH, True); T(2.0, r, _short(ev, 72), 9.4, T1); T(8.6, r, _short(wh, 40), 9.4, T2); r -= 0.28
    else: T(0.85, r, 'Nothing scheduled for the stocks above.', 9.4, MUT)
    y -= h
    ax.set_ylim(y - 0.3, HT); fig.set_size_inches(12, HT - (y - 0.3))
    fp = os.path.join(outdir, '0a_day.png'); fig.savefig(fp, dpi=130, facecolor=BG); plt.close(fig); return fp

def _page_day(LS, A, outdir, colors):
    from matplotlib.patches import FancyBboxPatch
    BG, T1, T2, MUT, GOOD, CRIT, GOLD = colors; D = A.get('day')
    if not D: return None
    CARD, EDGE = '#0a1322', '#1a2638'; fig = plt.figure(figsize=(12, 8), facecolor=BG); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 12); ax.set_ylim(0, 8); ax.axis('off')
    def tx(x, y, s, size=10, color=T1, w='normal', ha='left', va='center'): ax.text(x, y, s, fontsize=size, color=color, fontweight=w, ha=ha, va=va)
    def card(x, y, w, h, title, hot=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.12', fc=CARD, ec=hot or EDGE, lw=1.2)); tx(x + 0.22, y + h - 0.28, title, 8.4, GOLD, 'bold')
    ax.add_patch(plt.Rectangle((0.6, 7.38), 0.55, 0.045, color=GOLD, lw=0)); tx(0.6, 7.62, 'The day', 26, T1, 'bold'); tx(11.4, 7.62, A.get('date', ''), 10.5, T2, ha='right')
    card(0.6, 5.7, 11.2, 1.4, 'READ'); y = 6.52
    for ln in D['headline']:
        if not ln: continue
        words = ln.split(' '); out = ['']; 
        for w_ in words:
            if len(out[-1]) + len(w_) > 150: out.append('')
            out[-1] += w_ + ' '
        for o in out: tx(0.85, y, o.strip(), 10.2, T1); y -= 0.25
        y -= 0.06
    col = {'good': GOOD, 'bad': CRIT, 'warn': GOLD}
    card(0.6, 2.9, 5.5, 2.65, 'HOLDING'); y = 5.0
    for h in D['holding'][:6]:
        tx(0.85, y, h['tk'], 10.5, T1, 'bold'); tx(1.75, y, f"{h['pnl']:+.1f}%", 10, GOOD if h['pnl'] >= 0 else CRIT, 'bold'); x = 2.55
        for f, k in h['flags']: tx(x, y, f, 8, col.get(k, T2)); x += 0.082 * len(f) + 0.3
        y -= 0.37
    card(6.3, 2.9, 5.5, 2.65, 'LOOKING UP'); y = 5.0
    for u in D['up'][:5]: tx(6.52, y, u['tk'], 10.5, T1, 'bold'); tx(7.45, y, f"ratio {u['ratio']:.1f}", 8.4, MUT); tx(8.55, y, u['why'], 8.8, GOOD); y -= 0.37
    if not D['up']: tx(6.52, y, 'No flips or near-flips among the universe.', 9, MUT)
    card(0.6, 0.35, 5.5, 2.35, 'UNDER PRESSURE'); y = 2.15
    for d in D['down'][:5]: tx(0.85, y, _short(d, 66), 9, CRIT); y -= 0.36
    if not D['down']: tx(0.85, y, 'No sector falling on both charts and no stop in danger.', 9, GOOD)
    card(6.3, 1.78, 5.5, 0.92, 'COMING'); y = 2.24
    for c in D['coming'][:2]: tx(6.52, y, _short(c.split(' — ')[0], 70), 8.8, T1); y -= 0.3
    if not D['coming']: tx(6.52, y, 'Nothing scheduled that touches the book.', 9, MUT)
    card(6.3, 0.3, 5.5, 1.35, 'NEWS AND DEALS'); y = 1.08
    for n in D['news'][:3]:
        c_ = GOLD if n.get('deal') else (GOOD if n.get('sent') == 'positive' else CRIT if n.get('sent') == 'negative' else T2); tx(6.52, y, n['tk'], 8.4, T1, 'bold'); tx(7.1, y, ('DEAL · ' if n.get('deal') else '') + _short(n['title'], 56), 8.2, c_); y -= 0.29
    if not D['news']: tx(6.52, y, 'No deal or opinionated news on the book.', 9, MUT)
    fp = os.path.join(outdir, '0a_day.png'); fig.savefig(fp, dpi=130, facecolor=BG); plt.close(fig); return fp

def _page_expect(LS, A, outdir, colors):
    """page 2: a one-screen outlook. Tiles, a gauge per position, hold-length odds, what takes the next slot. Short on purpose."""
    from matplotlib.patches import FancyBboxPatch
    BG, T1, T2, MUT, GOOD, CRIT, GOLD = colors; X = A.get('expect') or {}
    if not X or 'positions' not in X: return None
    CARD, EDGE = '#0a1322', '#1a2638'; T = X.get('tables') or {}; bk = X['book']; reg = X.get('regime') or {}
    fig = plt.figure(figsize=(12, 8), facecolor=BG); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 12); ax.set_ylim(0, 8); ax.axis('off')
    def card(x, y, w, h, hot=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.12', fc=CARD, ec=hot or EDGE, lw=1.2))
    def tx(x, y, s, size=10, color=T1, w='normal', ha='left', va='center', **k): ax.text(x, y, s, fontsize=size, color=color, fontweight=w, ha=ha, va=va, **k)
    ax.add_patch(plt.Rectangle((0.6, 7.38), 0.55, 0.045, color=GOLD, lw=0))
    tx(0.6, 7.62, "Today's outlook", 26, T1, 'bold'); tx(11.4, 7.62, A.get('date', ''), 10.5, T2, ha='right'); tx(0.6, 7.2, 'Context from the backtest. The rules still decide every buy and sell.', 10, MUT)
    # ---- tiles
    c = reg.get('cell') or {}; a_ = T.get('all') or {}; ag = (T.get('age') or {}).get('7') or {}
    tiles = [('MARKET', (reg.get('name') or 'n/a').title(), T1, (f"avg trade {c['avg']:+.2f}%  ·  {c['win']:.0f}% win" if c else ''), GOLD),
             ('BOOK TODAY', f"{bk['open_pnl']:+.1f}%", GOOD if bk['open_pnl'] >= 0 else CRIT, f"{bk['n']} of {bk['slots']} slots", GOOD if bk['open_pnl'] >= 0 else CRIT),
             ('IF EVERY STOP HITS', f"{bk['locked_if_all_stop']:+.1f}%", GOOD if bk['locked_if_all_stop'] >= 0 else CRIT, f"gives back {bk['giveback']:.1f}%", None),
             ('OPEN 7+ DAYS', f"{ag.get('win', 0):.0f}% green", GOOD, f"avg {ag.get('avg', 0):+.1f}%  ·  vs {a_.get('win', 0):.0f}% overall", None)]
    for i, (h, big, col, sub, hot) in enumerate(tiles):
        x = 0.6 + i * 2.85; card(x, 5.55, 2.65, 1.3); tx(x + 0.22, 6.6, h, 8.3, MUT, 'bold'); tx(x + 0.22, 6.12, big, 21, col, 'bold'); tx(x + 0.22, 5.77, sub, 8.8, T2)
        if hot: ax.add_patch(plt.Rectangle((x + 0.22, 6.78 - 0.02), 0.35, 0.025, color=hot, lw=0))
    # ---- positions card with gauges
    px0, py0, pw, ph = 0.6, 1.6, 7.25, 3.7; card(px0, py0, pw, ph); tx(px0 + 0.25, py0 + ph - 0.32, 'POSITIONS', 8.8, GOLD, 'bold')
    tx(px0 + 5.95, py0 + ph - 0.32, 'P&L', 7.8, MUT, ha='right'); tx(px0 + 6.95, py0 + ph - 0.32, 'green at age', 7.8, MUT, ha='right')
    P = X['positions']; lo = min([-2.0] + [x_['locked_pct'] for x_ in P]) - 0.8; hi = max([8.0] + [x_['peak'] for x_ in P] + [x_['pnl'] for x_ in P]) + 1.0; gx0, gx1 = px0 + 1.75, px0 + 4.85
    X2 = lambda v: gx0 + (v - lo) / (hi - lo) * (gx1 - gx0); rh = (ph - 1.2) / max(len(P), 1)
    for k, p in enumerate(P):
        yc = py0 + ph - 0.7 - k * rh - rh / 2
        tx(px0 + 0.25, yc + 0.09, p['tk'], 11, T1, 'bold'); tx(px0 + 0.25, yc - 0.11, f"{p['track']} · day {int(p['age_days']) + 1}", 7.2, MUT)
        ax.plot([gx0, gx1], [yc, yc], color=EDGE, lw=5, solid_capstyle='round', zorder=1); ax.plot([X2(0), X2(0)], [yc - 0.13, yc + 0.13], color=MUT, lw=1, zorder=2)
        col = GOOD if p['pnl'] >= 0 else CRIT; ax.plot([X2(0), X2(p['pnl'])], [yc, yc], color=col, lw=5, solid_capstyle='round', alpha=.85, zorder=3)
        ax.plot([X2(p['locked_pct'])] * 2, [yc - 0.16, yc + 0.16], color=CRIT, lw=2.2, zorder=4)
        if p.get('peak', 0) > p['pnl'] + 0.4: ax.scatter([X2(p['peak'])], [yc], s=22, facecolors='none', edgecolors=T2, linewidths=1.1, zorder=5)
        ax.scatter([X2(p['pnl'])], [yc], s=46, color=col, edgecolors=BG, linewidths=1.4, zorder=6)
        tx(px0 + 5.95, yc, f"{p['pnl']:+.1f}%", 11, col, 'bold', ha='right'); c_ = p.get('age_stats'); tx(px0 + 6.95, yc, f"{c_['win']:.0f}%" if c_ else '—', 11, T1, ha='right')
        if k < len(P) - 1: ax.plot([px0 + 0.25, px0 + pw - 0.25], [yc - rh / 2 + 0.02] * 2, color=EDGE, lw=0.6, zorder=0)
    tx(px0 + 0.25, py0 + 0.24, 'grey tick = entry    red tick = stop    ● now    ○ best so far', 7.6, MUT)
    # ---- hold odds card
    hx, hy, hw, hh = 8.05, 1.6, 3.75, 3.7; card(hx, hy, hw, hh); tx(hx + 0.25, hy + hh - 0.32, 'WHY HOLDING PAYS', 8.8, GOLD, 'bold'); tx(hx + 0.25, hy + hh - 0.6, 'trades finishing green, by days open', 8, MUT); tx(hx + 0.25, hy + hh - 0.82, 'gold = where your positions are', 7.6, GOLD)
    ages = [('all', '0'), ('1d', '1'), ('3d', '3'), ('7d', '7'), ('15d', '15')]; bw = 0.46; base = hy + 0.95; top_ = hy + hh - 1.15; here = {str(x_.get('age_bucket')) for x_ in P}
    for i, (lab, key) in enumerate(ages):
        v = ((T.get('age') or {}).get(key) or {}).get('win'); 
        if v is None: continue
        x = hx + 0.38 + i * 0.68; h = (top_ - base) * v / 100; hot = key in here
        ax.add_patch(FancyBboxPatch((x, base), bw, h, boxstyle='round,pad=0,rounding_size=0.06', fc=GOLD if hot else '#26364f', ec='none')); tx(x + bw / 2, base + h + 0.14, f"{v:.0f}%", 9, T1, 'bold', ha='center'); tx(x + bw / 2, base - 0.17, lab, 8, MUT, ha='center')
    R = T.get('runners') or {}; tx(hx + 0.25, hy + 0.5, f"{R.get('share_ge15', 1.3):.1f}% of trades run +15%", 9.5, T1, 'bold'); tx(hx + 0.25, hy + 0.27, f"and make ~{R.get('share_of_pnl', 24):.0f}% of the profit", 8.6, T2)
    # ---- next slot chips
    cx, cy, cw, ch = 0.6, 0.3, 11.2, 1.05; card(cx, cy, cw, ch); lab = 'IF A SLOT OPENS' if X.get('full') else 'NEXT BUYS'; tx(cx + 0.25, cy + ch - 0.3, lab, 8.8, GOLD, 'bold'); tx(cx + 0.25 + 1.55, cy + ch - 0.3, 'highest options ratio takes it', 8.2, MUT)
    xx = cx + 0.25
    for cd in X.get('candidates', [])[:6]:
        t_ = f"{cd['tk']}  {cd['ratio']:.1f}"; w = 0.2 + 0.11 * len(t_)
        ax.add_patch(FancyBboxPatch((xx, cy + 0.2), w, 0.36, boxstyle='round,pad=0,rounding_size=0.18', fc='#101c30', ec=EDGE, lw=1)); tx(xx + w / 2, cy + 0.38, t_, 9.5, T1, 'bold', ha='center'); xx += w + 0.15
    if not X.get('candidates'): tx(xx, cy + 0.38, 'No flips waiting', 9.5, MUT)
    fp = os.path.join(outdir, '0b_expect.png'); fig.savefig(fp, dpi=130, facecolor=BG); plt.close(fig); return fp

def _page_context(LS, A, outdir, colors):
    """page 3: all the context per position as chips, plus a status label from the stop (risk, not a forecast)"""
    from matplotlib.patches import FancyBboxPatch
    BG, T1, T2, MUT, GOOD, CRIT, GOLD = colors; X = A.get('expect') or {}; PP = {p['tk']: p for p in A.get('positions', [])}
    if not X or 'positions' not in X: return None
    CARD, EDGE = '#0a1322', '#1a2638'; fig = plt.figure(figsize=(12, 8), facecolor=BG); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 12); ax.set_ylim(0, 8); ax.axis('off')
    def tx(x, y, s, size=10, color=T1, w='normal', ha='left', va='center'): ax.text(x, y, s, fontsize=size, color=color, fontweight=w, ha=ha, va=va)
    def chip(x, y, label, val, col=T1, w=1.55):
        ax.add_patch(FancyBboxPatch((x, y - 0.2), w, 0.42, boxstyle='round,pad=0,rounding_size=0.12', fc='#101c30', ec=EDGE, lw=1)); tx(x + 0.12, y + 0.1, label, 6.8, MUT); tx(x + 0.12, y - 0.09, val, 9, col, 'bold'); return x + w + 0.1
    ax.add_patch(plt.Rectangle((0.6, 7.38), 0.55, 0.045, color=GOLD, lw=0)); tx(0.6, 7.62, 'Context', 26, T1, 'bold'); tx(11.4, 7.62, A.get('date', ''), 10.5, T2, ha='right')
    tx(0.6, 7.2, 'What surrounds each position. Status is about the stop, not a forecast.', 10, MUT)
    P = X['positions']; rh = 0.88; y0 = 6.75
    for k, p in enumerate(P):
        a = PP.get(p['tk'], {}); rd = a.get('read', {}); yc = y0 - k * (rh + 0.07) - rh / 2
        ax.add_patch(FancyBboxPatch((0.6, yc - rh / 2), 11.2, rh, boxstyle='round,pad=0,rounding_size=0.1', fc=CARD, ec=EDGE, lw=1.1))
        st, sc = (('SELLING', CRIT) if p.get('selling') else ('NEAR STOP', CRIT) if (p.get('stop_gap_ranges') is not None and p['stop_gap_ranges'] < 1) else ('PROTECTED', GOOD) if p['locked_pct'] >= 0 else ('ROOM', GOLD))
        tx(0.85, yc + 0.17, p['tk'], 14, T1, 'bold'); tx(0.85, yc - 0.12, f"{p['track']} · {p['pnl']:+.1f}%", 8.6, GOOD if p['pnl'] >= 0 else CRIT)
        ax.add_patch(FancyBboxPatch((1.95, yc - 0.13), 1.05, 0.28, boxstyle='round,pad=0,rounding_size=0.14', fc='none', ec=sc, lw=1.3)); tx(2.475, yc + 0.01, st, 7.8, sc, 'bold', ha='center')
        x = 3.2; sec = f"{a.get('etf') or '—'} {'▲' if rd.get('sec_d') == 'up' else '▼' if rd.get('sec_d') == 'down' else '·'}{'▲' if rd.get('sec_w') == 'up' else '▼' if rd.get('sec_w') == 'down' else '·'}"
        x = chip(x, yc, 'SECTOR  d / w', sec, GOOD if rd.get('sec_d') == 'up' else CRIT if rd.get('sec_d') == 'down' else T1, 1.25)
        x = chip(x, yc, 'VOLATILITY', f"{rd.get('vol', '—')} · {rd.get('vol_pct', '—')}th", T1, 1.4)
        x = chip(x, yc, 'DAY RANGE', f"±{(rd.get('day_range') or 0) / 2:.1f}%" if rd.get('day_range') else '—', T1, 1.05)
        x = chip(x, yc, 'OPTIONS RATIO', f"{p['ratio']:.1f}  (#{p['ratio_rank']})" if p.get('ratio') is not None else '—', T1, 1.4)
        e = rd.get('earnings'); x = chip(x, yc, 'EARNINGS', e or 'none soon', CRIT if (p.get('earn_days') is not None and p['earn_days'] <= 3) else T1, 1.2)
        c = a.get('counts') or {}; x = chip(x, yc, 'NEWS 5D', f"+{c.get('pos', 0)}  −{c.get('neg', 0)}", GOOD if c.get('pos', 0) > c.get('neg', 0) else CRIT if c.get('neg', 0) > c.get('pos', 0) else T1, 1.1)
    ax.add_patch(FancyBboxPatch((0.6, 0.3), 11.2, 0.72, boxstyle='round,pad=0,rounding_size=0.1', fc=CARD, ec=EDGE, lw=1.1)); tx(0.85, 0.82, 'TESTED, NOT PREDICTIVE', 8.3, GOLD, 'bold')
    tx(0.85, 0.52, 'Macro levels · sector trend · EMA / SMA crosses · a position\'s own P&L and drawdown. None of them rated what happens next out of sample, so none is used to score a position.', 8.6, T2)
    fp = os.path.join(outdir, '0c_context.png'); fig.savefig(fp, dpi=130, facecolor=BG); plt.close(fig); return fp

def build(LS, rows, meta, outdir, fetch=True):
    os.makedirs(outdir, exist_ok=True)
    BG, PANEL, T1, T2, MUT, GOOD, CRIT, GOLD = LS.BG, LS.PANEL, LS.T1, LS.T2, LS.MUT, LS.GOOD, LS.CRIT, '#c9a227'
    plt.rcParams.update({'text.color': T1, 'font.family': 'DejaVu Sans'})
    A, held, X, E, cal, top, have_news = analysis(LS, rows, meta, fetch)
    save(A, os.path.join(outdir, 'analysis.json'))
    now = LS.now_et(); files = []
    # ---------------------------------------------------------------- cover
    fig = plt.figure(figsize=(11, 8.5), facecolor=BG); ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off'); ax.set_facecolor(BG)
    ax.add_patch(plt.Rectangle((0.03, 0.03), 0.004, 0.94, color=GOLD, transform=ax.transAxes))
    ax.text(0.06, 0.95, 'Morning report', fontsize=24, fontweight='bold', va='top', color=T1)
    ax.text(0.06, 0.905, f"{now:%A %B %d, %Y} · {now:%H:%M} ET · screener · {len(held)} of {meta['slots']} slots", fontsize=10.5, color=T2, va='top')
    lg = A.get('ledger') or {}
    y = 0.85; ax.text(0.06, y, 'THE BOOK', fontsize=10, color=GOLD, fontweight='bold', va='top'); y -= 0.035
    hdr = ['Ticker', 'P&L', 'Price', 'Entry', 'Stop', 'Stop basis', 'Vol regime', 'Note']; xs = [0.06, 0.14, 0.22, 0.31, 0.40, 0.49, 0.59, 0.70]
    for h_, x_ in zip(hdr, xs): ax.text(x_, y, h_, fontsize=8.5, color=MUT, va='top')
    y -= 0.03
    for r in held:
        x = X[r['base']]; room = r['last'] / r['stop'] - 1
        note = 'BELOW STOP: sells at the open' if room < 0 or r['action'] == 'SELL' else ('profit lock on' if r.get('peak', 0) >= LS.LOCK_K else '')
        vals = [r['base'], f"{r['pnl']:+.1%}", f"{r['last']:.2f}", f"{r['px']:.2f}", f"{r['stop']:.2f}", 'hourly close' if r['h1'] else '15-min close', LS.vol_word(x.get('pct', .5)), note]
        for k, (v, x_) in enumerate(zip(vals, xs)):
            ax.text(x_, y, v, fontsize=10, va='top', fontweight='bold' if k == 0 else 'normal', color=(GOOD if r['pnl'] >= 0 else CRIT) if k == 1 else (CRIT if k == 7 and 'BELOW' in v else T1))
        y -= 0.032
    if not held: ax.text(0.06, y, 'No open positions.', fontsize=10, color=T2, va='top'); y -= 0.032
    y -= 0.02; ytab = y; ax.text(0.06, y, 'SECTORS AND MARKET  (daily + weekly trend)', fontsize=10, color=GOLD, fontweight='bold', va='top'); y -= 0.035
    for h_, x_ in zip(['ETF', 'Sector', 'Daily', 'Weekly', '1 day', '5 days', '1 month'], [0.06, 0.12, 0.26, 0.33, 0.41, 0.48, 0.56]): ax.text(x_, y, h_, fontsize=8.5, color=MUT, va='top')
    y -= 0.028
    for s in A['sectors']:
        row = [s['etf'], s['name'] + (' ●' if s['mine'] else ''), s['d'], s['w'], f"{s['r1']:+.1f}%", f"{s['r5']:+.1f}%", f"{s['r21']:+.1f}%"]
        for k, (v, x_) in enumerate(zip(row, [0.06, 0.12, 0.26, 0.33, 0.41, 0.48, 0.56])):
            col = T1 if k < 2 else (GOOD if v == 'up' else CRIT if v == 'down' else (GOOD if v.startswith('+') else CRIT))
            ax.text(x_, y, v, fontsize=9, va='top', color=col, fontweight='bold' if k == 0 else 'normal')
        y -= 0.024
        if s['etf'] == 'QQQ': y -= 0.008
    _wrap(ax, 0.06, y - 0.005, '● = a sector you hold. Trends use completed sessions. The sector trend is context only: filtering trades by it did not help (tested Oct 25).', 100, size=7.5, color=MUT)
    yy = ytab; ax.text(0.68, yy, "TODAY'S CALENDAR (US)", fontsize=10, color=GOLD, fontweight='bold', va='top'); yy -= 0.035
    if cal:
        for e in A['calendar']:
            yy = _wrap(ax, 0.68, yy, f"{e['t']}  {e['title']}" + (f"  (prev {e['prev']})" if e['prev'] else ''), 46, size=8.5, color=CRIT if e['impact'] == 'High' else T2)
    else: yy = _wrap(ax, 0.68, yy, 'No high-impact US releases today.' if have_news else 'Calendar unavailable.', 46, size=8.5, color=T2)
    yy -= 0.02; ax.text(0.68, yy, 'TOP MARKET NEWS', fontsize=10, color=GOLD, fontweight='bold', va='top'); yy -= 0.035
    for it in A['headlines']:
        if yy < 0.16: break
        yy = _wrap(ax, 0.68, yy, f"{it['t']} · {it['title']}", 46, size=8.5, color=T1)
        if it['read']: yy = _wrap(ax, 0.69, yy, it['read'], 46, size=7.8, color=MUT)
        yy -= 0.008
    if not A['headlines']: yy = _wrap(ax, 0.68, yy, 'No headlines (add HELIOUS_API_KEY; the free feed runs 60 minutes behind).', 46, size=8.5, color=MUT)
    ax.text(0.06, 0.04, 'Rules decide every buy and sell; this report is context. Sources: screener price data, HAR range model, Yahoo daily ETFs, Massive + Helious news.', fontsize=7.5, color=MUT)
    f0 = os.path.join(outdir, '0_cover.png'); fig.savefig(f0, dpi=110, facecolor=BG); plt.close(fig); files.append(f0)
    try:
        fd = _page_brief(LS, A, outdir, (BG, T1, T2, MUT, GOOD, CRIT, GOLD))
        if fd: files.append(fd)
        fx = _page_expect(LS, A, outdir, (BG, T1, T2, MUT, GOOD, CRIT, GOLD))
        if fx: files.append(fx)
        fc = _page_context(LS, A, outdir, (BG, T1, T2, MUT, GOOD, CRIT, GOLD))
        if fc: files.append(fc)
    except Exception as ex: print(f'  ! expectations page: {str(ex)[:80]}')
    # ---------------------------------------------------------------- one page per position
    for k, (r, p) in enumerate(zip(held, A['positions'])):
        x = X[r['base']]; H = r['H']; t = r['base']; rd = p['read']; sn = p['_sn']
        fig = plt.figure(figsize=(11, 8.5), facecolor=BG); bg = fig.add_axes([0, 0, 1, 1]); bg.axis('off')
        bg.add_patch(plt.Rectangle((0.03, 0.03), 0.004, 0.94, color=GOOD if r['pnl'] >= 0 else CRIT, transform=bg.transAxes))
        bg.text(0.06, 0.95, t, fontsize=24, fontweight='bold', va='top'); bg.text(0.16, 0.945, f"{r['pnl']:+.1%}", fontsize=20, va='top', color=GOOD if r['pnl'] >= 0 else CRIT)
        bg.text(0.06, 0.905, f"{p['sector']} · price {r['last']:.2f} · entry {r['px']:.2f}" + (f" ({p['entered']})" if p['entered'] else '') +
                f" · stop {r['stop']:.2f} on {'an hourly' if r['h1'] else 'a 15-minute'} close · best {r.get('peak', 0):+.1%}", fontsize=10, color=T2, va='top')
        ax = fig.add_axes([0.06, 0.56, 0.56, 0.31]); LS._chart(ax, H, r['e'], r['px'], r['stop'], 130, big=True, h1=r['h1']); ax.tick_params(colors=MUT, labelsize=8)
        y = 0.87; bg.text(0.66, y, 'MODEL READ', fontsize=10, color=GOLD, fontweight='bold', va='top'); y -= 0.035
        lines = [f"Short-term trend (15-min): {rd['t15']}", f"Hourly trend: {rd['t1h']}", f"Daily trend: {rd['td']}",
                 f"Sector {p['etf']}: daily {rd['sec_d']}, weekly {rd['sec_w']}" if p['etf'] else 'Sector ETF: n/a',
                 f"Volatility: {rd['vol']} ({rd['vol_pct']}% percentile of the last year)", f"Next earnings: {rd['earnings']}" if rd['earnings'] else 'Next earnings: none in the calendar']
        for ln in lines: y = _wrap(bg, 0.66, y, ln, 44, size=9.5, color=T1)
        rl = LS.range_levels(H)
        if rl:
            y = _wrap(bg, 0.66, y, f"Range budget today: ~{rl['budget']:.1%} (wide {2.4 * rl['sig']:.1%}), {'premarket' if rl['pre'] else 'today'} so far {rl['lo']:.2f} - {rl['hi']:.2f}", 44, size=9, color=T1)
            y = _wrap(bg, 0.66, y, f"From the low so far: expected high ~{rl['hi_typ']:.2f} (wide {rl['hi_wide']:.2f})", 44, size=9, color=GOOD)
            y = _wrap(bg, 0.66, y, f"From the high so far: expected low ~{rl['lo_typ']:.2f} (wide {rl['lo_wide']:.2f})", 44, size=9, color=CRIT)
            y = _wrap(bg, 0.66, y, "(the range stays the same size: a lower low moves the expected high down by the same amount)", 50, size=7.5, color=MUT)
        if x.get('live') and (x.get('low') or x.get('high')):
            for side in ('low', 'high'):
                e_ = x.get(side)
                if e_: y = _wrap(bg, 0.66, y, f"Today's {side} looks in ({e_['p']:.0%} it holds): other side ~{e_['tgt'][0]:.2f} typical, 80% band {e_['tgt'][1]:.2f}", 44, size=9, color=GOOD)
        yb = 0.515
        for head, body in (('WHY WE HOLD', p['why']), ('WHAT WE WANT TO SEE', p['want']), ('WHY IT WOULD FAIL', p['fail'])):
            bg.text(0.06, yb, head, fontsize=9.5, color=GOLD, fontweight='bold', va='top'); yb = _wrap(bg, 0.06, yb - 0.026, body, 100, size=8.6, color=T1, lh=1.32) - 0.010
        c = p['counts']; yn = y - 0.02; bg.text(0.66, yn, f"NEWS (5 days): {c['pos']} positive · {c['neg']} negative · {c['neu']} neutral", fontsize=9, color=GOLD, fontweight='bold', va='top'); yn -= 0.032
        for a_ in p['news']:
            if yn < 0.12: break
            c_ = GOOD if a_['sent'] == 'positive' else CRIT if a_['sent'] == 'negative' else T1
            tag = f"[{a_['pub']}] " if a_['pub'] in ('name', 'sector') else ''
            yn = _wrap(bg, 0.66, yn, f"{tag}{a_['t']} · {a_['title']}", 46, size=8.2, color=c_)
            if a_['why'] and not tag: yn = _wrap(bg, 0.67, yn, a_['why'][:150] + ('…' if len(a_['why']) > 150 else ''), 50, size=7.4, color=MUT)
            yn -= 0.006
        if not p['news']: _wrap(bg, 0.66, yn, 'No recent articles on the name or its sector.', 46, size=8.5, color=MUT)
        fp = os.path.join(outdir, f'{k + 1}_{t}.png'); fig.savefig(fp, dpi=110, facecolor=BG); plt.close(fig); files.append(fp)
    return files
