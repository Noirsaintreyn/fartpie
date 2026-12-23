"""Dec 1 2026: INTRADAY CROSS ALERT for the sub-$5 daily vector (Rey: 'signalled the second they cross' - the SOC buy came after the move because the daily alert fires after the close).
Every weekday, before the premarket (04:00 ET), the names whose DAILY vector is bear (level above price) and that pass the same gates as daily_small (price < $5, 20d median $vol >= $500k, ATRP >= the frozen top-third cut,
level within 25% of price) are put on a watch list with their level. 04:00-20:00 ET the Webull quote snapshot is polled every ~30 s; the first time a name trades through its level a CROSSING alert goes to the daily-small channel (once per name per day).
This is an EARLY WARNING, not the backtested signal: the daily flip is only confirmed on the close (the 16:20 alert); an intraday cross can fail by the close. Read-only market data, never an order. CROSSWATCH_OFF=1 disables it.
Dec 1 2026 (Rey: 'add a 1h and 4h notification even though they may not backtest well, its better to spot moves earlier'): the same alert on the 1h and 4h vector levels. Names = the daily gates (price < $5, $vol, ATRP top third; NOT limited to daily-bear names,
so a collapsed name like SOC with a far-away daily level is covered); levels from Webull 15m bars resampled to RTH 1h (09:30 bins) and 4h (09:30 / 13:30), completed bars only, refreshed every 5 min. The 1h/4h alerts are labelled as not backtested.
  python3 cross_watch.py --levels     build and print today's watch list      python3 cross_watch.py --once   one poll
"""
import json, os, sys, time, datetime as dt
import numpy as np, pandas as pd
import daily_small as DS
import webull_feed as WF
LIVE = DS.LIVE; LV_F = f'{LIVE}/cross_levels.json'; ST_F = f'{LIVE}/cross_state.json'; NEAR = 0.25; POLL = int(os.getenv('CROSSWATCH_POLL', '30'))
CUT = json.load(open(os.path.join(DS.HERE, 'flip_card_cuts.json')))['ATRP']
_SRC = {'yahoo': False}
def yahoo_bars15(names, chunk=40):
    """Dec 7 2026 fallback: 15m bars from Yahoo (60d) in the frame the Webull feed returns ({tk: df with a UTC 'datetime' column}), used when the Webull feed is off or returns nothing."""
    import yfinance as yf; out = {}; names = list(names)
    for i in range(0, len(names), chunk):
        ch = names[i:i + chunk]
        try: X = yf.download(ch, period='60d', interval='15m', group_by='ticker', progress=False, auto_adjust=False, threads=False)
        except Exception as e: log('yahoo bars error', str(e)[:80]); continue
        for tk in ch:
            try:
                x = (X[tk] if isinstance(X.columns, pd.MultiIndex) else X).dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]   # Dec 9 2026: a 1-name chunk also comes back MultiIndex (was silently dropped)
                if len(x): x = x.reset_index(); x.columns = ['datetime'] + list(x.columns[1:]); x['datetime'] = pd.to_datetime(x.datetime, utc=True); out[tk] = x
            except Exception: pass
        time.sleep(1)
    return out
def _bars15(names):
    B = {}
    if WF.enabled():
        try: B = WF.bars15(names, count=1200)
        except Exception as e: log('webull bars error', str(e)[:80])
    if B: _SRC['yahoo'] = False; return B
    if not _SRC['yahoo']: log('Webull bars unavailable: using Yahoo 15m for the 1h/4h watch and close confirmations')
    _SRC['yahoo'] = True; return yahoo_bars15(names)
def log(*a): print(DS.now_et().strftime('%H:%M:%S ET'), 'cross_watch', *a, flush=True)
def _load(f, d):
    try: return json.load(open(f))
    except Exception: return d
def _save(f, d):                                                                                  # Dec 8 2026: atomic write (tmp + replace) so a crash mid-write cannot leave a truncated state file
    tmp = f + '.tmp'
    with open(tmp, 'w') as h: json.dump(d, h)
    os.replace(tmp, f)
_SENT = set()                                                                                     # Dec 8 2026: in-process dedupe that survives a lost/unsaved state file (CAPR 1h close posted ~20x)
def build_levels(D=None):
    today = DS.now_et().normalize(); tks = DS.universe(); D = D if D is not None else DS.get_daily(tks); out = {}; gate = {}
    for tk, q in D.items():
        q = q[q.index < today]                                                    # completed sessions only
        if len(q) < 150: continue
        try:
            reg, lev, atr, _ = DS.run_state_machine(q.assign(datetime=q.index)); i = len(q) - 1; c = q.close.values; v = q.volume.values.astype(float)
            if c[i] >= DS.MAX_PX: continue
            dv = float(pd.Series(c * v).rolling(20).median().iat[-1]); atrp = float(atr[i] / c[i])
            if dv >= DS.MIN_DV and atrp >= CUT: gate[tk] = dict(px=float(c[i]), atrp=atrp, dv=dv)        # 1h/4h watch universe: daily gates only
            if reg[i] == 1 or lev[i] != lev[i] or lev[i] <= c[i]: continue
            if dv < DS.MIN_DV or atrp < CUT or lev[i] / c[i] - 1 > NEAR: continue
            out[tk] = dict(lev=float(lev[i]), px=float(c[i]), atrp=atrp, dv=dv, day=str(q.index[i].date()))
        except Exception as e: log('skip', tk, str(e)[:60])
    d = dict(built=str(today.date()), levels=out, gate=gate, intra={}, intra_t=0); json.dump(d, open(LV_F, 'w')); log(f'watch list: {len(out)} names (bear daily vector, level within {NEAR:.0%}, ATRP >= {CUT:.1%})'); return d
def _rth(df):
    x = df.copy(); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert(DS.ET).dt.tz_localize(None); x = x.set_index('datetime')[['open', 'high', 'low', 'close', 'volume']]
    m = x.index.hour * 60 + x.index.minute; return x[(m >= 570) & (m < 960)]
def _bars(x, rule):
    return x.resample(rule, origin='start_day', offset='9h30min', label='left', closed='left').agg(dict(open='first', high='max', low='min', close='last', volume='sum')).dropna(subset=['close'])
_Q = {}                                                                                           # (tk, tf) -> dict(q = completed + forming bar, reg, lev) for the chart cards
_RAW15 = {'x': {}, 't': 0}                                                                       # latest RTH 15m bars per watch-list name (read by fast_watch)
def build_intraday(names, now=None):
    """-> (watch, flips). watch {tk: {tf: dict(lev, atr, t)}}: 1h / 4h vector bear with its level above the last COMPLETED bar close and within NEAR.
    flips {tk: {tf: dict(t, lev, prev, close)}}: the last completed bar CLOSED the vector bull (flip confirmed on the bar close)."""
    now = now or DS.now_et(); B = _bars15(list(names)); W, Fp = {}, {}; raw = {}
    for tk, df in B.items():
        try:
            x = _rth(df); raw[tk] = x
            if len(x) < 200: continue
            for tf, rule, hrs in (('1h', '1h', 1), ('4h', '4h', 4)):
                qa = _bars(x, rule); q = qa[qa.index + pd.Timedelta(hours=hrs) <= now]                    # completed bars only
                if _SRC['yahoo'] and len(q) and x.index[-1] < min(q.index[-1] + pd.Timedelta(hours=hrs), q.index[-1].normalize() + pd.Timedelta(hours=16)) - pd.Timedelta(minutes=15): q = q.iloc[:-1]   # Yahoo may lag: bar is complete only if its last 15m sub-bar is in
                if len(q) < 60: continue
                reg, lev, atr, _ = DS.run_state_machine(q.assign(datetime=q.index)); i = len(q) - 1; c = float(q.close.iat[-1]); _Q[(tk, tf)] = dict(q=qa, reg=np.asarray(reg), lev=np.asarray(lev), nc=len(q))
                if reg[i] == 1 and reg[i - 1] != 1: Fp.setdefault(tk, {})[tf] = dict(t=str(q.index[-1]), lev=float(lev[i]), prev=float(lev[i - 1]) if lev[i - 1] == lev[i - 1] else float('nan'), close=c)
                if reg[i] == 1 or lev[i] != lev[i] or lev[i] <= c or lev[i] / c - 1 > NEAR: continue
                W.setdefault(tk, {})[tf] = dict(lev=float(lev[i]), atr=float(atr[i]), t=str(q.index[-1]))
        except Exception as e: log('intraday skip', tk, str(e)[:60])
    _RAW15.update(x=raw, t=time.time())                                                        # Dec 9 2026: shared with fast_watch (small-cap 5m-close signals) so it does not re-download
    return W, Fp
def _tags(tk, tf, upto):
    """price-grade tags on the signal bar (qa up to and including it), cuts from the daily 2019-21 flips"""
    import flip_card as FC
    k = _Q[(tk, tf)]; q = k['q'].iloc[:upto]; a = DS.run_state_machine(q.assign(datetime=q.index))[2]; t, F, cuts = FC.tags(q, a[-1]); return q, t, F, cuts
def _daily_ctx(tk, L):
    if tk in L: return f"daily vector still BEAR, level {L[tk]['lev']:.2f} ({L[tk]['lev'] / L[tk]['px'] - 1:+.0%} from the last close {L[tk]['px']:.2f}): this is an {'intraday' } move inside a daily downtrend"
    return 'daily vector is not on the bear watch list (already bull, or level more than 25% away)'
def alert_tf(tk, tf, p, info, L, G):
    import intraday_card as IC
    k = _Q[(tk, tf)]; q, t, F, cuts = _tags(tk, tf, k['nc'] + 1 if len(k['q']) > k['nc'] else k['nc'])                  # include the forming bar if there is one
    pts = sum(t.values()); gr = 'ABCD'[3 - pts]; lev = info['lev']; rtxt, _ = IC.ribbon_state(q.assign(close=np.r_[q.close.values[:-1], p]))
    png = IC.card(tk, tf, 'CROSS', q, k['reg'], k['lev'], t, F, cuts, lev, live=p, daily=_daily_ctx(tk, L))
    tag = lambda ok, s: ('● ' if ok else '○ ') + s
    txt = (f"⚡ {tk} · {tf.upper()} CROSS · provisional grade {gr} ({pts}/3)\n"
           f"Trading {p:.4g}, {p / lev - 1:+.1%} through the {tf} vector level {lev:.4g} at {DS.now_et():%H:%M} ET. The {tf} bar is still open: this becomes a signal only if it CLOSES above the level, and a confirmation post follows. It can fail before then.\n"
           f"Tags: {tag(t['HA'], f'ATR {F['ATRP']:.1%}')} · {tag(t['V'], f'volume {F['VOLR']:.1f}x (bar still building)')} · {tag(t['F'], f'body {F['BODY']:.2f} ATR')}. Cuts are daily-calibrated, so read the grade loosely on {tf}.\n"
           f"Ribbon: {rtxt}.\n{_daily_ctx(tk, L)}.\nPlan: wait for the close; if it confirms, entry next bar open, exit when the {tf} vector flips back bear. Use a limit order, the book is thin. Not backtested as an alert.")
    return txt, png
def _ladder(tk, tf, F, G, entry):
    import json, os
    try: P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'atr_ladder.json')))['p']
    except Exception: return None
    a = G[tk]['atrp'] * G[tk]['px'] if tk in G else F['ATRP'] * entry
    return [(float(x), entry + float(x) * a, p) for x, p in P.items() if float(x) <= 8]
def alert_close(tk, tf, fl, L, G):
    import intraday_card as IC
    k = _Q[(tk, tf)]; q, t, F, cuts = _tags(tk, tf, k['nc']); pts = sum(t.values()); gr = 'ABCD'[3 - pts]; c = fl['close']; rtxt, _ = IC.ribbon_state(q)
    png = IC.card(tk, tf, 'CLOSE', q, k['reg'], k['lev'], t, F, cuts, fl['prev'] if fl['prev'] == fl['prev'] else fl['lev'], daily=_daily_ctx(tk, L), ladder=_ladder(tk, tf, F, G, c))
    tag = lambda ok, s: ('● ' if ok else '○ ') + s
    txt = (f"✅ {tk} · {tf.upper()} FLIP CONFIRMED · grade {gr} ({pts}/3)\n"
           f"The {tf} bar ending {pd.Timestamp(fl['t']) + pd.Timedelta(hours=1 if tf == '1h' else 4):%H:%M} ET closed {c:.4g}, above the old {tf} level {fl['prev']:.4g}; the vector is now bull with its level at {fl['lev']:.4g} ({fl['lev'] / c - 1:+.1%} from the close). That level is the exit: a {tf} bear flip ends the trade.\n"
           f"Tags: {tag(t['HA'], f'ATR {F['ATRP']:.1%}')} · {tag(t['V'], f'volume {F['VOLR']:.1f}x')} · {tag(t['F'], f'body {F['BODY']:.2f} ATR')} (daily cuts: ATR>{cuts['ATRP']:.1%}, vol>{cuts['VOLR']:.1f}x, body>{cuts['BODY']:.2f}).\n"
           f"Ribbon: {rtxt}.\n{_daily_ctx(tk, L)}.\nEntry next bar open (limit). Targets are in the chart: chance the run reaches each one.\nNot backtested as an alert; 1h/4h flips grade on uncalibrated cuts.")
    try:                                                                                          # Dec 22 2026 (Rey): expected move on the sub-$5 1h/4h flips (research 833); top fifth -> the expected-move channel too
        import expmove as EM; x = EM.score_bars('sc', tf, tk, k['q'].iloc[:k['nc']]); _EMX[(tk, tf)] = x
        if x: txt += '\n' + EM.line(x)
    except Exception as e: log('expmove score', tk, tf, str(e)[:80]); _EMX[(tk, tf)] = None
    return txt, png
_EMX = {}
def alert(tk, p, L):
    n = DS.now_et()
    return (f"⚡ CROSSING {tk} {p:.2f} — through its daily vector level {L['lev']:.2f} ({p / L['lev'] - 1:+.1%}) at {n:%H:%M} ET (prior close {L['px']:.2f}).\n"
            f"Early warning only: the daily flip is confirmed on the CLOSE and an intraday cross can fail by then; the after-close alert is the backtested signal. "
            f"ATRP {L['atr' if 'atr' in L else 'atrp']:.1%} · 20d median volume ${L['dv'] / 1e6:.1f}M. Late fills here are thin: use a limit.")

# ---------------------------------------------------------------- Dec 2 2026: next-rung updates (Rey: 'add the probability we reach next target')
# Reports 595/596: after a flip has run y ATR it goes on to the next rung ~55-80% of the time (stable across eras, age-free), so the useful update is the
# chance of the NEXT rung given the run so far. Rungs are daily-ATR multiples from the entry; the exit stays the vector. Tracks daily after-close positions
# (live/daily_small_state.json 'pos', entry = flip close, needs 'atrp') and 1h/4h CLOSE alerts sent from here. RUNG_OFF=1 disables.
RUNG_F = f'{LIVE}/rung_state.json'; RUNGS = [1, 2, 3, 5, 8, 13]
def _lad():
    try: return {float(k): v for k, v in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'atr_ladder.json')))['p'].items()}
    except Exception: return None
def rung_add(R, tk, src, entry, atr, lev):
    k = f'{tk}|{src}'
    if k not in R and atr and atr == atr and atr > 0: R[k] = dict(tk=tk, src=src, entry=float(entry), atr=float(atr), lev=float(lev) if lev == lev else None, t0=time.time(), posted=[])
def rung_text(r, p, e, S):
    i = RUNGS.index(r); nxt = [x for x in RUNGS[i + 1:i + 3]]; cond = lambda x: S[x] / S[r] if S.get(r) else float('nan')
    px = lambda x: e['entry'] + x * e['atr']
    src = {'D': 'daily flip', '1h': '1h flip', '4h': '4h flip'}.get(e['src'], e['src'])
    t = f"\U0001fa9c {e['tk']} +{r:g} ATR \u2014 {p:.2f} ({p / e['entry'] - 1:+.0%} from the {src} entry {e['entry']:.2f})\n"
    t += f"Where it stands: {S[r]:.0%} of sub-$5 flips get this far (2022+ daily history)."
    if nxt: t += "\nFrom here: " + ', '.join(f"{cond(x):.0%} reach {x:g} ATR ({px(x):.2f})" for x in nxt) + ". Each rung reached has kept going most of the time, so the return sits in the tail."
    t += "\n" + (f"No fixed target: the exit is still the vector, bear flip on a close below {e['lev']:.2f}." if e['lev'] else "No fixed target: the exit is still the vector bear flip.") + " Pooled history (not name-specific); rungs are daily-ATR multiples."
    return t
def rung_check(st, dry=False):
    if os.getenv('RUNG_OFF') == '1': return []
    S = _lad()
    if not S: return []
    R = _load(RUNG_F, {}); out = []
    try:
        for tk, p in (_load(f'{LIVE}/daily_small_state.json', {}).get('pos') or {}).items():                 # daily after-close positions (entry = flip close)
            if p.get('atrp'): rung_add(R, tk, 'D', p['px'], p['atrp'] * p['px'], p.get('lev', float('nan')))
        live = set((_load(f'{LIVE}/daily_small_state.json', {}).get('pos') or {}))
        for k in [k for k, e in R.items() if (e['src'] == 'D' and e['tk'] not in live) or time.time() - e['t0'] > 40 * 86400 or 13 in e['posted']]: R.pop(k)     # exited / old / done
        if not R: json.dump(R, open(RUNG_F, 'w')); return []
        if not WF.enabled(): return []
        P = WF.prices(sorted({e['tk'] for e in R.values()}))
        for k, e in list(R.items()):
            p = P.get(e['tk'])
            if p is None or p != p: continue
            if e['lev'] and p < e['lev'] and e['src'] != 'D': R.pop(k); continue                              # lost the vector level: stop (daily positions stop when the daily job posts the SELL)
            hit = [r for r in RUNGS if p >= e['entry'] + r * e['atr']]
            if not hit or hit[-1] in e['posted'] or hit[-1] not in S: continue
            r = hit[-1]; e['posted'] += [x for x in RUNGS if x <= r and x not in e['posted']]
            txt = rung_text(r, p, e, S); log(txt.split('\n')[0]); out.append(f"{e['tk']}:+{r:g}ATR")
            if not dry: DS.post(txt)
    finally: json.dump(R, open(RUNG_F, 'w'))
    return out
def poll(lv, st, dry=False):
    L = lv.get('levels', {}); G = lv.get('gate', {}); I = lv.get('intra', {}); FL = lv.get('flips', {}); hit = []
    if not dry and _RAW15.get('x'):                                                              # Dec 23 2026: ENTRY / REAL replies on the expected-move channel's sub-$5 posts
        try: import expmove as EM; EM.check('sc', {tk: _rth(df) for tk, df in _RAW15['x'].items()})
        except Exception as e: log('expmove check', str(e)[:80])
    def send(txt, png):
        log(txt.split('\n')[0])
        if not dry: DS.post(txt, path=png)
    for tk, d in FL.items():                                                                          # CLOSE: the completed bar closed the vector bull
        for tf, fl in d.items():
            k = f"{tk}|{tf}|C|{fl['t']}"
            if k in st['seen'] or k in _SENT: continue
            st['seen'].append(k); _SENT.add(k)
            if not dry: _save(ST_F, st)                                                             # write-ahead: mark as sent BEFORE posting, so a later error in this poll cannot cause a re-post
            try:
                txt, png = alert_close(tk, tf, fl, L, G); send(txt, png); hit.append(f'{tk}:{tf}:close')
                x = _EMX.get((tk, tf))
                if x and x.get('top'):
                    import expmove as EM; cap = EM.caption('sc', tk, tf, x, fl['close'], lev=fl.get('lev'), extra=f"The {tf} bar closed {fl['close']:.4g} above the old level {fl['prev']:.4g}: entry next bar open (limit, thin book). Not backtested as an alert.")
                    log('expected move TOP', tk, tf, f"+{x['run']:.1%}")
                    if not dry:
                        lv = EM.levels(x); cap += ('\n' + EM.levels_line(lv).replace('{tf}', tf)) if lv else ''
                        mid = EM.post(cap, [png] if png else [])
                        if mid: EM.remember(f"sc|{tk}|{tf}", mid, entry=fl['close']); EM.arm(f"sc|{tk}|{tf}", mid, 'sc', tf, tk, x); EM.site_log(tk, tf, x, fl['close'])
                if not dry and tk in G:
                    R = _load(RUNG_F, {}); rung_add(R, tk, tf, fl['close'], (G[tk].get('atrp') or G[tk].get('atr')) * G[tk]['px'], fl.get('lev', float('nan'))); json.dump(R, open(RUNG_F, 'w'))
            except Exception as e: log('close alert error', tk, tf, str(e)[:100])
    todo = [(t, 'D', L[t]['lev'], None) for t in L if f"{t}|{lv['built']}" not in st['seen']]
    if os.getenv('FASTWATCH_OFF') != '1' and os.getenv('FASTWATCH_SC', '1') != '0': todo = []      # Dec 9 2026 (Rey): the daily cross is now the 5m-CLOSE signal in fast_watch (small-cap book)
    # 1h/4h: CLOSE confirmations only (Rey, Dec 1: 'I don't need crosses, just closed above'); alert_tf (the intrabar cross post) is kept but not sent
    try: hit += rung_check(st, dry)
    except Exception as e: log('rung check error', str(e)[:100])
    if not todo: return hit
    if not WF.enabled(): return hit                                                                 # intrabar crosses need the Webull quote feed; 1h/4h CLOSE confirmations above do not
    try: P = WF.prices(sorted({t for t, _, _, _ in todo}))
    except Exception as e: log('price snapshot error', str(e)[:100]); return hit
    for tk, tf, lev, info in todo:
        p = P.get(tk)
        if p is None or p != p or p <= lev + (0.1 * info['atr'] if info else 0): continue                  # a wick that barely tags the level is not a cross: >= 0.1 ATR through it
        key = f"{tk}|{lv['built']}" if tf == 'D' else f"{tk}|{tf}|X|{lev:.4f}"
        if key in _SENT: continue
        _SENT.add(key)
        if tf == 'D': st['seen'].append(key); log(alert(tk, p, L[tk]).split('\n')[0]); hit.append(f'{tk}:D')
        else:
            st['seen'].append(key)
            try: send(*alert_tf(tk, tf, p, info, L, G)); hit.append(f'{tk}:{tf}')
            except Exception as e: log('cross alert error', tk, tf, str(e)[:100])
            continue
        if not dry: _save(ST_F, st); DS.post(alert(tk, p, L[tk]))
    return hit
def run_loop():
    if os.getenv('CROSSWATCH_OFF') == '1': return log('off (CROSSWATCH_OFF=1)')
    if not WF.enabled(): log('Webull keys not usable on this service: running on Yahoo bars (1h/4h close confirmations only, no intrabar crosses)')
    log('up')
    while True:
        try:
            n = DS.now_et(); m = n.hour * 60 + n.minute
            if n.weekday() >= 5 or not (235 <= m < 1200): time.sleep(300); continue
            if 963 <= m < 985: time.sleep(60); continue                  # Dec 2 2026: stay off the Webull API 16:03-16:25 so the after-close option-volume pull gets its token check (it hit 429)
            lv = _load(LV_F, {})
            if lv.get('built') != str(n.date()): lv = build_levels()
            if lv.get('gate') and time.time() - lv.get('intra_t', 0) > ((90 if _SRC['yahoo'] else 45) if m % 30 < 4 else 300) and 570 <= m < 965:   # right after each :00/:30 bar close, refresh fast so the CLOSE confirmation is on time
                lv['intra'], lv['flips'] = build_intraday(lv['gate'].keys()); lv['intra_t'] = time.time(); json.dump(lv, open(LV_F, 'w'))
                log(f"intraday watch: {sum(len(v) for v in lv['intra'].values())} levels on {len(lv['intra'])} names")
            st = _load(ST_F, {'seen': []})
            try: hit = poll(lv, st)
            finally: st['seen'] = st['seen'][-800:]; _save(ST_F, st)                              # always persist what was marked sent, even if poll raised
        except Exception as e: log('error', str(e)[:120])
        time.sleep(POLL)
def selftest():
    rng = np.random.default_rng(3); idx = pd.bdate_range('2025-01-02', periods=400); today = DS.now_et().normalize(); idx = idx[idx < today][-400:]
    c = 2.0 * np.exp(np.cumsum(rng.normal(-0.003, 0.05, len(idx)))); q = pd.DataFrame(dict(open=c, high=c * 1.04, low=c * .96, close=c, volume=3e6), index=idx)
    d = build_levels({'TST': q}); print('selftest levels', d['levels'])
    if d['levels']:
        L = d['levels']['TST']; WF.enabled = lambda: True; WF.prices = lambda s: {'TST': L['lev'] * 1.01}; st = {'seen': []}; print('hit', poll(d, st, dry=True)); print('again', poll(d, st, dry=True))
if __name__ == '__main__':
    if '--selftest' in sys.argv: selftest()
    elif '--levels' in sys.argv: d = build_levels(); print(json.dumps(d['levels'], indent=0)[:1500])
    elif '--once' in sys.argv: lv = _load(LV_F, {}) or build_levels(); print('hit', poll(lv, _load(ST_F, {'seen': []}), dry=True))
    else: run_loop()
