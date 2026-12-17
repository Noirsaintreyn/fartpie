"""Dec 17 2026 (Rey): every large-cap BUY posts the EMA chart, then HEADLINE, STORY, RISK and GOOD END.

Reads are scored -2..+2 from the research (IDEOLOGY 776 / 777, stats in live_data/story_stats.json):
  +-2 = strongest in recent out-of-sample years, +-1 = works but weaker, 0 = no edge lately (not shown as for / against).
  A read on its good side counts +w ("supports the play"), on its bad side -w ("-1 doesn't support, -2 opposite bias").
Day reads (dispersion, credit, growth, 10-year weekly vector, Baa spreads, volatility relief) come from market_news.overlay and are
cached once a session in live/story_day.json together with the S&P sector-peer vector states. Signal reads: A+ (SPY in a downtrend)
and sector leader / crowded. The headline stays the 4-point conditions grade: in 776 the summed score sorted trades worse than the
grade, so the scores are the breakdown, not a replacement. Display only - nothing here changes what the book buys."""
import os, json, time, threading
import numpy as np, pandas as pd

ST_F = os.path.join('live_data', 'story_stats.json')
_ST, _RUN = {}, {'on': False}


def _stats():
    if not _ST:
        try: _ST.update(json.load(open(ST_F)))
        except Exception as e: print(f'  ! story stats: {str(e)[:60]}')
    return _ST


def _day_file(LS): return os.path.join(getattr(LS, 'LIVE', 'live'), 'story_day.json')


def session_key(LS):
    """the last completed session (reads are as of that close)"""
    now = LS.now_et(); d = now.normalize()
    if now.weekday() >= 5 or now.hour < 16: d = pd.bdate_range(end=d - pd.Timedelta(days=1), periods=1)[0]
    return f'{d:%Y-%m-%d}'


# ---------------------------------------------------------------- data
def sector_peers(LS):
    """daily vector state (bull = 1) of every S&P 500 name at the last completed close, and per-sector counts"""
    import market_news as MN
    S = json.load(open('sp500_sectors.json')); sym = {t: t.replace('.', '-') for t in S}
    now = LS.now_et(); states = {}
    tks = sorted(S)
    for i in range(0, len(tks), 120):
        ch = tks[i:i + 120]
        try: Z = MN._yf([sym[t] for t in ch], '2y')
        except Exception as e: print(f'  ! peers download: {str(e)[:60]}'); continue
        for t in ch:
            z = Z.get(sym[t])
            if z is None or len(z) < 150: continue
            z = z[z.index < now.normalize()] if now.hour < 16 else z
            D = pd.DataFrame({'dt': z.index, 'open': z['Open'].values, 'high': z['High'].values, 'low': z['Low'].values, 'close': z['Close'].values}).dropna()
            try: states[t] = int(LS.vec(D).reg.iloc[-1] == 1)
            except Exception: pass
    secs = {}
    for t, v in states.items(): secs.setdefault(S[t], [0, 0]); secs[S[t]][0] += v; secs[S[t]][1] += 1
    return dict(states=states, sectors=secs, n=len(states))


def refresh(LS, rows):
    import market_news as MN
    key = session_key(LS); t0 = time.time()
    Y = MN._yf(['SPY', '^VIX', 'QQQ'], '1y'); O = MN.overlay(LS, rows, Y, True)
    if not O.get('ok'): print('  ! story refresh: overlay unavailable'); return None
    try: O['peers'] = sector_peers(LS)
    except Exception as e: print(f'  ! story peers: {str(e)[:60]}')
    O['key'] = key; O['built'] = str(LS.now_et())
    f = _day_file(LS); tmp = f + '.tmp'; json.dump(O, open(tmp, 'w'), default=float); os.replace(tmp, f)
    print(f'  story day reads cached for {key} ({time.time() - t0:.0f}s, peers {len((O.get("peers") or {}).get("states", {}))} names)')
    return O


def refresh_async(LS, rows):
    """called from each scan: rebuild the day reads once per session in the background (signals never wait on it)"""
    n = LS.now_et()
    if _RUN['on'] or n.hour * 60 + n.minute >= 15 * 60 + 55: return             # premarket / intraday only (the first scan of the day builds it)
    try: c = json.load(open(_day_file(LS)))
    except Exception: c = {}
    if c.get('key') == session_key(LS): return
    def go():
        _RUN['on'] = True
        try: refresh(LS, rows)
        except Exception as e: print(f'  ! story refresh: {str(e)[:80]}')
        finally: _RUN['on'] = False
    threading.Thread(target=go, daemon=True).start()


def day(LS, max_days=6):
    try:
        c = json.load(open(_day_file(LS)))
        if (pd.Timestamp(session_key(LS)) - pd.Timestamp(c.get('key', '2000-01-01'))).days <= max_days: return c
    except Exception: pass
    return None


# ---------------------------------------------------------------- reads
def _pp(x): return f'{x:+.2f}%'


def day_reads(O):
    """[(key, label, value -2..+2, state text, evidence text)] for the day reads with a weight"""
    S = _stats(); W = S.get('weights', {}); RS = S.get('reads', {}); out = []
    def ev(k): r = RS.get(k) or {}; return f"its good side has been worth {r.get('diff', 0):+.2f} pts a trade since 2019, {r.get('diff24', 0):+.2f} in 2024-26"
    def add(k, label, fav, state):
        w = int(W.get(k, 0))
        if w and fav is not None: out.append(dict(key=k, label=label, val=w if fav else -w, state=state, ev=ev(k)))
    if 'disp_low' in O:
        add('DISPLOW', 'Dispersion', bool(O['disp_low']), f"dispersion across the screener's names is {'low' if O['disp_low'] else 'high'} ({O['disp']:.3f} vs a 1-year median of {O['disp_med']:.3f})")
    if O.get('hyief') is not None:
        add('HYIEF', 'Credit', O['hyief'] > 0, f"high yield has {'beaten' if O['hyief'] > 0 else 'lagged'} Treasuries by {abs(O['hyief']):.1f}% over the month (HYG vs IEF)")
    if O.get('growth_slow') is not None:
        add('GROWTHOK', 'Growth', not O['growth_slow'], f"growth is {'steady' if not O['growth_slow'] else 'slowing'} (NY Fed weekly index {O.get('wei13', 0):+.2f} vs 13 weeks ago)")
    if O.get('bondw') is not None:
        add('BONDW', '10-year', bool(O['bondw']), f"the 10-year (IEF) is {'above' if O['bondw'] else 'under'} its weekly vector")
    if O.get('crtight') is not None:
        add('CRTIGHT', 'Baa spreads', bool(O['crtight']), f"Baa corporate spreads are {'tightening' if O['crtight'] else 'widening'} over 21 days ({O.get('baa21', 0):+.2f} pts)")
    if O.get('har_relief'):                                         # rare good state (about 1 day in 9); the normal state is 0, not a minus
        add('HARREL', 'Vol relief', True, f"volatility relief: a HAR model expects Nasdaq volatility below its 22-day level ({O.get('har_ratio', 1):.2f}x), right after a spike")
    return out


def signal_reads(LS, r, O):
    S = _stats(); out = []; base = r.get('base') or r['ticker'].split(' ')[0]
    try:
        d = LS.spy_downtrend()
        if d and d.get('down'):
            a = S.get('aplus', {}); on, off = a.get('on24') or {}, a.get('off24') or {}
            out.append(dict(key='APLUS', label='A+', val=2, state=f"flipped up while SPY is in a downtrend (daily vector bear, {d['s200']:+.1%} vs its 200-day)",
                            ev=f"those flips averaged {_pp(on.get('mean', 0))} a trade in 2024-26 vs {_pp(off.get('mean', 0))} for the rest"))
    except Exception as e: print(f'  ! story A+: {str(e)[:60]}')
    P = (O or {}).get('peers') or {}; secs = json.load(open('sp500_sectors.json')) if os.path.exists('sp500_sectors.json') else {}
    sec = LS.sector_of(base) if hasattr(LS, 'sector_of') else secs.get(base, 'Other'); c = (P.get('sectors') or {}).get(sec)
    if c and c[1] >= 6:
        me = (P.get('states') or {}).get(base); bull, n = c[0] - (me or 0), c[1] - (1 if me is not None else 0); sh = bull / n
        q1, q2 = (S.get('peers') or {}).get('cuts', [.625, .774]); pk = S.get('peers') or {}
        if sh <= q1: v, st = 2, f"it is leading its sector: only {sh:.0%} of {sec} names are above their daily vector"
        elif sh >= q2: v, st = -2, f"its sector is crowded: {sh:.0%} of {sec} names are already above their daily vector"
        else: v, st = 0, f"{sh:.0%} of {sec} names are above their daily vector"
        out.append(dict(key='PEERS', label='Sector', val=v, state=st, share=sh, sector=sec,
                        ev=f"leaders (sector under {q1:.0%} bull) averaged {_pp((pk.get('leader') or {}).get('mean', 0))} a trade vs {_pp((pk.get('crowded') or {}).get('mean', 0))} for crowded flips (over {q2:.0%}), worse in every era"))
    return out


def _turn(O, reads):
    """the most useful 'what would make it better' line"""
    neg = [x for x in reads if x['val'] < 0]
    for x in sorted(neg, key=lambda z: z['val']):
        if x['key'] == 'BONDW' and O.get('ief_trig'): return f"the 10-year back above its weekly vector (an IEF weekly close above about {O['ief_trig']:.2f}) would swing that read from -2 to +2"
        if x['key'] == 'HYIEF': return "high yield outrunning Treasuries over the month would swing credit from -2 to +2"
        if x['key'] == 'DISPLOW' and O.get('disp_med'): return f"dispersion falling back under its 1-year median ({O['disp_med']:.3f}) would swing that read from -2 to +2"
        if x['key'] == 'GROWTHOK': return "the NY Fed weekly economic index turning up against 13 weeks ago would swing growth from -2 to +2"
        if x['key'] == 'PEERS': return None
    if not O.get('vixcalm') and O.get('vix20'): return f"the VIX back at or under its 20-day average ({O['vix20']:.1f}) would lift the grade by one"
    return None


def _grade_stats(g, recent=False):
    G = (_stats().get('grades') or {}).get(str(g)) or {}; return G.get('r24' if recent else 'all') or {}


def _bottom(g, net):
    if g <= 1 or net <= -4: tone = 'a weak backdrop'
    elif g >= 2 and net >= 4: tone = 'a strong backdrop'
    else: tone = 'a mixed backdrop'
    return tone


def _fit(lines, limit=1900):
    txt = '\n'.join(l for l in lines if l)
    while len(txt) > limit and any(' ' in l for l in lines):
        i = max(range(len(lines)), key=lambda k: len(lines[k] or ''))
        s = lines[i]; cut = s.rfind('. ', 0, len(s) - 2)
        lines[i] = (s[:cut + 1] if cut > 40 else s[:max(40, len(s) - (len(txt) - limit) - 3)] + '...')
        txt = '\n'.join(l for l in lines if l)
    return txt[:limit]


# ---------------------------------------------------------------- the signal post
def signal_text(LS, r, rank=None, O=None, split=False):
    """split=True -> (signal line for the chart post, write-up for the message under it)"""
    O = O or day(LS); S = _stats()
    tk = r['ticker']; base = r.get('base') or tk.split(' ')[0]; tf = '1h' if r.get('h1') else '15m'
    last, stop = float(r['last']), r.get('stop'); risk = (last - stop) / last if stop is not None and stop == stop else None
    pre = LS.now_et().hour * 60 + LS.now_et().minute < LS.RTH0
    head = (f"\U0001f7e2 **BUY {tk}** · {tf} vector flip · entry {'at the 09:30 open' if pre else 'at the next open'} (~{last:.2f})"
            + (f" · stop {stop:.2f} (-{risk:.1%})" if risk is not None else '') + (f" · #{rank[0]} of {rank[1]} buys this bar" if rank and rank[1] > 1 else ''))
    if not O or not O.get('ok'):
        body = '**Headline:** conditions read not ready yet (it rebuilds after each close); the trade is taken as usual.'
        return (head, body) if split else head + '\n' + body
    dr = day_reads(O); sr = signal_reads(LS, r, O); reads = dr + sr
    g = int(O['grade']); net = sum(x['val'] for x in reads); pos = sorted([x for x in reads if x['val'] > 0], key=lambda x: -x['val']); neg = sorted([x for x in reads if x['val'] < 0], key=lambda x: x['val'])
    flags = [x['label'] if x['key'] == 'APLUS' else 'sector leader' if x['key'] == 'PEERS' and x['val'] > 0 else 'crowded sector' for x in sr if x['val'] != 0]
    headline = (f"**Headline:** grade {g}/4 · reads net {net:+d} ({sum(x['val'] for x in pos):+d} for, {sum(x['val'] for x in neg):+d} against)"
                + (' · ' + ' · '.join(flags) if flags else ''))
    gs, g24 = _grade_stats(g), _grade_stats(g, True)
    # story
    st = []
    pe = next((x for x in sr if x['key'] == 'PEERS'), None); ap = next((x for x in sr if x['key'] == 'APLUS'), None)
    if ap: st.append(f"{base} {ap['state']}; {ap['ev']}.")
    if pe and pe['val'] > 0: st.append(f"{base} is {pe['state'][6:]}; {pe['ev']}.")
    sup = [x for x in pos if x['key'] not in ('APLUS', 'PEERS')][:3]
    if sup: st.append('Supporting it: ' + '; '.join(f"{x['state']} ({x['val']:+d})" for x in sup) + '.')
    if gs: st.append(f"Book trades at grade {g} averaged {_pp(gs['mean'])} ({gs['win']}% won, n {gs['n']:,})" + (f", {_pp(g24['mean'])} in 2024-26." if g24 else '.'))
    sk = (S.get('stocks') or {}).get(base)
    if sk and sk.get('n'):
        if sk['n'] >= 10: st.append(f"{base}'s own flips in the book since 2019: {sk['n']} trades, {_pp(sk['mean'])} avg, {sk['win']}% won, best tenth {_pp(sk.get('best10') or 0)}.")
        else: st.append(f"{base} has only {sk['n']} past trades in the book, too few to lean on.")
    sec = pe['sector'] if pe else None; ss = (S.get('sectors') or {}).get(sec) if sec else None
    if ss and ss.get('n', 0) >= 100 and ss.get('grade', 0) < 0: st.append(f"Caution: in {sec} the grade has run backwards (grade 2-4 trades did {ss['grade']:+.2f} pts worse than 0-1, n {ss['n']}).")
    # risk
    rk = []
    if neg: rk.append('Against it: ' + '; '.join(f"{x['state']} ({x['val']:+d})" for x in neg[:3]) + '.')
    if gs: rk.append(f"{100 - gs['win']}% of grade-{g} trades lost; the average loser was {_pp(gs['avg_loss'])}" + (f" and this stop is {risk:.1%} away." if risk is not None else '.'))
    try:
        now = LS.now_et(); evs = [e for e in LS.earn_events(base) if not e[2] and e[0] > now and (e[0] - now).days <= 14]
        if evs:
            e = min(evs, key=lambda z: z[0]); s = f"Earnings {e[0]:%a %b %-d} {'after the close' if e[1] else 'before the open'} ({np.busday_count(now.date(), e[0].date())} trading days)"
            ES = json.load(open(os.path.join('live_data', 'event_stats.json'))) if os.path.exists(os.path.join('live_data', 'event_stats.json')) else {}
            gb = '0-1' if g <= 1 else '2' if g == 2 else '3-4'; c = ES.get(f"EARN|bull15|g{gb}|mtf1") or {}
            if c.get('n'): s += f": into earnings, names above their 15m vector at grade {gb} were stopped at the first bar {c['stop_open'] * 100:.0f}% of the time and averaged {_pp((c.get('hold') or 0) * 100)} held to the vector exit (n {c['n']})"
            rk.append(s + '.')
    except Exception as ex: print(f'  ! story earnings: {str(ex)[:60]}')
    if not neg and not rk: rk.append('No scored read is against it today.')
    # good end
    gd = []
    if gs: gd.append(f"Winners at grade {g} averaged {_pp(gs['avg_win'])} and the best tenth {_pp(gs['best10'])}" + (f" (A+ flips: best tenth {_pp(((S.get('aplus') or {}).get('on') or {}).get('best10', 0))})." if ap else '.'))
    t = _turn(O, reads)
    if t: gd.append(f"What would make it better: {t}.")
    bottom = f"**Bottom line:** {_bottom(g, net)} ({len(pos)} reads for, {len(neg)} against). The book takes every signal at the same size; this is the context for picking by hand."
    parts = [headline, '**Story:** ' + ' '.join(st), '**Risk:** ' + ' '.join(rk), '**Good end:** ' + ' '.join(gd) if gd else None, bottom]
    return (head, _fit(parts)) if split else _fit([head] + parts)


# ---------------------------------------------------------------- the morning report / site / regime card
def day_paras(O):
    """[headline, story, risk, good end, bottom line] for the large-cap book's backdrop today (no single stock)"""
    if not O or not O.get('ok'): return []
    dr = day_reads(O); g = int(O['grade']); net = sum(x['val'] for x in dr)
    pos = sorted([x for x in dr if x['val'] > 0], key=lambda x: -x['val']); neg = sorted([x for x in dr if x['val'] < 0], key=lambda x: x['val'])
    gs, g24 = _grade_stats(g), _grade_stats(g, True)
    head = (f"Headline: grade {g}/4, reads net {net:+d} ({sum(x['val'] for x in pos):+d} for, {sum(x['val'] for x in neg):+d} against). "
            "Each read is scored -2 to +2 from the research: 2 for the reads that were strongest in recent out-of-sample years, 1 for weaker ones, and 0 for reads with no edge lately; "
            "a read on its bad side counts against. Two more are added on each signal: A+ (flipping up while SPY is in a downtrend) and whether the stock is leading or crowded in its sector.")
    story = ('Story: ' + (' '.join(f"{x['state'][0].upper() + x['state'][1:]} ({x['val']:+d}; {x['ev']})." for x in pos) if pos else 'No scored read is supporting the book today.')
             + (f" Book trades at grade {g} averaged {_pp(gs['mean'])} ({gs['win']}% won, n {gs['n']:,})" + (f" and {_pp(g24['mean'])} in 2024-26." if g24 else '.') if gs else ''))
    risk = ('Risk: ' + (' '.join(f"{x['state'][0].upper() + x['state'][1:]} ({x['val']:+d}; {x['ev']})." for x in neg) if neg else 'No scored read is against the book today.')
            + (f" {100 - gs['win']}% of grade-{g} trades lost, the average loser {_pp(gs['avg_loss'])}." if gs else '')
            + (' The high-prob warning is on: growth slowing and energy-led inflation risk together.' if O.get('both') else ''))
    t = _turn(O, dr)
    good = ('Good end: ' + (f"winners at grade {g} averaged {_pp(gs['avg_win'])} and the best tenth {_pp(gs['best10'])}; the book's edge is in those few big winners." if gs else '')
            + (f" What would make it better: {t}." if t else ''))
    bottom = f"Bottom line: {_bottom(g, net)} for the large-cap book ({len(pos)} reads for, {len(neg)} against); every signal is still taken at the same size."
    return [head, story, risk, good, bottom]
