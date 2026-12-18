"""Dec 17 2026 (Rey): every large-cap BUY posts the EMA chart, then a HEADLINE, STORY, RISK and GOOD END as two note pictures
(note 1: the setup = headline + what is for it + story; note 2: what is against it + risk + good end + bottom line). The morning
market read gets the same two notes for the large-cap book's backdrop.

Reads are scored -2..+2 from the research (IDEOLOGY 776 / 777, stats in live_data/story_stats.json):
  +-2 = strongest in recent out-of-sample years, +-1 = works but weaker, 0 = no edge lately (not listed as for / against).
  A read on its good side counts +w ("supports the play"), on its bad side -w ("-1 doesn't support, -2 opposite bias").
Day reads (dispersion, credit, growth, 10-year weekly vector, Baa spreads, volatility relief) come from market_news.overlay and are
cached once a session in live/story_day.json with the S&P sector-peer vector states. Signal reads: A+ (SPY in a downtrend) and sector
leader / crowded. The headline stays the 4-point conditions grade: in 776 the summed score sorted trades worse than the grade, so
the scores are the breakdown, not a replacement. Display only - nothing here changes what the book buys."""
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


# ================================================================ data
def sector_peers(LS):
    """daily vector state (bull = 1) of every S&P 500 name at the last completed close, and per-sector counts"""
    import market_news as MN
    S = json.load(open('sp500_sectors.json')); sym = {t: t.replace('.', '-') for t in S}
    now = LS.now_et(); states = {}; tks = sorted(S)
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


# ================================================================ reads
def _pp(x): return f'{x:+.2f}%'


def day_reads(O):
    """[dict(key, label, val -2..+2, state, ev)] for the day reads with a weight"""
    S = _stats(); W = S.get('weights', {}); RS = S.get('reads', {}); out = []
    def add(k, label, fav, state):
        w = int(W.get(k, 0)); r = RS.get(k) or {}
        if not w or fav is None: return
        if fav: ev = (f"with it: {r.get('on', 0):+.2f}% a trade, {r.get('on_win', 0)}% won  ·  without: {r.get('off', 0):+.2f}%, {r.get('off_win', 0)}% won"
                      f"  ·  2024-26 {r.get('on24', 0):+.2f}% vs {r.get('off24', 0):+.2f}%")
        else: ev = (f"when against: {r.get('off', 0):+.2f}% a trade, {r.get('off_win', 0)}% won  ·  when for: {r.get('on', 0):+.2f}%, {r.get('on_win', 0)}% won"
                    f"  ·  2024-26 {r.get('off24', 0):+.2f}% vs {r.get('on24', 0):+.2f}%")
        sg = 1 if fav else -1
        out.append(dict(key=k, label=label, val=w * sg, state=state, ev=ev, d_all=sg * r.get('diff', 0), d_24=sg * r.get('diff24', 0)))
    if 'disp_low' in O:
        add('DISPLOW', 'Dispersion', bool(O['disp_low']), f"Dispersion across the screener's names is {'low' if O['disp_low'] else 'high'} ({O['disp']:.3f} vs a 1-year median of {O['disp_med']:.3f})")
    if O.get('hyief') is not None:
        add('HYIEF', 'Credit', O['hyief'] > 0, f"High yield has {'beaten' if O['hyief'] > 0 else 'lagged'} Treasuries by {abs(O['hyief']):.1f}% over the month (HYG vs IEF)")
    if O.get('growth_slow') is not None:
        add('GROWTHOK', 'Growth', not O['growth_slow'], f"Growth is {'steady' if not O['growth_slow'] else 'slowing'} (NY Fed weekly index {O.get('wei13', 0):+.2f} vs 13 weeks ago)")
    if O.get('bondw') is not None:
        add('BONDW', '10-year', bool(O['bondw']), f"The 10-year (IEF) is {'above' if O['bondw'] else 'under'} its weekly vector")
    if O.get('crtight') is not None:
        add('CRTIGHT', 'Baa spreads', bool(O['crtight']), f"Baa corporate spreads are {'tightening' if O['crtight'] else 'widening'} over 21 days ({O.get('baa21', 0):+.2f} pts)")
    if O.get('har_relief'):                                         # rare good state (about 1 day in 9); the normal state is 0, not a minus
        add('HARREL', 'Vol relief', True, f"Volatility relief: a HAR model expects Nasdaq volatility below its 22-day level ({O.get('har_ratio', 1):.2f}x), right after a spike")
    return out


def signal_reads(LS, r, O):
    S = _stats(); out = []; base = r.get('base') or r['ticker'].split(' ')[0]
    try:
        d = LS.spy_downtrend()
        if d and d.get('down'):
            a = S.get('aplus', {}); on, off = a.get('on24') or {}, a.get('off24') or {}
            o_, f_ = a.get('on') or {}, a.get('off') or {}
            out.append(dict(key='APLUS', label='A+', val=2, state=f"A+: flipped up while SPY is in a downtrend (daily vector bear, {d['s200']:+.1%} vs its 200-day)",
                            ev=f"A+ flips: {o_.get('mean', 0):+.2f}% a trade, {o_.get('win', 0)}% won  ·  others: {f_.get('mean', 0):+.2f}%, {f_.get('win', 0)}% won  ·  2024-26 {on.get('mean', 0):+.2f}% vs {off.get('mean', 0):+.2f}%",
                            d_all=o_.get('mean', 0) - f_.get('mean', 0), d_24=on.get('mean', 0) - off.get('mean', 0)))
    except Exception as e: print(f'  ! story A+: {str(e)[:60]}')
    P = (O or {}).get('peers') or {}
    sec = LS.sector_of(base) if hasattr(LS, 'sector_of') else 'Other'; c = (P.get('sectors') or {}).get(sec)
    if c and c[1] >= 6:
        me = (P.get('states') or {}).get(base); bull, n = c[0] - (me or 0), c[1] - (1 if me is not None else 0); sh = bull / n
        pk = S.get('peers') or {}; q1, q2 = pk.get('cuts', [.625, .774])
        if sh <= q1: v, st = 2, f"Leading its sector: only {sh:.0%} of {sec} names are above their daily vector"
        elif sh >= q2: v, st = -2, f"Crowded sector: {sh:.0%} of {sec} names are already above their daily vector"
        else: v, st = 0, f"{sh:.0%} of {sec} names are above their daily vector"
        L_, C_, L24, C24 = pk.get('leader') or {}, pk.get('crowded') or {}, pk.get('leader24') or {}, pk.get('crowded24') or {}
        if v >= 0: ev = (f"leaders (sector under {q1:.0%} bull): {L_.get('mean', 0):+.2f}% a trade, {L_.get('win', 0)}% won  ·  crowded (over {q2:.0%}): {C_.get('mean', 0):+.2f}%, {C_.get('win', 0)}% won"
                         f"  ·  2024-26 {L24.get('mean', 0):+.2f}% vs {C24.get('mean', 0):+.2f}%")
        else: ev = (f"crowded flips (sector over {q2:.0%} bull): {C_.get('mean', 0):+.2f}% a trade, {C_.get('win', 0)}% won  ·  leaders (under {q1:.0%}): {L_.get('mean', 0):+.2f}%, {L_.get('win', 0)}% won"
                    f"  ·  2024-26 {C24.get('mean', 0):+.2f}% vs {L24.get('mean', 0):+.2f}%")
        dd, d24 = L_.get('mean', 0) - C_.get('mean', 0), L24.get('mean', 0) - C24.get('mean', 0)
        out.append(dict(key='PEERS', label='Sector', val=v, state=st, share=sh, sector=sec, ev=ev, d_all=dd if v >= 0 else -dd, d_24=d24 if v >= 0 else -d24))
    return out


_FG = {}
def _fg_stats():
    if not _FG:
        try: _FG.update(json.load(open(os.path.join('live_data', 'flipgrade_stats.json'))))
        except Exception as e: print(f'  ! flip grade stats: {str(e)[:60]}')
    return _FG


def flip_grade(LS, r):
    """research 779: FLIP GRADE 0-4 = ATRP (15m ATR / close at the last RTH bar before the entry), flip-bar volume (vs the median of the prior 20 bars),
    the stock's own HAR ratio and its 22-day Yang-Zhang vol (both at the prior close), each scoring 1 on its favourable side of the 2019-21 median"""
    from vector_pine import run_state_machine
    X = _fg_stats(); H = r.get('H')
    if not X or H is None or not len(H): return None
    m = H.dt.dt.hour * 60 + H.dt.dt.minute; R_ = H[(m >= LS.RTH0) & (m < LS.RTH1) & (H.volume > 0)].drop_duplicates('dt').reset_index(drop=True)
    if len(R_) < 300: return None
    b = pd.Timestamp(r.get('bar') if r.get('bar') is not None else H.dt.iloc[-1]); bm = b.hour * 60 + b.minute
    e = b + pd.Timedelta('15min') if LS.RTH0 <= bm < LS.RTH1 else (b.normalize() + pd.Timedelta(minutes=LS.RTH0) if bm < LS.RTH0 else b.normalize() + pd.Timedelta(days=1, minutes=LS.RTH0))
    a15 = np.asarray(run_state_machine(R_[['open', 'high', 'low', 'close']].assign(datetime=R_.dt))[2], float)
    k = int(R_.dt.searchsorted(e)) - 1
    if k < 30 or not a15[k] > 0: return None
    c, v = R_.close.values, R_.volume.values.astype(float); med = np.median(v[k - 20:k])
    D = R_.groupby(R_.dt.dt.normalize()).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last')); D = D[D.index < e.normalize()]
    if len(D) < 40: return None
    hc = X['har_coef']; gk = (0.5 * np.log(D.high / D.low) ** 2 - (2 * np.log(2) - 1) * np.log(D.close / D.open) ** 2).clip(lower=1e-8)
    hf = np.exp(hc['const'] + hc['d1'] * np.log(np.sqrt(gk)) + hc['w5'] * np.log(np.sqrt(gk.rolling(5).mean())) + hc['m22'] * np.log(np.sqrt(gk.rolling(22).mean())))
    o_ = np.log(D.open / D.close.shift(1)); c_ = np.log(D.close / D.open); rs = np.log(D.high / D.close) * np.log(D.high / D.open) + np.log(D.low / D.close) * np.log(D.low / D.open); kk = 0.34 / (1.34 + 23 / 21)
    V = dict(ATRP15=a15[k] / c[k], RVOL15=(v[k] / med if med > 0 else np.nan), HARX=float((hf / np.sqrt(gk.rolling(22).mean())).iloc[-1]),
             YZ=float(np.sqrt((o_.rolling(22).var() + kk * c_.rolling(22).var() + (1 - kk) * rs.rolling(22).mean()) * 252).iloc[-1]))
    parts = []
    for f in X['parts']:
        sd = X['sides'][f]; x = V[f]
        ok = None if x != x else (x > sd['median'] if sd['fav'] == 'high' else x <= sd['median'])
        txt = {'ATRP15': f"ATRP {x:.2%}", 'RVOL15': f"flip volume {x:.1f}x", 'HARX': f"HAR {x:.2f}x ({'vol easing' if x <= 1 else 'vol rising'})", 'YZ': f"Yang-Zhang {x:.0%}"}[f]
        parts.append(dict(key=f, ok=ok, txt=txt))
    fg = int(sum(1 for p_ in parts if p_['ok'])) if all(p_['ok'] is not None for p_ in parts) else None
    return dict(fg=fg, parts=parts, vals=V)


def _turn(O, reads):
    """the most useful 'what would make it better' line"""
    for x in sorted([x for x in reads if x['val'] < 0], key=lambda z: z['val']):
        if x['key'] == 'BONDW' and O.get('ief_trig'): return f"the 10-year back above its weekly vector (an IEF weekly close above about {O['ief_trig']:.2f}) would swing that read from -2 to +2"
        if x['key'] == 'HYIEF': return "high yield outrunning Treasuries over the month would swing credit from -2 to +2"
        if x['key'] == 'DISPLOW' and O.get('disp_med'): return f"dispersion falling back under its 1-year median ({O['disp_med']:.3f}) would swing that read from -2 to +2"
        if x['key'] == 'GROWTHOK': return "the NY Fed weekly economic index turning up against 13 weeks ago would swing growth from -2 to +2"
    if not O.get('vixcalm') and O.get('vix20'): return f"the VIX back at or under its 20-day average ({O['vix20']:.1f}) would lift the grade by one"
    return None


def _grade_stats(g, recent=False):
    G = (_stats().get('grades') or {}).get(str(g)) or {}; return G.get('r24' if recent else 'all') or {}


def _tone(g, net):
    return 'Weak backdrop' if (g <= 1 or net <= -4) else 'Strong backdrop' if (g >= 2 and net >= 4) else 'Mixed backdrop'


# ================================================================ the parts (one structure, drawn as notes or written as text)
def signal_parts(LS, r, rank=None, O=None):
    O = O or day(LS); S = _stats(); now = LS.now_et()
    tk = r['ticker']; base = r.get('base') or tk.split(' ')[0]; tf = '1h' if r.get('h1') else '15m'
    last, stop = float(r['last']), r.get('stop'); risk = (last - stop) / last if stop is not None and stop == stop else None
    pre = now.hour * 60 + now.minute < LS.RTH0; ent = 'at the 09:30 open' if pre else 'at the next open'
    rk_ = f" · #{rank[0]} of {rank[1]} buys this bar" if rank and rank[1] > 1 else ''; stp = f" · stop {stop:.2f} (-{risk:.1%})" if risk is not None else ''
    P = dict(kind='signal', accent='buy', title=f'BUY {tk}', when=f"{now:%a %b %-d %H:%M} ET", sub=f"Entry {ent} ~{last:.2f}{stp}{rk_}",
             line=f"\U0001f7e2 **BUY {tk}** · {tf} vector flip · entry {ent} (~{last:.2f}){stp}{rk_}")
    if not O or not O.get('ok'):
        P.update(ok=False); return P
    reads = day_reads(O) + signal_reads(LS, r, O); g = int(O['grade']); net = sum(x['val'] for x in reads)
    pros = sorted([x for x in reads if x['val'] > 0], key=lambda x: -x['val']); cons = sorted([x for x in reads if x['val'] < 0], key=lambda x: x['val'])
    flags = ['A+' if x['key'] == 'APLUS' else 'Sector leader' if x['val'] > 0 else 'Crowded sector' for x in reads if x['key'] in ('APLUS', 'PEERS') and x['val'] != 0]
    gs, g24 = _grade_stats(g), _grade_stats(g, True); story, rk, gd = [], [], []
    gb = '0-1' if g <= 1 else '2' if g == 2 else '3-4'; FX = _fg_stats()
    if gs: story.append(f"Book trades at market grade {g} averaged {_pp(gs['mean'])} ({gs['win']}% won, n {gs['n']:,})" + (f", {_pp(g24['mean'])} in 2024-26." if g24 else '.'))
    sk, sg = (S.get('stocks') or {}).get(base), (FX.get('stock_grade') or {}).get(f"{base}|{gb}")
    if sg and sg.get('n', 0) >= 10:
        story.append(f"{base}'s own flips at market grade {gb}: {sg['won']} of {sg['n']} won ({sg['won'] / sg['n']:.0%}), avg {_pp(sg['mean'])}" + (f", best tenth {_pp(sg['best10'])}" if sg.get('best10') is not None else '')
                     + (f"; all its book trades since 2019 {_pp(sk['mean'])} avg, {sk['win']}% won (n {sk['n']})." if sk and sk.get('n', 0) >= 10 else '.'))
    elif sk and sk.get('n'):
        story.append(f"{base}'s own flips in the book since 2019: {sk['n']} trades, {_pp(sk['mean'])} avg, {sk['win']}% won." if sk['n'] >= 10 else f"{base} has only {sk['n']} past trades in the book, too few to lean on.")
    fgr = None
    try:                                                                         # 779: the flip grade and its record at this market grade
        fgr = flip_grade(LS, r)
        if fgr and fgr['fg'] is not None:
            c_ = (FX.get('cross') or {}).get(f"{gb}|{fgr['fg']}") or {}; f_ = (FX.get('fg') or {}).get(str(fgr['fg'])) or {}
            story.append(f"Flip grade {fgr['fg']}/4: " + ', '.join(p_['txt'] + (' (+)' if p_['ok'] else ' (-)') for p_ in fgr['parts']) + '.'
                         + (f" Flips at market grade {gb} and flip grade {fgr['fg']}: {c_['won']} of {c_['n']} won ({c_['won'] / c_['n']:.0%}), avg {_pp(c_['mean'])}." if c_.get('n') else '')
                         + (f" All flip grade {fgr['fg']} flips: {_pp(f_['mean'])} avg, 2024-26 {_pp(f_['mean24'])}." if f_.get('n') else ''))
    except Exception as ex: print(f'  ! story flip grade: {str(ex)[:60]}')
    pe = next((x for x in reads if x['key'] == 'PEERS'), None); ss = (S.get('sectors') or {}).get(pe['sector']) if pe else None
    if ss and ss.get('n', 0) >= 100 and ss.get('grade', 0) < 0: story.append(f"Caution: in {pe['sector']} the grade has run backwards (grade 2-4 trades did {ss['grade']:+.2f} pts worse than 0-1, n {ss['n']}).")
    if pe and pe['val'] == 0: story.append(pe['state'] + ' (neither leading nor crowded).')
    if gs: rk.append(f"{100 - gs['win']}% of grade-{g} trades lost; the average loser was {_pp(gs['avg_loss'])}" + (f" and this stop is {risk:.1%} away." if risk is not None else '.'))
    try:
        evs = [e for e in LS.earn_events(base) if not e[2] and e[0] > now and (e[0] - now).days <= 14]
        if evs:
            e = min(evs, key=lambda z: z[0]); s = f"Earnings {e[0]:%a %b %-d} {'after the close' if e[1] else 'before the open'} ({np.busday_count(now.date(), e[0].date())} trading days)"
            ef = os.path.join('live_data', 'event_stats.json'); ES = json.load(open(ef)) if os.path.exists(ef) else {}
            gb = '0-1' if g <= 1 else '2' if g == 2 else '3-4'; c = ES.get(f"EARN|bull15|g{gb}|mtf1") or {}
            if c.get('n'): s += f": into earnings, names above their 15m vector at grade {gb} were stopped at the first bar {c['stop_open'] * 100:.0f}% of the time and averaged {_pp((c.get('hold') or 0) * 100)} held to the vector exit (n {c['n']})"
            rk.append(s + '.')
    except Exception as ex: print(f'  ! story earnings: {str(ex)[:60]}')
    if gs: gd.append(f"Winners at grade {g} averaged {_pp(gs['avg_win'])} and the best tenth {_pp(gs['best10'])}" + (f"; A+ flips' best tenth {_pp(((S.get('aplus') or {}).get('on') or {}).get('best10', 0))}." if 'A+' in flags else '.'))
    t = _turn(O, reads)
    if t: gd.append(f"What would make it better: {t}.")
    fgv = (fgr or {}).get('fg'); fgs = ' '.join(('ATRP', 'VOL', 'HAR', 'YZ')[i] + ('+' if q_['ok'] else '-') for i, q_ in enumerate((fgr or {}).get('parts') or [])) if fgr else ''
    P.update(tk=tk, tag=f"BUY · {tf} vector flip",
             kpi1=[('MARKET GRADE', f'{g}/4', _gcol(g), {0: 'weakest backdrop', 1: 'weak backdrop', 2: 'normal backdrop', 3: 'good backdrop', 4: 'best backdrop'}[g]),
                   ('FLIP GRADE', f'{fgv}/4' if fgv is not None else 'n/a', _gcol(fgv), fgs),
                   ('READS NET', f'{net:+d}', GOOD if net > 0 else BAD if net < 0 else AMBER, f"{sum(x['val'] for x in pros):+d} for / {sum(x['val'] for x in cons):+d} against"),
                   ('ENTRY / STOP', f'{last:.2f}', TXT, f"stop {stop:.2f} ({-risk:.1%})" if risk is not None else '')],
             kpi2=[('STOP DISTANCE', f'{-risk:.1%}' if risk is not None else 'n/a', BAD, 'to the vector stop'),
                   ('LOSS RATE', f"{100 - gs['win']}%" if gs else 'n/a', BAD, f'grade-{g} trades'),
                   ('AVG LOSER', _pp(gs['avg_loss']) if gs else 'n/a', BAD, f'grade {g}'),
                   ('BEST TENTH', _pp(gs['best10']) if gs else 'n/a', GOOD, f"avg winner {_pp(gs['avg_win'])}" if gs else '')])
    P.update(ok=True, fg=fgv, grade=g, net=net, plus=sum(x['val'] for x in pros), minus=sum(x['val'] for x in cons), flags=flags, pros=pros, cons=cons, story=story, risk=rk, good=gd,
             bottom=f"{_tone(g, net)}, with {len(pros)} reads for and {len(cons)} against. The book takes every signal at the same size; this is the context for picking by hand.")
    return P


def day_parts(O):
    if not O or not O.get('ok'): return None
    reads = day_reads(O); g = int(O['grade']); net = sum(x['val'] for x in reads)
    pros = sorted([x for x in reads if x['val'] > 0], key=lambda x: -x['val']); cons = sorted([x for x in reads if x['val'] < 0], key=lambda x: x['val'])
    gs, g24 = _grade_stats(g), _grade_stats(g, True); key = O.get('key')
    story = ([f"Book trades at grade {g} averaged {_pp(gs['mean'])} ({gs['win']}% won, n {gs['n']:,})" + (f" and {_pp(g24['mean'])} in 2024-26." if g24 else '.')] if gs else [])
    story.append("Each signal adds two more reads: A+ (flipping up while SPY is in a downtrend) and whether the stock leads its sector or flips into a crowded one.")
    rk = ([f"{100 - gs['win']}% of grade-{g} trades lost, the average loser {_pp(gs['avg_loss'])}."] if gs else [])
    if O.get('both'): rk.append('The high-prob warning is on: growth slowing and energy-led inflation risk together.')
    gd = ([f"Winners at grade {g} averaged {_pp(gs['avg_win'])} and the best tenth {_pp(gs['best10'])}; the book's edge is in those few big winners."] if gs else [])
    t = _turn(O, reads)
    if t: gd.append(f"What would make it better: {t}.")
    kp = sum(x['val'] for x in pros); km = sum(x['val'] for x in cons)
    return dict(kind='market', accent='market', ok=True, title='Market read', tk='Market read', tag='LARGE-CAP BACKDROP', line='', grade=g, net=net,
                kpi1=[('MARKET GRADE', f'{g}/4', _gcol(g), 'SPY vector, VIX, growth, inflation'), ('READS NET', f'{net:+d}', GOOD if net > 0 else BAD if net < 0 else AMBER, 'scored -2..+2 each'),
                      ('FOR', f'{kp:+d}', GOOD, f'{len(pros)} reads'), ('AGAINST', f'{km:+d}', BAD, f'{len(cons)} reads')],
                kpi2=[('LOSS RATE', f"{100 - gs['win']}%" if gs else 'n/a', BAD, f'grade-{g} trades'), ('AVG LOSER', _pp(gs['avg_loss']) if gs else 'n/a', BAD, f'grade {g}'),
                      ('AVG WINNER', _pp(gs['avg_win']) if gs else 'n/a', GOOD, f'grade {g}'), ('BEST TENTH', _pp(gs['best10']) if gs else 'n/a', GOOD, 'where the edge is')],
                when=(f"{pd.Timestamp(key):%a %b %-d} close" if key else 'last close'), sub=f"The large-cap book's backdrop · conditions grade {g}/4",
                plus=sum(x['val'] for x in pros), minus=sum(x['val'] for x in cons), flags=[], pros=pros, cons=cons, story=story, risk=rk, good=gd,
                bottom=f"{_tone(g, net)} for the large-cap book, with {len(pros)} reads for and {len(cons)} against. Every signal is still taken at the same size.")


def headline_text(P):
    fg = f" · Flip grade {P['fg']}/4" if P.get('fg') is not None else ''
    return f"Market grade {P['grade']}/4{fg} · reads net {P['net']:+d} ({P['plus']:+d} for, {P['minus']:+d} against)"


def text_from(P):
    """Discord text fallback when the notes cannot be drawn"""
    if not P or not P.get('ok'): return '**Headline:** conditions read not ready yet (it rebuilds after each close); the trade is taken as usual.'
    rd = lambda L: '; '.join(f"{x['state']} ({x['val']:+d}, {x.get('d_all', 0):+.2f} pts a trade)" for x in L)
    L = [f"**Headline:** {headline_text(P)}" + (' · ' + ' · '.join(P['flags']) if P['flags'] else ''),
         '**Story:** ' + ((f"For it: {rd(P['pros'])}. " if P['pros'] else '') + ' '.join(P['story'])),
         '**Risk:** ' + ((f"Against it: {rd(P['cons'])}. " if P['cons'] else 'No scored read is against it. ') + ' '.join(P['risk'])),
         ('**Good end:** ' + ' '.join(P['good'])) if P['good'] else None, f"**Bottom line:** {P['bottom']}"]
    return '\n'.join(x for x in L if x)[:1990]


def signal_text(LS, r, rank=None, O=None, split=False):
    P = signal_parts(LS, r, rank, O); body = text_from(P)
    return (P['line'], body) if split else P['line'] + '\n' + body


def day_paras(O):
    P = day_parts(O)
    if not P: return []
    rd = lambda L: ' '.join(f"{x['state']} ({x['val']:+d}; {x['ev']})." for x in L)
    return [f"Headline: {headline_text(P)}. Each read is scored -2 to +2 from the research: 2 for the reads that were strongest in recent out-of-sample years, 1 for weaker ones, "
            "0 for reads with no edge lately; a read on its bad side counts against.",
            'Story: ' + (rd(P['pros']) if P['pros'] else 'No scored read is supporting the book today.') + ' ' + ' '.join(P['story']),
            'Risk: ' + (rd(P['cons']) if P['cons'] else 'No scored read is against the book today.') + ' ' + ' '.join(P['risk']),
            'Good end: ' + ' '.join(P['good']), 'Bottom line: ' + P['bottom']]


# ================================================================ the note pictures (PIL; DejaVu fonts ship with matplotlib, so Render draws the same)
BG, CARD, BORDER, TILE, TXT, BODY, MUTED, DIV = '#070b13', '#0d1320', '#1c2638', '#121a29', '#e8ecf3', '#c4cbd7', '#7f8a9c', '#1d2738'
GOOD, BAD, AMBER, BLUE = '#36c08a', '#e5604f', '#e0b04a', '#5b8def'
def _gcol(g, top=4):
    if g is None: return MUTED
    return GOOD if g >= 3 else AMBER if g == 2 else BAD

_F = {}
def _font(size, bold=False, serif=False):
    k = (size, bold, serif)
    if k not in _F:
        from PIL import ImageFont
        from matplotlib import font_manager as fm
        _F[k] = ImageFont.truetype(fm.findfont(fm.FontProperties(family='DejaVu Serif' if serif else 'DejaVu Sans', weight='bold' if bold else 'normal')), size)
    return _F[k]


def _wrap(text, font, width):
    lines, cur = [], ''
    for w in text.split():
        t = (cur + ' ' + w).strip()
        if font.getlength(t) <= width or not cur: cur = t
        else: lines.append(cur); cur = w
    return lines + ([cur] if cur else [])


def _mix(c1, c2, a):
    h = lambda c: [int(c[i:i + 2], 16) for i in (1, 3, 5)]
    return '#' + ''.join(f'{int(x * (1 - a) + y * a):02x}' for x, y in zip(h(c1), h(c2)))


def _note(P, idx, path):
    from PIL import Image, ImageDraw
    Wd, M, PAD = 1200, 28, 52; x0 = M + PAD; xr = Wd - M - PAD; tw = xr - x0
    acc = GOOD if P.get('accent') == 'buy' else AMBER
    ops = []; y = M + 40
    lab = ('VALIANT · SIGNAL NOTE' if P['kind'] == 'signal' else 'VALIANT · MARKET READ') + f"  {idx}/2  ·  " + ('THE SETUP' if idx == 1 else 'RISK AND GOOD END')
    ops.append(('label', y, lab)); ops.append(('when', y, P.get('when', ''))); y += 40
    ops.append(('title', y, (P.get('tk') or P['title'], P.get('tag', '')))); y += 70
    sub = P['sub'] if P['kind'] == 'signal' else f"As of the {P.get('when', 'last close')}"
    for ln in _wrap(sub, _font(18), tw): ops.append(('sub', y, ln)); y += 28
    y += 18; ops.append(('div', y, None)); y += 26
    K = P.get('kpi1' if idx == 1 else 'kpi2') if P.get('ok') else None
    if K: ops.append(('kpis', y, K)); y += 116
    if idx == 1 and P.get('flags'): ops.append(('pills', y, P['flags'])); y += 48
    def section(name, color):
        nonlocal y
        y += 10; ops.append(('sec', y, (name, color))); y += 40
    def para(text, size=19, color=BODY, bold=False, indent=0, lh=31):
        nonlocal y
        for ln in _wrap(text, _font(size, bold), tw - indent): ops.append(('text', y, (ln, size, bold, color, indent))); y += lh
        y += 8
    def row(x):
        nonlocal y
        ops.append(('badge', y, x['val'])); ops.append(('diff', y, (x.get('d_all'), x.get('d_24')))); y0 = y
        for ln in _wrap(x['state'], _font(19), tw - 66 - 190): ops.append(('text', y, (ln, 19, False, TXT, 66))); y += 29
        for ln in _wrap(x['ev'], _font(15), tw - 66 - 190): ops.append(('text', y + 1, (ln, 15, False, MUTED, 66))); y += 23
        y = max(y, y0 + 66) + 12; ops.append(('rowdiv', y - 8, None))
    if not P.get('ok'):
        section('HEADLINE', acc); para('The conditions read is not ready yet (it rebuilds at the first scan after each close). The trade is taken as usual.')
    elif idx == 1:
        section('FOR IT', GOOD)
        if P['pros']:
            for x in P['pros']: row(x)
        else: para('No scored read supports it today.', color=MUTED)
        section('STORY', BLUE)
        for t in P['story']: para(t)
    else:
        section('AGAINST IT', BAD)
        if P['cons']:
            for x in P['cons']: row(x)
        else: para('No scored read is against it today.', color=MUTED)
        section('RISK', BAD)
        for t in P['risk']: para(t)
        if P['good']:
            section('GOOD END', GOOD)
            for t in P['good']: para(t)
        y += 8; bl = _wrap(P['bottom'], _font(19, True), tw - 48)
        ops.append(('callout', y, len(bl))); y += 46
        for ln in bl: ops.append(('text', y, (ln, 19, True, TXT, 28))); y += 30
        y += 22
    y += 18; ops.append(('div', y, None)); y += 18
    foot = _wrap('Context only: the book takes every signal at the same size. Read scores -2..+2 from research 776 / 777. Market grade = SPY vector, VIX, growth, inflation; '
                 'flip grade = ATRP, flip-bar volume, HAR, Yang-Zhang (research 779).', _font(13), tw)
    ops.append(('foot', y, foot)); y += 19 * len(foot) + 12
    H = y + M + 16
    im = Image.new('RGB', (Wd, H), BG); d = ImageDraw.Draw(im)
    d.rounded_rectangle([M, M, Wd - M, H - M], 16, fill=CARD, outline=BORDER, width=1)
    d.rounded_rectangle([M, M, Wd - M, M + 6], 3, fill=acc)
    for k, yy, p in ops:
        if k == 'label': d.text((x0, yy), p, font=_font(13, True), fill=MUTED)
        elif k == 'when': d.text((xr, yy), p, font=_font(13), fill=MUTED, anchor='ra')
        elif k == 'title':
            d.text((x0, yy), p[0], font=_font(52, True, True), fill=TXT); w = _font(52, True, True).getlength(p[0])
            if p[1]:
                f = _font(15, True); pw = f.getlength(p[1]) + 30; px = x0 + w + 22
                d.rounded_rectangle([px, yy + 18, px + pw, yy + 50], 16, fill=_mix(CARD, acc, .18), outline=_mix(CARD, acc, .55), width=1)
                d.text((px + pw / 2, yy + 34), p[1], font=f, fill=acc, anchor='mm')
        elif k == 'sub': d.text((x0, yy), p, font=_font(18), fill=MUTED)
        elif k == 'div': d.line([x0, yy, xr, yy], fill=DIV, width=1)
        elif k == 'rowdiv': d.line([x0 + 66, yy, xr, yy], fill=_mix(CARD, DIV, .7), width=1)
        elif k == 'kpis':
            n = len(p); gap = 14; w = (tw - gap * (n - 1)) / n
            for i, (lb, val, col, sb) in enumerate(p):
                xx = x0 + i * (w + gap); d.rounded_rectangle([xx, yy, xx + w, yy + 98], 10, fill=TILE, outline=BORDER, width=1)
                d.text((xx + 18, yy + 14), lb, font=_font(12, True), fill=MUTED); d.text((xx + 18, yy + 34), val, font=_font(30, True), fill=col)
                if sb: d.text((xx + 18, yy + 74), sb if _font(13).getlength(sb) < w - 30 else sb[:int(len(sb) * (w - 40) / _font(13).getlength(sb))] + '...', font=_font(13), fill=MUTED)
        elif k == 'pills':
            xx = x0
            for f_ in p:
                col = BAD if f_ == 'Crowded sector' else acc; f = _font(15, True); pw = f.getlength(f_) + 30
                d.rounded_rectangle([xx, yy, xx + pw, yy + 32], 16, fill=_mix(CARD, col, .16), outline=_mix(CARD, col, .6), width=1)
                d.text((xx + pw / 2, yy + 16), f_, font=f, fill=col, anchor='mm'); xx += pw + 10
        elif k == 'sec':
            f = _font(14, True); d.text((x0, yy), p[0], font=f, fill=p[1]); lx = x0 + f.getlength(p[0]) + 16
            d.line([lx, yy + 9, xr, yy + 9], fill=DIV, width=1)
        elif k == 'badge':
            c = GOOD if p > 0 else BAD; d.rounded_rectangle([x0, yy + 2, x0 + 48, yy + 28], 6, fill=_mix(CARD, c, .22), outline=c, width=1)
            d.text((x0 + 24, yy + 15), f'{p:+d}', font=_font(15, True), fill=c, anchor='mm')
        elif k == 'text': d.text((x0 + p[4], yy), p[0], font=_font(p[1], p[2]), fill=p[3])
        elif k == 'diff' and p[0] is not None:
            c = GOOD if p[0] > 0 else BAD
            d.text((xr, yy - 2), f"{p[0]:+.2f}", font=_font(24, True), fill=c, anchor='ra')
            d.text((xr, yy + 28), 'pts a trade since 2019', font=_font(12), fill=MUTED, anchor='ra')
            if p[1] is not None: d.text((xr, yy + 45), f"{p[1]:+.2f} in 2024-26", font=_font(12, True), fill=_mix(c, MUTED, .35), anchor='ra')
        elif k == 'callout':
            hh = 46 + p * 30 + 10; d.rounded_rectangle([x0, yy, xr, yy + hh], 10, fill=TILE, outline=BORDER, width=1); d.rectangle([x0, yy, x0 + 5, yy + hh], fill=acc)
            d.text((x0 + 28, yy + 16), 'BOTTOM LINE', font=_font(13, True), fill=acc)
        elif k == 'foot':
            for i, ln in enumerate(p): d.text((x0, yy + i * 19), ln, font=_font(13), fill=MUTED)
    im.save(path); return path


def notes(P, prefix):
    """-> [note 1 png, note 2 png] (one note when the read is not ready)"""
    if not P: return []
    out = [_note(P, 1, f'{prefix}_note1.png')]
    if P.get('ok'): out.append(_note(P, 2, f'{prefix}_note2.png'))
    return out
