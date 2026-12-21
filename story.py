"""Dec 17 2026 (Rey): every large-cap BUY posts the EMA chart, then two note pictures with FLIP information only (the flip grade and its parts,
A+, sector leader / crowded, the stock's own record, stop and earnings). The morning MARKET READ carries the market side in three notes:
1 the setup (market grade, macro regime and what this mix did, how each book does in this regime, the reads for it), 2 risk and good end
(the reads against it with their cost per trade), 3 news and events in our universe (macro calendar from FRED, earnings, 8-K filings, headlines).

Reads are scored -2..+2 from the research (776 / 777 market reads, 779 flip parts): a read on its good side counts +w, on its bad side -w, and every
row shows what it has meant per trade (both sides' average and win rate, since 2019 and 2024-26). The flip grade (0-5) and the market grade (0-4)
stay the headlines. Display only - nothing here changes what the book buys.
Dec 20 2026 (Rey): the flip grade is 0-5 - Gann swing up (close above the last 2-day swing top, prior close; research 812 / 812b) is the 5th part.
The market read carries a breadth score: share of S&P 500 names above their daily vector, and what the sector spread has meant for SPY's next month (research 814 / 814b)."""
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
def gann_up(h, l, c):
    """Gann 2-day swing chart (research lib808): 1 if the swing trend is up at the last bar (a close above the last swing top, not yet a close
    under the last swing bottom), else 0. Needs daily high / low / close arrays (oldest first)."""
    h, l, c = np.asarray(h, float), np.asarray(l, float), np.asarray(c, float); n = len(c)
    if n < 10: return None
    top = np.full(n, np.nan); bot = np.full(n, np.nan); d = 1; hh = ll = 0; ext_h, ext_l = h[0], l[0]; lt = lb = np.nan
    for i in range(1, n):
        if not (h[i] <= h[i - 1] and l[i] >= l[i - 1]):
            hh = hh + 1 if h[i] > h[i - 1] else 0; ll = ll + 1 if l[i] < l[i - 1] else 0
        if d == 1:
            if h[i] > ext_h: ext_h = h[i]
            if ll >= 2: lt = ext_h; d = -1; ext_l = l[i]; hh = 0
        else:
            if l[i] < ext_l: ext_l = l[i]
            if hh >= 2: lb = ext_l; d = 1; ext_h = h[i]; ll = 0
        top[i], bot[i] = lt, lb
    up = False
    for i in range(2, n):
        if not up and top[i - 1] == top[i - 1] and c[i] > top[i - 1]: up = True
        elif up and bot[i - 1] == bot[i - 1] and c[i] < bot[i - 1]: up = False
    return int(up)


def sector_peers(LS):
    """daily vector state (bull = 1) of every S&P 500 name at the last completed close, and per-sector counts"""
    import market_news as MN
    S = json.load(open('sp500_sectors.json')); sym = {t: t.replace('.', '-') for t in S}
    now = LS.now_et(); states = {}; st5 = {}; gann = {}; tks = sorted(S); last = None
    for i in range(0, len(tks), 120):
        ch = tks[i:i + 120]
        try: Z = MN._yf([sym[t] for t in ch], '2y')
        except Exception as e: print(f'  ! peers download: {str(e)[:60]}'); continue
        for t in ch:
            z = Z.get(sym[t])
            if z is None or len(z) < 150: continue
            z = z[z.index < now.normalize()] if now.hour < 16 else z
            D = pd.DataFrame({'dt': z.index, 'open': z['Open'].values, 'high': z['High'].values, 'low': z['Low'].values, 'close': z['Close'].values}).dropna()
            if len(D): last = max(last, D.dt.iloc[-1]) if last is not None else D.dt.iloc[-1]
            try: rg = LS.vec(D).reg; states[t] = int(rg.iloc[-1] == 1); st5[t] = int(rg.iloc[-6] == 1)
            except Exception: pass
            try:
                gu = gann_up(D.high.values, D.low.values, D.close.values)
                if gu is not None: gann[t] = gu
            except Exception: pass
    secs = {}
    for t, v in states.items(): secs.setdefault(S[t], [0, 0]); secs[S[t]][0] += v; secs[S[t]][1] += 1
    return dict(states=states, sectors=secs, n=len(states), states5=st5, gann=gann, asof=f"{pd.Timestamp(last):%Y-%m-%d}" if last is not None else None)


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
    """research 779: FLIP GRADE = ATRP (15m ATR / close at the last RTH bar before the entry), flip-bar volume (vs the median of the prior 20 bars),
    the stock's own HAR ratio and its 22-day Yang-Zhang vol (both at the prior close), each scoring 1 on its favourable side of the 2019-21 median;
    Dec 20 2026 (812 / 812b, Rey): + GANN = the stock's Gann 2-day swing trend is up at the prior close (Yahoo daily bars, as in the research) -> 0-5"""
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
    if 'GANN' in X['parts']: V['GANN'] = _gann_prior(LS, r, e, D)
    parts = []
    for f in X['parts']:
        sd = X['sides'][f]; x = V[f]
        ok = None if x != x else (x > sd['median'] if sd['fav'] == 'high' else x <= sd['median'])
        txt = {'ATRP15': f"ATRP {x:.2%}", 'RVOL15': f"flip volume {x:.1f}x", 'HARX': f"HAR {x:.2f}x ({'vol easing' if x <= 1 else 'vol rising'})", 'YZ': f"Yang-Zhang {x:.0%}",
               'GANN': f"Gann swing {'up' if x == 1 else 'down'}"}[f] if x == x else f"{f} n/a"
        parts.append(dict(key=f, ok=ok, txt=txt))
    fg = int(sum(1 for p_ in parts if p_['ok'])) if all(p_['ok'] is not None for p_ in parts) else None
    return dict(fg=fg, parts=parts, vals=V, top=len(parts))


_GN = {}
def _gann_prior(LS, r, e, D):
    """Gann swing state at the close before the entry `e`. Same-session S&P names come from the day cache (Yahoo daily, built each morning);
    otherwise one Yahoo daily pull per name per day; last resort the daily bars rebuilt from the 15m RTH bars (agree ~87% of days with Yahoo daily)."""
    base = r.get('base') or r['ticker'].split(' ')[0]; ed = pd.Timestamp(e).normalize()
    try:
        c = day(LS, 0) or {}; pk = c.get('peers') or {}
        if base in (pk.get('gann') or {}) and pk.get('asof') and pd.Timestamp(pk['asof']) == pd.bdate_range(end=ed - pd.Timedelta(days=1), periods=1)[0]:
            return float(pk['gann'][base])
    except Exception as ex: print(f'  ! gann cache {base}: {str(ex)[:60]}')
    k = f"{base}|{ed:%Y-%m-%d}"
    if k not in _GN:
        v = None
        try:
            import market_news as MN
            z = MN._yf([base.replace('.', '-')], '1y').get(base.replace('.', '-'))
            if z is not None:
                z = z[z.index < ed].dropna(subset=['High', 'Low', 'Close'])
                if len(z) >= 60: v = gann_up(z.High.values, z.Low.values, z.Close.values)
        except Exception as ex: print(f'  ! gann daily {base}: {str(ex)[:60]}')
        if v is not None: _GN[k] = float(v)
        elif D is not None and len(D) >= 60: return float(gann_up(D.high.values, D.low.values, D.close.values))      # not cached: Yahoo is retried next time
        else: return np.nan
    return _GN[k]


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


# ================================================================ trade note: flip information only
_OV = {}
def _ovl():
    if not _OV:
        try: _OV.update(json.load(open(os.path.join('live_data', 'overlay_stats.json'))))
        except Exception as e: print(f'  ! overlay stats: {str(e)[:60]}')
    return _OV


def flip_reads(fgr):
    """the four flip-grade parts as +1 / -1 rows with what each side has meant per trade (book trades, research 779)"""
    X = _fg_stats(); PS = X.get('part_stats') or {}; out = []
    for p_ in (fgr or {}).get('parts') or []:
        if p_['ok'] is None: continue
        k = p_['key']; sd = X['sides'][k]; x = fgr['vals'][k]; md = sd['median']; s_ = PS.get(k) or {}
        on, off, on24, off24 = (s_.get(z) or {} for z in ('on', 'off', 'on24', 'off24'))
        state = {'ATRP15': f"ATRP {x:.2%} at the flip bar (median {md:.2%}; higher has been better)",
                 'RVOL15': f"Flip-bar volume {x:.1f}x the prior 20 bars (median {md:.1f}x; higher has been better)",
                 'HARX': f"HAR {x:.2f}x: volatility expected to {'ease' if x <= 1 else 'rise'} (under {md:.2f}x has been better)",
                 'YZ': f"Yang-Zhang volatility {x:.0%} over 22 days (median {md:.0%}; higher has been better)",
                 'GANN': f"Gann swing trend {'up: closed above its last 2-day swing top' if x == 1 else 'down: no close above its last 2-day swing top since its last swing low broke'} (up has been better)"}[k]
        if p_['ok']: ev = (f"with it: {on.get('mean', 0):+.2f}% a trade, {on.get('win', 0)}% won  ·  without: {off.get('mean', 0):+.2f}%, {off.get('win', 0)}% won"
                           f"  ·  2024-26 {on24.get('mean', 0):+.2f}% vs {off24.get('mean', 0):+.2f}%")
        else: ev = (f"when against: {off.get('mean', 0):+.2f}% a trade, {off.get('win', 0)}% won  ·  when for: {on.get('mean', 0):+.2f}%, {on.get('win', 0)}% won"
                    f"  ·  2024-26 {off24.get('mean', 0):+.2f}% vs {on24.get('mean', 0):+.2f}%")
        d, d24 = on.get('mean', 0) - off.get('mean', 0), on24.get('mean', 0) - off24.get('mean', 0); sg = 1 if p_['ok'] else -1
        out.append(dict(key=k, label=k, val=sg, state=state, ev=ev, d_all=sg * d, d_24=sg * d24))
    return out


def _tone_flip(fg, net, top=4):
    if top >= 5: return 'Strong flip' if (fg >= 4 and net >= 2) else 'Weak flip' if (fg <= 2 or net <= -2) else 'Mixed flip'     # 0-5: 4-5 carried it (812b; 0-3 traded alike)
    return 'Strong flip' if (fg >= 3 and net >= 2) else 'Weak flip' if (fg <= 1 or net <= -2) else 'Mixed flip'


def signal_parts(LS, r, rank=None, O=None):
    O = O or day(LS) or {}; X = _fg_stats(); S = _stats(); now = LS.now_et()
    tk = r['ticker']; base = r.get('base') or tk.split(' ')[0]; tf = '1h' if r.get('h1') else '15m'
    last, stop = float(r['last']), r.get('stop'); risk = (last - stop) / last if stop is not None and stop == stop else None
    pre = now.hour * 60 + now.minute < LS.RTH0; ent = 'at the 09:30 open' if pre else 'at the next open'
    rk_ = f" · #{rank[0]} of {rank[1]} buys this bar" if rank and rank[1] > 1 else ''; stp = f" · stop {stop:.2f} (-{risk:.1%})" if risk is not None else ''
    P = dict(kind='signal', accent='buy', tk=tk, title=f'BUY {tk}', tag=f"BUY · {tf} vector flip", when=f"{now:%a %b %-d %H:%M} ET", sub=f"Entry {ent} ~{last:.2f}{stp}{rk_}",
             line=f"\U0001f7e2 **BUY {tk}** · {tf} vector flip · entry {ent} (~{last:.2f}){stp}{rk_}")
    fgr = None
    try: fgr = flip_grade(LS, r)
    except Exception as ex: print(f'  ! story flip grade: {str(ex)[:60]}')
    if not fgr or fgr.get('fg') is None:
        P.update(ok=False); return P
    fg = fgr['fg']; top = fgr.get('top', 4); reads = flip_reads(fgr) + signal_reads(LS, r, O); net = sum(x['val'] for x in reads)
    pros = sorted([x for x in reads if x['val'] > 0], key=lambda x: -x['val']); cons = sorted([x for x in reads if x['val'] < 0], key=lambda x: x['val'])
    flags = ['A+' if x['key'] == 'APLUS' else 'Sector leader' if x['val'] > 0 else 'Crowded sector' for x in reads if x['key'] in ('APLUS', 'PEERS') and x['val'] != 0]
    FT = (X.get('fg_taken') or {}).get(str(fg)) or {}; ft, ft24 = FT.get('all') or {}, FT.get('r24') or {}
    sk, sa = (X.get('stock_fg') or {}).get(f"{base}|{fg}"), (X.get('stock_all') or {}).get(base)
    story, rk, gd = [], [], []
    if ft: story.append(f"Book trades at flip grade {fg} averaged {_pp(ft['mean'])} ({ft['win']}% won, n {ft['n']:,})" + (f", {_pp(ft24['mean'])} in 2024-26." if ft24 else '.'))
    if sk and sk.get('n', 0) >= 10:
        story.append(f"{base}'s own flips at flip grade {fg}: {round(sk['win'] * sk['n'] / 100)} of {sk['n']} won ({sk['win']}%), avg {_pp(sk['mean'])}" + (f", best tenth {_pp(sk['best10'])}" if sk.get('best10') is not None else '')
                     + (f"; all its flips {_pp(sa['mean'])} avg, {sa['win']}% won (n {sa['n']})." if sa else '.'))
    elif sa: story.append(f"{base}'s flips since 2019: {sa['n']}, {_pp(sa['mean'])} avg, {sa['win']}% won" + (f"; only {sk['n']} at flip grade {fg}, too few to split." if sk else '.'))
    if ft: rk.append(f"{100 - ft['win']}% of flip-grade-{fg} trades lost; the average loser was {_pp(ft['avg_loss'])}" + (f" and this stop is {risk:.1%} away." if risk is not None else '.'))
    try:
        evs = [e for e in LS.earn_events(base) if not e[2] and e[0] > now and (e[0] - now).days <= 14]
        if evs:
            e = min(evs, key=lambda z: z[0]); ef = os.path.join('live_data', 'event_stats.json'); ES = json.load(open(ef)) if os.path.exists(ef) else {}; im = ES.get('EARN|implied') or {}
            rk.append(f"Earnings {e[0]:%a %b %-d} {'after the close' if e[1] else 'before the open'} ({np.busday_count(now.date(), e[0].date())} trading days): the stock can gap through the stop"
                      + (f"; stocks moved more than the options implied {im['beat'] * 100:.0f}% of the time." if im.get('n') else '.'))
    except Exception as ex: print(f'  ! story earnings: {str(ex)[:60]}')
    if ft: gd.append(f"Winners at flip grade {fg} averaged {_pp(ft['avg_win'])} and the best tenth {_pp(ft['best10'])}" + (f"; A+ flips' best tenth {_pp(((S.get('aplus') or {}).get('on') or {}).get('best10', 0))}." if 'A+' in flags else '.'))
    if sk and sk.get('best10') is not None and sk.get('n', 0) >= 10: gd.append(f"{base}'s best tenth at this flip grade: {_pp(sk['best10'])}.")
    summ = ' '.join({'ATRP15': 'ATRP', 'RVOL15': 'VOL', 'HARX': 'HAR', 'YZ': 'YZ', 'GANN': 'GANN'}.get(q_['key'], q_['key']) + ('+' if q_['ok'] else '-') for q_ in fgr['parts'])
    P.update(ok=True, fg=fg, top=top, net=net, plus=sum(x['val'] for x in pros), minus=sum(x['val'] for x in cons), flags=flags, pros=pros, cons=cons, story=story, risk=rk, good=gd,
             bottom=f"{_tone_flip(fg, net, top)}: flip grade {fg}/{top}, {len(pros)} flip reads for and {len(cons)} against. The book takes every signal at the same size; this is the context for picking by hand.",
             kpi1=[('FLIP GRADE', f'{fg}/{top}', _gcol(fg, top), summ),
                   ('FLIP READS NET', f'{net:+d}', GOOD if net > 0 else BAD if net < 0 else AMBER, f"{sum(x['val'] for x in pros):+d} for / {sum(x['val'] for x in cons):+d} against"),
                   (f'{base} FLIPS', _pp(sa['mean']) if sa else 'n/a', (GOOD if sa['mean'] > 0 else BAD) if sa else MUTED, f"{sa['win']}% won · {sa['n']} flips since 2019" if sa else ''),
                   ('ENTRY / STOP', f'{last:.2f}', TXT, f"stop {stop:.2f} ({-risk:.1%})" if risk is not None else '')],
             kpi2=[('STOP DISTANCE', f'{-risk:.1%}' if risk is not None else 'n/a', BAD, 'to the vector stop'),
                   ('LOSS RATE', f"{100 - ft['win']}%" if ft else 'n/a', BAD, f'flip grade {fg} trades'),
                   ('AVG LOSER', _pp(ft['avg_loss']) if ft else 'n/a', BAD, f'flip grade {fg}'),
                   ('BEST TENTH', _pp(ft['best10']) if ft else 'n/a', GOOD, f"avg winner {_pp(ft['avg_win'])}" if ft else '')])
    return P


# ================================================================ market read: grade, macro regime, books in this regime, news and events
REL = {10: ('CPI inflation', '08:30'), 50: ('Jobs report', '08:30'), 46: ('PPI', '08:30'), 9: ('Retail sales', '08:30'), 53: ('GDP', '08:30'),
       54: ('PCE inflation and spending', '08:30'), 192: ('JOLTS job openings', '10:00'), 180: ('Jobless claims', '08:30')}


def fomc_dates(live='live'):
    """FOMC decision days (the second day of each meeting) from the Fed's calendar page, cached a week (FRED's FOMC series is a daily data release, not the meetings)"""
    import re, requests
    f = os.path.join(live, 'fomc_dates.json')
    try:
        c = json.load(open(f))
        if time.time() - c.get('t', 0) < 7 * 86400 and c.get('dates'): return c['dates']
    except Exception: pass
    h = requests.get('https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm', headers={'User-Agent': 'Mozilla/5.0 (research)'}, timeout=30).text
    parts = re.split(r'<h4><a id="\d+">(\d{4}) FOMC Meetings</a></h4>', h); out = []
    for i in range(1, len(parts), 2):
        for mon, days in re.findall(r'fomc-meeting__month[^>]*><strong>([^<]+)</strong>.*?fomc-meeting__date[^>]*>([^<]+)<', parts[i + 1], re.S):
            if 'notation' in days.lower(): continue
            dd = re.findall(r'\d+', days)
            if dd:
                try: out.append(str(pd.Timestamp(f"{mon.split('/')[-1]} {dd[-1]} {parts[i]}").date()))
                except Exception: pass
    out = sorted(set(out))
    if out:
        try: json.dump(dict(t=time.time(), dates=out), open(f, 'w'))
        except Exception: pass
    return out


def macro_calendar(days=8, live='live'):
    """scheduled US macro releases for the next `days` days: FRED's release calendar (CPI, jobs, PPI, retail sales, GDP, PCE, JOLTS, claims) + FOMC decisions
    from the Fed's page; works without the Helious feed"""
    import requests, market_news as MN
    now = pd.Timestamp.now(tz='America/New_York').tz_localize(None).normalize(); end = now + pd.Timedelta(days=days)
    d = requests.get('https://api.stlouisfed.org/fred/releases/dates', timeout=30,
                     params=dict(api_key=MN._fred_key(), file_type='json', realtime_start=f'{now:%Y-%m-%d}', realtime_end=f'{end:%Y-%m-%d}',
                                 include_release_dates_with_no_data='true', limit=1000)).json()
    seen = sorted({(x['date'], int(x['release_id'])) for x in d.get('release_dates', []) if int(x['release_id']) in REL})
    out = [dict(date=dt, title=REL[i][0], time=REL[i][1]) for dt, i in seen]
    try: out += [dict(date=dt, title='FOMC decision', time='14:00') for dt in fomc_dates(live) if now <= pd.Timestamp(dt) <= end]
    except Exception as e: print(f'  ! fomc dates: {str(e)[:60]}')
    nowt = pd.Timestamp.now(tz='America/New_York').tz_localize(None)
    out = [z for z in out if pd.Timestamp(f"{z['date']} {z['time']}") >= nowt]                 # only what is still ahead
    return sorted(out, key=lambda z: (z['date'], z['time']))


def breadth(O=None):
    """Dec 20 2026 (Rey: just the score and what it means going forward): share of S&P 500 names above their daily vector (score 0-100, change on the week)
    and the sector spread (std of the 11 sector bull shares). Forward line = SPY's next 20 sessions in that spread tercile since 2016 (814b passed on the
    mean and the worst tenth; the drawdown odds failed 2018-21, so they are not shown)."""
    pk = (O or {}).get('peers')
    if not pk:                                                          # the Discord / site overlay has no peers: use the day cache (built each morning) if it is recent
        try:
            c = json.load(open(os.path.join('live', 'story_day.json'))) or {}; ref = pd.Timestamp((O or {}).get('key') or pd.Timestamp.now(tz='America/New_York').tz_localize(None).normalize())
            pk = c.get('peers') if abs((ref - pd.Timestamp(c.get('key', '2000-01-01'))).days) <= 4 else None
        except Exception: pk = None
    if not pk or not pk.get('states') or len(pk['states']) < 300: return None
    try: R = json.load(open(os.path.join('live_data', 'breadth_stats.json')))
    except Exception as e: print(f'  ! breadth stats: {str(e)[:60]}'); return None
    st = pk['states']; sc = round(100 * sum(st.values()) / len(st)); s5 = pk.get('states5') or {}
    ch = (sc - round(100 * sum(s5.values()) / len(s5))) if len(s5) >= 300 else None
    sh = [v[0] / v[1] for v in (pk.get('sectors') or {}).values() if v[1] >= 5]
    if len(sh) < 8: return None
    sd = float(np.std(sh, ddof=1)); q1, q2 = R['cuts']; lv = 'low' if sd <= q1 else 'high' if sd >= q2 else 'mid'
    F = R['fwd']; f = F[lv]; word = {'low': 'moving together', 'mid': 'mixed', 'high': 'split'}[lv]
    feel = {'low': 'a firmer month than usual', 'mid': 'an ordinary month', 'high': 'a softer month with a bigger downside tail'}[lv]
    score = (f"Breadth {sc}/100: {sc}% of S&P 500 names are above their daily vector" + (f" ({ch:+d} on the week)" if ch is not None else '') + f"; sectors are {word} (spread {sd:.2f}).")
    fwd = (f"Going forward: sectors this {word} have meant {feel} for SPY: {f['mean']:+.1f}% on average over the next 20 sessions, worst tenth {f['worst10']:+.1f}% "
           f"(together {F['low']['mean']:+.1f}% / {F['low']['worst10']:+.1f}%, split {F['high']['mean']:+.1f}% / {F['high']['worst10']:+.1f}%; since {R.get('since', 2016)}).")
    return dict(score=sc, chg=ch, sd=round(sd, 3), lvl=lv, word=word, text=score, fwd=fwd, asof=pk.get('asof'))


def day_parts(O, news=None, cal=None):
    if not O or not O.get('ok'): return None
    reads = day_reads(O); g = int(O['grade']); net = sum(x['val'] for x in reads); OS = _ovl()
    pros = sorted([x for x in reads if x['val'] > 0], key=lambda x: -x['val']); cons = sorted([x for x in reads if x['val'] < 0], key=lambda x: x['val'])
    gs, g24 = _grade_stats(g), _grade_stats(g, True); key = O.get('key'); inten = int(O.get('intensity', 0))
    H = O.get('hist') or {}; c = H.get('combo') or {}; a = H.get('all') or {}
    mk = f"{O.get('ratevol', 0)}{O.get('discount', 0)}{O.get('growth_slow', 0)}{O.get('inflrisk', 0)}"
    cs, cb = (OS.get('combo_small_all') or {}).get(mk), (OS.get('combo_small_bot') or {}).get(mk)
    macro = [dict(ok=not O.get('ratevol'), text=f"Rates are {'jumpy' if O.get('ratevol') else 'calm'}: the 2-year yield moves {O.get('rv2', 0):.1f} bp a day"),
             dict(ok=not O.get('discount'), text=("Stocks fall when yields rise (a discount-rate tape)" if O.get('discount') else "Stocks and yields move together (a growth-scare tape)") + f", 63-day correlation {O.get('corr', 0):+.2f}"),
             dict(ok=not O.get('growth_slow'), text=f"Growth is {'slowing' if O.get('growth_slow') else 'steady or improving'} (NY Fed weekly index {O.get('wei13', 0):+.2f} vs 13 weeks ago)"),
             dict(ok=not O.get('inflrisk'), text=f"Energy-led inflation risk is {'on: breakevens and oil both rising' if O.get('inflrisk') else 'off'}")]
    mixline = (f"This exact mix has come up on {c['days']:,} trading days since 2009: the S&P 500 rose {c['spy21']:+.1f}% over the next month ({c['up21']}% of the time) and {c['spy63']:+.1f}% over three months ({c['up63']}%), "
               f"against {a.get('spy21', 0):+.1f}% and {a.get('spy63', 0):+.1f}% on all days.") if c.get('days') else ''
    books = []
    if gs: books.append(dict(title='Large-cap book', desc=f"its trades at market grade {g}: {gs['win']}% won, n {gs['n']:,}" + (f"; {_pp(g24['mean'])} in 2024-26" if g24 else ''), val=gs['mean']))
    if c.get('live') is not None: books.append(dict(title='Large-cap flips', desc=f"every screener flip in this macro mix: n {c.get('live_n', 0):,} (all mixes {_pp(a.get('live', 0) or 0)})", val=c['live']))
    if c.get('hp') is not None: books.append(dict(title='High-prob picks', desc=f"its picks in this macro mix: n {c.get('hp_n', 0):,}" + ('; warning ON (growth slowing with energy inflation)' if O.get('both') else ''), val=c['hp']))
    if cs: books.append(dict(title='Sub-$5 flips', desc=f"in this macro mix: {cs['win']}% won, n {cs['n']:,}" + (f"; the bot's group {_pp(cb['mean'])} (n {cb['n']})" if cb and cb['n'] >= 10 else '') + " · today's list, so delisted names are missing", val=cs['mean']))
    story = ["Each signal note adds the flip side: the flip grade (ATRP, flip-bar volume, HAR, Yang-Zhang, Gann swing), A+ and whether the stock leads its sector."]
    rk = ([f"{100 - gs['win']}% of grade-{g} trades lost, the average loser {_pp(gs['avg_loss'])}."] if gs else [])
    if O.get('both'): rk.append('The high-prob warning is on: growth slowing and energy-led inflation risk together.')
    gd = ([f"Winners at grade {g} averaged {_pp(gs['avg_win'])} and the best tenth {_pp(gs['best10'])}; the book's edge is in those few big winners."] if gs else [])
    t = _turn(O, reads)
    if t: gd.append(f"What would make it better: {t}.")
    when = (f"{pd.Timestamp(key):%a %b %-d} close" if key else 'last close')
    try: br = breadth(O)
    except Exception as e: print(f'  ! breadth: {str(e)[:60]}'); br = None
    P = dict(kind='market', accent='market', ok=True, tk='Market read', title='Market read', tag='LARGE-CAP BACKDROP', line='', grade=g, net=net, inten=inten, when=when, sub=f"As of the {when}", breadth=br,
             plus=sum(x['val'] for x in pros), minus=sum(x['val'] for x in cons), flags=[], pros=pros, cons=cons, story=story, risk=rk, good=gd, macro=macro, mixline=mixline, books=books,
             bottom=f"{_tone(g, net)} for the large-cap book, with {len(pros)} reads for and {len(cons)} against. Every signal is still taken at the same size.",
             kpi1=[('MARKET GRADE', f'{g}/4', _gcol(g), 'SPY vector, VIX, growth, inflation'),
                   ('MACRO INTENSITY', f'{inten}/4', GOOD if inten <= 1 else AMBER if inten == 2 else BAD, f"S&P next 3m in this mix {c['spy63']:+.1f}%" if c.get('days') else ''),
                   ('READS NET', f'{net:+d}', GOOD if net > 0 else BAD if net < 0 else AMBER, f"{sum(x['val'] for x in pros):+d} for / {sum(x['val'] for x in cons):+d} against"),
                   ('LARGE-CAP AT GRADE', _pp(gs['mean']) if gs else 'n/a', (GOOD if gs['mean'] > 0 else BAD) if gs else MUTED, f"per trade · {gs['win']}% won" if gs else '')],
             kpi2=[('LOSS RATE', f"{100 - gs['win']}%" if gs else 'n/a', BAD, f'grade-{g} trades'), ('AVG LOSER', _pp(gs['avg_loss']) if gs else 'n/a', BAD, f'grade {g}'),
                   ('AVG WINNER', _pp(gs['avg_win']) if gs else 'n/a', GOOD, f'grade {g}'), ('BEST TENTH', _pp(gs['best10']) if gs else 'n/a', GOOD, 'where the edge is')])
    if news is not None or cal is not None:
        N = news or {}; now = pd.Timestamp.now(tz='America/New_York').tz_localize(None)
        cal_ = [dict(when=f"{pd.Timestamp(z['date']):%a %b %-d} {z['time']}", text=z['title'], tag='', col=AMBER) for z in (cal or [])][:7]
        ern = [dict(when=f"{pd.Timestamp(z['when']):%a %b %-d}", text=f"{z['tk']} reports {z['timing']}", tag=z.get('book', ''), col=BLUE) for z in (N.get('earnings') or [])][:9]
        fil = [dict(when=f"{pd.Timestamp(z['date']):%a %b %-d}", text=f"{z['tk']}: {z['what']}"[:110], tag={'bad': 'warning', 'good': 'deal'}.get(z.get('flag'), ''), col=BAD if z.get('flag') == 'bad' else GOOD if z.get('flag') == 'good' else MUTED)
               for z in (N.get('filings') or [])][:8]
        hl = []
        for z in (N.get('names_news') or []) + (N.get('feed') or []):
            tkz = z.get('tk'); tkz = ', '.join(tkz[:2]) if isinstance(tkz, list) else (tkz or '')
            hl.append(dict(when=str(z.get('time', ''))[5:16].replace('T', ' '), text=(f"{tkz}: " if tkz else '') + str(z.get('title', ''))[:120], tag=str(z.get('source', ''))[:18], col=MUTED))
            if len(hl) >= 6: break
        P.update(events=dict(cal=cal_, earn=ern, fil=fil, news=hl),
                 kpi3=[('MACRO RELEASES', str(len(cal or [])), AMBER, 'next 8 days (FRED calendar)'), ('EARNINGS', str(len(N.get('earnings') or [])), BLUE, 'our universe, next 14 days'),
                       ('8-K FILINGS', str(len(N.get('filings') or [])), BAD if any(z.get('flag') == 'bad' for z in (N.get('filings') or [])) else TXT,
                        f"last 7 days · {sum(1 for z in (N.get('filings') or []) if z.get('flag') == 'bad')} flagged"),
                       ('HEADLINES', str(len(N.get('names_news') or []) + len(N.get('feed') or [])), TXT, 'on the names we hold or watch')])
    return P


def headline_text(P):
    if P['kind'] == 'signal': return f"Flip grade {P['fg']}/{P.get('top', 4)} · flip reads net {P['net']:+d} ({P['plus']:+d} for, {P['minus']:+d} against)"
    return f"Market grade {P['grade']}/4 · macro intensity {P.get('inten', 0)}/4 · reads net {P['net']:+d} ({P['plus']:+d} for, {P['minus']:+d} against)"


def text_from(P):
    """Discord text fallback when the notes cannot be drawn"""
    if not P or not P.get('ok'): return '**Headline:** the flip read is not ready (no bar history yet); the trade is taken as usual.'
    rd = lambda L: '; '.join(f"{x['state']} ({x['val']:+d}, {x.get('d_all', 0):+.2f} pts a trade)" for x in L)
    L = [f"**Headline:** {headline_text(P)}" + (' · ' + ' · '.join(P['flags']) if P['flags'] else ''),
         '**Story:** ' + ((f"For it: {rd(P['pros'])}. " if P['pros'] else '') + ' '.join(P['story'])),
         '**Risk:** ' + ((f"Against it: {rd(P['cons'])}. " if P['cons'] else 'No flip read is against it. ') + ' '.join(P['risk'])),
         ('**Good end:** ' + ' '.join(P['good'])) if P['good'] else None, f"**Bottom line:** {P['bottom']}"]
    return '\n'.join(x for x in L if x)[:1990]


def signal_text(LS, r, rank=None, O=None, split=False):
    P = signal_parts(LS, r, rank, O); body = text_from(P)
    return (P['line'], body) if split else P['line'] + '\n' + body


def day_paras(O):
    P = day_parts(O)
    if not P: return []
    rd = lambda L: ' '.join(f"{x['state']} ({x['val']:+d}; {x.get('d_all', 0):+.2f} pts a trade since 2019)." for x in L)
    return [f"Headline: {headline_text(P)}. Each read is scored -2 to +2 from the research; a read on its bad side counts against.",
            'Macro regime: ' + ' '.join(m['text'] + '.' for m in P['macro']) + (' ' + P['mixline'] if P['mixline'] else ''),
            *([P['breadth']['text'] + ' ' + P['breadth']['fwd']] if P.get('breadth') else []),
            'The books in this regime: ' + ' '.join(f"{b['title']} {_pp(b['val'])} a trade ({b['desc']})." for b in P['books']),
            'For it: ' + (rd(P['pros']) if P['pros'] else 'no scored read is supporting the book today.'),
            'Against it: ' + (rd(P['cons']) if P['cons'] else 'no scored read is against the book today.') + ' ' + ' '.join(P['risk']),
            'Good end: ' + ' '.join(P['good']), 'Bottom line: ' + P['bottom']]


# ================================================================ the note pictures (PIL; DejaVu fonts ship with matplotlib, so Render draws the same)
BG, CARD, BORDER, TILE, TXT, BODY, MUTED, DIV = '#070b13', '#0d1320', '#1c2638', '#121a29', '#e8ecf3', '#c4cbd7', '#7f8a9c', '#1d2738'
GOOD, BAD, AMBER, BLUE = '#36c08a', '#e5604f', '#e0b04a', '#5b8def'
def _gcol(g, top=4):
    if g is None: return MUTED
    if top >= 5: return GOOD if g >= 4 else AMBER if g == 3 else BAD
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
    for w in str(text).split():
        t = (cur + ' ' + w).strip()
        if font.getlength(t) <= width or not cur: cur = t
        else: lines.append(cur); cur = w
    return lines + ([cur] if cur else [])


def _mix(c1, c2, a):
    h = lambda c: [int(c[i:i + 2], 16) for i in (1, 3, 5)]
    return '#' + ''.join(f'{int(x * (1 - a) + y * a):02x}' for x, y in zip(h(c1), h(c2)))


TITLES = {('signal', 1): 'THE SETUP', ('signal', 2): 'RISK AND GOOD END', ('market', 1): 'THE SETUP', ('market', 2): 'RISK AND GOOD END', ('market', 3): 'NEWS AND EVENTS'}


def _note(P, idx, path, total):
    from PIL import Image, ImageDraw
    Wd, M, PAD = 1200, 28, 52; x0 = M + PAD; xr = Wd - M - PAD; tw = xr - x0
    acc = GOOD if P.get('accent') == 'buy' else AMBER
    ops = []; y = M + 40
    lab = ('VALIANT · SIGNAL NOTE' if P['kind'] == 'signal' else 'VALIANT · MARKET READ') + f"  {idx}/{total}  ·  " + TITLES.get((P['kind'], idx), '')
    ops.append(('label', y, lab)); ops.append(('when', y, P.get('when', ''))); y += 40
    ops.append(('title', y, (P.get('tk') or P['title'], P.get('tag', '')))); y += 70
    for ln in _wrap(P['sub'], _font(18), tw): ops.append(('sub', y, ln)); y += 28
    y += 18; ops.append(('div', y, None)); y += 26
    K = P.get({1: 'kpi1', 2: 'kpi2', 3: 'kpi3'}[idx]) if P.get('ok') else None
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
    def dotrow(m):
        nonlocal y
        ops.append(('dot', y, GOOD if m['ok'] else BAD))
        for ln in _wrap(m['text'], _font(19), tw - 40): ops.append(('text', y, (ln, 19, False, TXT, 32))); y += 30
        y += 6
    def kvrow(b):
        nonlocal y
        y0 = y; ops.append(('kvval', y, b['val']))
        ops.append(('text', y, (b['title'], 19, True, TXT, 0))); y += 29
        for ln in _wrap(b['desc'], _font(15), tw - 200): ops.append(('text', y + 1, (ln, 15, False, MUTED, 0))); y += 23
        y = max(y, y0 + 58) + 12; ops.append(('rowdiv0', y - 8, None))
    def evrow(e):
        nonlocal y
        ops.append(('evwhen', y, (e['when'], e['col'])))
        tg = str(e.get('tag') or '')[:16]; e = dict(e, tag=tg)
        lines = _wrap(e['text'], _font(18), tw - 190 - ((_font(13, True).getlength(tg) + 40) if tg else 0))
        if e.get('tag'): ops.append(('evtag', y, (e['tag'], e['col'])))
        for ln in lines: ops.append(('text', y, (ln, 18, False, TXT, 190))); y += 28
        y += 6
    if not P.get('ok'):
        section('HEADLINE', acc); para('The flip read is not ready (not enough bar history yet). The trade is taken as usual.')
    elif idx == 1:
        section('HEADLINE', acc)
        for ln in _wrap(headline_text(P), _font(24, True), tw): ops.append(('head', y, ln)); y += 36
        y += 4
        if P['kind'] == 'market':
            section('MACRO REGIME', AMBER)
            for m in P['macro']: dotrow(m)
            if P.get('mixline'): y += 4; para(P['mixline'], size=17, color=MUTED, lh=27)
            if P.get('breadth'):
                section('BREADTH', BLUE); para(P['breadth']['text']); para(P['breadth']['fwd'], size=17, color=MUTED, lh=27)
            if P.get('books'):
                section('THE BOOKS IN THIS REGIME', BLUE)
                for b in P['books']: kvrow(b)
        section('FOR IT', GOOD)
        if P['pros']:
            for x in P['pros']: row(x)
        else: para('No scored read supports it today.', color=MUTED)
        if P['kind'] == 'signal':
            section('STORY', BLUE)
            for t in P['story']: para(t)
    elif idx == 2:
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
    else:
        E = P.get('events') or {}
        for name, k_, col, empty in (('MACRO CALENDAR', 'cal', AMBER, 'No scheduled US macro release in the next 8 days.'), ('EARNINGS IN OUR UNIVERSE', 'earn', BLUE, 'No earnings in our universe in the next 14 days.'),
                                     ('8-K FILINGS, LAST 7 DAYS', 'fil', BAD, 'No 8-K filings from our names in the last 7 days.'), ('HEADLINES', 'news', TXT, 'No headlines on our names right now.')):
            section(name, col)
            if E.get(k_):
                for e in E[k_]: evrow(e)
            else: para(empty, color=MUTED)
    y += 18; ops.append(('div', y, None)); y += 18
    foot = _wrap('Context only: the book takes every signal at the same size. Scores -2..+2 and every row\'s per-trade difference come from research 776 / 777 / 779. '
                 'Market grade = SPY vector, VIX, growth, inflation; flip grade = ATRP, flip-bar volume, HAR, Yang-Zhang, Gann swing.', _font(13), tw)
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
        elif k == 'rowdiv0': d.line([x0, yy, xr, yy], fill=_mix(CARD, DIV, .7), width=1)
        elif k == 'head': d.text((x0, yy), p, font=_font(24, True), fill=TXT)
        elif k == 'kpis':
            n = len(p); gap = 14; w = (tw - gap * (n - 1)) / n
            for i, (lb, val, col, sb) in enumerate(p):
                xx = x0 + i * (w + gap); d.rounded_rectangle([xx, yy, xx + w, yy + 98], 10, fill=TILE, outline=BORDER, width=1)
                d.text((xx + 18, yy + 14), lb, font=_font(12, True), fill=MUTED); d.text((xx + 18, yy + 34), val, font=_font(30, True), fill=col)
                if sb:
                    f13 = _font(13); s2 = sb
                    while f13.getlength(s2) > w - 30 and len(s2) > 4: s2 = s2[:-2]
                    d.text((xx + 18, yy + 74), s2 if s2 == sb else s2.rstrip() + '...', font=f13, fill=MUTED)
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
        elif k == 'dot': d.ellipse([x0 + 4, yy + 8, x0 + 18, yy + 22], fill=p)
        elif k == 'kvval':
            c = GOOD if p > 0 else BAD
            d.text((xr, yy - 2), f"{p:+.2f}%", font=_font(24, True), fill=c, anchor='ra'); d.text((xr, yy + 28), 'avg per trade', font=_font(12), fill=MUTED, anchor='ra')
        elif k == 'evwhen': d.text((x0, yy + 2), p[0], font=_font(15, True), fill=p[1])
        elif k == 'evtag':
            if p[0]:
                f = _font(13, True); pw = f.getlength(p[0]) + 22
                d.rounded_rectangle([xr - pw, yy + 2, xr, yy + 26], 12, fill=_mix(CARD, p[1], .16), outline=_mix(CARD, p[1], .55), width=1); d.text((xr - pw / 2, yy + 14), p[0], font=f, fill=p[1], anchor='mm')
        elif k == 'text': d.text((x0 + p[4], yy), p[0], font=_font(p[1], p[2]), fill=p[3])
        elif k == 'diff' and p[0] is not None:
            c = GOOD if p[0] >= 0.005 else BAD if p[0] <= -0.005 else AMBER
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
    """-> the note pngs: a signal gets 2 (1 when the flip read is not ready); the market read gets 3 when news / events were passed in"""
    if not P: return []
    total = 1 if not P.get('ok') else (3 if P.get('events') is not None else 2)
    return [_note(P, i, f'{prefix}_note{i}.png', total) for i in range(1, total + 1)]


# ================================================================ lock-in terminal (degencap.uk 'Lock-in' tab): signal feed, macro gauge, news -> macro tags
def feed_add(LS, r, P=None):
    """append every posted BUY / SELL to live/signal_feed.json (newest last, 300 kept) with the flip read when there is one"""
    f = os.path.join(getattr(LS, 'LIVE', 'live'), 'signal_feed.json')
    try: F = json.load(open(f))
    except Exception: F = []
    now = LS.now_et(); b = r.get('bar')
    z = dict(id=f"{r['ticker']}|{r['action']}|{pd.Timestamp(b) if b is not None else now:%Y-%m-%d %H:%M}", t=f'{now:%Y-%m-%d %H:%M:%S}', bar=f'{pd.Timestamp(b):%Y-%m-%d %H:%M}' if b is not None else None,
             tk=r['ticker'], base=r.get('base') or r['ticker'].split(' ')[0], action=r['action'], tf='1h' if r.get('h1') else '15m',
             price=round(float(r['last']), 2), stop=(round(float(r['stop']), 2) if r.get('stop') is not None and r['stop'] == r['stop'] else None),
             entry=(round(float(r['px']), 2) if r.get('px') else None), pnl=(round(float(r['pnl']) * 100, 2) if r.get('pnl') is not None and r['pnl'] == r['pnl'] else None))
    if r.get('lvl') is not None: z['lvl'] = round(float(r['lvl']), 2)                        # TOUCH / STOPTOUCH: the vector level price touched
    if r['action'] in ('TOUCH', 'STOPTOUCH'): z['src'] = 'webull' if r.get('src') == 'webull' else 'live'
    if P and P.get('ok'):
        z.update(fg=P.get('fg'), fgtop=P.get('top', 4), net=P.get('net'), flags=P.get('flags'), parts=(P.get('kpi1') or [[None] * 4])[0][3],
                 pros=[dict(s=x['state'], v=x['val'], d=round(x.get('d_all') or 0, 2)) for x in P['pros']], cons=[dict(s=x['state'], v=x['val'], d=round(x.get('d_all') or 0, 2)) for x in P['cons']],
                 bottom=P.get('bottom'), kpi=[[k[0], k[1], k[3], k[2]] for k in (P.get('kpi1') or []) + (P.get('kpi2') or [])],
                 story=P.get('story') or [], risk=P.get('risk') or [], good=P.get('good') or [])
    if any(x.get('id') == z['id'] for x in F): return
    F = (F + [z])[-300:]
    try: tmp = f + '.tmp'; json.dump(F, open(tmp, 'w'), default=float); os.replace(tmp, f)
    except Exception as e: print(f'  ! signal feed: {str(e)[:60]}')


NEWS_TAGS = [('RATES', '10-year / rates', r'\b(fed|fomc|powell|rate[s]?|yield[s]?|treasur|bond[s]?|hike|cut[s]?|basis points?|monetary)\b'),
             ('INFL', 'Energy-led inflation', r'\b(cpi|pce|inflation|prices?|oil|crude|opec|gasoline|brent|wti|tariff[s]?)\b'),
             ('GROWTH', 'Growth', r'\b(jobs?|payrolls?|unemployment|jobless|gdp|retail sales|recession|layoffs?|pmi|ism|consumer|spending|economy|economic)\b'),
             ('CREDIT', 'Credit', r'\b(credit|default[s]?|spreads?|junk|high[- ]yield|bankrupt\w*|private credit|downgrade[sd]?|bank[s]?)\b'),
             ('RISK', 'VIX / risk', r'\b(vix|volatility|sell-?off|crash|war|geopolit\w*|shutdown|debt ceiling|sanction[s]?|panic|plunge[sd]?)\b')]
TAG_READ = {'RATES': ('BONDW', 'ratevol'), 'INFL': ('inflrisk', None), 'GROWTH': ('GROWTHOK', 'growth_slow'), 'CREDIT': ('HYIEF', 'CRTIGHT'), 'RISK': ('vixcalm', None)}


def _tag_state(tag, O, reads):
    rv = {x['key']: x for x in reads}
    if tag == 'RATES':
        x = rv.get('BONDW'); s = f"10-year {'above' if O.get('bondw') else 'under'} its weekly vector" + (f" ({x['val']:+d})" if x else '') + f"; rates {'jumpy' if O.get('ratevol') else 'calm'}"
        return s, (x['val'] if x else 0)
    if tag == 'INFL': return f"energy-led inflation risk {'ON' if O.get('inflrisk') else 'off'} (a market-grade part)", (-1 if O.get('inflrisk') else 1)
    if tag == 'GROWTH':
        x = rv.get('GROWTHOK'); return f"growth {'slowing' if O.get('growth_slow') else 'steady'}" + (f" ({x['val']:+d})" if x else ''), (x['val'] if x else 0)
    if tag == 'CREDIT':
        x, y = rv.get('HYIEF'), rv.get('CRTIGHT'); v = (x['val'] if x else 0) + (y['val'] if y else 0)
        return f"credit {'beating' if (O.get('hyief') or 0) > 0 else 'lagging'} Treasuries" + (f" ({x['val']:+d})" if x else '') + (f", Baa {'tightening' if O.get('crtight') else 'widening'} ({y['val']:+d})" if y else ''), v
    if tag == 'RISK': return f"VIX {O.get('vix', 0):.1f} vs its 20-day {O.get('vix20', 0):.1f} ({'calm' if O.get('vixcalm') else 'elevated'}, a market-grade part)", (1 if O.get('vixcalm') else -1)
    return '', 0


def tag_news(items, O, reads):
    """which macro read a headline or a release touches, with that read's state right now (the gauge itself moves when the reads rebuild)"""
    import re
    out = []
    for it in items:
        txt = str(it.get('title') or it.get('text') or ''); tags = []
        for key, label, rx in NEWS_TAGS:
            if re.search(rx, txt, re.I):
                st, v = _tag_state(key, O or {}, reads); tags.append(dict(key=key, label=label, state=st, val=v))
        out.append(dict(it, tags=tags))
    return out


def _cached_calendar(live):
    f = os.path.join(live, 'macro_cal.json')
    try:
        c = json.load(open(f))
        if time.time() - c.get('t', 0) < 3600: return c['cal']
    except Exception: pass
    cal = macro_calendar(days=10, live=live)
    try: json.dump(dict(t=time.time(), cal=cal), open(f, 'w'))
    except Exception: pass
    return cal


CAL_TAG = {'CPI inflation': 'INFL', 'PCE inflation and spending': 'INFL', 'PPI': 'INFL', 'Jobs report': 'GROWTH', 'Jobless claims': 'GROWTH', 'JOLTS job openings': 'GROWTH',
           'Retail sales': 'GROWTH', 'GDP': 'GROWTH', 'FOMC decision': 'RATES'}


def feed_sync(LS):
    """Dec 17 2026: a touch between scans goes straight into the site snapshot's Lock-in feed (screener_service pushes the file when it changes)"""
    live = getattr(LS, 'LIVE', 'live'); f = os.path.join(live, 'site_snapshot.json')
    try:
        S = json.load(open(f)); F = json.load(open(os.path.join(live, 'signal_feed.json')))[-80:]
        S.setdefault('lockin', {})['feed'] = F; tmp = f + '.tmp'; json.dump(S, open(tmp, 'w'), default=float); os.replace(tmp, f)
    except Exception as e: print(f'  ! lockin feed sync: {str(e)[:60]}')


def _levels(rows, meta):
    """the vector levels the terminal watches against Webull prices: bear names -> the flip trigger (touch = BUY heads-up),
    held trades and skipped-but-open flips -> their stop (touch = SELL heads-up). Same rows the 60 s cross watch uses."""
    L, nz = [], (lambda v: None if v is None or v != v else round(float(v), 2))
    hm = {r['ticker'] for r in (meta or {}).get('hm', [])}
    for r in rows or []:
        if r.get('base') == 'QQQ': continue
        if r['action'] in ('HOLD', 'SELL', 'BUY') and r.get('px') and r.get('stop') == r.get('stop'):
            L.append(dict(tk=r['ticker'], base=r['base'], kind='stop', lvl=nz(r['stop']), last=nz(r['last']), entry=nz(r['px']), held=True))
        elif r.get('track', '15m') == '15m' and r['action'] == 'FLAT' and r.get('state15') == -1 and r.get('trig') == r.get('trig') and 'no new entries' not in (r.get('note') or ''):
            L.append(dict(tk=r['ticker'], base=r['base'], kind='trig', lvl=nz(r['trig']), last=nz(r['last']), ratio=nz(r.get('ratio')), held=False))
    for r in (meta or {}).get('hm', []):
        if r['action'] in ('HOLD', 'SELL', 'BUY') and r.get('stop') == r.get('stop'):
            L.append(dict(tk=r['ticker'], base=r['base'], kind='stop', lvl=nz(r['stop']), last=nz(r['last']), entry=nz(r.get('px')), held=False, hm=True))
    return L


def _hm(meta):
    """open flips that did not make the basket (every slot was full), in the book's ratio order"""
    out = []
    for r in (meta or {}).get('hm', []):
        if r['action'] not in ('HOLD', 'SELL', 'BUY'): continue
        e = r.get('e'); out.append(dict(tk=r['ticker'], base=r['base'], tf='1h' if r.get('h1') else '15m', t0=(f'{pd.Timestamp(e):%Y-%m-%d %H:%M}' if e is not None else None),
                                        entry=round(float(r['px']), 2) if r.get('px') else None, last=round(float(r['last']), 2), stop=round(float(r['stop']), 2) if r.get('stop') == r.get('stop') else None,
                                        pnl=round(float(r['pnl']) * 100, 2) if r.get('pnl') == r.get('pnl') and r.get('pnl') is not None else None,
                                        ratio=round(float(r['ratio']), 2) if r.get('ratio') == r.get('ratio') and r.get('ratio') is not None else None, selling=r['action'] == 'SELL'))
    out.sort(key=lambda z: -(z['ratio'] if z['ratio'] is not None else -1e9))
    for i, z in enumerate(out): z['rank'] = i + 1
    return out


def lockin_block(LS, snap, rows=None, meta=None):
    """everything the Lock-in terminal needs beyond the positions / signals already in the snapshot"""
    live = getattr(LS, 'LIVE', 'live'); O = day(LS) or {}; out = dict(asof=f"{LS.now_et():%Y-%m-%d %H:%M}")
    try: out['levels'] = _levels(rows, meta); out['hm'] = _hm(meta)
    except Exception as e: print(f'  ! lockin levels: {str(e)[:60]}'); out['levels'] = []; out['hm'] = []
    P = day_parts(O) if O.get('ok') else None
    if P:
        out['gauge'] = dict(grade=P['grade'], inten=P.get('inten'), net=P['net'], plus=P['plus'], minus=P['minus'], when=P.get('when'), key=O.get('key'),
                            reads=[dict(label=x['label'], val=x['val'], state=x['state'], d=round(x.get('d_all') or 0, 2), d24=round(x.get('d_24') or 0, 2)) for x in P['pros'] + P['cons']],
                            macro=P['macro'], mixline=P['mixline'], books=[dict(title=b['title'], val=b['val'], desc=b['desc']) for b in P['books']],
                            parts=dict(spybull=O.get('spybull'), vixcalm=O.get('vixcalm'), vix=O.get('vix'), vix20=O.get('vix20'), growth_slow=O.get('growth_slow'), inflrisk=O.get('inflrisk')),
                            bottom=P['bottom'], breadth=P.get('breadth'))
    reads = (P or {}).get('pros', []) + (P or {}).get('cons', [])
    try:
        cal = _cached_calendar(live)
        out['calendar'] = [dict(z, tags=[dict(key=CAL_TAG.get(z['title'], ''), label=dict((k, l) for k, l, _ in NEWS_TAGS).get(CAL_TAG.get(z['title'], ''), ''),
                                               state=_tag_state(CAL_TAG.get(z['title'], ''), O, reads)[0], val=_tag_state(CAL_TAG.get(z['title'], ''), O, reads)[1])] if CAL_TAG.get(z['title']) else [])
                           for z in cal]
    except Exception as e: print(f'  ! lockin calendar: {str(e)[:60]}'); out['calendar'] = []
    N = (snap or {}).get('news') or {}; heads = []
    for z in (N.get('names_news') or []) + (N.get('feed') or []):
        tk = z.get('tk'); tk = ', '.join(tk[:2]) if isinstance(tk, list) else (tk or '')
        heads.append(dict(time=str(z.get('time', '')), tk=tk, title=str(z.get('title', ''))[:200], source=str(z.get('source', ''))[:24], url=z.get('url')))
    heads = sorted(heads, key=lambda z: z['time'], reverse=True)[:40]
    out['news'] = tag_news(heads, O, reads)
    out['filings'] = (N.get('filings') or [])[:12]; out['earnings'] = (N.get('earnings') or [])[:12]
    try: out['feed'] = json.load(open(os.path.join(live, 'signal_feed.json')))[-80:]
    except Exception: out['feed'] = []
    return out
