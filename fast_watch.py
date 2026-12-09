"""Dec 9 2026 (Rey: "send the signal when a 5m close and signal when 15m close"): 5m-CLOSE signals on the 15m and 1h vectors of the most volatile
S&P 500 names. Alerts only, never an order.

Why (report 673, Oct 7 - Dec 8 2026, 100 names, fills at closes): acting on the first 5m close through the 1h vector trigger / stop beat waiting
for the 1h close by ~2% per name (t 3.3, 74% of names, both halves); on the 15m vector it was a tie. One 9-week falling tape: a lead, not a proven edge.

Per name and timeframe (15m and 1h vector, levels from the last COMPLETED 15m / 1h bar):
  EARLY BUY  a 5m bar closes above the bull trigger (vector level + 0.35 ATR) while that vector is bear. Not confirmed yet.
  CONFIRMED  the 15m (1h) bar the early buy happened in closes and the vector flips bull -> keep the position.
  FAILED     that 15m (1h) bar closes without flipping -> sell at that close (about 1 in 4 on 15m, 1 in 3 on 1h in report 673).
  FLIP       a 15m (1h) bar closes the vector bull without an early 5m signal before it (e.g. the cross happened on the bar's last 5m close).
  SELL       once bull, a 5m bar closes below the stop (level - 0.35 ATR of the last completed bar), or the 15m (1h) bar closes the vector bear.
Follow-ups are posted as replies to the buy post. Positions carry overnight like the vector.

Universe: S&P 500 names in the top fifth by daily ATR14/close at the last completed session (FASTWATCH_TOPQ, default 0.8), or the FASTWATCH_TOPN highest-ATRP names;
rebuilt each weekday ~09:00 ET. No NEW buys from 14:00 ET (FASTWATCH_PM_CUT, minutes; same rule as live_screener.pm_blocked), exits always run.
Replay check (Dec 9): over the last 10 sessions the live rules reproduce report 673's 5m-close trades exactly (1h 42/42, 15m 69/69 on 30 names).
Data: 15m bars from the Webull feed when it works, else Yahoo 15m (60 days); 5m closes = Webull snapshot at the 5m boundary, else the Yahoo 5m bar.
Discord: FASTWATCH_CHANNEL_ID (else LARGECAP_CHANNEL_ID / VECTOR_CHANNEL_ID). FASTWATCH_OFF=1 disables. FASTWATCH_CHARTS=0 posts text only.
  python3 fast_watch.py --universe       build and print today's universe
  python3 fast_watch.py --replay DAYS    replay the rules over the last DAYS sessions from Yahoo 5m bars (no posts) and print the trades
"""
import json, os, sys, time
import numpy as np, pandas as pd, requests
import daily_small as DS                      # now_et, LIVE, HERE, run_state_machine (sys.path set there)
import webull_feed as WF
import cross_watch as CW                      # _bars15 (Webull or Yahoo 15m), _rth, _bars (09:30-anchored resample)
BREAK = 0.35; NEAR_ATR = 1.5
LIVE = DS.LIVE; ST_F = f'{LIVE}/fast_state.json'; UNI_F = f'{LIVE}/fast_universe.json'
TOPQ = float(os.getenv('FASTWATCH_TOPQ', '0.8')); TOPN = int(os.getenv('FASTWATCH_TOPN', '0'))   # TOPN > 0: the N highest-ATRP names instead of the top fifth
PM_CUT = int(os.getenv('FASTWATCH_PM_CUT', '840'))   # no NEW buys from 14:00 ET (same rule as live_screener.pm_blocked; exits still run)
CHARTS = os.getenv('FASTWATCH_CHARTS', '1') != '0'
STEP = {'15m': pd.Timedelta('15min'), '1h': pd.Timedelta('1h')}
def log(*a): print(DS.now_et().strftime('%H:%M:%S ET'), 'fast_watch', *a, flush=True)
def _load(f, d):
    try: return json.load(open(f))
    except Exception: return d
def _save(f, d):
    tmp = f + '.tmp'
    with open(tmp, 'w') as h: json.dump(d, h, default=str)
    os.replace(tmp, f)

# ---------------------------------------------------------------- Discord (bot token, replies supported)
def _channel(): return os.getenv('FASTWATCH_CHANNEL_ID') or os.getenv('LARGECAP_CHANNEL_ID') or os.getenv('VECTOR_CHANNEL_ID')
def post(text, path=None, reply_to=None):
    """-> message id (str) or None. Text over 1,900 chars is cut (these posts are short)."""
    ch, tok = _channel(), os.getenv('DISCORD_TOKEN')
    if not (ch and tok): log('no channel/token: not posted'); return None
    body = {'content': text[:1900]}
    if reply_to: body['message_reference'] = {'message_id': str(reply_to), 'fail_if_not_exists': False}
    url = f'https://discord.com/api/v10/channels/{ch}/messages'; H = {'Authorization': f'Bot {tok}'}
    for k in range(3):
        try:
            if path and os.path.exists(path):
                with open(path, 'rb') as fh:
                    r = requests.post(url, headers=H, data={'payload_json': json.dumps(body)}, files={'files[0]': (os.path.basename(path), fh, 'image/png')}, timeout=60)
            else: r = requests.post(url, headers=H, json=body, timeout=20)
            if r.status_code == 429: time.sleep(float(r.json().get('retry_after', 2)) + .5); continue
            r.raise_for_status(); return r.json().get('id')
        except Exception as e:
            log('discord post failed', str(e)[:100]); time.sleep(2)
    return None

# ---------------------------------------------------------------- universe
def build_universe(today=None):
    import yfinance as yf
    today = today or DS.now_et().normalize()
    sp = [t.replace('.', '-') for t in json.load(open(os.path.join(DS.HERE, 'sp500_tickers.json')))]
    D = yf.download(sp, period='3mo', interval='1d', group_by='ticker', progress=False, auto_adjust=False, threads=True); A = {}
    for t in sp:
        try:
            q = D[t].dropna(subset=['Close']); q = q[q.index.tz_localize(None) < today] if q.index.tz is not None else q[q.index < today]   # completed sessions only
            if len(q) < 30: continue
            tr = np.maximum(q.High - q.Low, np.maximum((q.High - q.Close.shift()).abs(), (q.Low - q.Close.shift()).abs()))
            A[t] = float((tr.ewm(alpha=1 / 14, adjust=False).mean() / q.Close).iat[-1])
        except Exception: pass
    if len(A) < 300:
        old = _load(UNI_F, {})
        if old.get('names'): log(f'universe build got only {len(A)} names: keeping the last list ({old.get("day")})'); return old
    s = pd.Series(A).sort_values(ascending=False); cut = float(s.iloc[TOPN - 1]) if TOPN > 0 else float(s.quantile(TOPQ)); names = {k: round(v, 5) for k, v in s[s >= cut].items()}
    U = dict(day=str(today.date()), cut=cut, names=names); _save(UNI_F, U); log(f'universe: {len(names)} S&P names with daily ATRP >= {cut:.2%}'); return U

# ---------------------------------------------------------------- vector state on completed 15m / 1h bars
def tf_bars(x15, tf):
    """x15: RTH 15m bars (ET-naive start index). -> bars of tf with an 'end' column (1h: 15:30 bar ends 16:00)."""
    q = x15 if tf == '15m' else CW._bars(x15, '1h')
    q = q.copy(); q['end'] = np.minimum((q.index + STEP[tf]).values, (q.index.normalize() + pd.Timedelta('16h')).values); return q
_CACHE = {}
def tf_state(x15, tf, B, key=None):
    """last COMPLETED tf bar at boundary B (complete = ends <= B and its last 15m sub-bar is in the data). -> dict or None. Cached per (key, tf, last bar, n bars)."""
    q = tf_bars(x15, tf); have = set(x15.index)
    ok = (q.end <= B) & np.array([(e - pd.Timedelta('15min')) in have for e in q.end])
    q = q[ok]
    if len(q) < 120: return None
    ck = (key, tf, q.index[-1], len(q), float(q.close.iat[-1]))
    if key is not None and _CACHE.get((key, tf), (None,))[0] == ck: return _CACHE[(key, tf)][1]
    reg, lev, atr, _ = DS.run_state_machine(q.assign(datetime=q.index)); reg, lev, atr = np.asarray(reg), np.asarray(lev), np.asarray(atr)
    i = len(q) - 1
    S = dict(start=q.index[i], end=pd.Timestamp(q.end.iat[i]), reg=int(reg[i]), prev=int(reg[i - 1]), lev=float(lev[i]), atr=float(atr[i]),
             trig=float(lev[i] + BREAK * atr[i]), stop=float(lev[i] - BREAK * atr[i]), close=float(q.close.iat[i]), q=q, regs=reg, levs=lev, atrs=atr)
    if key is not None: _CACHE[(key, tf)] = (ck, S)
    return S
def cur_bar(tf, t):
    """start and end of the tf bar that contains time t (RTH)"""
    if tf == '15m': s = t.floor('15min')
    else:
        m0 = t.normalize() + pd.Timedelta('9h30min'); s = m0 + ((t - m0) // pd.Timedelta('1h')) * pd.Timedelta('1h')
    return s, min(s + STEP[tf], s.normalize() + pd.Timedelta('16h'))

# ---------------------------------------------------------------- the rules for one 5m boundary
def decide(tk, tf, S, B, p5, pos, atrp, flip_done=False, pm_cut=None):
    """S = tf_state at B, p5 = close of the 5m bar ending at B (or None), pos = open position dict or None,
    flip_done = this flip bar was already acted on (EARLY->CONFIRMED or FLIP). -> (events, new_pos). Same rule as report 673's x5 book, plus
    FLIP for flips with no early 5m signal (e.g. the cross came on the bar's last 5m close, which IS the bar close)."""
    ev = []
    if pos is not None and not pos['conf'] and S['end'] >= pd.Timestamp(pos['bar_end']):     # the tf bar of the early buy has closed
        if S['start'] == pd.Timestamp(pos['bar_start']):
            if S['reg'] == 1: pos = dict(pos, conf=True); ev.append(('CONFIRMED', S['close'], S))
            else: ev.append(('FAILED', S['close'], S)); pos = None
        elif S['reg'] == 1: pos = dict(pos, conf=True); ev.append(('CONFIRMED', S['close'], S))   # missed the bar (data gap) and it is bull now
        else: ev.append(('FAILED', p5 if p5 is not None else S['close'], S)); pos = None
    if pos is not None and pos['conf'] and not ev:
        if S['reg'] != 1 and S['end'] > pd.Timestamp(pos['t_in']): ev.append(('SELL', S['close'], dict(S, why='close'))); pos = None     # tf bar closed the vector bear
        elif p5 is not None and S['reg'] == 1 and p5 < S['stop'] and B > pd.Timestamp(pos['t_in']): ev.append(('SELL', p5, dict(S, why='5m'))); pos = None
    pm_cut = PM_CUT if pm_cut is None else pm_cut; late = B.hour * 60 + B.minute >= pm_cut
    if pos is None and not ev and S['reg'] == 1 and S['prev'] != 1 and not flip_done and B - S['end'] <= pd.Timedelta('30min') and not late:
        pos = dict(tk=tk, tf=tf, t_in=str(S['end']), p_in=S['close'], bar_start=str(S['start']), bar_end=str(S['end']), conf=True, atrp=atrp, msg=None)
        ev.append(('FLIP', S['close'], S))
    elif pos is None and not ev and p5 is not None and S['reg'] != 1 and p5 > S['trig'] and not late:
        bs, be = cur_bar(tf, B - pd.Timedelta('5min'))
        if be > B and S['end'] <= bs:                                                         # tf bar still forming after this 5m close, and the state is current
            pos = dict(tk=tk, tf=tf, t_in=str(B), p_in=float(p5), bar_start=str(bs), bar_end=str(be), conf=False, atrp=atrp, msg=None)
            ev.append(('EARLY', p5, S))
    return ev, pos

# ---------------------------------------------------------------- texts and chart
def text(kind, tk, tf, price, B, S, pos, atrp):
    tfw = '15m' if tf == '15m' else '1h'; ent = pos.get('p_in') if pos else None; r = (price / ent - 1) if ent else None
    if kind == 'EARLY':
        return (f"⚡ EARLY BUY {tk} · {tfw} vector · 5m close {price:.2f} at {B:%H:%M} ET\n"
                f"Closed above the {tfw} bull trigger {S['trig']:.2f} (level {S['lev']:.2f} + 0.35 ATR). Not confirmed: the {tfw} bar closes at {pd.Timestamp(pos['bar_end']):%H:%M}. "
                f"If it closes without flipping, sell at that close (failed break). Once confirmed, sell on a 5m close below the stop.\n"
                f"Daily ATRP {atrp:.1%} ({'one of the ' + str(TOPN) + ' most volatile S&P names' if TOPN > 0 else 'top fifth of the S&P 500 by volatility'}). Report 673: on the 1h vector the 5m close beat waiting for the 1h close by ~2%/stock over 9 weeks; on 15m it was a tie. Alerts only.")
    if kind == 'CONFIRMED':
        return f"✅ CONFIRMED {tk} · {tfw} vector flipped bull on the {S['end']:%H:%M} close {price:.2f} ({r:+.1%} from the 5m buy). Stop: a 5m close below {S['stop']:.2f}."
    if kind == 'FLIP':
        return (f"✅ BUY {tk} · {tfw} vector flipped bull on the {S['end']:%H:%M} close {price:.2f} (no early 5m signal before it). "
                f"Stop: a 5m close below {S['stop']:.2f}. Daily ATRP {atrp:.1%}. Alerts only.")
    if kind == 'FAILED':
        return f"↩️ FAILED BREAK {tk} · the {tfw} bar closed {price:.2f} without flipping — sell ({r:+.1%} from the 5m buy {ent:.2f})."
    if kind == 'SELL':
        why = f"a 5m close {price:.2f} at {B:%H:%M} ET below the {tfw} stop {S['stop']:.2f}" if S.get('why') == '5m' else f"the {tfw} bar closed the vector bear at {price:.2f}"
        return f"\U0001f53b SELL {tk} · {tfw} vector · {why} ({r:+.1%} from the buy {ent:.2f} on {pd.Timestamp(pos['t_in']):%a %H:%M})."
    return ''
def chart(tk, tf, S, kind, price, B, pos):
    """5m candles (today + prior session, Yahoo) with the tf vector level / trigger and the signal marker. -> png path or None"""
    if not CHARTS: return None
    try:
        import yfinance as yf, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        b = yf.download(tk, period='5d', interval='5m', prepost=False, progress=False, auto_adjust=False, threads=False)
        if isinstance(b.columns, pd.MultiIndex): b.columns = b.columns.get_level_values(0)
        b = b.dropna(subset=['Close']).rename(columns=str.lower); b.index = b.index.tz_convert(DS.ET).tz_localize(None); b = b[b.index < B]
        days = sorted(set(b.index.normalize()))[-2:]; X = b[b.index.normalize().isin(days)]
        if len(X) < 10: return None
        q = S['q']; ci = np.searchsorted(q.index.values, X.index.values, side='right') - 1; ok = ci >= 0
        rg = np.where(ok, S['regs'][np.clip(ci, 0, None)], 0); lv = np.where(ok, S['levs'][np.clip(ci, 0, None)], np.nan); tg = lv + BREAK * np.where(ok, S['atrs'][np.clip(ci, 0, None)], np.nan)
        BG, PANEL, GRID, T1, T2 = '#080c16', '#0f1626', '#1b2438', '#f1f5f9', '#94a3b8'; BULL, BEAR, LVL = '#3b82f6', '#fb7185', '#a3e635'
        n = len(X); x = np.arange(n); up = X.close.values >= X.open.values
        fig, ax = plt.subplots(figsize=(11, 5.6), dpi=130, facecolor=BG); ax.set_facecolor(PANEL); [s.set_color(GRID) for s in ax.spines.values()]; ax.tick_params(colors=T2, labelsize=8); ax.grid(color=GRID, lw=.5)
        for i in range(n):
            c = BULL if rg[i] == 1 else BEAR
            ax.plot([i, i], [X.low.iat[i], X.high.iat[i]], color=c, lw=.8); ax.add_patch(plt.Rectangle((i - .36, min(X.open.iat[i], X.close.iat[i])), .72, max(abs(X.close.iat[i] - X.open.iat[i]), 1e-6), facecolor=c if up[i] else PANEL, edgecolor=c, lw=.6))
        ax.plot(x, np.where(rg == 1, lv, np.nan), color=LVL, lw=2, drawstyle='steps-post', label=f'{tf} vector level (floor)')
        ax.plot(x, np.where(rg != 1, lv, np.nan), color=BEAR, lw=2, drawstyle='steps-post', label=f'{tf} vector level (ceiling)')
        ax.plot(x, np.where(rg != 1, tg, np.nan), color=BEAR, lw=.9, ls='--', drawstyle='steps-post', label='bull trigger')
        if kind in ('EARLY', 'CONFIRMED', 'FLIP'): ax.axhline(S['stop'] if kind != 'EARLY' else S['trig'], color='#94a3b8', lw=.8, ls=':')
        ax.scatter([n - 1], [price], marker='^' if kind in ('EARLY', 'CONFIRMED', 'FLIP') else 'v', s=140, color='#22c55e' if kind in ('EARLY', 'CONFIRMED', 'FLIP') else '#f43f5e', edgecolor='white', zorder=9)
        if pos and pos.get('p_in') and kind in ('SELL', 'FAILED', 'CONFIRMED'):
            j = X.index.searchsorted(pd.Timestamp(pos['t_in'])) - 1
            if 0 <= j < n: ax.scatter([j], [pos['p_in']], marker='^', s=100, color='#22c55e', edgecolor='white', zorder=9)
        for d in days[1:]: ax.axvline(X.index.searchsorted(d) - .5, color=T2, lw=.6, alpha=.5)
        tl = [i for i, t in enumerate(X.index) if t.minute == 30 and t.hour in (9, 11, 13)]; ax.set_xticks(tl); ax.set_xticklabels([f"{X.index[i]:%a %H:%M}" for i in tl])
        lo, hi = X.low.min(), X.high.max(); ax.set_ylim(lo - (hi - lo) * .05, hi + (hi - lo) * .12); ax.set_xlim(-1, n + 1)
        ax.set_title(f'{tk}  |  {tf} vector  |  {kind} {price:.2f} at {B:%a %b %d %H:%M} ET  |  5m candles', color=T1, fontsize=12, loc='left')
        ax.legend(loc='upper left', fontsize=7.5, facecolor=PANEL, edgecolor=GRID, labelcolor=T2)
        fig.tight_layout(); out = f'{LIVE}/fast_{tk}_{tf}_{kind}.png'; fig.savefig(out, facecolor=BG); plt.close(fig); return out
    except Exception as e: log('chart error', tk, str(e)[:80]); return None

# ---------------------------------------------------------------- data
def x15_all(names, B):
    out = {}
    for tk, df in CW._bars15(list(names)).items():
        try:
            x = CW._rth(df); x = x[x.index + pd.Timedelta('15min') <= B]                          # completed 15m bars only
            if len(x) >= 300: out[tk] = x
        except Exception: pass
    return out
def p5_all(names, B):
    """close of the 5m bar ending at B: Webull snapshot taken right after B, else the Yahoo 5m bar [B-5m, B)."""
    names = sorted(names)
    if not names: return {}
    if WF.enabled():
        try:
            P = WF.prices(names)
            if P: return {k: float(v) for k, v in P.items() if v == v}
        except Exception as e: log('webull snapshot error', str(e)[:80])
    import yfinance as yf; out = {}
    for i in range(0, len(names), 40):
        ch = names[i:i + 40]
        try: X = yf.download(ch, period='1d', interval='5m', group_by='ticker', progress=False, auto_adjust=False, threads=False)
        except Exception as e: log('yahoo 5m error', str(e)[:80]); continue
        for tk in ch:
            try:
                x = (X[tk] if isinstance(X.columns, pd.MultiIndex) else X).dropna(subset=['Close']); x.index = x.index.tz_convert(DS.ET).tz_localize(None)
                k = B - pd.Timedelta('5min')
                if k in x.index: out[tk] = float(x.Close.at[k])
            except Exception: pass
        time.sleep(.5)
    return out

# ---------------------------------------------------------------- one boundary
def step(B, U, st, X15, dry=False, p5_fn=p5_all, post_fn=post, sink=None, state_fn=None, pm_cut=None):
    """B = the 5m boundary just closed. X15 = {tk: completed RTH 15m bars at B}. st = {'pos': {...}, 'seen': [...]}."""
    states = {}
    for tk in (X15 if state_fn is None else U['names']):
        for tf in ('15m', '1h'):
            S = tf_state(X15[tk], tf, B, key=tk) if state_fn is None else state_fn(tk, tf, B)
            if S is not None: states[(tk, tf)] = S
    opening = B.hour * 60 + B.minute <= 580                                                        # 09:35 / 09:40: overnight gaps, check every bear name
    px15 = {tk: S['close'] for (tk, tf), S in states.items() if tf == '15m'}                         # freshest completed price (<= 15 min old) for the near test
    cand = {tk for (tk, tf), S in states.items() if f'{tk}|{tf}' in st['pos'] or (S['reg'] != 1 and (opening or px15.get(tk, S['close']) >= S['trig'] - NEAR_ATR * S['atr']))}
    P = p5_fn(cand, B) if cand else {}
    for (tk, tf), S in states.items():
        key = f'{tk}|{tf}'; pos = st['pos'].get(key); atrp = U['names'].get(tk, float('nan'))
        fb = f"{key}|{S['start']}"; ev, new = decide(tk, tf, S, B, P.get(tk), pos, atrp, flip_done=fb in st.setdefault('flipbars', []), pm_cut=pm_cut)
        if any(k in ('CONFIRMED', 'FLIP') for k, _, _ in ev): st['flipbars'].append(fb)
        for kind, price, SS in ev:
            sk = f"{key}|{kind}|{B}"
            if sk in st['seen']: continue
            st['seen'].append(sk)
            ref = new if kind in ('EARLY', 'FLIP') else pos
            if sink is not None: sink.append(dict(tk=tk, tf=tf, kind=kind, t=B, price=float(price), p_in=(ref or {}).get('p_in')))
            if dry: continue
            _save(ST_F, dict(st, pos={**st['pos'], **({key: new} if new else {})}))                  # write-ahead: never re-post after a crash
            mid = post_fn(text(kind, tk, tf, float(price), B, SS, ref, atrp), chart(tk, tf, SS, kind, float(price), B, ref), reply_to=(pos or {}).get('msg') if kind not in ('EARLY', 'FLIP') else None)
            if kind in ('EARLY', 'FLIP') and new is not None: new['msg'] = mid
            log(kind, tk, tf, f'{price:.2f}')
        if new is None: st['pos'].pop(key, None)
        else: st['pos'][key] = new
    st['seen'] = st['seen'][-3000:]; st['flipbars'] = st.get('flipbars', [])[-3000:]
    return states

def run_loop():
    if os.getenv('FASTWATCH_OFF') == '1': return log('off (FASTWATCH_OFF=1)')
    log('up', 'webull feed' if WF.enabled() else 'Yahoo bars (Webull feed off)')
    done = None; X15, x15_t = {}, None
    while True:
        try:
            n = DS.now_et(); m = n.hour * 60 + n.minute
            if n.weekday() >= 5 or not (540 <= m <= 965): time.sleep(60); continue
            U = _load(UNI_F, {})
            if U.get('day') != str(n.date()): U = build_universe()
            B = n.floor('5min'); bm = B.hour * 60 + B.minute
            lag = 15 if WF.enabled() else 45
            if 575 <= bm <= 960 and B != done and (n - B).total_seconds() >= lag:
                if x15_t is None or B.minute % 15 == 0 or B - x15_t >= pd.Timedelta('15min'):
                    X15 = x15_all(U['names'].keys(), B); x15_t = B
                    last = max((x.index[-1] for x in X15.values()), default=None)
                    if last is not None and B.minute % 15 == 0 and last + pd.Timedelta('15min') < B and (n - B).total_seconds() < 150:
                        log(f'15m bar ending {B:%H:%M} not published yet: retry'); x15_t = None; time.sleep(20); continue
                st = _load(ST_F, {'pos': {}, 'seen': []})
                try: step(B, U, st, X15)
                finally: _save(ST_F, st)
                done = B
        except Exception as e: log('error', str(e)[:150])
        time.sleep(5)

# ---------------------------------------------------------------- replay (validation against report 673, no posts)
def replay(days=10, names=None, pm_cut=None):
    """the vector is causal (pivots confirm after their right-hand bars), so states are computed once on the full history and read at each boundary."""
    import yfinance as yf
    U = _load(UNI_F, {}) or build_universe(); names = names or list(U['names']); U = dict(U, names={k: U['names'][k] for k in names if k in U['names']})
    raw = yf.download(names, period='60d', interval='5m', group_by='ticker', progress=False, auto_adjust=False, threads=True); B5 = {}
    for tk in names:
        try:
            x = raw[tk].dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]; x.index = x.index.tz_convert(DS.ET).tz_localize(None)
            B5[tk] = x[(x.index.hour * 60 + x.index.minute >= 570) & (x.index.hour * 60 + x.index.minute < 960)]
        except Exception: pass
    FULL = {}
    for tk, b in B5.items():
        x15 = b.groupby([b.index.normalize(), pd.Grouper(freq='15min', origin='start_day', offset='0min')]).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum')).dropna()
        x15.index = x15.index.get_level_values(1)
        for tf in ('15m', '1h'):
            q = tf_bars(x15, tf)
            if len(q) < 150: continue
            reg, lev, atr, _ = DS.run_state_machine(q.assign(datetime=q.index)); FULL[(tk, tf)] = (q, np.asarray(reg), np.asarray(lev), np.asarray(atr))
    def state_fn(tk, tf, B):
        if (tk, tf) not in FULL: return None
        q, reg, lev, atr = FULL[(tk, tf)]; i = int(np.searchsorted(q.end.values, np.datetime64(B), side='right')) - 1
        if i < 120: return None
        return dict(start=q.index[i], end=pd.Timestamp(q.end.iat[i]), reg=int(reg[i]), prev=int(reg[i - 1]), lev=float(lev[i]), atr=float(atr[i]),
                    trig=float(lev[i] + BREAK * atr[i]), stop=float(lev[i] - BREAK * atr[i]), close=float(q.close.iat[i]), q=q.iloc[:i + 1], regs=reg[:i + 1], levs=lev[:i + 1], atrs=atr[:i + 1])
    alld = sorted(set().union(*[set(b.index.normalize()) for b in B5.values()]))[-days:]
    bounds = [d + pd.Timedelta(minutes=m) for d in alld for m in range(575, 961, 5)]
    st = {'pos': {}, 'seen': []}; sink = []
    p5 = lambda cand, B_: {tk: float(B5[tk].close.at[B_ - pd.Timedelta('5min')]) for tk in cand if tk in B5 and (B_ - pd.Timedelta('5min')) in B5[tk].index}
    for B in bounds: step(B, U, st, {}, dry=True, p5_fn=p5, sink=sink, state_fn=state_fn, pm_cut=pm_cut)
    return pd.DataFrame(sink), st

if __name__ == '__main__':
    if '--universe' in sys.argv: U = build_universe(); print(len(U['names']), list(U['names'])[:20])
    elif '--replay' in sys.argv:
        d = int(sys.argv[sys.argv.index('--replay') + 1]); E, st = replay(d)
        pd.set_option('display.width', 200); print(E.to_string()); print('open positions:', list(st['pos']))
    else: run_loop()
