"""Dec 9 2026 (Rey): 5m-CLOSE signals inside the screeners' own channels. Alerts only, never an order.
  "send the signal when a 5m close and signal when 15m close" -> "add 5m closes as the signal for large cap, neg gamma large cap and small cap screener"

Books
  LC  large cap    the large-cap screener's OPTIONS-RATIO names (live_screener's own rule), 15m and 1h vectors on premarket + RTH 15m bars read from
                   the screener's own store (live/{tk}_15m.parquet, same levels as #large-cap). Posts to #large-cap (LARGECAP_CHANNEL_ID).
                   No NEW buys from 14:00 ET (live_screener.pm_blocked rule).
  NG  (retired Dec 22 2026: the channel is now the expected-move channel, posted at the bar close by live_screener) was: an LC early buy whose name/timeframe passes the signal-model gates (NEG: 15m, 20d options ratio >= 2 and prior-close net gamma < 0;
                   PCV / P/C z / SKEW / CHARM via option_models.tags) is ALSO posted to the neg-gamma channel (NEGGAMMA_CHANNEL_ID), follow-ups too.
  SC  small cap    the sub-$5 watch list cross_watch builds each morning (price < $5, 20d median $vol >= $500k, ATRP >= the top-third cut), DAILY, 1h and
                   4h vectors on RTH bars. Posts to the small-cap channel (daily_small's channel). Open positions from the after-close daily BUY alert are
                   tracked too, so a 5m close below the daily stop posts a sell. cross_watch's intrabar daily CROSSING alert is replaced by the 5m-close one.

Per name and timeframe (levels from the last COMPLETED bar of that timeframe):
  EARLY BUY  a 5m bar closes above the bull trigger (vector level + 0.35 ATR) while that vector is bear. Not confirmed yet.
  CONFIRMED  the bar the early buy happened in closes and the vector flips bull -> keep the position (reply).
  FAILED     that bar closes without flipping -> sell at that close (reply). Report 673: ~1 in 4 on 15m, ~1 in 3 on 1h.
  SELL       once bull, a 5m bar closes below the stop (level - 0.35 ATR of the last completed bar), or the bar closes the vector bear (reply).
  A flip on the bar close with no early 5m signal is NOT re-posted here (live_screener / cross_watch / daily_small already post bar-close flips);
  it is tracked silently so its 5m-close sell still posts.

Evidence (report 673, Oct 7 - Dec 8 2026, RTH bars, 100 high-ATRP S&P names): acting on the 5m close beat waiting for the 1h close by ~2%/name (t 3.3);
on 15m it was a tie. Not tested: premarket bars, the options-ratio names, small caps, the daily and 4h vectors. Replay check: on RTH data the rules reproduce
report 673's 5m-close trades exactly (1h 42/42, 15m 69/69). FASTWATCH_OFF=1 disables everything; FASTWATCH_SC=0 / FASTWATCH_LC=0 one book; FASTWATCH_CHARTS=0 text only.
  python3 fast_watch.py --universe       build and print today's universes
  python3 fast_watch.py --replay DAYS    replay the LC rules over the last DAYS sessions from Yahoo RTH 5m bars (no posts)
"""
import json, os, sys, time
import numpy as np, pandas as pd, requests
import daily_small as DS                      # now_et, LIVE, HERE, run_state_machine, get_daily, small-cap channel
import webull_feed as WF
import cross_watch as CW                      # _bars15 (Webull or Yahoo 15m), _bars (09:30-anchored resample), sub-$5 watch list, shared raw 15m bars
VLINE = __import__('os').getenv('VECTOR_LINE', '0') == '1'   # Dec 19 2026 (Rey): no vector line on Discord charts, candle colours only
BREAK = 0.35; NEAR_ATR = 1.5
LIVE = DS.LIVE; ST_F = f'{LIVE}/fast_state.json'; UNI_F = f'{LIVE}/fast_universe.json'
CHARTS = os.getenv('FASTWATCH_CHARTS', '1') != '0'
STEP = {'15m': pd.Timedelta('15min'), '1h': pd.Timedelta('1h'), '4h': pd.Timedelta('4h')}
MINBARS = {'15m': 120, '1h': 120, '4h': 60, 'D': 120}
TFW = {'15m': '15m', '1h': '1h', '4h': '4h', 'D': 'daily'}
BOOKS = {
    'LC': dict(label='large cap', tfs=('15m', '1h'), first=240 if os.getenv('FASTWATCH_SESSION', 'pre') == 'pre' else 570, pm_cut=int(os.getenv('FASTWATCH_PM_CUT', '840')),
               chan=lambda: os.getenv('FASTWATCH_LC_CHANNEL_ID') or os.getenv('LARGECAP_CHANNEL_ID') or os.getenv('VECTOR_CHANNEL_ID'), ng=True, store=True,
               on=os.getenv('FASTWATCH_LC', '1') != '0'),
    'SC': dict(label='small cap', tfs=('D', '1h', '4h'), first=570, pm_cut=int(os.getenv('FASTWATCH_SC_PM_CUT', '9999')),
               chan=lambda: os.getenv('FASTWATCH_SC_CHANNEL_ID') or DS._target()[0], ng=False, store=False, on=os.getenv('FASTWATCH_SC', '1') != '0'),
}
def log(*a): print(DS.now_et().strftime('%H:%M:%S ET'), 'fast_watch', *a, flush=True)
def _load(f, d):
    try: return json.load(open(f))
    except Exception: return d
def _save(f, d):
    tmp = f + '.tmp'
    with open(tmp, 'w') as h: json.dump(d, h, default=str)
    os.replace(tmp, f)

# ---------------------------------------------------------------- Discord (bot token, replies supported)
def post(text, path=None, reply_to=None, channel=None, hook=None):
    """-> message id (str) or None. Bot token + channel (replies work), else a webhook URL (no replies)."""
    ch, tok = channel, os.getenv('DISCORD_TOKEN')
    body = {'content': text[:1900]}
    if ch and tok:
        url, H = f'https://discord.com/api/v10/channels/{ch}/messages', {'Authorization': f'Bot {tok}'}
        if reply_to: body['message_reference'] = {'message_id': str(reply_to), 'fail_if_not_exists': False}
    elif hook: url, H = hook + ('&' if '?' in hook else '?') + 'wait=true', {}
    else: log('no channel / DISCORD_TOKEN: logged, not posted'); return None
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

# ---------------------------------------------------------------- universes
def build_lc(today):
    """the large-cap screener's OPTIONS-RATIO names, built with live_screener's own rule so the two lists cannot drift. Daily ATRP for the text only."""
    import yfinance as yf, live_screener as LS
    R, thru = LS.options_ratio(); last = R.attrs.get('now', R.ffill().iloc[-1]); now = DS.now_et()
    names = sorted(t for t in R.columns if t not in LS.NO_ETF and ((last.get(t, 0) >= LS.CUT2 and LS.in_sp(t, now)) or (t in LS.OLD_UNIVERSE and last.get(t, 0) >= 1.5)))
    A = {}
    try:
        ys = {LS.YF_SYM.get(t, t): t for t in names}
        D = yf.download(list(ys), period='3mo', interval='1d', group_by='ticker', progress=False, auto_adjust=False, threads=True)
        for sy, t in ys.items():
            q = (D[sy] if isinstance(D.columns, pd.MultiIndex) else D).dropna(subset=['Close']); q = q[q.index.tz_localize(None) < today] if q.index.tz is not None else q[q.index < today]
            tr = np.maximum(q.High - q.Low, np.maximum((q.High - q.Close.shift()).abs(), (q.Low - q.Close.shift()).abs())); A[t] = round(float((tr.ewm(alpha=1 / 14, adjust=False).mean() / q.Close).iat[-1]), 5)
    except Exception as e: log('daily ATRP fetch failed', str(e)[:80])
    log(f'LC universe: {len(names)} options-ratio names (ratio data through {thru:%Y-%m-%d})')
    return dict(names={t: A.get(t, float('nan')) for t in names}, ratio_thru=str(thru.date()))
_DAILY = {'day': None, 'q': {}}
def build_sc(today):
    """cross_watch's sub-$5 watch list for today (built ~04:00) + 2 years of daily bars for the daily vector."""
    lv = _load(CW.LV_F, {})
    if lv.get('built') != str(today.date()) or not lv.get('gate'): return None
    names = {t: round(float(v.get('atrp', float('nan'))), 5) for t, v in lv['gate'].items()}
    for t, p in (_load(DS.STATE_F, {}).get('pos') or {}).items(): names.setdefault(t, round(float(p.get('atrp') or float('nan')), 5))   # open daily positions stay tracked even above $5
    try: _DAILY.update(day=str(today.date()), q={t: q[q.index < today] for t, q in DS.get_daily(sorted(names)).items()})
    except Exception as e: log('small-cap daily bars failed', str(e)[:80])
    log(f'SC universe: {len(names)} sub-$5 watch-list names, daily bars for {len(_DAILY["q"])}')
    return dict(names=names)
def universes(today, U, force=False):
    if U.get('day') == str(today.date()) and not force and all(U.get(b) or not BOOKS[b]['on'] for b in BOOKS): return U
    U = dict(U, day=str(today.date()))
    if BOOKS['LC']['on'] and (force or not U.get('LC') or U.get('LC_day') != str(today.date())):
        try:
            x = build_lc(today)
            if x['names']: U['LC'], U['LC_day'] = x, str(today.date())
        except Exception as e: log('LC universe failed', str(e)[:100])
    if BOOKS['SC']['on'] and (force or not U.get('SC') or U.get('SC_day') != str(today.date()) or _DAILY['day'] != str(today.date())):
        x = build_sc(today)
        if x: U['SC'], U['SC_day'] = x, str(today.date())
    _save(UNI_F, U); return U

# ---------------------------------------------------------------- vector state on completed bars
def tf_bars(x15, tf):
    """x15: 15m bars (ET-naive start index). -> bars of tf with an 'end' column (the 15:30 1h bar and the 13:30 4h bar end at 16:00)."""
    q = x15 if tf == '15m' else CW._bars(x15, tf)
    q = q.copy(); q['end'] = np.minimum((q.index + STEP[tf]).values, (q.index.normalize() + pd.Timedelta('16h')).values); return q
_CACHE = {}
def _state(q, key, tf):
    if len(q) < MINBARS[tf]: return None
    ck = (q.index[-1], len(q), float(q.close.iat[-1]))
    if key is not None and _CACHE.get((key, tf), (None,))[0] == ck: return _CACHE[(key, tf)][1]
    reg, lev, atr, _ = DS.run_state_machine(q.assign(datetime=q.index)); reg, lev, atr = np.asarray(reg), np.asarray(lev), np.asarray(atr)
    i = len(q) - 1
    S = dict(start=q.index[i], end=pd.Timestamp(q.end.iat[i]), reg=int(reg[i]), prev=int(reg[i - 1]), lev=float(lev[i]), atr=float(atr[i]),
             trig=float(lev[i] + BREAK * atr[i]), stop=float(lev[i] - BREAK * atr[i]), close=float(q.close.iat[i]), q=q, regs=reg, levs=lev, atrs=atr)
    if key is not None: _CACHE[(key, tf)] = (ck, S)
    return S
def tf_state(x15, tf, B, key=None):
    """last COMPLETED tf bar at boundary B (complete = ends <= B and its last 15m sub-bar is in the data)."""
    q = tf_bars(x15, tf); have = set(x15.index)
    q = q[(q.end <= B) & np.array([(e - pd.Timedelta('15min')) in have for e in q.end])]
    return _state(q, key, tf)
def d_state(tk, x15, B, key=None):
    """daily vector: completed daily bars (index = session 09:30, end = 16:00) + today's session from the 15m bars once its 15:45 bar is in."""
    d = _DAILY['q'].get(tk)
    if d is None or len(d) < MINBARS['D']: return None
    q = d[['open', 'high', 'low', 'close', 'volume']].copy(); q.index = pd.DatetimeIndex(q.index) + pd.Timedelta('9h30min')
    if x15 is not None and len(x15):
        today = B.normalize(); t = x15[(x15.index >= today + pd.Timedelta('9h30min')) & (x15.index < today + pd.Timedelta('16h'))]
        if len(t) and (today + pd.Timedelta('15h45min')) in t.index and B >= today + pd.Timedelta('16h') and today + pd.Timedelta('9h30min') not in q.index:
            q.loc[today + pd.Timedelta('9h30min')] = [t.open.iat[0], t.high.max(), t.low.min(), t.close.iat[-1], t.volume.sum()]
    q = q.sort_index(); q['end'] = q.index.normalize() + pd.Timedelta('16h'); q = q[q.end <= B]
    return _state(q, key, 'D')
def cur_bar(tf, t):
    """start and end of the tf bar that contains time t (RTH)"""
    if tf == '15m': s = t.floor('15min')
    elif tf == 'D': return t.normalize() + pd.Timedelta('9h30min'), t.normalize() + pd.Timedelta('16h')
    else:
        m0 = t.normalize() + pd.Timedelta('9h30min'); s = m0 + ((t - m0) // STEP[tf]) * STEP[tf]
    return s, min(s + STEP[tf], s.normalize() + pd.Timedelta('16h'))

# ---------------------------------------------------------------- the rules for one 5m boundary
def decide(tk, tf, S, B, p5, pos, atrp, flip_done=False, pm_cut=840):
    """S = state of the last completed tf bar at B, p5 = close of the 5m bar ending at B (or None), pos = open position or None,
    flip_done = this flip bar was already acted on. -> (events, new_pos). Same rule as report 673's x5 book, plus FLIP for bar-close flips
    with no early 5m signal (the cross came on the bar's last 5m close, which IS the bar close)."""
    ev = []
    if pos is not None and not pos['conf'] and S['end'] >= pd.Timestamp(pos['bar_end']):     # the bar of the early buy has closed
        if S['start'] == pd.Timestamp(pos['bar_start']):
            if S['reg'] == 1: pos = dict(pos, conf=True); ev.append(('CONFIRMED', S['close'], S))
            else: ev.append(('FAILED', S['close'], S)); pos = None
        elif S['reg'] == 1: pos = dict(pos, conf=True); ev.append(('CONFIRMED', S['close'], S))   # missed the bar (data gap) and it is bull now
        else: ev.append(('FAILED', p5 if p5 is not None else S['close'], S)); pos = None
    if pos is not None and pos['conf'] and not ev:
        if S['reg'] != 1 and S['end'] > pd.Timestamp(pos['t_in']): ev.append(('SELL', S['close'], dict(S, why='close'))); pos = None
        elif p5 is not None and S['reg'] == 1 and p5 < S['stop'] and B > pd.Timestamp(pos['t_in']): ev.append(('SELL', p5, dict(S, why='5m'))); pos = None
    late = B.hour * 60 + B.minute >= pm_cut
    if pos is None and not ev and S['reg'] == 1 and S['prev'] != 1 and not flip_done and B - S['end'] <= pd.Timedelta('30min') and not late:
        pos = dict(tk=tk, tf=tf, t_in=str(S['end']), p_in=S['close'], bar_start=str(S['start']), bar_end=str(S['end']), conf=True, atrp=atrp, msg=None)
        ev.append(('FLIP', S['close'], S))
    elif pos is None and not ev and p5 is not None and S['reg'] != 1 and p5 > S['trig'] and not late:
        bs, be = cur_bar(tf, B - pd.Timedelta('5min'))
        if be > B and S['end'] <= bs:                                                         # bar still forming after this 5m close, and the state is current
            pos = dict(tk=tk, tf=tf, t_in=str(B), p_in=float(p5), bar_start=str(bs), bar_end=str(be), conf=False, atrp=atrp, msg=None)
            ev.append(('EARLY', p5, S))
    return ev, pos

# ---------------------------------------------------------------- texts and chart
def text(book, kind, tk, tf, price, B, S, pos, atrp):
    tfw = TFW[tf]; ent = pos.get('p_in') if pos else None; r = (price / ent - 1) if ent else None
    when = 'at the close (16:00)' if tf == 'D' else f"at {pd.Timestamp(pos['bar_end']):%H:%M}" if pos else ''
    if kind == 'EARLY':
        ctx = (f"Options-ratio name, daily ATRP {atrp:.1%}; levels use premarket + regular bars like the screener."
               if book == 'LC' else f"Sub-$5 watch list, daily ATRP {atrp:.1%}." + (" The after-close daily alert stays the backtested signal; this is the 5m-close early entry." if tf == 'D' else ''))
        return (f"⚡ EARLY BUY {tk} · {tfw} vector · 5m close {price:.4g} at {B:%H:%M} ET\n"
                f"Closed above the {tfw} bull trigger {S['trig']:.4g} (level {S['lev']:.4g} + 0.35 ATR). Not confirmed: the {tfw} bar closes {when}. "
                f"If it closes without flipping, sell at that close (failed break). Once confirmed, sell on a 5m close below the stop.\n{ctx} Alerts only.")
    if kind == 'CONFIRMED':
        return f"✅ CONFIRMED {tk} · {tfw} vector flipped bull on the {S['end']:%a %H:%M} close {price:.4g} ({r:+.1%} from the 5m buy). Stop: a 5m close below {S['stop']:.4g}."
    if kind == 'FAILED':
        return f"↩️ FAILED BREAK {tk} · the {tfw} bar closed {price:.4g} without flipping — sell ({r:+.1%} from the 5m buy {ent:.4g})."
    if kind == 'SELL':
        why = f"a 5m close {price:.4g} at {B:%H:%M} ET below the {tfw} stop {S['stop']:.4g}" if S.get('why') == '5m' else f"the {tfw} bar closed the vector bear at {price:.4g}"
        src = ' (from the after-close daily BUY)' if pos and pos.get('src') == 'daily' else ''
        tail = ' The daily close still decides the vector exit; this is the 5m-close sell.' if tf == 'D' and S.get('why') == '5m' else ''
        return f"\U0001f53b SELL {tk} · {tfw} vector · {why} ({r:+.1%} from the buy {ent:.4g} on {pd.Timestamp(pos['t_in']):%a %b %d %H:%M}{src}).{tail}"
    return ''
def chart(tk, tf, S, kind, price, B, pos):
    """5m candles (today + prior session, Yahoo) with the tf vector level / trigger and the signal marker. -> png path or None"""
    if not CHARTS: return None
    try:
        import yfinance as yf, live_screener as LS
        from matplotlib.figure import Figure; from matplotlib.patches import Rectangle          # no pyplot: other watchers draw charts in parallel threads
        b = yf.download(LS.YF_SYM.get(tk, tk), period='5d', interval='5m', prepost=False, progress=False, auto_adjust=False, threads=False)
        if isinstance(b.columns, pd.MultiIndex): b.columns = b.columns.get_level_values(0)
        b = b.dropna(subset=['Close']).rename(columns=str.lower); b.index = b.index.tz_convert(DS.ET).tz_localize(None); b = b[b.index < B]
        days = sorted(set(b.index.normalize()))[-2:]; X = b[b.index.normalize().isin(days)]
        if len(X) < 10: return None
        q = S['q']; ci = np.searchsorted(q.index.values, X.index.values, side='right') - 1; ok = ci >= 0
        rg = np.where(ok, S['regs'][np.clip(ci, 0, None)], 0); lv = np.where(ok, S['levs'][np.clip(ci, 0, None)], np.nan); tg = lv + BREAK * np.where(ok, S['atrs'][np.clip(ci, 0, None)], np.nan)
        BG, PANEL, GRID, T1, T2 = '#080c16', '#0f1626', '#1b2438', '#f1f5f9', '#94a3b8'; BULL, BEAR, LVL = '#3b82f6', '#fb7185', '#a3e635'
        n = len(X); x = np.arange(n); up = X.close.values >= X.open.values
        fig = Figure(figsize=(11, 5.6), dpi=130, facecolor=BG); ax = fig.add_subplot(111); ax.set_facecolor(PANEL); [s.set_color(GRID) for s in ax.spines.values()]; ax.tick_params(colors=T2, labelsize=8); ax.grid(color=GRID, lw=.5)
        for i in range(n):
            c = BULL if rg[i] == 1 else BEAR
            ax.plot([i, i], [X.low.iat[i], X.high.iat[i]], color=c, lw=.8); ax.add_patch(Rectangle((i - .36, min(X.open.iat[i], X.close.iat[i])), .72, max(abs(X.close.iat[i] - X.open.iat[i]), 1e-6), facecolor=c if up[i] else PANEL, edgecolor=c, lw=.6))
        if VLINE:
            ax.plot(x, np.where(rg == 1, lv, np.nan), color=LVL, lw=2, drawstyle='steps-post', label=f'{TFW[tf]} vector level (floor)')
            ax.plot(x, np.where(rg != 1, lv, np.nan), color=BEAR, lw=2, drawstyle='steps-post', label=f'{TFW[tf]} vector level (ceiling)')
            ax.plot(x, np.where(rg != 1, tg, np.nan), color=BEAR, lw=.9, ls='--', drawstyle='steps-post', label='bull trigger')
        if (kind == 'CONFIRMED') if not VLINE else kind in ('EARLY', 'CONFIRMED'): ax.axhline(S['stop'] if kind != 'EARLY' else S['trig'], color='#94a3b8', lw=.8, ls=':')
        ax.scatter([n - 1], [price], marker='^' if kind in ('EARLY', 'CONFIRMED') else 'v', s=140, color='#22c55e' if kind in ('EARLY', 'CONFIRMED') else '#f43f5e', edgecolor='white', zorder=9)
        if pos and pos.get('p_in') and kind in ('SELL', 'FAILED', 'CONFIRMED'):
            j = X.index.searchsorted(pd.Timestamp(pos['t_in'])) - 1
            if 0 <= j < n: ax.scatter([j], [pos['p_in']], marker='^', s=100, color='#22c55e', edgecolor='white', zorder=9)
        for d in days[1:]: ax.axvline(X.index.searchsorted(d) - .5, color=T2, lw=.6, alpha=.5)
        tl = [i for i, t in enumerate(X.index) if t.minute == 30 and t.hour in (9, 11, 13)]; ax.set_xticks(tl); ax.set_xticklabels([f"{X.index[i]:%a %H:%M}" for i in tl])
        lo, hi = X.low.min(), X.high.max(); ax.set_ylim(lo - (hi - lo) * .05, hi + (hi - lo) * .12); ax.set_xlim(-1, n + 1)
        ax.set_title(f'{tk}  |  {TFW[tf]} vector  |  {kind} {price:.4g} at {B:%a %b %d %H:%M} ET  |  5m candles', color=T1, fontsize=12, loc='left')
        ax.legend(loc='upper left', fontsize=7.5, facecolor=PANEL, edgecolor=GRID, labelcolor=T2)
        fig.tight_layout(); out = f'{LIVE}/fast_{tk}_{tf}_{kind}.png'; fig.savefig(out, facecolor=BG); return out
    except Exception as e: log('chart error', tk, str(e)[:80]); return None
def ng_tags(tk, tf):
    """Dec 22 2026: the neg-gamma channel became the EXPECTED-MOVE channel (expmove.py). Its model scores the CLOSED flip bar (range, volume, distance to the level),
    which a 5m early signal does not have yet, so early buys are no longer posted there: live_screener.post_neg_gamma posts the top-fifth flips at the bar close."""
    return []

# ---------------------------------------------------------------- data
def _sess(x, first):
    m = x.index.hour * 60 + x.index.minute; return x[(m >= first) & (m < 960) & (x.index.dayofweek < 5)]
def _et(df):
    x = df.copy(); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert(DS.ET).dt.tz_localize(None)
    return x.drop_duplicates('datetime', keep='last').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]
def x15_all(names, B, first=240, store=True):
    """completed 15m bars at B. LC: the bars the large-cap screener stores (live/{tk}_15m.parquet). SC: cross_watch's last pull if it is <= 6 min old.
    Anything missing or stale is fetched here (Webull, else Yahoo)."""
    out, need = {}, []
    raw = getattr(CW, '_RAW15', {}) if not store else {}
    fresh = not store and time.time() - raw.get('t', 0) <= 360
    for tk in names:
        try:
            if store: x = _et(pd.read_parquet(f'live/{tk}_15m.parquet'))
            elif fresh and tk in raw.get('x', {}): x = raw['x'][tk]
            else: raise KeyError(tk)
            x = _sess(x, first); x = x[x.index + pd.Timedelta('15min') <= B]
            if len(x) >= 300 and x.index[-1] + pd.Timedelta('30min') >= B.floor('15min'): out[tk] = x; continue
        except Exception: pass
        need.append(tk)
    if need:
        got = {}
        if WF.enabled():
            try: got = {tk: df for tk, df in WF.bars15(need, count=1200).items()}
            except Exception as e: log('webull bars error', str(e)[:80])
        rest = [t for t in need if t not in got]
        if rest:
            import yfinance as yf, live_screener as LS
            for i in range(0, len(rest), 40):
                ch = rest[i:i + 40]; ys = {LS.YF_SYM.get(t, t): t for t in ch}
                try: X = yf.download(list(ys), period='60d', interval='15m', prepost=first < 570, group_by='ticker', progress=False, auto_adjust=False, threads=False)
                except Exception as e: log('yahoo 15m error', str(e)[:80]); continue
                for sy, tk in ys.items():
                    try:
                        y = (X[sy] if isinstance(X.columns, pd.MultiIndex) else X).dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]
                        y = y.reset_index(); y.columns = ['datetime'] + list(y.columns[1:]); got[tk] = y
                    except Exception: pass
                time.sleep(1)
        for tk, df in got.items():
            try:
                x = _sess(_et(df), first); x = x[x.index + pd.Timedelta('15min') <= B]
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
    import yfinance as yf, live_screener as LS; out = {}
    for i in range(0, len(names), 40):
        ch = names[i:i + 40]; ys = {LS.YF_SYM.get(t, t): t for t in ch}
        try: X = yf.download(list(ys), period='1d', interval='5m', group_by='ticker', progress=False, auto_adjust=False, threads=False)
        except Exception as e: log('yahoo 5m error', str(e)[:80]); continue
        for sy, tk in ys.items():
            try:
                x = (X[sy] if isinstance(X.columns, pd.MultiIndex) else X).dropna(subset=['Close']); x.index = x.index.tz_convert(DS.ET).tz_localize(None)
                k = B - pd.Timedelta('5min')
                if k in x.index: out[tk] = float(x.Close.at[k])
            except Exception: pass
        time.sleep(.5)
    return out
def sync_daily_positions(st):
    """SC: open positions from the after-close daily BUY alert (daily_small state) are tracked so a 5m close below the daily stop posts a sell."""
    P = _load(DS.STATE_F, {}).get('pos') or {}; sold = st.setdefault('sold_D', {})
    for tk, p in P.items():
        k = f'SC|{tk}|D'
        if k in st['pos'] or sold.get(tk) == str(p.get('day')): continue
        day = pd.Timestamp(str(p.get('day'))[:10]); st['pos'][k] = dict(tk=tk, tf='D', t_in=str(day + pd.Timedelta('16h')), p_in=float(p['px']), bar_start=str(day + pd.Timedelta('9h30min')),
                                                                         bar_end=str(day + pd.Timedelta('16h')), conf=True, atrp=p.get('atrp'), msg=None, src='daily', day=str(p.get('day')))
    for k in [k for k, v in st['pos'].items() if v.get('src') == 'daily' and v['tk'] not in P]: st['pos'].pop(k)    # the daily job closed it
    for tk in [t for t in sold if t not in P]: sold.pop(tk)

# ---------------------------------------------------------------- one boundary, one book
def step(B, U, st, X15, book='LC', dry=False, p5_fn=p5_all, post_fn=post, sink=None, state_fn=None):
    """B = the 5m boundary just closed. U = the book's universe {'names': {tk: atrp}}. X15 = {tk: completed 15m bars at B}."""
    cfg = BOOKS[book]; states = {}
    if book == 'SC' and not dry: sync_daily_positions(st)
    names = set(U['names']) | {k.split('|')[1] for k in st['pos'] if k.startswith(book + '|')}
    for tk in names:
        for tf in cfg['tfs']:
            if state_fn is not None: S = state_fn(tk, tf, B)
            elif tf == 'D': S = d_state(tk, X15.get(tk), B, key=f'{book}|{tk}')
            elif tk in X15: S = tf_state(X15[tk], tf, B, key=f'{book}|{tk}')
            else: S = None
            if S is not None: states[(tk, tf)] = S
    opening = B.hour * 60 + B.minute <= 580                                                        # 09:35 / 09:40: overnight gaps, check every bear name
    pxf = {tk: (X15[tk].close.iat[-1] if tk in X15 and len(X15[tk]) else None) for tk in names}      # freshest completed price for the near test
    cand = {tk for (tk, tf), S in states.items() if f'{book}|{tk}|{tf}' in st['pos'] or (S['reg'] != 1 and (opening or (pxf.get(tk) or S['close']) >= S['trig'] - NEAR_ATR * S['atr']))}
    P = p5_fn(cand, B) if cand else {}
    ch = cfg['chan']()
    for (tk, tf), S in states.items():
        try:
            key = f'{book}|{tk}|{tf}'; pos = st['pos'].get(key); atrp = U['names'].get(tk, (pos or {}).get('atrp') or float('nan'))
            fb = f"{key}|{S['start']}"; ev, new = decide(tk, tf, S, B, P.get(tk), pos, atrp, flip_done=fb in st.setdefault('flipbars', []), pm_cut=cfg['pm_cut'])
            if any(k in ('CONFIRMED', 'FLIP') for k, _, _ in ev): st['flipbars'].append(fb)
            for kind, price, SS in ev:
                sk = f"{key}|{kind}|{B}"
                if sk in st['seen']: continue
                st['seen'].append(sk)
                ref = new if kind in ('EARLY', 'FLIP') else pos
                if sink is not None: sink.append(dict(book=book, tk=tk, tf=tf, kind=kind, t=B, price=float(price), p_in=(ref or {}).get('p_in')))
                if kind == 'SELL' and (pos or {}).get('src') == 'daily': st.setdefault('sold_D', {})[tk] = pos.get('day')
                if dry or kind == 'FLIP': continue                                                 # bar-close flips are posted by the screeners themselves
                _save(ST_F, dict(st, pos={**st['pos'], **({key: new} if new else {})}))          # write-ahead: never re-post after a crash
                txt = text(book, kind, tk, tf, float(price), B, SS, ref, atrp); png = chart(tk, tf, SS, kind, float(price), B, ref)
                if kind == 'EARLY':                                                                # Dec 10 2026: VIX gate state shown (not blocking: the 5m alerts are untested, report 699)
                    try:
                        import risk_gate as RG; txt += '\n' + RG.vix_line()
                        if book == 'SC':                                                           # Dec 10 2026 (Rey): SPY CTA flow tag on the small-cap book (703), prior close
                            cg = RG.spy_cta(B, same_close=False); txt += '\n' + RG.cta_line(cg)
                            if not dry: RG.log_cta_tag(tk, B, float(price), cg, f'fast_watch_{tf}')
                    except Exception as e: log('gate / cta line', str(e)[:60])
                mid = post_fn(txt, png, reply_to=(pos or {}).get('msg') if kind != 'EARLY' else None, channel=ch)
                if kind == 'SELL' and book == 'SC':                                                # Dec 22 2026: exit of a sub-$5 flip the expected-move channel posted (reply under it)
                    try: import expmove as EM; EM.exit_post(f"sc|{tk}|{tf}", txt, [png] if png else [])
                    except Exception as e: log('expmove exit', str(e)[:60])
                if kind == 'EARLY' and new is not None:
                    new['msg'] = mid
                    if cfg['ng'] and (os.getenv('NEGGAMMA_CHANNEL_ID') or os.getenv('NEGGAMMA_WEBHOOK_URL')):
                        tg = ng_tags(tk, tf)
                        if tg: new['ng'] = post_fn(f"[{', '.join(tg)}] " + txt, png, channel=os.getenv('NEGGAMMA_CHANNEL_ID'), hook=os.getenv('NEGGAMMA_WEBHOOK_URL')) or 'posted'
                elif (pos or {}).get('ng'): post_fn(txt, png, reply_to=pos['ng'] if pos['ng'] != 'posted' else None, channel=os.getenv('NEGGAMMA_CHANNEL_ID'), hook=os.getenv('NEGGAMMA_WEBHOOK_URL'))
                log(book, kind, tk, tf, f'{price:.4g}')
            if new is None: st['pos'].pop(key, None)
            else: st['pos'][key] = new
        except Exception as e: log('step error', book, tk, tf, str(e)[:100])
    st['seen'] = st['seen'][-4000:]; st['flipbars'] = st.get('flipbars', [])[-4000:]
    return states

def run_loop():
    if os.getenv('FASTWATCH_OFF') == '1': return log('off (FASTWATCH_OFF=1)')
    log('up', 'webull feed' if WF.enabled() else 'Yahoo bars (Webull feed off)', '|', ', '.join(f"{b} -> {BOOKS[b]['chan']() or 'NO CHANNEL'}" for b in BOOKS if BOOKS[b]['on']))
    done = None; X = {b: {} for b in BOOKS}; xt = {b: None for b in BOOKS}; u_try = 0; U = _load(UNI_F, {})
    while True:
        try:
            n = DS.now_et(); m = n.hour * 60 + n.minute
            if n.weekday() >= 5 or not (540 <= m <= 965): time.sleep(60); continue
            if time.time() - u_try > 600 and (U.get('day') != str(n.date()) or any(BOOKS[b]['on'] and U.get(f'{b}_day') != str(n.date()) for b in BOOKS) or (BOOKS['SC']['on'] and _DAILY['day'] != str(n.date()))):
                u_try = time.time(); U = universes(n.normalize(), U)                                # at most one rebuild try per 10 min
            B = n.floor('5min'); bm = B.hour * 60 + B.minute; lag = 15 if WF.enabled() else 45
            if 575 <= bm <= 960 and B != done and (n - B).total_seconds() >= lag:
                st = _load(ST_F, {'pos': {}, 'seen': []}); retry = False
                for b, cfg in BOOKS.items():
                    if not cfg['on'] or not (U.get(b) or {}).get('names'): continue
                    names = set(U[b]['names']) | {k.split('|')[1] for k in st['pos'] if k.startswith(b + '|')}
                    newest = max((x.index[-1] for x in X[b].values()), default=None)
                    stale = newest is None or newest + pd.Timedelta('15min') < B.floor('15min')
                    if xt[b] is None or B.minute % 15 == 0 or stale or B - xt[b] >= pd.Timedelta('15min'):
                        X[b] = x15_all(names, B, first=cfg['first'], store=cfg['store']); xt[b] = B
                        newest = max((x.index[-1] for x in X[b].values()), default=None)
                        if B.minute % 15 == 0 and (newest is None or newest + pd.Timedelta('15min') < B) and (n - B).total_seconds() < 150:
                            log(f'{b}: 15m bar ending {B:%H:%M} not published yet: retry'); retry = True; xt[b] = None; continue
                    try: step(B, U[b], st, X[b], book=b)
                    finally: _save(ST_F, st)
                if retry: time.sleep(20); continue
                done = B
        except Exception as e: log('error', str(e)[:150]); time.sleep(30)
        time.sleep(5)

# ---------------------------------------------------------------- replay (validation of the rules against report 673, LC book, RTH bars, no posts)
def replay(days=10, names=None, pm_cut=9999):
    """the vector is causal (pivots confirm after their right-hand bars), so states are computed once on the full history and read at each boundary."""
    import yfinance as yf
    U = _load(UNI_F, {}); base = (U.get('LC') or build_lc(DS.now_et().normalize()))['names']; names = names or list(base)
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
    st = {'pos': {}, 'seen': []}; sink = []; Ub = dict(names={k: base.get(k, float('nan')) for k in names})
    p5 = lambda cand, B_: {tk: float(B5[tk].close.at[B_ - pd.Timedelta('5min')]) for tk in cand if tk in B5 and (B_ - pd.Timedelta('5min')) in B5[tk].index}
    BOOKS['LC'] = dict(BOOKS['LC'], pm_cut=pm_cut)
    for B in bounds: step(B, Ub, st, {}, book='LC', dry=True, p5_fn=p5, sink=sink, state_fn=state_fn)
    return pd.DataFrame(sink), st

if __name__ == '__main__':
    if '--universe' in sys.argv:
        U = universes(DS.now_et().normalize(), {}, force=True); print({b: len((U.get(b) or {}).get('names', {})) for b in BOOKS})
    elif '--replay' in sys.argv:
        d = int(sys.argv[sys.argv.index('--replay') + 1]); E, st = replay(d)
        pd.set_option('display.width', 200); print(E.to_string()); print('open positions:', list(st['pos']))
    else: run_loop()
