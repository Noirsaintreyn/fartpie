"""Dec 26 2026 (Rey): "add the forced buying to the large cap screener, only signal the indexes for that trade". Research 903 (fartpie xs/report_903_index_flows.py).

Forced-flow (calendar) trades on the INDEX ETFs only, posted in #large-cap (LARGECAP_CHANNEL_ID). Alerts only: never an order, not in the book ledger, no slots.
Models = prop_live.model_trades, the same code as the NQ prop engine (research 894), run on each ETF's own 15m RTH vector (09:30-15:45 bar opens):
  MEPM-V15  last session of the month, a 15m flip closing after the London 16:00 fix and by 15:45 ET, side = against REL (SPY minus ACWX month-to-date,
            through the prior close): US beat the world -> pensions/global funds sell US into the fix -> short; US lagged -> long.
  MEAM-V15  last session, a 15m flip closing 09:45 .. the fix, side = against SPY month-to-date (rebalancing against the month's move).
  TOM-V15   first 3 sessions of the month, bull flips closing 09:45 .. 15:45 (new-month cash buying the index).
Entry = the flip bar's close; exit = the close of the bar that flips the vector back, or the 16:00 close. No extra stop (903b: a stop on a 15m close beyond
  level -/+ 1 ATR never fires before the flip-back; a touch stop helped QQQ and hurt SPY 2019-21, so the tested exits stay).
903 pass rule (combined positive in 2019-21 and in 2018 + 2022+; a model negative in the test years is left out):
  QQQ  MEPM-V15, TOM-V15          (MEAM-V15 out: -0.003%/trade 2018 + 2022+)
  SPY  MEPM-V15, MEAM-V15, TOM-V15
Runs only on flow days (last session, first 3 sessions). INDEXFLOW_OFF=1 disables it; INDEXFLOW_CHANNEL_ID overrides the channel.
  python3 index_flow.py --replay      replay the last ~60 sessions of Yahoo 15m bars bar by bar (no posts) and check against model_trades on the full series
"""
import json, os, sys, time
import datetime as dt
import numpy as np, pandas as pd
import daily_small as DS                      # now_et, LIVE
import prop_live as PL                        # calendar, day inputs, model_trades (shared with the NQ prop engine)
from vector_pine import run_state_machine     # prop_live puts xs/ on sys.path

MODELS = {'QQQ': ('MEPM-V15', 'TOM-V15'), 'SPY': ('MEPM-V15', 'MEAM-V15', 'TOM-V15')}
STATS = {  # research 903, 2018-26 RTH 15m, % per trade after 2 bp
    'QQQ|MEPM-V15': dict(n=16, win=.81, avg=.67, n22=8, avg22=1.25, worst=-.35), 'QQQ|TOM-V15': dict(n=76, win=.63, avg=.23, n22=45, avg22=.15, worst=-2.43),
    'SPY|MEPM-V15': dict(n=19, win=.68, avg=.47, n22=7, avg22=1.0, worst=-.41), 'SPY|MEAM-V15': dict(n=16, win=.56, avg=.21, n22=8, avg22=.37, worst=-.41),
    'SPY|TOM-V15': dict(n=77, win=.55, avg=.10, n22=38, avg22=.08, worst=-1.64)}
NAME = {'MEPM-V15': 'Month-end fix flow (PM)', 'MEAM-V15': 'Month-end rebalance (AM)', 'TOM-V15': 'Turn of month'}
WINDOW = 1500
LIVE = DS.LIVE; ST_F = f'{LIVE}/index_flow_state.json'
CHARTS = os.getenv('INDEXFLOW_CHARTS', '1') != '0'
def log(*a): print(DS.now_et().strftime('%H:%M:%S ET'), 'index_flow', *a, flush=True)
def _load(f, d):
    try: return json.load(open(f))
    except Exception: return d
def _save(f, d):
    tmp = f + '.tmp'
    with open(tmp, 'w') as h: json.dump(d, h, default=str)
    os.replace(tmp, f)
def channel(): return os.getenv('INDEXFLOW_CHANNEL_ID') or os.getenv('LARGECAP_CHANNEL_ID') or os.getenv('VECTOR_CHANNEL_ID')
def early_close(d):
    """NYSE 13:00 closes: the day after Thanksgiving, Dec 24 and Jul 3 on weekdays (research 903 dropped half days, so no flow signals on them)"""
    if d.weekday() >= 5: return False
    if (d.month, d.day) in ((12, 24), (7, 3)): return True
    th = [x for x in pd.date_range(dt.date(d.year, 11, 1), dt.date(d.year, 11, 30)) if x.weekday() == 3][3].date()
    return d == th + dt.timedelta(days=1)
def flow_day(d): return (d == PL.last_session_of_month(d) or PL.first3(d)) and not early_close(d)


# ---------------------------------------------------------------- bars (RTH 15m, t = bar open, ET naive), kept per ETF on the disk
def _rth(df):
    """{datetime UTC, open, high, low, close, volume} -> RTH 15m bars with t = bar open ET"""
    x = df.copy(); x['t'] = pd.to_datetime(x['datetime'], utc=True).dt.tz_convert(DS.ET).dt.tz_localize(None)
    m = x.t.dt.hour * 60 + x.t.dt.minute
    return x[(m >= 570) & (m <= 945) & (m % 15 == 0)][['t', 'open', 'high', 'low', 'close', 'volume']]
def _store_f(tk): return f'{LIVE}/index_flow_{tk}_15m.csv'
def load_bars(tk):
    try: return pd.read_csv(_store_f(tk), parse_dates=['t'])
    except Exception: return pd.DataFrame(columns=['t', 'open', 'high', 'low', 'close', 'volume'])
_SEED = {}
def refresh(now):
    """add newly CLOSED RTH bars (Webull feed, Yahoo fallback); seed 60 days from Yahoo when the store is short. -> {tk: bars}"""
    import cross_watch as CW
    out = {}; day = str(now.date())
    short = [tk for tk in MODELS if len(load_bars(tk)) < WINDOW or _SEED.get(tk) != day]     # Yahoo 60d once a day too: fills any gap since the last flow day
    feeds = [CW.yahoo_bars15(short)] if short else []
    for tk in short: _SEED[tk] = day
    feeds.append(CW._bars15(list(MODELS)))
    for tk in MODELS:
        B = load_bars(tk)
        for F in feeds:
            if tk in F and len(F[tk]): B = pd.concat([B, _rth(F[tk])])
        nn = now.tz_localize(None) if getattr(now, 'tzinfo', None) else now
        B = B[B.t + pd.Timedelta('15min') <= nn]                                     # closed bars only
        B = B.dropna(subset=['close']).sort_values('t').drop_duplicates('t', keep='last').tail(20000)
        B.to_csv(_store_f(tk), index=False); out[tk] = B.reset_index(drop=True)
    return out


# ---------------------------------------------------------------- one bar close
_INFO = {}
def info_for(d):
    if _INFO.get('day') == str(d): return _INFO['v']
    v = dict(day=str(d), ld=d == PL.last_session_of_month(d), tom=PL.first3(d), fix=PL.fix_minute(d))
    if v['ld']:
        try: x = PL.daily_inputs(d); v.update(pm_side=-int(np.sign(x['rel'])), am_side=-int(np.sign(x['spym'])), rel=x['rel'], spym=x['spym'])
        except Exception as e: v.update(pm_side=0, am_side=0, err=str(e)[:100]); log('daily inputs failed', str(e)[:100])
    _INFO.update(day=str(d), v=v); return v
def step(bars, st, post_fn=None, dry=False):
    """bars: {tk: RTH 15m bars}. Posts entries/exits for the newest closed bar of each ETF. -> list of (kind, tk, model, text)"""
    out = []
    for tk, B in bars.items():
        if len(B) < 260: continue
        q = B.tail(WINDOW).reset_index(drop=True); reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=np.arange(len(q))))
        reg = np.asarray(reg); lv = np.asarray(lv, float); atr = np.asarray(atr, float); i = len(q) - 1
        tb = pd.Timestamp(q.t.iat[i]); d = tb.date(); key_bar = f'{tk}|{tb}'
        if key_bar in st.setdefault('seen', []): continue
        st['seen'] = (st['seen'] + [key_bar])[-400:]
        is_last = tb.hour * 60 + tb.minute == 945; px = float(q.close.iat[i]); end = tb + pd.Timedelta('15min')
        for k, p in list(st.setdefault('pos', {}).items()):                     # exits: flip back, or the 15:45 bar (closes 16:00)
            if not k.startswith(tk + '|'): continue
            if int(reg[i]) != int(p['side']) or is_last or str(d) != p['day']:
                r = p['side'] * (px / p['entry'] - 1); why = '16:00 close (flat by the close)' if is_last or str(d) != p['day'] else f'the 15m vector flipped back on the {end:%H:%M} close'
                txt = f"🏁 EXIT {tk} · {NAME[p['model']]} {'long' if p['side'] > 0 else 'short'} · {why} at {px:.2f} ({r:+.2%} from {p['entry']:.2f})"
                st['pos'].pop(k); out.append(('EXIT', tk, p['model'], txt))
                if post_fn and not dry: post_fn(txt, None, reply_to=p.get('msg'), channel=channel())
        sd = 1 if (reg[i] == 1 and reg[i - 1] != 1) else -1 if (reg[i] == -1 and reg[i - 1] != -1) else 0
        if not sd or is_last or not flow_day(d): continue
        inf = info_for(d)
        got = [x for x in PL.model_trades(q, reg, lambda dd: inf if str(dd) == inf['day'] else None, live=True) if x['i_entry'] == i and x['model'] in MODELS[tk]]
        for x in got:
            k = f"{tk}|{x['model']}"
            if k in st['pos']: continue
            stop = float(lv[i]) if np.isfinite(lv[i]) else None
            txt = entry_text(tk, x['model'], sd, px, end, stop, inf)
            png = chart(tk, q, reg, i, sd, px) if (post_fn and not dry and CHARTS) else None
            mid = post_fn(txt, png, channel=channel()) if (post_fn and not dry) else None
            st['pos'][k] = dict(model=x['model'], side=sd, entry=px, t=str(end), day=str(d), msg=mid); out.append(('ENTRY', tk, x['model'], txt))
    return out
def entry_text(tk, model, sd, px, end, stop, inf):
    s = STATS[f'{tk}|{model}']; side = 'LONG' if sd > 0 else 'SHORT'
    if model == 'MEPM-V15':
        why = (f"last session of the month, after the London 16:00 fix. US {'beat' if inf.get('rel', 0) > 0 else 'lagged'} the rest of the world this month "
               f"(SPY minus ACWX month-to-date {inf.get('rel', 0):+.1%}), so global funds rebalance {'out of' if sd < 0 else 'into'} US stocks into the close.")
    elif model == 'MEAM-V15':
        why = (f"last session of the month, morning before the London fix. SPY is {inf.get('spym', 0):+.1%} month-to-date; month-end rebalancing trades against the month's move.")
    else:
        why = "first 3 sessions of the month: new-month cash (payroll / retirement contributions, fund inflows) buying the index."
    act = 'buy' if sd > 0 else 'short (or puts / an inverse ETF)'
    return (f"🏦 FORCED FLOW · {tk} · {side} · 15m close {px:.2f} at {end:%H:%M} ET\n"
            f"{NAME[model]}: {why} Entered on the 15m vector's {'bull' if sd > 0 else 'bear'} flip — {act} at this close.\n"
            f"Exit: the close of the 15m bar that flips the vector back, or the 16:00 close (same day, never held overnight)."
            + (f" The 15m vector level is {stop:.2f} now (it trails); a 15m close back through it is the exit." if stop else '') + "\n"
            f"Backtest on {tk} 2018-26: {s['n']} trades, {s['win']:.0%} win, {s['avg']:+.2f}% avg ({s['avg22']:+.2f}% since 2022, {s['n22']} trades), worst {s['worst']:+.2f}%. "
            f"Index-only alert — not in the large-cap book.")


# ---------------------------------------------------------------- chart: 5m candles (today + prior session) coloured by the 15m vector
def chart(tk, q, reg, i, sd, px):
    try:
        import yfinance as yf
        from matplotlib.figure import Figure; from matplotlib.patches import Rectangle
        end = pd.Timestamp(q.t.iat[i]) + pd.Timedelta('15min')
        b = yf.download(tk, period='5d', interval='5m', prepost=False, progress=False, auto_adjust=False, threads=False)
        if isinstance(b.columns, pd.MultiIndex): b.columns = b.columns.get_level_values(0)
        b = b.dropna(subset=['Close']).rename(columns=str.lower); b.index = b.index.tz_convert(DS.ET).tz_localize(None); b = b[b.index < end]
        days = sorted(set(b.index.normalize()))[-2:]; X = b[b.index.normalize().isin(days)]
        if len(X) < 10: return None
        ci = np.searchsorted(pd.DatetimeIndex(q.t).values, X.index.values, side='right') - 1; rg = np.where(ci >= 0, reg[np.clip(ci, 0, None)], 0)
        BG, PANEL, GRID, T1, T2 = '#080c16', '#0f1626', '#1b2438', '#f1f5f9', '#94a3b8'; BULL, BEAR = '#3b82f6', '#fb7185'
        n = len(X); up = X.close.values >= X.open.values
        fig = Figure(figsize=(11, 5.6), dpi=130, facecolor=BG); ax = fig.add_subplot(111); ax.set_facecolor(PANEL); [s.set_color(GRID) for s in ax.spines.values()]; ax.tick_params(colors=T2, labelsize=8); ax.grid(color=GRID, lw=.5)
        for j in range(n):
            c = BULL if rg[j] == 1 else BEAR
            ax.plot([j, j], [X.low.iat[j], X.high.iat[j]], color=c, lw=.8); ax.add_patch(Rectangle((j - .36, min(X.open.iat[j], X.close.iat[j])), .72, max(abs(X.close.iat[j] - X.open.iat[j]), 1e-6), facecolor=c if up[j] else PANEL, edgecolor=c, lw=.6))
        ax.scatter([n - 1], [px], marker='^' if sd > 0 else 'v', s=150, color='#22c55e' if sd > 0 else '#f43f5e', edgecolor='white', zorder=9)
        for dd in days[1:]: ax.axvline(X.index.searchsorted(dd) - .5, color=T2, lw=.6, alpha=.5)
        tl = [j for j, t in enumerate(X.index) if t.minute == 30 and t.hour in (9, 11, 13)]; ax.set_xticks(tl); ax.set_xticklabels([f"{X.index[j]:%a %H:%M}" for j in tl])
        lo, hi = X.low.min(), X.high.max(); ax.set_ylim(lo - (hi - lo) * .05, hi + (hi - lo) * .12); ax.set_xlim(-1, n + 1)
        ax.set_title(f"{tk}  |  forced flow  |  {'LONG' if sd > 0 else 'SHORT'} {px:.2f} at {end:%a %b %d %H:%M} ET  |  5m candles, 15m vector colours", color=T1, fontsize=12, loc='left')
        fig.tight_layout(); out = f'{LIVE}/index_flow_{tk}.png'; fig.savefig(out, facecolor=BG); return out
    except Exception as e: log('chart error', tk, str(e)[:80]); return None


# ---------------------------------------------------------------- loop (screener_service thread)
def run_loop():
    if os.getenv('INDEXFLOW_OFF') == '1': return log('off (INDEXFLOW_OFF=1)')
    import fast_watch as FW; import webull_feed as WF
    log('up ->', channel() or 'NO CHANNEL', '|', ', '.join(f"{k}: {'/'.join(v)}" for k, v in MODELS.items()))
    done = None
    while True:
        try:
            n = DS.now_et(); m = n.hour * 60 + n.minute; d = n.date()
            if n.weekday() >= 5 or not PL.is_session(d) or not flow_day(d) or not (584 <= m <= 965): time.sleep(60); continue
            B = n.floor('15min'); lag = 15 if WF.enabled() else 45
            if B != done and 585 <= B.hour * 60 + B.minute <= 960 and (n - B).total_seconds() >= lag:
                bars = refresh(n); newest = min(pd.Timestamp(x.t.iat[-1]) for x in bars.values() if len(x)) if bars else None
                if newest is None or newest + pd.Timedelta('15min') < B.tz_localize(None):
                    if (n - B).total_seconds() < 240: log(f'bar ending {B:%H:%M} not published yet: retry'); time.sleep(20); continue
                st = _load(ST_F, {'pos': {}, 'seen': []})
                try:
                    for kind, tk, mdl, txt in step(bars, st, post_fn=FW.post): log(kind, tk, mdl)
                finally: _save(ST_F, st)
                done = B
        except Exception as e: log('error', str(e)[:150]); time.sleep(30)
        time.sleep(10)


# ---------------------------------------------------------------- replay check
def replay():
    import cross_watch as CW
    F = CW.yahoo_bars15(list(MODELS)); bars = {tk: _rth(F[tk]).reset_index(drop=True) for tk in MODELS if tk in F}
    st = {'pos': {}, 'seen': []}; got = []
    for tk, B in bars.items():
        days = sorted(set(B.t.dt.date))
        for j in range(int(os.getenv("IF_REPLAY_START", WINDOW // 2)), len(B)):
            d = B.t.iat[j].date()
            if not flow_day(d): continue
            for kind, t_, mdl, txt in step({tk: B.iloc[:j + 1]}, st, dry=True): got.append((kind, tk, mdl, str(B.t.iat[j]), txt.split('\n')[0]))
        # research path on the same bars (full series, not windowed)
        reg = np.asarray(run_state_machine(B[['open', 'high', 'low', 'close']].assign(datetime=np.arange(len(B))))[0])
        res = [x for x in PL.model_trades(B, reg, lambda dd: info_for(dd) if flow_day(dd) else None) if x['model'] in MODELS[tk] and x["t_entry"] >= B.t.iat[int(os.getenv("IF_REPLAY_START", WINDOW // 2))]]
        live_e = sorted((g[3], g[2]) for g in got if g[0] == 'ENTRY' and g[1] == tk)
        res_e = sorted((str(x['t_entry'] - pd.Timedelta('15min')), x['model']) for x in res)
        print(f'{tk}: {len(B)} bars {B.t.iat[0]:%b %d}..{B.t.iat[-1]:%b %d}; live-replay entries {len(live_e)}, research entries {len(res_e)}, identical: {live_e == res_e}')
        for e in res: print('   research', e['model'], e['t_entry'], 'long' if e['side'] > 0 else 'short', f"{e['entry']:.2f} -> {e['exit'] if e['exit'] else 'open'} ({e['why']})")
    for g in got: print('  ', g[0], g[1], g[2], g[3], '|', g[4])


if __name__ == '__main__':
    if '--replay' in sys.argv: replay()
