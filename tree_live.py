"""Jan 2 2027 (Rey: "yea lets do tier a only ... delete the big trades replace it with this"): the TIER A tree, live, in the old big-trades (expected-move) channel.
Research: 981 / 993 / 995 / 996 (SAVED_MODEL_TREE.md in the research repo).
  Entry : a 15m regular-hours vector BULL flip, bought at the flip bar's close, when the last COMPLETED weekly vector is bull, daily bear, 4h bull and 1h bull
          (1h bins on :30, 4h bins 09:30 / 13:30, as in research).
  Book  : 4 slots (25% each), one position per stock, first signals first (same bar: alphabetical). No options-ratio filter; 86 large caps (live_data/tree_universe.txt).
  Exit  : the 4h vector turning non-bull at a 4h close (13:30 / 16:00 ET), or - if SPY's daily vector was bull at entry - the close of the first day SPY's daily
          vector is bear. Whichever comes first.
Data: Yahoo (15m RTH bars kept on disk and merged every run; 1h 730 days and daily 10 years refreshed once a day). Own process: yfinance is not thread-safe.
  python tree_live.py --mode prep|scan|preview|close|intro|seed|status [--dry]
Exit codes: 0 ok, 3 = the bar the mode needs is not in the feed yet (the caller retries), 1 = error."""
import argparse, json, os, sys, time, datetime as dt
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, 'xs'))
try:
    from dotenv import load_dotenv; load_dotenv(os.path.join(HERE, '.env')); load_dotenv(os.path.join(HERE, 'discord_bot', '.env'))
except Exception: pass
from vector_pine import run_state_machine

ET = 'America/New_York'; SLOTS = 4; MIN15 = 600                                  # research: no 15m flip before bar 600 of the history
LIVE = os.getenv('LIVE_DIR', os.path.join(HERE, 'live')); TD = os.path.join(LIVE, 'tree'); os.makedirs(TD, exist_ok=True)
LEDGER = os.path.join(LIVE, 'tree_ledger.json'); B15F = os.path.join(TD, 'b15.pkl'); H1F = os.path.join(TD, 'h1.pkl'); D1F = os.path.join(TD, 'd1.pkl')
BT_JSON = os.path.join(HERE, 'live_data', 'tree_backtest.json'); BT_PNG = os.path.join(HERE, 'live_data', 'tree_backtest.png'); HM_PNG = os.path.join(HERE, 'live_data', 'tree_heatmap.png')
UNIV = open(os.path.join(HERE, 'live_data', 'tree_universe.txt')).read().split()
YF_SYM = {'BRKB': 'BRK-B', 'BFB': 'BF-B'}
AGG = dict(open='first', high='max', low='min', close='last', volume='sum')
BG, PANEL, T1, MUT, GRID, BLUE, CRIT, GOLD = '#05080f', '#0a1322', '#dfe7f1', '#7d8ca0', '#1a2638', '#3d93ff', '#ff4d5e', '#d4a84b'


def log(*a): print(pd.Timestamp.now(tz=ET).strftime('%H:%M:%S ET'), 'tree', *a, flush=True)
def now_et(): return pd.Timestamp.now(tz=ET).tz_localize(None)


# ------------------------------------------------------------------ engine (pure: frames in, states / signals / exits out; tested against research in 996c)
def rth(df):
    if df is None or not len(df): return df
    mm = df.index.hour * 60 + df.index.minute; return df[(mm >= 570) & (mm < 960) & (df.index.dayofweek < 5)]
def bin1h(ix): mm = ix.hour * 60 + ix.minute; return ix.normalize() + pd.to_timedelta((mm - 30) // 60 * 60 + 30, unit='m')
def bin4h(ix): mm = ix.hour * 60 + ix.minute; return ix.normalize() + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')
def end4h(t): return t + (pd.Timedelta('4h') if t.hour * 60 + t.minute == 570 else pd.Timedelta('150min'))
def monday(ix): return ix.normalize() - pd.to_timedelta(ix.dayofweek, unit='D')

def vec(X):
    rg, lv, at, fl = run_state_machine(X[['open', 'high', 'low', 'close']].assign(datetime=X.index))
    return dict(rg=np.asarray(rg, float), lv=np.asarray(lv, float), at=np.asarray(at, float), fl=[(int(i), int(s)) for i, s in fl], ix=X.index, c=X.close.values.astype(float))

def frames(L, h1=None, d1=None):
    """L: regular-hours 15m bars (index = bar start, naive ET). h1 / d1: Yahoo 1h / daily history, used for the days BEFORE the 15m bars start
    (1h, 4h) and for every day before today's (daily). -> {'15m','1h','4h','D','W'} frames + their vectors"""
    L = L.sort_index(); first = L.index.normalize().min()
    H = L.groupby(bin1h(L.index)).agg(AGG)
    if h1 is not None and len(h1): H = pd.concat([rth(h1)[lambda x: x.index.normalize() < first], H])
    F4 = H.groupby(bin4h(H.index)).agg(AGG)
    Dh = H.groupby(H.index.normalize()).agg(AGG)                               # daily = regular-hours intraday bars rolled up (as in research), Yahoo daily only before the 1h history
    D = pd.concat([d1[d1.index < Dh.index.min()], Dh]) if d1 is not None and len(d1) else Dh
    W = D.groupby(monday(D.index)).agg(AGG)
    F = {'15m': L, '1h': H, '4h': F4, 'D': D, 'W': W}
    return {k: (X, vec(X)) for k, X in F.items()}

def prev_state(F, tf, key):
    """state of the last bar of timeframe tf that STARTED before `key` (the start of the bar that holds the 15m bar) = the last completed bar"""
    X, v = F[tf]; p = X.index.searchsorted(key, 'left') - 1
    return (v['rg'][p], p) if p >= 0 else (np.nan, -1)

def states_at(F, t):
    t = pd.Timestamp(t); ix = pd.DatetimeIndex([t])
    return {tf: prev_state(F, tf, k)[0] for tf, k in (('1h', bin1h(ix)[0]), ('4h', bin4h(ix)[0]), ('D', t.normalize()), ('W', monday(ix)[0]))}

def tier_a(s): return s['W'] == 1 and s['D'] == -1 and s['4h'] == 1 and s['1h'] == 1

def signals(F, since, until=None):
    """tier A 15m bull flips on bars starting in [since, until]. -> [dict(t, close, states)]"""
    L, v = F['15m']; out = []
    for j, s in v['fl']:
        if s != 1 or j < MIN15: continue
        t = v['ix'][j]
        if t < since or (until is not None and t > until): continue
        a = v['at'][j]
        if not np.isfinite(a) or a <= 0 or v['c'][j] - v['lv'][j] + .35 * a <= 0: continue
        st = states_at(F, t)
        if tier_a(st): out.append(dict(t=t, close=float(v['c'][j]), states=st))
    return out

def exit_4h(F, t_in, asof):
    """first 4h bar from the entry's own 4h bin on whose close the 4h vector is not bull (completed by `asof`). -> (exit time, 4h close) or None"""
    X, v = F['4h']; q0 = X.index.searchsorted(bin4h(pd.DatetimeIndex([t_in]))[0], 'left')
    for q in range(q0, len(X)):
        e = end4h(X.index[q])
        if e > asof: break
        if v['rg'][q] != 1: return e, float(X.close.iat[q])
    return None

def spy_armed(FS, t_in):
    """SPY's daily vector bull on the last completed day before the entry day"""
    s, p = prev_state(FS, 'D', pd.Timestamp(t_in).normalize()); return bool(s == 1)

def exit_spy(FS, t_in, asof):
    """close of the first day (entry day included) SPY's daily vector is bear, completed by `asof`. -> exit time or None"""
    X, v = FS['D']; d0 = pd.Timestamp(t_in).normalize(); q0 = X.index.searchsorted(d0, 'left')
    for q in range(q0, len(X)):
        e = X.index[q] + pd.Timedelta('16h')
        if e > asof: break
        if v['rg'][q] == -1: return e
    return None

def close_at(F, t):
    """the stock's price at time t (a 15m bar END): close of the 15m bar that ends at t (or the last one before)"""
    L, _ = F['15m']; k = L.index.searchsorted(pd.Timestamp(t) - pd.Timedelta('15min'), 'right') - 1
    return float(L.close.iat[k]) if k >= 0 else np.nan

def trade_exit(F, FS, t_in, armed, asof):
    """-> (exit time, exit price, reason) or None while open"""
    x4 = exit_4h(F, t_in, asof); xs = exit_spy(FS, t_in, asof) if armed else None
    if xs is not None and (x4 is None or xs < x4[0]): return xs, close_at(F, xs), 'spy'
    if x4 is not None: return x4[0], x4[1], '4h'
    return None


# ------------------------------------------------------------------ data
def _yf(tks, period, interval, prepost=False, chunk=40):
    import yfinance as yf; out = {}
    for i in range(0, len(tks), chunk):
        part = tks[i:i + chunk]; syms = [YF_SYM.get(t, t) for t in part]; D = None
        for k in range(3):
            try: D = yf.download(syms, period=period, interval=interval, prepost=prepost, group_by='ticker', threads=True, progress=False, auto_adjust=False)
            except Exception as e: log(f'yahoo {interval} try {k + 1}: {str(e)[:60]}')
            if D is not None and len(D): break
            time.sleep(3 * (k + 1))
        if D is None or not len(D): continue
        for tk, sy in zip(part, syms):
            try:
                Y = (D[sy] if isinstance(D.columns, pd.MultiIndex) else D).dropna(subset=['Close'])
                if not len(Y): continue
                Y = Y.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].astype(float)
                ix = pd.DatetimeIndex(Y.index); Y.index = ix.tz_convert(ET).tz_localize(None) if ix.tz is not None else ix
                out[tk] = Y[(Y[['open', 'high', 'low', 'close']] > 0).all(axis=1)]
            except Exception: pass
    return out

def _load(f):
    try: return pd.read_pickle(f)
    except Exception: return {}

def refresh_history(force=False):
    """1h (730 days) and daily (10 years) once a day"""
    today = now_et().normalize(); res = {}
    for f, period, iv in ((H1F, '730d', '1h'), (D1F, '10y', '1d')):
        S = _load(f)
        if not force and S.get('day') == today and len(S.get('d', {})) >= .9 * (len(UNIV) + 1): res[iv] = S['d']; continue
        d = _yf(UNIV + ['SPY'], period, iv)
        miss = [t for t in UNIV + ['SPY'] if t not in d]
        if miss and iv == '1h': d.update(_yf(miss, '700d', iv, chunk=10))             # a name newer than the window (GEV) fails the 730-day request
        if iv == '1d': d = {k: v.set_axis(v.index.normalize()).loc[lambda x: x.index < today] for k, v in d.items()}   # never today's still-forming daily bar
        else: d = {k: rth(v).loc[lambda x: x.index < today] for k, v in d.items()}
        if len(d) >= .5 * len(UNIV): pd.to_pickle(dict(day=today, d=d), f); log(f'{iv} history: {len(d)} names')
        res[iv] = d or S.get('d', {})
    return res['1h'], res['1d']

def load_15m(with_forming=False):
    """15m regular-hours bars on disk, topped up from Yahoo (60 days on the first run, 5 days after). Completed bars only unless with_forming."""
    S = _load(B15F); B = S.get('d', {}); n = now_et()
    period = '5d' if len(B) >= .9 * len(UNIV) and S.get('t') and n - pd.Timestamp(S['t']) < pd.Timedelta(days=4) else '60d'
    Y = _yf(UNIV + ['SPY'], period, '15m'); forming = {}
    for tk, y in Y.items():
        y = rth(y); done = y[y.index + pd.Timedelta('15min') <= n]; forming[tk] = y[y.index + pd.Timedelta('15min') > n]
        old = B.get(tk)
        if old is None or not len(old):                                          # seed from the screener's own 15m store when it has this name (longer history)
            try:
                s = pd.read_parquet(os.path.join(LIVE, f'{tk}_15m.parquet')); s.index = pd.to_datetime(s.pop('datetime'), utc=True).tz_convert(ET).tz_localize(None)
                old = rth(s[['open', 'high', 'low', 'close', 'volume']].astype(float)); old = old[(old.volume > 0) & (old.index < done.index.min())]
            except Exception: old = None
        m = pd.concat([old, done]) if old is not None and len(old) else done
        B[tk] = m[~m.index.duplicated(keep='last')].sort_index().loc[lambda x: x.index >= n - pd.Timedelta(days=420)]
    if Y: pd.to_pickle(dict(t=n, d=B), B15F)
    if with_forming: return {tk: (pd.concat([b, forming[tk]]) if tk in forming and len(forming[tk]) else b) for tk, b in B.items()}
    return B


# ------------------------------------------------------------------ ledger
def ledger():
    try: return json.load(open(LEDGER))
    except Exception: return dict(open={}, closed=[], pending={}, posted={}, start=None, intro=None, done_upto=None, equity=1.0, curve=[])
def save(G): json.dump(G, open(LEDGER + '.tmp', 'w'), default=str, indent=0); os.replace(LEDGER + '.tmp', LEDGER)

def book_equity(G, px=None):
    """compounded book: each trade is 25% of the book when it opens (closed trades realised, open ones marked at px or entry)"""
    eq = 1.0                                                                    # live book: pre-live (seeded) positions count from the go-live price, replayed closed trades not at all
    for c in G['closed']:
        if 'ret_live' in c or not c.get('seed'): eq *= 1 + c.get('w', .25) * c.get('ret_live', c['ret'])
    opn = sum(p.get('w', .25) * ((px or {}).get(tk, p.get('last', p['px'])) / p.get('px_live', p['px']) - 1) for tk, p in G['open'].items())
    return eq * (1 + opn)


# ------------------------------------------------------------------ Discord
def chan():
    ch = os.getenv('TREE_CHANNEL_ID') or os.getenv('EXPMOVE_CHANNEL_ID') or os.getenv('NEGGAMMA_CHANNEL_ID')
    hook = os.getenv('TREE_WEBHOOK_URL') or os.getenv('EXPMOVE_WEBHOOK_URL') or os.getenv('NEGGAMMA_WEBHOOK_URL')
    return ch, os.getenv('DISCORD_TOKEN'), hook

DRY = {'on': False}
def post(text, files=(), reply_to=None):
    import requests
    ch, tok, hook = chan(); files = [f for f in (files or []) if f and os.path.exists(f)]
    if DRY['on'] or os.getenv('TREE_DRY') == '1' or not ((ch and tok) or hook):
        log('(not posted)', text.replace('\n', ' | ')[:300], [os.path.basename(f) for f in files]); return None
    fh = [open(f, 'rb') for f in files]
    try:
        body = {'content': text[:1990]}
        if reply_to and ch and tok: body['message_reference'] = {'message_id': str(reply_to), 'fail_if_not_exists': False}
        url, hdr = (f'https://discord.com/api/v10/channels/{ch}/messages', {'Authorization': f'Bot {tok}'}) if (ch and tok) else (hook + ('&' if '?' in hook else '?') + 'wait=true', {})
        if files: r = requests.post(url, headers=hdr, data={'payload_json': json.dumps(body)}, files={f'files[{i}]': (os.path.basename(f), h, 'image/png') for i, (f, h) in enumerate(zip(files, fh))}, timeout=60)
        else: r = requests.post(url, headers=hdr, json=body, timeout=30)
        r.raise_for_status()
        try: return r.json().get('id')
        except Exception: return None
    except Exception as e: log('post failed', str(e)[:160]); return None
    finally: [h.close() for h in fh]

def chart(tk, F, path, kind='BUY', entry=None, bars=110):
    """15m candles coloured by trend state (no levels drawn), EMA 50 / 200, the entry line on exits"""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    L, v = F['15m']; k = min(bars, len(L)); X = L.tail(k); rg = v['rg'][-k:]; t = np.arange(k)
    e50 = L.close.ewm(span=50, adjust=False).mean().values[-k:]; e200 = L.close.ewm(span=200, adjust=False).mean().values[-k:]
    fig, ax = plt.subplots(figsize=(10, 5.6), facecolor=BG, dpi=130); ax.set_facecolor(PANEL)
    for sp in ax.spines.values(): sp.set_visible(False)
    col = np.where(rg == 1, BLUE, np.where(rg == -1, CRIT, MUT))
    ax.vlines(t, X.low, X.high, color=col, lw=1, zorder=3); top, bot = np.maximum(X.open, X.close), np.minimum(X.open, X.close)
    ax.bar(t, np.maximum(top - bot, (X.high.max() - X.low.min()) * .0025), bottom=bot, width=.7, color=col, zorder=4)
    ax.plot(t, e50, color='#fbbf24', lw=1.2, zorder=5); ax.plot(t, e200, color='#c084fc', lw=1.4, zorder=5)
    if entry: ax.axhline(entry, color=GOLD, lw=1, ls=(0, (4, 3)), zorder=6); ax.text(k + .4, entry, f'entry {entry:.2f}', color=GOLD, fontsize=8, va='center')
    mk = {'BUY': ('^', '#4da3ff'), 'SELL': ('v', CRIT)}.get(kind)
    if mk: ax.scatter([k - 1], [X.close.iloc[-1]], marker=mk[0], s=150, color=mk[1], zorder=7)
    lo, hi = X.low.min(), X.high.max()
    if entry: lo, hi = min(lo, entry), max(hi, entry)
    pad = (hi - lo) * .06; ax.set_ylim(lo - pad, hi + pad); ax.set_xlim(-1, k + 9)
    ix = np.linspace(0, k - 1, 6).astype(int); ax.set_xticks(ix); ax.set_xticklabels([f'{X.index[i]:%a %b %d %H:%M}' for i in ix])
    ax.tick_params(colors=MUT, labelsize=8); ax.grid(color=GRID, lw=.5, alpha=.6)
    ax.set_title(f'{tk}  15m  \u00b7  TIER A {kind}', color=T1, fontsize=13, fontweight='bold', loc='left')
    fig.tight_layout(); fig.savefig(path, facecolor=BG); plt.close(fig); return path


# ------------------------------------------------------------------ run
def _frames_all(B, h1, d1, names):
    out = {}
    for tk in names:
        L = B.get(tk)
        if L is None or len(L) < MIN15 + 5: continue
        try: out[tk] = frames(L, h1.get(tk), d1.get(tk))
        except Exception as e: log(f'frames {tk}: {str(e)[:80]}')
    return out

def _fmt_days(a, b): d = (pd.Timestamp(b) - pd.Timestamp(a)).days; return f'{d} day' + ('s' if d != 1 else '')

def do_exits(G, FR, FS, asof, live_post=True):
    msgs = []
    for tk, p in list(G['open'].items()):
        F = FR.get(tk)
        if F is None: continue
        x = trade_exit(F, FS, pd.Timestamp(p['t']), p.get('spy'), asof)
        if x is None: continue
        te, px, why = x; ret = px / p['px'] - 1 - .0002
        late = asof - te > pd.Timedelta('20min')
        G['closed'].append(dict(tk=tk, t_in=p['t'], px_in=p['px'], t_out=str(te), px_out=px, ret=ret, why=why, w=p.get('w', .25), seed=p.get('seed', False),
                                ret_live=px / p.get('px_live', p['px']) - 1 - .0002)); G['open'].pop(tk)
        G['pending'].pop(tk, None)
        why_t = {'4h': "the 4h trend turned down at the 4h close", 'spy': "SPY's daily trend turned down at today's close"}[why]
        txt = (f"\U0001f6aa TIER A \u00b7 SELL {tk} at {px:.2f} ({ret:+.1%} from {p['px']:.2f}, held {_fmt_days(p['t'], te)})\n{why_t.capitalize()}"
               + (f" ({pd.Timestamp(te):%a %b %d %H:%M} ET; posted late)" if late else f" ({pd.Timestamp(te):%H:%M} ET).") + f"\nSlot freed: {len(G['open'])}/{SLOTS} held.")
        png = chart(tk, F, os.path.join(TD, f'exit_{tk}.png'), 'SELL', entry=p['px'])
        if live_post: post(txt, [png], reply_to=p.get('mid'))
        msgs.append(txt)
    return msgs

def do_entries(G, FR, FS, since, asof, live_post=True, seed=False):
    cand = []
    for tk, F in FR.items():
        if tk == 'SPY': continue
        for s in signals(F, since, asof - pd.Timedelta('15min')):
            te = s['t'] + pd.Timedelta('15min')
            x4 = exit_4h(F, s['t'], asof)
            if x4 is not None and x4[0] <= te: continue                        # its own 4h bin closed non-bull on the entry bar: research skips it (zero-length trade)
            cand.append((s['t'], tk, s))
    cand.sort(key=lambda z: (z[0], z[1])); out = []
    for t, tk, s in cand:
        if tk in G['open'] or len(G['open']) >= SLOTS:
            if tk not in G['open']: G.setdefault('skipped', []).append(dict(tk=tk, t=str(t), px=s['close'])); G['skipped'] = G['skipped'][-200:]
            continue
        arm = spy_armed(FS, t); F = FR[tk]
        p = dict(t=str(t), px=s['close'], spy=arm, w=1.0 / SLOTS, seed=seed, mid=None)
        if seed:                                                               # replay: it may already have exited
            x = trade_exit(F, FS, t, arm, asof)
            if x is not None:
                G['closed'].append(dict(tk=tk, t_in=str(t), px_in=s['close'], t_out=str(x[0]), px_out=x[1], ret=x[1] / s['close'] - 1 - .0002, why=x[2], w=1.0 / SLOTS, seed=True)); continue
        G['open'][tk] = p
        if live_post:
            te = t + pd.Timedelta('15min'); late = asof - te > pd.Timedelta('20min')
            txt = (f"\U0001f333 TIER A \u00b7 BUY {tk} at {s['close']:.2f} (15m close {te:%H:%M} ET{'; posted late' if late else ''})\n"
                   f"Pullback inside a weekly uptrend, short-term trend turned back up. Slot {len(G['open'])}/{SLOTS} (25% of the book).\n"
                   f"Exit: when the 4h trend turns down at a 4h close (13:30 / 16:00 ET)" + (" or SPY's daily trend turns down, whichever is first." if arm else ".")
                   + " I'll reply here when it sells.")
            p['mid'] = post(txt, [chart(tk, F, os.path.join(TD, f'buy_{tk}.png'), 'BUY')])
        out.append((tk, s))
    return out

def run(mode, dry=False):
    DRY['on'] = dry; G = ledger(); n = now_et(); today = n.normalize()
    if mode == 'status':
        print(json.dumps(dict(open=G['open'], closed=len(G['closed']), equity=book_equity(G), start=G.get('start'), intro=G.get('intro')), indent=1, default=str)); return 0
    if mode == 'intro': return intro(G, dry)
    h1, d1 = refresh_history(force=(mode == 'prep'))
    if mode == 'prep': return 0
    B = load_15m(with_forming=(mode == 'preview'))
    spy = B.get('SPY')
    if spy is None or not len(spy): log('no SPY 15m bars'); return 3
    last = spy.index.max(); need = {'scan': n.floor('15min') - pd.Timedelta('15min'), 'close': today + pd.Timedelta('15h45min'), 'seed': None, 'preview': today + pd.Timedelta('15h45min')}[mode]
    if need is not None and n.dayofweek < 5 and last < need:
        log(f'{mode}: last SPY bar {last} < {need}, not in the feed yet'); return 3
    names = sorted(set(G['open']) | set(UNIV)) + ['SPY']; FR = _frames_all(B, h1, d1, names); FS = FR.get('SPY')
    if FS is None: log('SPY frames missing'); return 1
    if mode == 'seed':
        since = today - pd.Timedelta(days=int(os.getenv('TREE_SEED_DAYS', '45')))
        G = dict(open={}, closed=[], pending={}, posted={}, start=None, intro=G.get('intro'), done_upto=None, skipped=[])
        do_entries(G, FR, FS, since, n, live_post=False, seed=True)
        for tk in G['open']:
            if tk in FR: G['open'][tk]['last'] = G['open'][tk]['px_live'] = float(FR[tk]['15m'][0].close.iat[-1])
        G['start'] = str(today); G['done_upto'] = str(last); save(G); patch_snapshot()
        log(f"seeded from {since:%Y-%m-%d}: open {list(G['open'])}, replayed closed {len(G['closed'])}"); return 0
    if mode == 'preview': return preview(G, FR, FS, n, dry)
    asof = last + pd.Timedelta('15min')
    done = pd.Timestamp(G['done_upto']) if G.get('done_upto') else asof - pd.Timedelta('15min') - pd.Timedelta('1s')
    since = max(done + pd.Timedelta('1s'), asof - pd.Timedelta('75min'))    # bars not processed yet, at most the last hour (no stale entries after downtime)
    xm = do_exits(G, FR, FS, asof); em = do_entries(G, FR, FS, since, asof)
    G['done_upto'] = str(last); G['start'] = G.get('start') or str(today)
    px = {tk: float(FR[tk]['15m'][0].close.iat[-1]) for tk in G['open'] if tk in FR}
    for tk, v in px.items(): G['open'][tk]['last'] = v
    G['curve'] = (G.get('curve') or []) + [[str(asof), round(book_equity(G, px), 5)]]; G['curve'] = G['curve'][-4000:]
    if mode == 'close':
        for tk in list(G.get('pending', {})):                                  # a 15:47 'sell at the close' heads-up whose exit did not happen
            if tk in G['open']:
                post(f"\u2705 TIER A \u00b7 {tk} HOLD: the 4h trend held at the close, the position stays open (last {px.get(tk, float('nan')):.2f}).", reply_to=G['open'][tk].get('mid'))
        G['pending'] = {}
    save(G); patch_snapshot(); log(f"{mode} {asof:%H:%M}: exits {len(xm)}, entries {[tk for tk, _ in em]}, open {list(G['open'])}"); return 0

def preview(G, FR, FS, n, dry):
    """15:47 ET: the forming 15:45 bar as if it closed now -> positions set to sell at the close; tier A flips forming on the last bar"""
    asof = n.normalize() + pd.Timedelta('16h'); lines = []
    for tk, p in G['open'].items():
        F = FR.get(tk)
        if F is None or tk in G.get('pending', {}): continue
        x = trade_exit(F, FS, pd.Timestamp(p['t']), p.get('spy'), asof)
        if x is not None and x[0] == asof:
            why = {'4h': 'the 4h trend is set to turn down at the 16:00 close', 'spy': "SPY's daily trend is set to turn down at the close"}[x[2]]
            post(f"\u23f3 TIER A \u00b7 {tk}: SELL AT THE CLOSE if it holds here ({x[1]:.2f}, {x[1] / p['px'] - 1:+.1%}): {why}. I'll confirm after the bell.", reply_to=p.get('mid'))
            G.setdefault('pending', {})[tk] = str(n); lines.append(tk)
    slots = SLOTS - len(G['open']) + len(lines)
    if slots > 0:
        form = []
        for tk, F in FR.items():
            if tk == 'SPY' or tk in G['open']: continue
            for s in signals(F, n.normalize() + pd.Timedelta('15h45min')):
                form.append((tk, s))
        for tk, s in sorted(form)[:slots]:
            post(f"\U0001f4e3 TIER A \u00b7 {tk} forming a BUY into the close ({s['close']:.2f} now). It counts only if the 16:00 close confirms; I'll post the BUY after the bell.")
    save(G); log(f'preview: sell-at-close {lines}'); return 0


# ------------------------------------------------------------------ website block (live/site_snapshot.json 'tree'; live_screener.write_site_snapshot also adds it)
def site_block():
    G = ledger()
    try: J = json.load(open(BT_JSON))
    except Exception: J = {}
    opn = [dict(tk=tk, t=str(p['t'])[:16], entry=round(p['px'], 2), last=round(p.get('last', p['px']), 2), pnl=round((p.get('last', p['px']) / p['px'] - 1) * 100, 2),
                spy=bool(p.get('spy')), seed=bool(p.get('seed'))) for tk, p in G.get('open', {}).items()]
    cl = [dict(tk=c['tk'], t_in=str(c['t_in'])[:16], px_in=round(c['px_in'], 2), t_out=str(c['t_out'])[:16], px_out=round(c['px_out'], 2), ret=round(c['ret'] * 100, 2),
               why=c.get('why'), seed=bool(c.get('seed'))) for c in G.get('closed', [])][-150:]
    live = [c for c in cl if not c['seed']]; cv = G.get('curve') or []
    if len(cv) > 400: k = np.unique(np.r_[np.linspace(0, len(cv) - 1, 400).astype(int), len(cv) - 1]); cv = [cv[i] for i in k]
    return dict(asof=str(now_et())[:16], slots=SLOTS, start=G.get('start'), open=opn, closed=cl[::-1],
                live=dict(n=len(live), win=round(sum(c['ret'] > 0 for c in live) / len(live) * 100, 1) if live else None, equity=round(book_equity(G), 4), curve=cv),
                backtest={k: J.get(k) for k in ('name', 'start', 'asof', 'slots', 'universe', 'stats', 'periods', 'monthly', 'yearly', 'mcurve')})

def patch_snapshot():
    f = os.path.join(LIVE, 'site_snapshot.json')
    try: S = json.load(open(f))
    except Exception: return
    S['tree'] = site_block(); json.dump(S, open(f + '.tree.tmp', 'w')); os.replace(f + '.tree.tmp', f)


# ------------------------------------------------------------------ intro post (once)
def intro_text(J, G):
    s = J['stats']; p = J['periods']; y = J['yearly']
    held = ', '.join(f"{tk} (since {pd.Timestamp(q['t']):%b %d}, {q['px']:.2f})" for tk, q in G.get('open', {}).items())
    return (f"\U0001f333 **TIER A** now runs this channel (it replaces the old big-trades posts)\n"
            f"**What it does:** buys a large-cap stock when it pulls back inside a weekly uptrend and the short-term trend turns back up. Long only, {J['universe']} large caps, "
            f"at most {SLOTS} positions at 25% of the book each. It sells when the 4-hour trend turns down (checked at 1:30 and 4:00 PM ET), or when the S&P's daily trend turns down.\n"
            f"**Backtest {J['start'][:4]} \u2013 Sep 2026** (2 bp a trade): {s['cagr']:+.1%}/yr vs QQQ {s['qqq']['cagr']:+.1%} and SPY {s['spy']['cagr']:+.1%}; "
            f"worst drawdown {s['dd']:.0%} vs QQQ {s['qqq']['dd']:.0%}.\n"
            f"Years: " + ' \u00b7 '.join(f"{k} {v:+.0f}%" for k, v in y.items()) + " (2026 to Sep).\n"
            f"**What to expect**\n"
            f"\u2022 About {s['trades_per_year']:.0f} trades a year (~2 a month); a typical hold is ~{s['hold_days']:.0f} days.\n"
            f"\u2022 Only ~{s['win']:.0%} of trades win. The average winner is {s['avg_win']:+.0%} and the average loser {s['avg_loss']:+.0%}, so a few big winners pay for many small "
            f"losses. Runs of {s['worst_streak']} losers in a row happened.\n"
            f"\u2022 {s['months_up']:.0%} of months were up; the worst month was {s['worst_month']:+.0%}.\n"
            f"\u2022 Honest read: from 2019 to 2024 it roughly matched QQQ's return (+20.5% vs +22.0%/yr) with half the drawdown. Most of the extra return came in crash-and-recovery "
            f"years (2020, 2025), when it buys the rebound. Expect it to trail QQQ in steady melt-up years.\n"
            f"**Posts:** BUY at a 15-minute close, the SELL as a reply under it. At 3:47 PM ET a heads-up if a position is set to sell at the close."
            + (f"\nHeld by the model right now (entered before this channel went live): {held}." if held else '') + "\nNot financial advice.")

def intro(G, dry):
    if G.get('intro') and os.getenv('TREE_INTRO_AGAIN') != '1': log('intro already posted', G['intro']); return 0
    J = json.load(open(BT_JSON)); txt = intro_text(J, G)
    mid = post(txt, [BT_PNG, HM_PNG])
    if mid: G['intro'] = str(now_et()); G['intro_mid'] = mid; save(G)
    if dry: print(txt)
    return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--mode', default='scan', choices=['prep', 'scan', 'preview', 'close', 'intro', 'seed', 'status']); ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    try: sys.exit(run(a.mode, a.dry))
    except SystemExit: raise
    except Exception:
        import traceback; traceback.print_exc(); sys.exit(1)
