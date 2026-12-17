"""Dec 10 2026: HIGH-PROBABILITY daily bot (Rey: 'a separate model that signals only the higher probability positions'; 'add the selector + vix relief').
Research: IDEOLOGY.md 695 (selector), 697 (book + gates), 700 (which VIX gate). Read-only; never places an order.

Rule (frozen in live_data/highprob_ref.json, fit on 2019-21 only):
  universe  current S&P 500 members, close >= $5
  signal    DAILY vector bull flip on the bar (vector_pine.run_state_machine, same parameters as every book)
  score     logistic probability of a green trade from 9 flip-day features (PUSH_Z, GAPSHARE, RVOL, RISK, ATRP, MKT, E_UP, E_DN, RS5);
            take it only when score >= the frozen cut (the top 20% of daily S&P flips in 2019-21)
  gate      VIX close <= its 20-day mean at the PRIOR close (risk_gate.vix_gate); closed -> no new buys (exits always post)
  book      6 slots, 1/6 each, best score first; exit = the daily vector's bear flip (a close below level - 0.35 ATR), no other stop
  fills     buy at the flip close, sell at the close that ends the bull state (Rey's fills) -> a 15:40 ET PREVIEW (flip forming, use a
            market-on-close order) and a 16:20 ET CONFIRM on the final bar.
Backtest (697 B3, 2018-26, 6 slots): +15.6%/yr, Sharpe 0.88, max DD -28.6%, trade win rate 40%; without the gate +7.3%, DD -35.8%.
Dec 10 2026 (Rey): the selector is now the ONLINE 300-flip learner (highprob_online.py, report 705b W_O300); the frozen 695 score is shown and used only if the online model fails.
Discord: HIGHPROB_CHANNEL_ID (falls back to OPS_CHANNEL_ID, then the large-cap channel with a [HIGH-PROB] prefix).
  python3 highprob.py --mode close --dry       scan the last completed bar, print only
  python3 highprob.py --mode preview --dry     scan the forming bar (during the session)"""
import argparse, json, os, sys, time, warnings
import numpy as np, pandas as pd, requests
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'xs'))
try:
    from dotenv import load_dotenv; load_dotenv(os.path.join(HERE, '.env')); load_dotenv(os.path.join(HERE, 'discord_bot/.env'))
except Exception: pass
from vector_pine import run_state_machine
import risk_gate as RG

ET = 'America/New_York'
LIVE = os.getenv('LIVE_DIR', os.path.join(HERE, 'live')); os.makedirs(LIVE, exist_ok=True)
STATE_F = os.path.join(LIVE, 'highprob_state.json')
REF = json.load(open(os.path.join(HERE, 'live_data', 'highprob_ref.json')))
K = int(os.getenv('HIGHPROB_SLOTS', '6')); MIN_PX = 5.0; BREAK_ATR = REF.get('break_atr', 0.35)
SEC_H = {'User-Agent': 'research rey@example.com'}


def now_et(): return pd.Timestamp.now(tz=ET).tz_localize(None)


def universe():
    m = json.load(open(os.path.join(HERE, 'sp500_pit_membership.json'))); last = m[sorted(m)[-1]]
    return sorted({'META' if t == 'FB' else t.replace('.', '-') for t in last})


def get_daily(tks, period='2y'):
    import yfinance as yf; out = {}
    for i in range(0, len(tks), 100):
        ch = tks[i:i + 100]
        for attempt in range(2):
            try:
                D = yf.download(ch, period=period, interval='1d', group_by='ticker', progress=False, auto_adjust=True, threads=True); break   # adjusted bars: reproduce 40/40 backtest flips (raw: 32/40)
            except Exception as e: print('  ! download', str(e)[:80]); D = None; time.sleep(5)
        if D is None: continue
        for tk in ch:
            try:
                q = (D[tk] if isinstance(D.columns, pd.MultiIndex) else D).dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]
                q.index = pd.DatetimeIndex(pd.to_datetime(q.index).date); q = q[~q.index.duplicated(keep='last')]
                q = q[(q.close > 0) & (q.high >= q.low)]
                if len(q) > 300: out[tk] = q.astype(float)
            except Exception: pass
        time.sleep(1)
    return out


def sig5(o, h, l, c):
    """685 ATRP vol model (fit 2019-21): 5-day sigma from the 14-day Wilder ATR as a share of price."""
    pc = np.r_[np.nan, c[:-1]]; tr_ = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)
    return np.exp(REF['A5'] + REF['B5'] * np.log(pd.Series(tr_).ewm(alpha=1 / 14, adjust=False).mean().values / c)) * np.sqrt(5 / 252)


def earnings_reactions(tk, idx):
    """session indexes (into idx) of 8-K item 2.02 earnings reactions: the filing day if accepted before 16:00 ET, else the next session (report 690/691)."""
    try:
        import catalysts as C
        cik = C._cik(tk.replace('-', '.')) or C._cik(tk)
        s = requests.get(f'https://data.sec.gov/submissions/CIK{int(cik):010d}.json', headers=SEC_H, timeout=25).json()['filings']['recent']
        df = pd.DataFrame({k: s[k] for k in ('form', 'items', 'acceptanceDateTime')})
        df = df[(df.form == '8-K') & df['items'].astype(str).str.contains('2.02', regex=False)]
        if not len(df): return np.array([], int)
        acc = pd.to_datetime(df.acceptanceDateTime, utc=True).dt.tz_convert(ET).dt.tz_localize(None)
        acc = acc[acc >= idx[0]]; day = acc.dt.normalize(); late = (acc.dt.hour * 60 + acc.dt.minute) >= 960
        rx = np.where(late, np.searchsorted(idx.values, day.values, side='right'), np.searchsorted(idx.values, day.values, side='left'))
        return np.unique(rx[rx < len(idx)])
    except Exception as e:
        print(f'  ! earnings {tk}: {str(e)[:60]}'); return None


def features(tk, q, spy_reg, iwm, rx=None):
    """flip-day features at the LAST bar of q (same definitions as reports 692/695)."""
    o, h, l, c, v = (q[k].values for k in ('open', 'high', 'low', 'close', 'volume')); i = len(c) - 1
    reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg, lv, atr = np.asarray(reg), np.asarray(lv), np.asarray(atr)
    s5 = sig5(o, h, l, c); push = np.log(c[i] / c[i - 5]); risk = c[i] - (lv[i] - BREAK_ATR * atr[i]); prv = v[i - 64:i - 4]
    ib = iwm.reindex(q.index[[i - 5, i]]).values
    F = dict(PUSH_Z=push / s5[i - 5], GAPSHARE=np.sum(np.log(o[i - 4:i + 1] / c[i - 5:i])) / push if push > 0 else np.nan,
             RVOL=v[i - 4:i + 1].sum() / (prv.sum() / 12) if prv.sum() > 0 else np.nan, RISK=risk / atr[i] if risk > 0 else np.nan,
             ATRP=np.log(atr[i] / c[i]) if atr[i] > 0 else np.nan, MKT=float(spy_reg.asof(q.index[i]) == 1),
             RS5=np.log(c[i] / c[i - 5]) - (np.log(ib[1] / ib[0]) if np.all(np.isfinite(ib)) else np.nan), E_UP=0.0, E_DN=0.0)
    if rx is not None and len(rx):
        w = rx[(rx >= i - 4) & (rx <= i)]
        if len(w):
            j = int(w.max()); eg = o[j] / c[j - 1] - 1 if j > 0 else np.nan
            F['E_UP'], F['E_DN'] = float(eg > 0), float(eg <= 0)
    return F, dict(reg=reg, lv=lv, atr=atr, stop=float(lv[i] - BREAK_ATR * atr[i]), lev=float(lv[i]), px=float(c[i]), day=q.index[i])


def score(F):
    z = REF['intercept']
    for f in REF['features']:
        x = F.get(f); x = REF['median'][f] if x is None or not np.isfinite(x) else float(np.clip(x, -50, 50))
        z += (x - REF['mean'][f]) / REF['sd'][f] * REF['coef'][f]
    return float(1 / (1 + np.exp(-z)))


def load_state():
    try: return json.load(open(STATE_F))
    except Exception: return {'pos': {}, 'seen': [], 'preview': {}}


def save_state(st): st['seen'] = st['seen'][-600:]; json.dump(st, open(STATE_F, 'w'), default=str, indent=0)


def _channel():
    ch = os.getenv('HIGHPROB_CHANNEL_ID') or os.getenv('OPS_CHANNEL_ID')
    return (ch, '') if ch else (os.getenv('LARGECAP_CHANNEL_ID') or '1570332365186793522', '[HIGH-PROB] ')


def post(text, files=None, dry=False):
    ch, pre = _channel(); text = pre + text; tok = os.getenv('DISCORD_TOKEN')
    print(text); print('   files:', files or '-')
    if dry or not (ch and tok): return True
    try:
        if files:
            fhs = [open(p, 'rb') for p in files]
            try:
                r = requests.post(f'https://discord.com/api/v10/channels/{ch}/messages', headers={'Authorization': f'Bot {tok}'}, data={'payload_json': json.dumps({'content': text[:1990]})},
                                  files={f'files[{k}]': (os.path.basename(p), fh, 'image/png') for k, (p, fh) in enumerate(zip(files, fhs))}, timeout=60)
            finally: [fh.close() for fh in fhs]
        else: r = requests.post(f'https://discord.com/api/v10/channels/{ch}/messages', headers={'Authorization': f'Bot {tok}'}, json={'content': text[:1990]}, timeout=20)
        r.raise_for_status(); return True
    except Exception as e: print('  ! discord post failed:', str(e)[:100]); return False


def chart(tk, q, info, kind, out):
    """daily candles (last 130 bars), SMA 20/50/100/200 ribbon, vector level colored by state, stop line."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    BG, T1, MUT = '#05080f', '#dfe7f1', '#7d8ca0'
    n = min(130, len(q)); x = q.iloc[-n:]; reg = info['reg'][-n:]; lv = info['lv'][-n:]; xs = np.arange(n)
    fig, ax = plt.subplots(figsize=(10, 5.2), facecolor=BG); ax.set_facecolor(BG)
    up = (x.close >= x.open).values
    ax.vlines(xs, x.low, x.high, color=np.where(up, '#22c55e', '#f43f5e'), lw=.8)
    ax.bar(xs, (x.close - x.open).abs().clip(lower=1e-9), bottom=np.minimum(x.open, x.close), color=np.where(up, '#22c55e', '#f43f5e'), width=.6)
    for w, col in ((20, '#fbbf24'), (50, '#38bdf8'), (100, '#a78bfa'), (200, '#f472b6')):
        ax.plot(xs, q.close.rolling(w).mean().iloc[-n:].values, color=col, lw=1.1, label=f'SMA {w}')
    for k in range(1, n):
        if np.isfinite(lv[k]) and np.isfinite(lv[k - 1]): ax.plot([k - 1, k], [lv[k - 1], lv[k]], color='#3d93ff' if reg[k] == 1 else '#ff4d5e', lw=2)
    ax.axhline(info['stop'], color=MUT, lw=.8, ls=':'); ax.text(1, info['stop'], f" exit below {info['stop']:.2f}", color=MUT, va='bottom', fontsize=8)
    ax.scatter([n - 1], [info['px']], marker='^' if kind == 'BUY' else 'v', s=160, color='#22c55e' if kind == 'BUY' else '#f43f5e', edgecolor='white', zorder=9)
    step = max(1, n // 8); ax.set_xticks(xs[::step]); ax.set_xticklabels([f'{d:%b %d}' for d in x.index[::step]], color=MUT, fontsize=8)
    ax.tick_params(colors=MUT); [s.set_color('#1a2638') for s in ax.spines.values()]; ax.grid(color='#1a2638', lw=.6)
    ax.set_title(f"{tk.replace('-', '.')}  daily vector  |  {info.get('title', '')}", color=T1, loc='left', fontsize=11)
    ax.legend(loc='upper left', fontsize=7, facecolor=BG, edgecolor='#1a2638', labelcolor=T1, ncol=4)
    fig.tight_layout(); fig.savefig(out, dpi=110, facecolor=BG); plt.close(fig); return out


def score_line(r, sel):
    if sel == 'online':
        return (f"Online score {r['oscore']:.2f} (cut {r['ocut']:.2f} = the top 20% of the model's scores over the last year; refit today on the last 300 exited S&P flips, 36 features incl. the stock's own shrunk win rate) "
                f"· frozen 2019-21 score {r['score']:.2f} (its cut {REF['cut']:.2f})")
    return f"Frozen score {r['score']:.2f} (cut {REF['cut']:.2f}; the top 20% of daily S&P flips) · {sel}"


def scan(mode='close', dry=False, any_day=False):
    """mode 'preview': the forming bar at ~15:40 ET (posts 'flip forming' / 'exit likely'); 'close': the final bar (books entries/exits)."""
    t0 = time.time(); today = now_et().normalize(); st = load_state(); st.setdefault('preview', {})
    names = universe(); D = get_daily(names + ['SPY', 'IWM'], period='10y')                 # Dec 10 2026: 10y so the online model's weekly vector / stock history are warmed up
    if 'SPY' not in D or 'IWM' not in D: raise RuntimeError('SPY/IWM daily bars missing')
    if not any_day and D['SPY'].index[-1] != today: print(f"  last bar {D['SPY'].index[-1]:%Y-%m-%d} is not today: nothing to do"); return None
    spy_reg = pd.Series(np.asarray(run_state_machine(D['SPY'][['open', 'high', 'low', 'close']].assign(datetime=D['SPY'].index))[0]), index=D['SPY'].index)
    iwm = D['IWM'].close; gate = RG.vix_gate(today); day = D['SPY'].index[-1]
    flips, exits = [], []
    for tk, q in D.items():
        if tk in ('SPY', 'IWM') or q.index[-1] != day: continue
        try:
            if tk in st['pos']:
                reg = np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0])
                if reg[-1] != 1: exits.append((tk, q))
                continue
            if q.close.iat[-1] < MIN_PX or len(q) < 300: continue
            reg = np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0])
            if not (reg[-1] == 1 and reg[-2] != 1): continue
            flips.append(tk)
        except Exception as e: print(f'  ! {tk}: {str(e)[:70]}')
    rows = []
    for tk in flips:
        q = D[tk]
        try:
            F, info = features(tk, q, spy_reg, iwm, earnings_reactions(tk, q.index)); s = score(F); rows.append(dict(tk=tk, score=s, F=F, info=info))
            print(f"  flip {tk:6s} score {s:.3f} {'frozen-qualifies' if s >= REF['cut'] else ''}  " + ' '.join(f'{k} {v:.2f}' for k, v in F.items() if v == v))
        except Exception as e: print(f'  ! features {tk}: {str(e)[:70]}')
    SEL = 'online'; oinfo = {}
    try:                                                                                     # Dec 10 2026 (Rey): the online 300-flip learner (705b W_O300) is the selector; frozen score shown
        import highprob_online as HO
        OT, oinfo = HO.online(D, day); om = {r.tk: r for r in OT.itertuples()} if len(OT) else {}
        for r in rows:
            o = om.get(r['tk']); r['oscore'] = float(o.score) if o is not None and o.score == o.score else np.nan; r['ocut'] = oinfo.get('cut', np.nan)
        top = sorted([r for r in rows if r['oscore'] == r['oscore'] and r['oscore'] >= r['ocut']], key=lambda r: -r['oscore'])
        print(f"  online model: refit on the last {HO.WINDOW} exited flips (from {oinfo.get('window_from')}), cut {oinfo.get('cut', float('nan')):.3f}, {oinfo.get('secs')}s; " + ', '.join(f"{r['tk']} {r['oscore']:.3f}" for r in rows))
    except Exception as e:
        SEL = 'frozen (online model failed: ' + str(e)[:60] + ')'; print('  ! online model failed, using the frozen selector:', str(e)[:120])
        for r in rows: r['oscore'] = np.nan; r['ocut'] = np.nan
        top = sorted([r for r in rows if r['score'] >= REF['cut']], key=lambda r: -r['score'])
    print(f"highprob {mode} {day:%Y-%m-%d}: {len(D) - 2} names, {len(flips)} daily flips, {len(top)} qualify, {len(exits)} exits; {RG.vix_line(gate)}; {time.time() - t0:.0f}s")
    dk = f'{day:%Y-%m-%d}'
    if mode == 'close':                                                   # Dec 17 2026: last close of every held name, for the site / morning report
        st['marks'] = {tk: dict(last=float(D[tk].close.iat[-1]), ret=float(D[tk].close.iat[-1]) / float(p['px']) - 1, asof=dk) for tk, p in st['pos'].items() if tk in D}
        try:                                                              # Dec 17 2026: S&P breadth (share of daily vectors bull), research 759 / 764, for the morning report
            regs = {}
            for tk, q in D.items():
                if tk in ('SPY', 'IWM') or len(q) < 300: continue
                q = q.iloc[-700:]                                       # 300 bars of warm-up, 400 days kept
                try: regs[tk] = pd.Series(np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]) == 1, index=q.index).astype(float)
                except Exception: pass
            br = pd.DataFrame(regs).iloc[-400:]; br = br.mean(axis=1).where(br.notna().sum(axis=1) >= 100).dropna()
            st['breadth'] = {f'{k:%Y-%m-%d}': round(float(v), 4) for k, v in br.items()}; print(f"  breadth {br.iloc[-1]:.0%} of {len(regs)} S&P names bull (1y median {br.iloc[-252:].median():.0%})")
        except Exception as e: print('  ! breadth', str(e)[:80])
    # ---------------- exits (always, gate or not)
    for tk, q in exits:
        p = st['pos'][tk]; px = float(q.close.iat[-1]); ret = px / float(p['px']) - 1
        if mode == 'preview':
            key = f'{tk}|XP|{dk}'
            if key not in st['seen'] and post(f"⚠️ HIGH-PROB {tk.replace('-', '.')}: the daily vector is breaking (last {px:.2f}, exit line {p.get('stop', float('nan')):.2f}). "
                                              f"If it closes there the rule SELLS AT THE CLOSE (market-on-close). In from {float(p['px']):.2f}: {ret:+.1%}.", dry=dry): st['seen'].append(key)
        else:
            key = f'{tk}|X|{dk}'
            if key in st['seen']: continue
            if post(f"\U0001f534 HIGH-PROB SELL {tk.replace('-', '.')}: the daily vector flipped bear on the {day:%a %b %d} close {px:.2f}. In from {float(p['px']):.2f} ({str(p['day'])[:10]}): {ret:+.1%} before costs.", dry=dry):
                st['seen'].append(key)
                if not dry:
                    st.setdefault('closed', []).append(dict(tk=tk, day=str(p['day'])[:10], px=float(p['px']), exit_day=dk, exit_px=px, ret=ret))   # Dec 17 2026: closed-trade log for the site
                    st['pos'].pop(tk, None); st.get('marks', {}).pop(tk, None)
    # ---------------- entries
    gone = {tk for tk, _ in exits} if mode == 'close' else set(); held = len([t for t in st['pos'] if t not in gone]); free = max(0, K - held)   # exits free their slots first (697 book order)
    if top and gate['open'] is False and RG.blocks(gate):
        key = f'GATE|{mode}|{dk}'
        if key not in st['seen'] and post(f"⏸️ HIGH-PROB: {len(top)} flip(s) qualified {'(forming)' if mode == 'preview' else 'on the close'} but the {RG.vix_line(gate)}. No buys today: "
                                          + ', '.join(f"{r['tk'].replace('-', '.')} {r['oscore'] if r['oscore'] == r['oscore'] else r['score']:.2f}" for r in top) + ". (697: the gate took the book from +7.3% to +15.6% a year.)", dry=dry): st['seen'].append(key)
        if not dry: save_state(st)
        return top, exits
    for k, r in enumerate(top):
        tk, info = r['tk'], r['info']; name = tk.replace('-', '.'); risk = (info['px'] - info['stop']) / info['px']
        slot = k < free
        if mode == 'preview':
            key = f'{tk}|P|{dk}'
            if key in st['seen']: continue
            info['title'] = f"flip forming {now_et():%H:%M} ET"; png = None
            try: png = chart(tk, D[tk], info, 'BUY', os.path.join(LIVE, f'hp_{tk}.png'))
            except Exception as e: print('  ! chart', str(e)[:80])
            txt = (f"\U0001f3af HIGH-PROB {name}: daily vector flip FORMING ({info['px']:.2f} at {now_et():%H:%M} ET). "
                   + (f"If it holds, the rule BUYS AT THE CLOSE (market-on-close); slot {held + k + 1}/{K}.\n" if slot else f"All {K} slots are full: tracked, not bought.\n")
                   + score_line(r, SEL) + f" · {RG.vix_line(gate)}\n"
                   f"Exit = the daily vector's bear flip: a close below {info['stop']:.2f} ({risk:.1%} under). No other stop.")
            if post(txt, [png] if png else None, dry=dry): st['seen'].append(key); st['preview'][f'{tk}|{dk}'] = r['oscore'] if r['oscore'] == r['oscore'] else r['score']
        else:
            key = f'{tk}|B|{dk}'
            if key in st['seen']: continue
            info['title'] = f"flip on the {day:%b %d} close"; png = None
            try: png = chart(tk, D[tk], info, 'BUY', os.path.join(LIVE, f'hp_{tk}.png'))
            except Exception as e: print('  ! chart', str(e)[:80])
            bt = REF['bt']
            txt = ((f"\U0001f3af HIGH-PROB BUY {name} · daily vector flip on the {day:%a %b %d} close {info['px']:.2f} · slot {held + 1}/{K} (1/{K} of the book)\n" if slot else
                    f"⭐ HIGH-PROB {name} qualified (daily flip, close {info['px']:.2f}) but all {K} slots are full: not bought.\n")
                   + score_line(r, SEL) + "\n"
                   f"Exit = the daily vector's bear flip: a close below {info['stop']:.2f} today ({risk:.1%} under; the line ratchets up). No other stop.\n"
                   f"{RG.vix_line(gate)}\n"
                   + (f"Backtest 2018-07 to 2026-10 (708 POOL), {K} slots + VIX gate: +19.4%/yr, Sharpe 1.06, max DD -22.6%, 41% of trades green (without the stock win rate +17.2%, 0.98, -27.5%)." if SEL == 'online' else
                      f"Backtest 2018-26, {K} slots + VIX gate: {bt['book6']['cagr']:+.1%}/yr, max DD {bt['book6']['maxdd']:.1%}, {bt['book6']['win']:.0%} of trades green."))
            if post(txt, [png] if png else None, dry=dry):
                st['seen'].append(key)
                if slot and not dry: st['pos'][tk] = dict(px=info['px'], day=str(day.date()), stop=info['stop'], score=r['score'], oscore=r['oscore'], sel=SEL); held += 1
    if mode == 'close':                                                   # previews that did not hold into the close
        for pk in [p for p in st['preview'] if p.endswith(dk)]:
            tk = pk.split('|')[0]
            if tk not in {r['tk'] for r in top}:
                key = f'{tk}|NOHOLD|{dk}'
                if key not in st['seen'] and post(f"↩️ HIGH-PROB {tk.replace('-', '.')}: the flip did not hold into the close (or fell below the cut). No trade.", dry=dry): st['seen'].append(key)
        st['preview'] = {p: v for p, v in st['preview'].items() if p.endswith(dk)}
    if not dry: save_state(st)
    return top, exits


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--mode', default='close', choices=['close', 'preview']); ap.add_argument('--dry', action='store_true')
    ap.add_argument('--any-day', action='store_true', help='testing: scan the last bar even if it is not today'); a = ap.parse_args()
    res = scan(a.mode, a.dry, a.any_day); sys.exit(3 if res is None else 0)          # 3 = today's bar not published yet (the worker retries)
