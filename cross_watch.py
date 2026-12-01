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
def log(*a): print(DS.now_et().strftime('%H:%M:%S ET'), 'cross_watch', *a, flush=True)
def _load(f, d):
    try: return json.load(open(f))
    except Exception: return d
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
    r = x.resample(rule, origin='start_day', offset='9h30min', label='left', closed='left').agg(dict(open='first', high='max', low='min', close='last', volume='sum')).dropna(subset=['close'])
    return r
def build_intraday(names, now=None):
    """{tk: {'1h': lev, '4h': lev}} for names whose 1h / 4h vector is bear with its level above price and within NEAR. Completed bars only."""
    now = now or DS.now_et(); B = WF.bars15(list(names), count=1200); out = {}
    for tk, df in B.items():
        try:
            x = _rth(df)
            if len(x) < 200: continue
            for tf, rule, hrs in (('1h', '1h', 1), ('4h', '4h', 4)):
                q = _bars(x, rule); q = q[q.index + pd.Timedelta(hours=hrs) <= now]                         # completed bars only
                if len(q) < 60: continue
                reg, lev, atr, _ = DS.run_state_machine(q.assign(datetime=q.index)); i = len(q) - 1; c = float(q.close.iat[-1])
                if reg[i] == 1 or lev[i] != lev[i] or lev[i] <= c or lev[i] / c - 1 > NEAR: continue
                out.setdefault(tk, {})[tf] = float(lev[i])
        except Exception as e: log('intraday skip', tk, str(e)[:60])
    return out
def alert_tf(tk, tf, p, lev, L):
    return (f"\u26a1 {tf.upper()} CROSS {tk} {p:.2f} \u2014 through its {tf} vector level {lev:.2f} ({p / lev - 1:+.1%}) at {DS.now_et():%H:%M} ET.\n"
            f"{tf} flips are confirmed on the {tf} bar close and this cross can fail before it. Not backtested as an alert (earlier = noisier). "
            f"ATRP {L['atrp']:.1%} \u00b7 20d median volume ${L['dv'] / 1e6:.1f}M \u00b7 daily close {L['px']:.2f}. Thin book: use a limit.")
def alert(tk, p, L):
    n = DS.now_et()
    return (f"⚡ CROSSING {tk} {p:.2f} — through its daily vector level {L['lev']:.2f} ({p / L['lev'] - 1:+.1%}) at {n:%H:%M} ET (prior close {L['px']:.2f}).\n"
            f"Early warning only: the daily flip is confirmed on the CLOSE and an intraday cross can fail by then; the after-close alert is the backtested signal. "
            f"ATRP {L['atr' if 'atr' in L else 'atrp']:.1%} · 20d median volume ${L['dv'] / 1e6:.1f}M. Late fills here are thin: use a limit.")
def poll(lv, st, dry=False):
    L = lv.get('levels', {}); G = lv.get('gate', {}); I = lv.get('intra', {})
    todo = [(t, 'D', L[t]['lev']) for t in L if f"{t}|{lv['built']}" not in st['seen']]
    for t, d in I.items():
        for tf, lev in d.items():
            k = f"{t}|{tf}|{lv['built']}|{lev:.4f}"                                                  # re-arms when the tf level changes
            if k not in st['seen']: todo.append((t, tf, lev))
    if not todo: return []
    P = WF.prices(sorted({t for t, _, _ in todo})); hit = []
    for tk, tf, lev in todo:
        p = P.get(tk)
        if p is None or p != p or p <= lev: continue
        if tf == 'D': st['seen'].append(f"{tk}|{lv['built']}"); t = alert(tk, p, L[tk])
        else: st['seen'].append(f"{tk}|{tf}|{lv['built']}|{lev:.4f}"); t = alert_tf(tk, tf, p, lev, {**G.get(tk, dict(atrp=0, dv=0, px=0)), 'px': G.get(tk, {}).get('px', 0)})
        log(t.split('\n')[0]); hit.append(f'{tk}:{tf}')
        if not dry: DS.post(t)
    return hit
def run_loop():
    if os.getenv('CROSSWATCH_OFF') == '1': return log('off (CROSSWATCH_OFF=1)')
    if not WF.enabled(): return log('off: Webull keys not set on this service (WEBULL_APP_KEY / WEBULL_APP_SECRET)')
    log('up')
    while True:
        try:
            n = DS.now_et(); m = n.hour * 60 + n.minute
            if n.weekday() >= 5 or not (235 <= m < 1200): time.sleep(300); continue
            lv = _load(LV_F, {})
            if lv.get('built') != str(n.date()): lv = build_levels()
            if lv.get('gate') and time.time() - lv.get('intra_t', 0) > 300 and 570 <= m < 965:
                lv['intra'] = build_intraday(lv['gate'].keys()); lv['intra_t'] = time.time(); json.dump(lv, open(LV_F, 'w'))
                log(f"intraday watch: {sum(len(v) for v in lv['intra'].values())} levels on {len(lv['intra'])} names")
            st = _load(ST_F, {'seen': []}); hit = poll(lv, st); st['seen'] = st['seen'][-800:]; json.dump(st, open(ST_F, 'w'))
            if not WF.enabled(): log('Webull feed went off (not subscribed?)'); time.sleep(900)
        except Exception as e: log('error', str(e)[:120])
        time.sleep(POLL)
def selftest():
    rng = np.random.default_rng(3); idx = pd.bdate_range('2025-01-02', periods=400); today = DS.now_et().normalize(); idx = idx[idx < today][-400:]
    c = 2.0 * np.exp(np.cumsum(rng.normal(-0.003, 0.05, len(idx)))); q = pd.DataFrame(dict(open=c, high=c * 1.04, low=c * .96, close=c, volume=3e6), index=idx)
    d = build_levels({'TST': q}); print('selftest levels', d['levels'])
    if d['levels']:
        L = d['levels']['TST']; WF.prices = lambda s: {'TST': L['lev'] * 1.01}; st = {'seen': []}; print('hit', poll(d, st, dry=True)); print('again', poll(d, st, dry=True))
if __name__ == '__main__':
    if '--selftest' in sys.argv: selftest()
    elif '--levels' in sys.argv: d = build_levels(); print(json.dumps(d['levels'], indent=0)[:1500])
    elif '--once' in sys.argv: lv = _load(LV_F, {}) or build_levels(); print('hit', poll(lv, _load(ST_F, {'seen': []}), dry=True))
    else: run_loop()
