"""Report 645 (Dec 7 2026, Rey: vector reads as support/resistance; per timeframe, how long until we know we're rejecting, so a 15m flip can be skipped if 30m/1h is rejecting). DECLARED BEFORE RESULTS.
Mechanism: in a bear regime the vector level above price is resistance. A TOUCH = first bar of a bear run with high >= prior bar's level. The touch bar either flips the vector (closes above: accepted) or closes back below (wick rejection). After a wick rejection the level is later ACCEPTED (vector flips bull) or CONFIRMED rejected (a close >= 1 ATR(touch bar) below the level first).
PART A (time to know), per TF 15m/30m/1h/4h, 33 equities + NQ RTH: P(flip on touch bar), P(confirmed reject | wick rejection), median bars/minutes to confirm, % of confirmations already known by 1/2/3/5 bars, and whether a strong wick (touch bar closes in lower third of its range) already predicts confirmation. By era.
PART B (skip filter): each 15m BULL flip (entry next open, exit next open after first close reg!=1, no other exit, 3bp equities; NQ in points, no cost) split by state of a higher TF (30m, 1h, 4h; last completed bar): BULL | BEAR+REJECTING (a wick-rejection touch within last 3 completed HTF bars, still bear) | BEAR other. Report n, mean net, false% (642 definition: exit before +1 ATR), train 2019-21 | test 2018+2022+, month-clustered t of REJECTING minus (BULL+BEAR other) in test. PASS = REJECTING worse in train AND test, |t_test|>=2 -> skip rule; otherwise not a rule. In-sample on 33 names, no fitting."""
import os, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'; ET = 'America/New_York'
AG = dict(open='first', high='max', low='min', close='last', volume='sum'); TFS = [('15m', '15min', 15), ('30m', '30min', 30), ('1h', '1h', 60), ('4h', '4h', 240)]
def build(d):
    R = {}
    for k, rule, mins in TFS:
        b = d.resample(rule, origin='start_day', offset='9h30min', label='left', closed='left').agg(AG).dropna(subset=['close']).copy()
        regs, lv, a, _ = run_state_machine(b[['high', 'low', 'close']]); b['reg'] = np.asarray(regs); b['lv'] = np.asarray(lv, float); b['a'] = np.asarray(a, float)
        st = b.index.to_series(); b['end'] = np.minimum((st + pd.Timedelta(minutes=mins)).values, (st.dt.normalize() + pd.Timedelta(hours=16)).values); R[k] = b.reset_index().rename(columns={'dt': 'start', 'index': 'start'})
    return R
def load_eq(tk):
    d = pd.read_parquet(SP + f'lse_5m/{tk}.parquet'); d['dt'] = pd.to_datetime(d.ts, utc=True).dt.tz_convert(ET).dt.tz_localize(None); m = d.dt.dt.hour * 60 + d.dt.dt.minute
    return d[(m >= 570) & (m < 960)].sort_values('dt').drop_duplicates('dt').set_index('dt')[['open', 'high', 'low', 'close', 'volume']]
def load_nq():
    d = pd.read_parquet('/home/claude/nqdrive/nq5_drive_et.parquet'); d['dt'] = pd.to_datetime(d.dt); m = d.dt.dt.hour * 60 + d.dt.dt.minute
    return d[(m >= 570) & (m < 960)].sort_values('dt').drop_duplicates('dt').set_index('dt')[['open', 'high', 'low', 'close', 'volume']]
def touches(B):
    reg = B.reg.values; hi = B.high.values; lo = B.low.values; cl = B.close.values; lv = B.lv.values; a = B.a.values; st = B.start.values; n = len(B); rows = []; tr = np.zeros(n, bool)
    for i in range(30, n):
        if reg[i - 1] == 1 or not (hi[i] >= lv[i - 1] > cl[i - 1]) or reg[i - 1] == 1: continue
        if i >= 2 and reg[i - 2] != 1 and hi[i - 1] >= lv[i - 2]: continue  # only the first touch of a run segment: previous bar not already a touch
        flip = reg[i] == 1; pos = (cl[i] - lo[i]) / max(hi[i] - lo[i], 1e-9); res = None; k = 0
        if flip: res, k = 'ACC0', 0
        else:
            tr[i] = True; thr = lv[i - 1] - a[i]
            for j in range(i + 1, n):
                if reg[j] == 1: res, k = 'ACC', j - i; break
                if cl[j] <= thr: res, k = 'REJ', j - i; break
        if res: rows.append((pd.Timestamp(st[i]), res, k, pos))
    return rows, tr
def flips15(R, tk, nq):
    B = R['15m']; reg = B.reg.values; op = B.open.values; hi = B.high.values; cl = B.close.values; a = B.a.values; st = B.start.values; n = len(B); rows = []
    H = {}
    for k in ('30m', '1h', '4h'):
        h = R[k]; _, tr = touches(h); rec = pd.Series(tr).rolling(3, min_periods=1).max().values > 0; H[k] = (h.end.values, h.reg.values, rec)
    for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
        if i < 60 or i + 2 >= n or not a[i] > 0: continue
        e = op[i + 1]; x = None; tgt = cl[i] + a[i]; hit = 0
        for j in range(i + 1, n):
            if hi[j] >= tgt and reg[j] == 1: hit = 1
            if reg[j] != 1: x = op[j + 1] if j + 1 < n else None; break
        if x is None: continue
        ret = (x - e) if nq else (x / e - 1) - .0003
        T = B.end.values[i]; rec = dict(tk=tk, t=pd.Timestamp(st[i]), ret=ret, false=1 - hit)
        for k, (he, hr, rc) in H.items():
            j = np.searchsorted(he, T, side='right') - 1
            rec[k] = 'NA' if j < 30 else ('BULL' if hr[j] == 1 else ('REJ' if rc[j] else 'BEAR'))
        rows.append(rec)
    return rows
if __name__ == '__main__':
    names = sorted(f[:-8] for f in os.listdir(SP + 'lse_5m') if f.endswith('.parquet')); A = []; Bq = []
    for tk in names + ['NQ']:
        try:
            R = build(load_nq() if tk == 'NQ' else load_eq(tk)); 
            for k in ('15m', '30m', '1h', '4h'):
                r, _ = touches(R[k]); A += [(tk, k) + x for x in r]
            Bq += flips15(R, tk, tk == 'NQ')
        except Exception as e: print('skip', tk, e)
        print(tk, len(A), len(Bq), flush=True)
    A = pd.DataFrame(A, columns=['tk', 'tf', 't', 'res', 'k', 'pos']); A.to_pickle(SP + 'e645A.pkl'); Bq = pd.DataFrame(Bq); Bq.to_pickle(SP + 'e645B.pkl')
    yr = A.t.dt.year; A['era'] = np.select([yr <= 2018, yr <= 2021, yr <= 2023], ['18', '19-21', '22-23'], '24-26'); mins = dict(('15m 30m 1h 4h'.split()[i], (15, 30, 60, 240)[i]) for i in range(4))
    for grp, nm in ((A[A.tk != 'NQ'], 'EQUITIES (33)'), (A[A.tk == 'NQ'], 'NQ')):
        print(f'\n##### PART A {nm}: resistance touches in bear runs')
        print('TF    touches  flip-on-touch  wick-rej n  P(confirm REJ)  med bars->min to confirm | confirmed within 1/2/3/5 bars | P(REJ) strong wick (close lower third) vs weak | REJ by era 18|19-21|22-23|24-26')
        for tf in ('15m', '30m', '1h', '4h'):
            S = grp[grp.tf == tf]; W = S[S.res != 'ACC0']
            if len(W) < 30: print(tf, 'few'); continue
            rj = W[W.res == 'REJ']; cum = ' '.join(f'{(rj.k<=c).mean()*100:3.0f}%' for c in (1, 2, 3, 5)); sw = W[W.pos <= 1 / 3]; ww = W[W.pos > 1 / 3]
            ers = ' | '.join(f'{(W[W.era==e].res=="REJ").mean()*100:3.0f}' for e in ('18', '19-21', '22-23', '24-26') if (W.era == e).sum() >= 20)
            print(f'{tf:4s} {len(S):7d}  {(S.res=="ACC0").mean()*100:5.1f}%   {len(W):7d}   {(W.res=="REJ").mean()*100:5.1f}%   {rj.k.median():4.0f} -> {rj.k.median()*mins[tf]:5.0f}m   | {cum} | {(sw.res=="REJ").mean()*100:4.1f}% vs {(ww.res=="REJ").mean()*100:4.1f}% | {ers}')
    yr = Bq.t.dt.year; Bq['split'] = np.where((yr >= 2019) & (yr <= 2021), 'train', 'test'); Bq['mon'] = Bq.t.dt.to_period('M')
    for grp, nm, u in ((Bq[Bq.tk != 'NQ'], 'EQUITIES 15m bull flips, net bp', 1e4), (Bq[Bq.tk == 'NQ'], 'NQ 15m bull flips, points per contract', 1)):
        print(f'\n##### PART B {nm}: by higher-TF state at flip. mean | false% | n  (train | test)')
        for k in ('30m', '1h', '4h'):
            line = []
            for st in ('BULL', 'BEAR', 'REJ'):
                c = []
                for sp in ('train', 'test'):
                    z = grp[(grp[k] == st) & (grp.split == sp)]; c.append(f'{z.ret.mean()*u:+7.1f} {z.false.mean()*100:4.0f}% n{len(z)}' if len(z) else '--')
                line.append(f'{st}: ' + ' | '.join(c))
            te = grp[grp.split == 'test']; A_ = te[te[k] == 'REJ']; B_ = te[te[k].isin(['BULL', 'BEAR'])]
            if len(A_) >= 30:
                m1, m0 = A_.ret.mean(), B_.ret.mean(); g = pd.concat([A_.assign(s=1), B_.assign(s=-1)]).groupby('mon').apply(lambda x: pd.Series(dict(a=(x.s == 1).sum(), b=(x.s == -1).sum(), sa=(x.ret[x.s == 1] - m1).sum(), sb=(x.ret[x.s == -1] - m0).sum())))
                se = np.sqrt(((g.sa / len(A_) - g.sb / len(B_)) ** 2).sum()); line.append(f'test REJ-minus-rest {(m1-m0)*u:+.1f} [t {(m1-m0)/se:+.1f}]')
            print(f'{k:4s} ' + '   '.join(line))
