"""Report 906c (declared in IDEOLOGY before results): overnight leg sized by the 0DTE gamma read inside the 904 Lucid lifecycle.
Run: python3 /home/claude/data888/run_redirect2.py xs/report_906c_on_lifecycle.py"""
import pickle
src = open('/home/claude/fartpie/xs/report_904_lucid_options.py').read(); src = src[:src.index("print('\\nPDF CHECK")]
exec(compile(src, 'r904', 'exec'))
L892 = pickle.load(open('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/legs892.pkl', 'rb'))
ONP = set(pd.to_datetime(L892['ON+'].day).dt.normalize()); ONM = set(pd.to_datetime(L892['ON-'].day).dt.normalize())
Z = pd.read_csv('/home/claude/data906/feat0p/QQQ.csv', parse_dates=['date', 'nd']); B = Z.dropna(subset=['nd']).set_index('nd'); B.index = B.index.normalize()
G0p, G0 = B.gex0p.dropna(), B.gex0.dropna()
GA = pd.read_csv('/home/claude/wt_main/live_data/gex/QQQ.csv', parse_dates=['date']).set_index('date').net_gex.sort_index(); GA.index = GA.index.normalize(); GA = GA.shift(1)
DD = [pd.Timestamp(D_[k]).normalize() for k in range(NS)]
def remap(Lx, rule):
    out, cnt = [], dict(on=0, changed=0, s1=0)
    for k in range(NS):
        d = DD[k]; row = []
        for th, net, mae, p in Lx[k]:
            if p[1] == 'N' and rule in ('swap0', 'swapA', 'flat'):
                cnt['on'] += 1; u0 = .4 if d in ONP else .1 if d in ONM else None
                if u0 is not None:
                    if rule == 'flat': u1 = .25
                    else:
                        g = G0p.get(d, np.nan) if rule == 'swap0' else GA.get(d, np.nan)
                        u1 = u0 if not np.isfinite(g) else (.4 if g < 0 else .1)
                    if u1 != u0: cnt['changed'] += 1
                    th = (min(th[0] / u0 * u1, 1.75),) + tuple(th[1:])
            elif rule == 's1n' and p[1] == 955 and p[0] == 570:
                g = G0.get(d, np.nan)
                if np.isfinite(g) and g < 0: th = (min(th[0] * 1.5, 1.75),) + tuple(th[1:]); cnt['s1'] += 1
            row.append((th, net, mae, p))
        out.append(row)
    return out, cnt
LISTS = {}
for nm, rule in (('V0 current', None), ('V1 ON-SWAP-0DTE', 'swap0'), ('V2 ON-SWAP-ALL', 'swapA'), ('V3 ON-FLAT', 'flat'), ('V4 S1N', 's1n')):
    if rule is None: LISTS[nm] = (LeN, LfN); continue
    e, c1 = remap(LeN, rule); f, c2 = remap(LfN, rule); LISTS[nm] = (e, f); print(nm, 'eval list:', c1, '| funded list:', c2, flush=True)
PRICE = {'OFF-40': 115, 'OFF-50': 130}; OPT = {'OFF-40': (.4, 0), 'OFF-50': (.5, 0)}
SETUPS = [('OFF-50 x1.5 lock', 'OFF-50', 1.5, int(.5 * TGT)), ('OFF-40 x1', 'OFF-40', 1.0, 0)]
starts = [k for k in range(NS) if t0 <= D_[k] <= pd.Timestamp('2025-10-31')]
OUT = {}
print('\nLIFECYCLES (904 measure: buy every start day, reset after a failed eval up to 365 days, no monthly fee; $/slot-yr on starts to 2024-06)')
for sn, o, xm, lock in SETUPS:
    cons, dll = OPT[o]; price = PRICE[o]; base = None
    for vn, (Le_, Lf_) in LISTS.items():
        EVM, FUM = {}, {}
        R = []
        for k in starts:
            kk, tries, funded, kp = k, 0, False, None
            while kk < NS and (D_[kk] - D_[k]).days <= 365:
                tries += 1
                if kk not in EVM: EVM[kk] = EV2(Le_, kk, cons, dll, xm, lock)
                r, k2 = EVM[kk]
                if r == 'pass': funded, kp = True, k2; break
                if r == 'open': break
                kk = k2 + 1
            if funded:
                if kp + 1 < NS:
                    if kp + 1 not in FUM: FUM[kp + 1] = FU2(Lf_, kp + 1, dll)
                    fr, k3, pays = FUM[kp + 1]
                else: fr, k3, pays = 'open', NS, []
                endk = k3 if fr in ('lost', 'graduated') else NS - 1
            else: fr, pays, endk = None, [], min(kk, NS - 1)
            mo = max((D_[min(endk, NS - 1)] - D_[k]).days, 1) / 30.44; paid = sum(x for _, x in pays)
            R.append(dict(start=D_[k], yr=D_[k].year, funded=funded, dtf=(D_[kp] - D_[k]).days if funded else np.nan, tries=tries, npay=len(pays), paid=paid,
                          blown=(fr == 'lost' and not pays) if funded else np.nan, net=paid - tries * price, mo=mo))
        R = pd.DataFrame(R); OUT[(sn, vn)] = R
        Q = R[R.start <= '2024-06-30']; tr = Q.yr.between(2019, 2021); rate = lambda q: q.net.sum() / q.mo.sum() * 12
        r_all, r_tr, r_te, bl = rate(Q), rate(Q[tr]), rate(Q[~tr]), Q.blown.mean()
        if base is None: base = (r_all, r_tr, r_te, bl)
        ok = vn != 'V0 current' and r_tr > base[1] and r_te > base[2] and bl <= base[3] + .02
        print(f"  {sn:16s} {vn:16s} funded by 30 d {(R.dtf <= 30).mean():.0%} | blown unpaid {bl:.1%} | payouts {Q.npay.mean():.2f} | $/SLOT-YR ${r_all:,.0f} (train ${r_tr:,.0f} / test ${r_te:,.0f})"
              f"{'  ADOPT' if ok else ''}", flush=True)
        print('      by era: ' + ' '.join(f"{e} ${rate(Q[Q.yr.map(era) == e]):,.0f}" for e in ERAS), flush=True)
pickle.dump(OUT, open('/home/claude/data906/out/r906c.pkl', 'wb'))
