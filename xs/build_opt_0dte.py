"""906 (Dec 27 2026, Rey: "for everything we tested with edge options, try only 0DTE data"). 0DTE-only option features per session from the raw ThetaData chains
(theta_backup: kind 'oi' rows keyed by report_date = OI at the prior close, published pre-market; kind 'eod' rows keyed by created[:10] with bid / ask / volume).
Row date d = the session BEFORE the trade session nd (same 'prior close' convention as theta_feat2, so consumers shift one session):
  next-session (0DTE) book = contracts expiring on nd, priced at d's close (IV from OTM mid, bisection, r 4%), OI from the report published the morning of nd (before nd's open):
     gex0 (net dollar gamma per 1%, calls +, puts -), vanna0, charm0, pc_oi0, oi0, zg0 (zero-gamma level: spot shifted -6%..+6%, IV / OI fixed, crossing nearest spot) and zg0_rel = zg0 / S - 1,
     skew0 = median put IV at 0.97-0.99 x S minus call IV at 1.01-1.03 x S, iv0 = median IV within 1% of spot.
  gex0p = the same book with OI from the report published the morning of d (known the evening of d: for overnight trades into nd).
  d's own 0DTE flow = volume on d of contracts expiring on d: pv0, cv0, pc_vol0 = pv0 / cv0, vol0, share0 = vol0 / all volume on d.
Usage: python3 -I xs/build_opt_0dte.py <theta dir> <out dir> TK ..."""
import sys, glob, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.special import ndtr
SRC, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True); R = 0.04
def bs(S, K, T, s, call):
    d1 = (np.log(S / K) + (R + .5 * s * s) * T) / (s * np.sqrt(T)); d2 = d1 - s * np.sqrt(T)
    c = S * ndtr(d1) - K * np.exp(-R * T) * ndtr(d2); p = K * np.exp(-R * T) * ndtr(-d2) - S * ndtr(-d1); return np.where(call, c, p)
def iv(S, K, T, px, call):
    lo = np.full(len(S), 1e-3); hi = np.full(len(S), 8.0)
    for _ in range(45):
        m = (lo + hi) / 2; v = bs(S, K, T, m, call); up = v < px; lo = np.where(up, m, lo); hi = np.where(up, hi, m)
    s = (lo + hi) / 2; ok = (s > 2e-3) & (s < 7.9); return np.where(ok, s, np.nan)
def greeks(S, K, T, sg):
    sq = np.sqrt(T); d1 = (np.log(S / K) + (R + .5 * sg ** 2) * T) / (sg * sq); d2 = d1 - sg * sq; ph = np.exp(-.5 * d1 ** 2) / np.sqrt(2 * np.pi)
    return ph / (S * sg * sq), -ph * d2 / sg, -ph * (2 * R * T - d2 * sg * sq) / (2 * T * sg * sq) / 365.0
for tk in sys.argv[3:]:
    EODS, OIS, SPOT, VOLALL = [], [], [], []
    for f in sorted(glob.glob(f'{SRC}/{tk}/{tk}_*.parquet')):
        try: x = pd.read_parquet(f, columns=['expiration', 'strike', 'right', 'open_interest', 'report_date', 'kind', 'created', 'bid', 'ask', 'volume'])
        except Exception as ex: print(tk, f, 'ERR', str(ex)[:80]); continue
        x['exp'] = pd.to_datetime(x.expiration.astype(str), errors='coerce')
        oi = x[x.kind == 'oi'].copy(); oi['d'] = pd.to_datetime(oi.report_date); oi = oi[(oi.exp - oi.d).dt.days.between(0, 4)][['d', 'exp', 'strike', 'right', 'open_interest']]   # report-day OI of contracts expiring that day
        ed = x[x.kind == 'eod'].copy(); ed['d'] = pd.to_datetime(ed.created.astype(str).str[:10], errors='coerce'); ed = ed.dropna(subset=['d'])
        if not len(ed): continue
        ed['mid'] = np.where((ed.bid > 0) & (ed.ask > 0), (ed.bid + ed.ask) / 2, np.nan); ed['call'] = ed.right.astype(str).str.upper().str[0] == 'C'; ed['dte'] = (ed.exp - ed.d).dt.days
        c = ed[ed.call & ed.mid.notna()][['d', 'exp', 'strike', 'mid', 'dte']].rename(columns={'mid': 'c'}); p = ed[~ed.call & ed.mid.notna()][['d', 'exp', 'strike', 'mid']].rename(columns={'mid': 'p'})
        cp = c.merge(p, on=['d', 'exp', 'strike']); cp = cp[(cp.dte >= 1) & (cp.dte <= 45)]; cp['gap'] = (cp.c - cp.p).abs()
        best = cp.sort_values('gap').groupby(['d', 'exp']).head(1); best['S'] = best.strike + best.c - best.p; SPOT.append(best.groupby('d').S.median())
        VOLALL.append(ed.groupby('d').volume.sum().rename('vol_all'))
        EODS.append(ed[ed.dte.between(0, 4)][['d', 'exp', 'strike', 'call', 'mid', 'dte', 'volume']]); OIS.append(oi)
    if not EODS: print(tk, 'no data'); continue
    E = pd.concat(EODS); O = pd.concat(OIS); S_ = pd.concat(SPOT).groupby(level=0).median(); VA = pd.concat(VOLALL).groupby(level=0).sum()
    days = sorted(set(E.d)); nxt = dict(zip(days[:-1], days[1:])); rows = []
    for d, g in E.groupby('d'):
        r = dict(date=d); S = S_.get(d, np.nan); r['spot'] = S
        z = g[g.dte == 0]; pv, cv = z[~z.call].volume.sum(), z[z.call].volume.sum()
        r.update(pv0=pv, cv0=cv, vol0=pv + cv, pc_vol0=pv / cv if cv > 0 else np.nan, share0=(pv + cv) / VA.get(d, np.nan) if VA.get(d, 0) > 0 else np.nan)
        nd = nxt.get(d)
        if nd is not None and S == S:
            e = g[(g.exp == nd) & g.mid.notna() & (g.mid >= .02) & (g.strike > .85 * S) & (g.strike < 1.15 * S)].copy()
            e = e[(e.call & (e.strike >= S)) | (~e.call & (e.strike <= S))]
            if len(e) >= 6:
                T = max((nd - d).days, 1) / 365.0; e['iv'] = iv(np.full(len(e), S), e.strike.values, np.full(len(e), T), e.mid.values, e.call.values); e = e.dropna(subset=['iv']); e['m'] = e.strike / S
                o = O[(O.d == nd) & (O.exp == nd)]
                if len(e) >= 6 and len(o):
                    o = o.merge(e[['strike', 'iv']].drop_duplicates('strike'), on='strike'); o['sgn'] = np.where(o.right.astype(str).str.upper().str[0] == 'C', 1, -1)
                    K, sg, w, sgn = o.strike.values, o.iv.values, o.open_interest.values.astype(float), o.sgn.values
                    if len(o) >= 6 and w.sum() > 0:
                        gm, va, ch = greeks(S, K, T, sg)
                        r.update(gex0=(sgn * w * gm * 100 * S * S * .01).sum(), vanna0=(sgn * w * va * 100 * S * .01).sum(), charm0=(sgn * w * ch * 100 * S).sum(),
                                 pc_oi0=w[sgn < 0].sum() / max(w[sgn > 0].sum(), 1.0), oi0=w.sum(), n0=len(o))
                        grid = S * np.linspace(.94, 1.06, 97); net = np.array([(sgn * w * greeks(s_, K, T, sg)[0] * 100 * s_ * s_ * .01).sum() for s_ in grid])
                        sc = np.where(np.sign(net[:-1]) != np.sign(net[1:]))[0]
                        if len(sc):
                            j = sc[np.argmin(np.abs(grid[sc] - S))]; zg = grid[j] - net[j] * (grid[j + 1] - grid[j]) / (net[j + 1] - net[j]); r.update(zg0=zg, zg0_rel=zg / S - 1)
                op = O[(O.d == d) & (O.exp == nd)]                           # OI known the evening of d (report of d's morning) for the night into nd
                if len(e) >= 6 and len(op):
                    op = op.merge(e[['strike', 'iv']].drop_duplicates('strike'), on='strike'); sgp = np.where(op.right.astype(str).str.upper().str[0] == 'C', 1, -1); wp = op.open_interest.values.astype(float)
                    if len(op) >= 6 and wp.sum() > 0: r.update(gex0p=(sgp * wp * greeks(S, op.strike.values, T, op.iv.values)[0] * 100 * S * S * .01).sum(), n0p=len(op))
                pu = e[(~e.call) & e.m.between(.97, .99)].iv.median(); ca = e[e.call & e.m.between(1.01, 1.03)].iv.median(); r['skew0'] = pu - ca
                r['iv0'] = e[(e.m - 1).abs() < .01].iv.median(); r['nd'] = nd
        rows.append(r)
    X = pd.DataFrame(rows).sort_values('date'); X.to_csv(f'{OUT}/{tk}.csv', index=False)
    print(tk, len(X), 'days', X.date.min().date(), X.date.max().date(), '| next-session 0DTE book on', int(X.gex0.notna().sum()), 'days | 0DTE volume on', int((X.vol0 > 0).sum()), 'days', flush=True)
