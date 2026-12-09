"""224c: pure randomness through the current LucidFlex 50K rules (40% eval consistency). Coin-flip trade a day to stop or target; vectorised over paths."""
import numpy as np
rng = np.random.default_rng(224); P = 100_000
def run(stop_d, rr, n_days=1500, cost_d=None):
    """stop_d: $ lost at the stop; rr: target / stop. Returns P(pass), median days to pass, P(first payout | funded), median funded days."""
    cost = cost_d if cost_d is not None else stop_d / 50          # 1 NQ point per trade at the same contract count as a 50-pt stop
    win_d = stop_d * rr - cost; loss_d = -stop_d - cost; p_win = 1 / (1 + rr)
    # ---- eval
    bal = np.zeros(P); floor = np.full(P, -2000.); peak = np.zeros(P); best = np.zeros(P); state = np.zeros(P, int); dpass = np.full(P, np.nan)
    for t in range(n_days):
        a = state == 0
        if not a.any(): break
        w = rng.random(P) < p_win; mae = np.where(w, rng.random(P) * stop_d, stop_d) + cost
        br = a & (bal - mae <= floor); state[br] = -1; a &= ~br
        pnl = np.where(w, win_d, loss_d); bal = np.where(a, bal + pnl, bal); best = np.where(a, np.maximum(best, pnl), best)
        ok = a & (bal >= 3000) & (best <= 0.4 * bal); state[ok] = 1; dpass[ok] = t + 1
        upd = a & ~ok & (floor < 100); peak = np.where(upd, np.maximum(peak, bal), peak); floor = np.where(upd, np.minimum(np.maximum(floor, peak - 2000), 100.), floor)
    p_pass = (state == 1).mean()
    # ---- funded, until the first payout
    bal = np.zeros(P); floor = np.full(P, -2000.); peak = np.zeros(P); d150 = np.zeros(P, int); st = np.zeros(P, int); dpay = np.full(P, np.nan)
    for t in range(n_days):
        a = st == 0
        if not a.any(): break
        w = rng.random(P) < p_win; mae = np.where(w, rng.random(P) * stop_d, stop_d) + cost
        br = a & (bal - mae <= floor); st[br] = -1; a &= ~br
        pnl = np.where(w, win_d, loss_d); bal = np.where(a, bal + pnl, bal); d150 += (a & (pnl >= 150)).astype(int)
        ok = a & (d150 >= 5) & (bal >= 1000); st[ok] = 1; dpay[ok] = t + 1
        upd = a & ~ok & (floor < 100); peak = np.where(upd, np.maximum(peak, bal), peak); floor = np.where(upd, np.minimum(np.maximum(floor, peak - 2000), 100.), floor)
    p_pay = (st == 1).mean()
    return p_pass, np.nanmedian(dpass), p_pay, np.nanmedian(dpay)
print('Closed form, continuous zero-edge random walk (no consistency, no $150 days):')
pe = np.exp(-2100 / 2000) * (2000 / 2900); pf = np.exp(-1000 / 2000)
print(f'  eval: P(reach +$2,100 before a $2,000 drop from the peak) = e^(-2100/2000) = {np.exp(-2100/2000):.3f}; then floor locked at +$100: P(+$3,000 before +$100 from +$2,100) = 2000/2900 = {2000/2900:.3f}; pass = {pe:.3f}')
print(f'  funded: P(+$1,000 before a $2,000 drop) = e^(-1000/2000) = {pf:.3f}; per eval bought = {pe*pf:.3f} -> {1/(pe*pf):.1f} evals per first payout')
print('\nCoin flip a day, to stop or target (100k paths):')
print(f"{'stop $':>7} {'R:R':>4} {'win $':>6} | {'pass':>5} {'days':>5} | {'paid':>5} {'days':>5} | {'per eval':>8} {'evals/payout':>12} {'50% chance':>10} {'90% chance':>10}")
for stop_d in (100, 150, 200, 300, 500, 750, 1000):
    for rr in (1, 2, 3):
        a, da, b, db = run(stop_d, rr); p = a * b
        n50 = int(np.ceil(np.log(0.5) / np.log(1 - p))) if p > 0 else 0; n90 = int(np.ceil(np.log(0.1) / np.log(1 - p))) if p > 0 else 0
        print(f"{stop_d:>7} {rr:>3}:1 {stop_d*rr:>6} | {a:5.1%} {da:5.0f} | {b:5.1%} {db:5.0f} | {p:8.1%} {(1/p if p>0 else float('inf')):12.1f} {n50:>10} {n90:>10}", flush=True)
