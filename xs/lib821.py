"""821 helpers: TD Sequential, Kalman trend (the post's filter), vector state, the live-rules book."""
import numpy as np, pandas as pd
def td(c, h, l):
    """returns arrays: sell9, buy9, sell13, buy13 (bool at the bar the signal completes)"""
    n = len(c); s9 = np.zeros(n, bool); b9 = np.zeros(n, bool); s13 = np.zeros(n, bool); b13 = np.zeros(n, bool)
    us = ds = 0; scd = bcd = -1; s8 = b8 = np.nan                                   # setup counts; countdown counts (-1 = inactive)
    for i in range(4, n):
        if c[i] > c[i - 4]: us += 1; ds = 0
        elif c[i] < c[i - 4]: ds += 1; us = 0
        else: us = ds = 0
        if us == 9: s9[i] = True; scd = 0; bcd = -1                                  # new sell countdown starts; cancels buy countdown
        if ds == 9: b9[i] = True; bcd = 0; scd = -1
        if scd >= 0 and i >= 2 and c[i] >= h[i - 2]:
            scd += 1
            if scd == 8: s8 = c[i]
            if scd >= 13 and h[i] >= s8: s13[i] = True; scd = -1
        if bcd >= 0 and i >= 2 and c[i] <= l[i - 2]:
            bcd += 1
            if bcd == 8: b8 = c[i]
            if bcd >= 13 and l[i] <= b8: b13[i] = True; bcd = -1
    return s9, b9, s13, b13
def kalman_trend(close):
    F = np.array([[1, 1], [0, 1.]]); Hm = np.array([1, 0.]); Q, R = np.diag([0, 1.1e-7]), 1e-4
    z = np.log(np.asarray(close, float)); x = np.array([z[0], 0.]); P = np.eye(2); tr = np.empty(len(z))
    for i, zz in enumerate(z):
        x = F @ x; P = F @ P @ F.T + Q; K = P @ Hm / (Hm @ P @ Hm + R); x = x + K * (zz - Hm @ x); P = P - np.outer(K, Hm @ P); tr[i] = x[1]
    return tr
