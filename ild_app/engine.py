"""Influence line calculations (port of the workbook's FindBM / FindSF macros)."""
import numpy as np

def _v(loads, gaps): return (loads, list(np.cumsum(gaps)))
A = [27, 27, 114, 114, 68, 68, 68, 68]
VEHICLES = {   # axle loads (kN), spacing from previous axle (m)
    "70R Wheeled": _v([80,120,120,170,170,170,170], [0,3.98,1.52,2.13,1.37,3.05,1.37]),
    "70R Tracked": _v([35]+[70]*9+[35], [0]+[.49]*10),
    "70R Bogie":   _v([200]*4, [0,1.2,10,1.2]),
    "Class A (2 trains)": _v(A*2, [0,1.1,3.2,1.2,4.3,3,3,3,18,1.1,3.2,1.2,4.3,3,3,3]),
}

def ordinate(L, a, c, kind):
    """Influence ordinate at section c for loads at positions a (0 if off the span)."""
    a = np.asarray(a, float)
    on = (a >= -1e-9) & (a <= L + 1e-9)
    if kind == "BM":
        y = np.where(a <= c, a * (L - c) / L, c * (L - a) / L)
    elif kind == "R right":
        y = a / L
    else:  # SF; "R left" is SF at c = 0
        left = (a < c - 1e-9) if c > 0 else np.zeros(a.shape, bool)
        y = np.where(left, -a / L, (L - a) / L)
    return np.where(on, y, 0.0)

def arrange(loads, off, reverse):
    P, o = np.array(loads, float), np.array(off, float)
    return (P[::-1], (o[-1] - o)[::-1]) if reverse else (P, o)

def maximum(L, loads, off, c, kind, both=True):
    """Exact maximum: the response peaks when an axle is at the section or a support."""
    best = (0.0, 0.0, False)          # value, first axle position, reversed
    for rev in ([False, True] if both else [False]):
        P, o = arrange(loads, off, rev)
        s = np.concatenate([t - o for t in (0, c, L)])
        s = np.concatenate([s - 1e-7, s, s + 1e-7])
        val = ordinate(L, s[:, None] + o, c, kind) @ P
        i = np.abs(val).argmax()
        if abs(val[i]) > abs(best[0]) + 1e-6:
            best = (float(val[i]), float(s[i]), rev)
    return best

def diagrams(L, P, pos, x):
    on = (pos >= 0) & (pos <= L)
    p, a = P[on], pos[on]
    RA = float((p * (L - a)).sum() / L)
    V = RA - ((x[:, None] > a) * p).sum(1)
    M = RA * x - (np.clip(x[:, None] - a, 0, None) * p).sum(1)
    return RA, float(p.sum() - RA), V, M
