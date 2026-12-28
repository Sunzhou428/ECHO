"""Constrained two-branch decode latency fit (milliseconds)."""

import numpy as np


def _nnls_cols(X, y, nonneg):
    """Least squares with selected coefficients clamped >= 0 (active-set)."""
    free = np.ones(X.shape[1], bool)
    for _ in range(10):
        c = np.zeros(X.shape[1])
        c[free], *_ = np.linalg.lstsq(X[:, free], y, rcond=None)
        bad = [i for i in nonneg if free[i] and c[i] < 0]
        if not bad:
            return c
        free[bad] = False
    return c


def fit(B, S, N, y, p_nonneg=(1,)):
    """p_nonneg: indices of the P branch (1, B, n) clamped >= 0. Default keeps aB>=0 only."""
    XP = np.c_[np.ones_like(B), B, N / 1000]
    XL = np.c_[np.ones_like(S), S / 131072]
    pn = list(p_nonneg)
    best = None
    for split in (0.3, 0.5, 0.7):  # multiple initial branch assignments on S quantiles
        useL = S >= np.quantile(S, split)
        for _ in range(50):
            cL = (
                _nnls_cols(XL[useL], y[useL], [1])
                if useL.sum() > 10
                else _nnls_cols(XL, y, [1])
            )
            cP = (
                _nnls_cols(XP[~useL], y[~useL], pn)
                if (~useL).sum() > 10
                else _nnls_cols(XP, y, pn)
            )
            new = XL @ cL >= XP @ cP
            if (new == useL).all():
                break
            useL = new
        pred = np.maximum(XP @ cP, XL @ cL)
        loss = np.mean(np.abs(pred / y - 1))
        if best is None or loss < best[0]:
            best = (loss, cP, cL)
    return best[1], best[2]


def predict(c, B, S, N):
    cP, cL = c
    return np.maximum(cP[0] + cP[1] * B + cP[2] * N / 1000, cL[0] + cL[1] * S / 131072)


def err(p, y):
    e = np.abs(p / y - 1)
    return float(e.mean() * 100), float(np.percentile(e, 90) * 100)
