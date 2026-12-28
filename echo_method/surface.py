"""Cost surface: predicts encode time and decode period for each E/D SM split.

The surface is a fitted, per-(model, profile) response with three branches:

    T_E      = c0 + c1*n + c2*n^2                (n = N/1000 encode tokens)
    T_D_gpu  = max(P, L)
      P      = a0 + aB*B + aN*N/1000             (host-launch floor)
      L      = b0 + bS*S/131072                  (KV read, S = summed context)
    T_D_per  = T_D_gpu + gap(B, S, N)            (period = busy + idle gap)

The decoder is the union of the platform floor and the memory branch, so it
cannot go below P however small the context is. The default fit uses the complete measured decode period directly; its
separate gap coefficients are zero.

"""

from __future__ import annotations

import json
from pathlib import Path


def load_bundle(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)


def in_domain(bundle: dict, profile: str, N: float, B: float, S: float) -> bool:
    d = bundle["domain"]
    return (
        profile in bundle["models"]
        and d["N"][0] <= N <= d["N"][1]
        and d["B"][0] <= B <= d["B"][1]
        and d["S"][0] <= S <= d["S"][1]
    )


def predict(bundle: dict, profile: str, N: float, B: float, S: float):
    """Return the predicted rows for one profile, or None outside the domain."""
    if not in_domain(bundle, profile, N, B, S):
        return None
    m = bundle["models"][profile]
    a0, aB, aN, b0, bS = m["GPU_max_coefficients"]
    P = a0 + aB * B + aN * N / 1000
    L = b0 + bS * S / 131072
    gpu = max(P, L)
    ef = [1, N / 1000, (N / 1000) ** 2]
    gf = [1, max(0, (B - 16) / 32), S / 131072, N / 1000]
    te = sum(a * b for a, b in zip(m["E_ms"], ef))
    gap = sum(a * b for a, b in zip(m["gap_coefficients"], gf))
    if te <= 0 or gpu <= 0 or gap < 0:
        return None
    return dict(
        profile=profile,
        E_ms=te,
        D_gpu_ms=gpu,
        D_period_ms=gpu + gap,
        GPU_platform_branch_ms=P,
        GPU_memory_branch_ms=L,
        cost_kind="MAX_SURFACE_APPROX",
    )


def rows_for(bundle: dict, N: float, B: float, S: float, profiles=None) -> list[dict]:
    """Predict every layout in the bundle that supports this (N, B, S)."""
    out = []
    for p in profiles or bundle["models"]:
        v = predict(bundle, p, N, B, S)
        if v is not None:
            out.append(v)
    return out
