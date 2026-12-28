"""Bridge from live scheduler snapshots to the ECHO policy and borrowing priors."""

import os
from collections import Counter

from echo_method import policy, surface
from banks import surface_layouts
from config import CONFIG
from online import work

COUNTS = Counter()


def estimate(profile, N, B, S):
    row = surface.predict(CONFIG, profile, N, B, S)
    if row:
        COUNTS["joint_predictions"] += 1
    return row


class Chooser:
    def choose(self, N, B, S, mincontext, maxcontext):
        fixed = os.environ.get("ECHO_FIXED_PROFILE")
        rows = []
        for name in CONFIG["models"]:
            row = estimate(name, N, B, S)
            if not row and fixed:
                # Fixed-tier sampling clamps only the regression inputs.
                box = CONFIG["domain"]
                point = [
                    min(max(x, lo), hi)
                    for x, (lo, hi) in zip((N, B, S), (box["N"], box["B"], box["S"]))
                ]
                row = estimate(name, *point)
            if row:
                rows.append(row)
        if fixed:
            chosen = next((r for r in rows if r["profile"] == fixed), None)
            if chosen is None:
                raise ValueError(f"No valid prediction for fixed profile {fixed}")
            e, d, _ = Response.layouts[fixed]
            result = dict(chosen, E_SM=e, D_SM=d, supported=True, reason="FIXED")
        else:
            result = policy.choose(rows, N, B, work.w, self.live_used)
        return dict(
            result,
            prediction_supported=result["supported"],
            overlap_SM=8,
            KV_used_ratio=self.live_used,
            KV_snapshot=self.live_snapshot,
        )


class Response:
    """Auxiliary priors for the scheduler; only Chooser selects joint layouts."""

    layouts = surface_layouts()
    model = CONFIG["runtime"]

    def validate_banks(self, proof):
        for name, layout in self.layouts.items():
            if tuple(proof[name][k] for k in ("E_SM", "D_SM", "overlap_SM")) != layout:
                raise RuntimeError(f"Incorrect physical layout: {name}")

    def predict(self, profile, N, B, S):
        row = estimate(profile, N, B, S)
        if row:
            return dict(row, D_ms=row["D_period_ms"])
        m = self.model["fallback"].get(profile)
        d = self.model["fallback_domain"]
        if not m or not all(d[k][0] <= x <= d[k][1] for k, x in zip("NBS", (N, B, S))):
            return None
        n = N / 1000
        e = sum(a * b for a, b in zip(m["E_ms"], (1, n, n * n)))
        features = (1, max(0, (B - 16) / 32), S / 131072, n)
        period, gpu = (
            sum(a * b for a, b in zip(m[k], features))
            for k in ("D_period_ms", "D_gpu_ms")
        )
        if min(e, period, gpu) > 0:
            return dict(E_ms=e, D_ms=period, D_gpu_ms=gpu)

    def solo_predict(self, profile, N):
        coeff = self.model["solo"].get(str(self.layouts[profile][0]))
        if coeff and 1961 <= N <= 6110:
            n = N / 1000
            value = sum(a * b for a, b in zip(coeff, (1, n, n * n)))
            if value > 0:
                return value
        row = estimate(profile, N, 7, 33703)
        return row["E_ms"] if row else None

    def native_D_predict(self, B, S):
        model = self.model["native_D"]
        d = model["domain"]
        if B <= 0 or not all(
            d[k][0] <= x <= d[k][1]
            for k, x in [("B", B), ("D_sumcontext", S), ("mean_context", S / B)]
        ):
            return None
        value = sum(
            a * b
            for a, b in zip(
                model["coefficients"], (1, max(0, (B - 16) / 32), S / 131072)
            )
        )
        return value if value > 0 else None
