"""Small positive measured E cost models, independent for each execution state.

For a single image the model is a*N + b*N^2 (connector tokens scaled by 1024).
Exact shapes use their EWMA; other shapes use a nonnegative least-squares fit.
This is a calibrated startup/generalization estimate, not an overlap guarantee.
The native/U/E-noD/E-joint states must never train one another implicitly.
"""

import math


class EncoderCost:
    def __init__(self):
        self.values = {}

    @staticmethod
    def key(sizes):
        key = tuple(sizes)
        if not key or any(type(n) is not int or n <= 0 for n in key):
            raise ValueError("Positive integer connector token sizes required")
        return key

    def update(self, sizes, ms, source):
        key = self.key(sizes)
        if (
            not math.isfinite(ms)
            or ms <= 0
            or not isinstance(source, str)
            or not source
        ):
            raise ValueError("Positive finite measured duration and source required")
        old = self.values.get(key)
        self.values[key] = dict(
            n=1 if old is None else old["n"] + 1,
            ms=ms if old is None else 0.7 * old["ms"] + 0.3 * ms,
            last_ms=ms,
            last_source=source,
        )
        return dict(self.values[key])

    def predict(self, sizes):
        key = self.key(sizes)
        if not self.values:
            return None
        if key in self.values:
            return dict(
                self.values[key],
                method="exact_shape_EWMA",
                extrapolated=False,
                calibration_shapes=len(self.values),
            )
        # Multi-image ED helpers are outside the current helper=1 contract.
        # Native multi-image batches remain measured by exact shape only.
        if len(key) != 1:
            return None
        rows = [(k[0] / 1024, v["ms"]) for k, v in self.values.items() if len(k) == 1]
        if not rows:
            return None
        # Unweighted per-shape means: a frequent small image must not erase the
        # information carried by a rare large one merely due to repeat count.
        s2 = sum(x * x for x, _ in rows)
        s3 = sum(x**3 for x, _ in rows)
        s4 = sum(x**4 for x, _ in rows)
        y1 = sum(x * y for x, y in rows)
        y2 = sum(x * x * y for x, y in rows)
        options = [(max(0, y1 / s2), 0), (0, max(0, y2 / s4))]
        det = s2 * s4 - s3 * s3
        if det > 1e-12 * s2 * s4:
            a, b = (y1 * s4 - y2 * s3) / det, (y2 * s2 - y1 * s3) / det
            if a >= 0 and b >= 0:
                options.append((a, b))
        a, b = min(
            options,
            key=lambda ab: sum((ab[0] * x + ab[1] * x * x - y) ** 2 for x, y in rows),
        )
        x = key[0] / 1024
        return dict(
            ms=a * x + b * x * x,
            n=sum(v["n"] for v in self.values.values()),
            method="nonnegative_linear_quadratic_connector_tokens",
            a_per_1024=a,
            b_per_1024_squared=b,
            calibration_shapes=len(rows),
            calibration_token_range=[
                min(x for x, _ in rows) * 1024,
                max(x for x, _ in rows) * 1024,
            ],
            extrapolated=not min(x for x, _ in rows) <= x <= max(x for x, _ in rows),
            last_source="measured_shape_fit_not_direct_observation",
        )


class ExecutionCosts:
    ROLES = ("native_primary", "full_green", "E_noD", "E_joint")

    def __init__(self):
        self.models = {role: EncoderCost() for role in self.ROLES}

    def update(self, role, sizes, ms, source):
        return self.models[role].update(sizes, ms, source)

    def predict(self, role, sizes):
        return self.models[role].predict(sizes)
