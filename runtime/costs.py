"""Real E96 no-D calibration replaces only launched solo source; old progress/score retained."""

import math


class E96CostModel:
    def __init__(self):
        from engine.shape_costs import EncoderCost

        self.values = {}
        self.shape_model = EncoderCost()

    def update(self, sizes, noD_ms, source):
        key = tuple(sizes)
        if not key or any(type(n) is not int or n <= 0 for n in key):
            raise ValueError("positive integer shape")
        if not math.isfinite(noD_ms) or noD_ms <= 0:
            raise ValueError("positive finite observed E96noD")
        old = self.values.get(key)
        self.values[key] = dict(
            n=1 if old is None else old["n"] + 1,
            noD_ms=noD_ms if old is None else 0.7 * old["noD_ms"] + 0.3 * noD_ms,
            last_source=source,
        )
        self.shape_model.update(key, noD_ms, source)
        return dict(self.values[key])

    def predict(self, sizes):
        value = self.values.get(tuple(sizes))
        if value is not None:
            return dict(value, method="exact_shape_EWMA")
        fit = self.shape_model.predict(sizes)
        return (
            None
            if fit is None
            else dict(
                fit,
                noD_ms=fit["ms"],
                last_source="independent_measured_E96_noD_shape_fit",
            )
        )


def select_solo(de, z, planning_k0):
    if z["launch"].is_set() and de._enable_inflight_cost:
        model = de._e96_cost_model.predict(z["sizes"])
        if model is None:
            return dict(
                ms=None,
                source="E96_noD_unknown",
                reason="no_corresponding_E96_noD_sample",
                U_model=None,
                prefix=[],
                E96_model=None,
            )
        return dict(
            ms=model["noD_ms"],
            source="E96_noD_calibrated",
            reason="launched_same_job_remaining_via_original_progress_fraction",
            U_model=None,
            prefix=[],
            E96_model=model,
        )
    result = planning_k0(de, z)
    result["E96_model"] = None
    return result


"""Separate fullGreen128 costs and read-only k0 planning alternative (not next-packet oracle)."""


class UCostModel:
    def __init__(self):
        from engine.shape_costs import EncoderCost

        self.values = {}
        self.visual = EncoderCost()
        self.handoff = EncoderCost()
        self.overhead_ms = None
        self.overhead_n = 0

    def seed_visual_only(self, sizes, ms, source):
        return self.visual.update(sizes, ms, source)

    def update(self, sizes, visual_ms, handoff_envelope_ms, source):
        key = tuple(sizes)
        if not key or any(type(n) is not int or n <= 0 for n in key):
            raise ValueError("positive integer sizes required")
        if not all(
            math.isfinite(x) and x > 0 for x in [visual_ms, handoff_envelope_ms]
        ):
            raise ValueError("positive finite observed durations required")
        old = self.values.get(key)
        n = 1 if old is None else old["n"] + 1
        self.values[key] = dict(
            n=n,
            visual_ms=visual_ms
            if old is None
            else 0.7 * old["visual_ms"] + 0.3 * visual_ms,
            handoff_envelope_ms=handoff_envelope_ms
            if old is None
            else 0.7 * old["handoff_envelope_ms"] + 0.3 * handoff_envelope_ms,
            last_source=source,
        )
        self.visual.update(key, visual_ms, source)
        self.handoff.update(key, handoff_envelope_ms, source)
        overhead = max(0.0, handoff_envelope_ms - visual_ms)
        self.overhead_ms = (
            overhead
            if self.overhead_ms is None
            else 0.7 * self.overhead_ms + 0.3 * overhead
        )
        self.overhead_n += 1
        return dict(self.values[key])

    def predict(self, sizes):
        value = self.values.get(tuple(sizes))
        if value is not None:
            return dict(value, method="exact_shape_EWMA")
        visual = self.visual.predict(sizes)
        if visual is None or self.overhead_ms is None:
            return None
        return dict(
            n=visual["n"],
            visual_ms=visual["ms"],
            handoff_envelope_ms=visual["ms"] + self.overhead_ms,
            last_source="measured_U_visual_plus_independent_observed_handoff_residual",
            method="visual_fit_plus_nonnegative_handoff_overhead",
            visual_fit=visual,
            handoff_residual_ms=self.overhead_ms,
            handoff_residual_n=self.overhead_n,
        )


def planning_k0(de, z):
    old = de.predict_E(z, False)

    def fallback(reason):
        return dict(ms=old, source="E96_solo", reason=reason, U_model=None, prefix=[])

    if z["launch"].is_set():
        return fallback("already_launched_E96_cannot_switch")
    if not de._fullsm_cost_enabled:
        return fallback("baseline_original_E96")
    model = de._u_cost_model.predict(z["sizes"])
    if model is None:
        return fallback("U_shape_not_calibrated")
    keys = {f.identifier for _, f in z["items"]}
    needs = []
    seen = set()
    for r in list(de.s.running) + list(de.s.waiting):
        if r.request_id in seen:
            continue
        seen.add(r.request_id)
        if de.is_d(r):
            continue
        c = r.num_computed_tokens
        q = min(de.s.max_num_scheduled_tokens, max(0, r.num_tokens_with_spec - c))
        if not q:
            continue
        for f in r.mm_features:
            p = f.mm_position
            if f.identifier in keys and p.offset < c + q and p.offset + p.length > c:
                needs.append(
                    dict(
                        request=r.request_id,
                        hash=f.identifier,
                        computed=c,
                        prefix_end=c + q,
                    )
                )
    if not needs:
        return fallback("no_current_P_prefix_pending_hash_dependency")
    return dict(
        ms=model["handoff_envelope_ms"],
        source="fullGreen128_handoff",
        reason="unlaunched_readonly_current_prefix_dependency_not_next_packet_guarantee",
        U_model=model,
        prefix=needs,
    )
