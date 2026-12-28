import math

from config import CONFIG, EXTRA_WORKSPACE_BYTES
from costs import E96CostModel, UCostModel
import fallback


def install():
    from engine import demand_ed as m
    from engine.buffer_ledger import BufferLedger

    budget = CONFIG["runtime"]["budget"]
    cap = budget["helper_buffer_bytes"]
    fallback.install(m, True, UCostModel)
    old = m.DemandED.__init__

    def init(de, *args, **kwargs):
        old(de, *args, **kwargs)
        de._enable_inflight_cost = True
        de._e96_cost_model = E96CostModel()
        de._buffer_cap = cap
        de._buffer_emit = m.emit
        de._buffer_ledger = BufferLedger(
            de,
            max_output_bytes=cap,
            bytes_per_embed=de.encoder_binding.bytes_per_embed(
                de.encoder_binding.tower.dtype
            ),
            native_spare_slots=budget["native_spare_slots"],
        )
        assert de.encoder_binding.model_type == budget["model_type"]
        assert de.encoder_binding.output_width == budget["output_width"]
        assert not de.all_encoder_graph.enabled
        assert (de.overlap_D_sms, de.overlap_E_sms) == (32, 96)
        worker = de.core.model_executor.driver_worker.worker
        actual = int(worker.available_kv_cache_memory_bytes)
        assert actual >= budget["profile_KV_pool_lower_bound_bytes"], (
            "Native profile fell below resource floor"
        )
        assert (
            de.s.kv_cache_manager.block_pool.num_gpu_blocks
            == (
                int(worker.available_kv_cache_memory_bytes)
                - budget["helper_buffer_bytes"]
                - EXTRA_WORKSPACE_BYTES
            )
            // budget["block_bytes"]
        )
        assert de.s.encoder_cache_manager.cache_size == budget["encoder_cache_slots"]
        assert de.s.max_num_encoder_input_tokens == budget["encoder_compute_tokens"]
        assert de.r.mm_budget.get_encoder_budget() == budget["encoder_compute_tokens"]
        # Populate E96 and handoff estimates from the first local warm-up.
        old_observe = de.observe_E

        def observe(z, cost):
            fields = old_observe(z, cost)
            if not z.get("fullsm_fallback") and not z["paired"]:
                state = de._e96_cost_model.update(
                    z["sizes"], cost, "actual_E96_noD_producer_span"
                )
                m.emit(
                    "E96_noD_model_updated",
                    sizes=z["sizes"],
                    actual_ms=cost,
                    model=state,
                )
            return fields

        de.observe_E = observe
        old_finish = de.finish

        def finish(*a, **kw):
            z = de.z
            result = old_finish(*a, **kw)
            if z is not None and de.z is None:
                for row in z["image_rows"]:
                    value = de.r.encoder_cache[row["feature"].identifier]
                    logical = de.encoder_binding.validate_output(
                        value, row["embeds"], de.encoder_binding.tower.dtype
                    )
                    m.emit(
                        "buffer_output_storage",
                        hash=row["feature"].identifier,
                        logical_bytes=logical,
                        reserved_bytes=row["embeds"]
                        * de._buffer_ledger.bytes_per_embed,
                    )
            return result

        de.finish = finish
        old_step = de.step

        def step(*a, **kw):
            result = old_step(*a, **kw)
            snap = de._buffer_ledger.snapshot()
            assert snap["output_bytes"] <= cap, (
                "Complete retained producer storage exceeded helper byte cap"
            )
            return result

        de.step = step

    m.DemandED.__init__ = init


class FiniteRegistry:
    def __init__(self):
        self.data = CONFIG["runtime"]["registry"]

    def predict_ms(self, kind, role, *, connector_tokens, B, context):
        m = self.data.get(kind + ":" + role)
        if not m or m["rank"] < m["columns"]:
            return None
        if (
            not all(math.isfinite(x) for x in (connector_tokens, B, context))
            or B <= 0
            or context <= 0
            or connector_tokens < 0
        ):
            return None
        n = connector_tokens / 1000
        b = B / 8
        c = context / 4096
        if role == "D128":
            n = 0
        lo, hi = m["training_box_n_b_c"]
        if any(x < low or x > high for x, low, high in zip((n, b, c), lo, hi)):
            return None
        vals = {"1": 1, "n": n, "n2": n * n, "b": b, "c": c}
        answer = sum(
            a * vals[f] for a, f in zip(m["coefficients"], m["features"].split(","))
        )
        return answer if math.isfinite(answer) and answer > 0 else None


def install_costs():
    from engine import demand_ed as m
    from startup_signature import signature

    old = m.DemandED.__init__

    def init(de, *a, **kw):
        old(de, *a, **kw)
        actual = signature(de.r)
        if actual != CONFIG["signature"]:
            raise ValueError(f"Unexpected device, model or software: {actual}")
        reg = FiniteRegistry()

        def state():
            D = {r.request_id: 1 for r in de.s.running if de.is_d(r)}
            B = len(D) or 1
            context = (
                sum(de.s.requests[rid].num_computed_tokens for rid in D) / len(D)
                if D
                else 1024
            )
            return B, context

        class EDict(dict):
            def __init__(self, paired=False):
                self.paired = paired

            def get(self, key, default=None):
                if key in self:
                    return super().get(key)
                sizes, paired = key if self.paired else (key, False)
                B, c = state()
                role = (
                    ("E96_D32" if paired else "E96_noD")
                    if self.paired
                    else "native_primary"
                )
                v = reg.predict_ms(
                    "E", role, connector_tokens=sum(sizes), B=B, context=c
                )
                return default if v is None else v

        class DDict(dict):
            def __init__(self, role):
                self.role = role

            def get(self, key, default=None):
                if key in self:
                    return super().get(key)
                B, bucket = key
                c = max(1, bucket * 1024)
                z = de.z
                n = sum(z["sizes"]) if z else 0
                v = reg.predict_ms("D", self.role, connector_tokens=n, B=B, context=c)
                return default if v is None else v

        de.native_model = EDict()
        de.E_model = EDict(True)
        de.D_full = DDict("D128")
        de.D_joint = DDict("D32_E96")
        de._fallback_joint_D_models = {
            "E112D16": DDict("D16_E112"),
            "E112D32shared16": {},
        }
        de._normal_counts = {}
        de._normal_D_model = de.D_joint
        borrow = de.borrow_D
        de._glm_resource_cost_borrow = borrow

        def bounded_borrow():
            z = de.z
            if z:
                B, c = state()
                n = sum(z["sizes"])
                if any(
                    reg.predict_ms(k, r, connector_tokens=n, B=B, context=c) is None
                    for k, r in [("E", "E96_D32"), ("D", "D128"), ("D", "D32_E96")]
                ):
                    return False
            return borrow()

        de.borrow_D = bounded_borrow

    m.DemandED.__init__ = init
