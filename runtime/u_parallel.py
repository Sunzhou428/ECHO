"""Parallel launch adapter: replace only prelaunch same-producer U fallback.
No Pro, KV-percent policy, postallocation split or speculative scheduler calls.
"""

import os
import math
import time


def actual_coherent_eligible(de):
    """Reuse the closure from the installed original schedule, not a second proxy."""
    import inspect

    expected = "/coherent.py"
    todo = [de.s.schedule]
    seen = set()
    while todo:
        fn = todo.pop()
        if inspect.ismethod(fn):
            fn = fn.__func__
        if not inspect.isfunction(fn) or id(fn) in seen:
            continue
        seen.add(id(fn))
        values = inspect.getclosurevars(fn).nonlocals
        if fn.__code__.co_filename.endswith(expected) and fn.__name__ == "schedule":
            eligible = values.get("eligible")
            if inspect.isfunction(eligible) and eligible.__code__.co_filename.endswith(
                expected
            ):
                return eligible
        todo.extend(
            x for x in values.values() if inspect.isfunction(x) or inspect.ismethod(x)
        )
    return None


def would_U(de):
    from d_opportunity import executable_D

    def no(reason):
        return {"allow": False, "reason": reason}

    try:
        z = de.z
        s = de.s
        if not z or z["launch"].is_set() or z.get("cancel_requested"):
            return no("NOT_UNLAUNCHED")
        if s.requests.get(z["req"].request_id) is not z["req"]:
            return no("OWNER_NOT_LIVE")
        # Do not replace a native hold that protects old P before a future U.
        # Readiness is monotonic before launch; UNKNOWN/not-ready keeps original path.
        if not z["ready"].is_set():
            return no("INPUTS_NOT_READY_KEEP_ORIGINAL")
        if not z.get("ready_cuda") or not z["ready_cuda"].query():
            return no("CUDA_INPUTS_NOT_READY_KEEP_ORIGINAL")
        eligible = getattr(
            de, "_u_actual_coherent_eligible", None
        ) or actual_coherent_eligible(de)
        if eligible is None:
            return no("UNKNOWN_ORIGINAL_COHERENT_CHAIN")
        held, coherent_reason = eligible(z)
        if held:
            return no("ORIGINAL_BOUNDED_COHERENT_HOLD_DUE")
        d = executable_D(de)
        if not d["supported"] or not d["D"]:
            return no("NO_SUPPORTED_EXECUTABLE_D")
        if len(s.skipped_waiting):
            return no("SKIPPED_WAITING")
        cfg = s.scheduler_config
        if (
            not cfg.enable_chunked_prefill
            or cfg.disable_chunked_mm_input
            or cfg.long_prefill_token_threshold
        ):
            return no("UNKNOWN_CHUNK_POLICY")
        if s.use_eagle or s.use_pp or s.need_mamba_block_aligned_split:
            return no("UNKNOWN_NATIVE_BRANCH")
        keys = {f.identifier for _, f in z["items"]}
        m = s.kv_cache_manager.coordinator.single_type_managers[0]
        free = s.kv_cache_manager.block_pool.get_num_free_blocks()
        need = 0
        budget = s.max_num_scheduled_tokens
        targets = []
        prefix = []

        def dependent(r, c, n):
            overlap = [
                f
                for f in r.mm_features
                if f.mm_position.offset < c + n
                and c < f.mm_position.offset + f.mm_position.length
            ]
            return bool(overlap) and all(
                f.modality == "image" and f.identifier in keys for f in overlap
            )

        for r in s.running:
            if budget <= 0:
                break
            if (
                r.status.name != "RUNNING"
                or s.requests.get(r.request_id) is not r
                or r.is_finished()
                or r.num_output_placeholders
                or r.lora_request is not None
                or r.structured_output_request is not None
            ):
                return no("UNKNOWN_RUNNING")
            c = r.num_computed_tokens
            n = min(r.num_tokens_with_spec - c, budget, s.max_model_len - 1 - c)
            if n <= 0:
                continue
            if not de.is_d(r):
                if c >= r.num_prompt_tokens:
                    return no("OUTPUT_RECOMPUTE")
                if dependent(r, c, n):
                    targets.append(r.request_id)
                elif not ready_other(de, r, c, n, keys):
                    return no("UNKNOWN_OTHER_P_DEPENDENCY")
            if len(m.req_to_blocks.get(r.request_id, ())) < math.ceil(c / m.block_size):
                return no("KV_PREFIX_UNKNOWN")
            blocks = m.get_num_blocks_to_allocate(r.request_id, c + n, [], c, c + n)
            need += blocks
            if need > free:
                return no("RUNNING_KV_NOT_FIT")
            prefix.append(dict(request=r.request_id, c=c, n=n, need=blocks))
            budget -= n
        if not targets and budget > 0 and len(s.running) < s.max_num_running_reqs:
            slots = s.max_num_running_reqs - len(s.running)
            for h in s.waiting:
                if budget <= 0 or slots <= 0:
                    break
                if (
                    h.status.name != "WAITING"
                    or h.num_computed_tokens
                    or h.num_output_tokens
                    or h.num_output_placeholders
                    or h.lora_request is not None
                    or h.structured_output_request is not None
                    or s.requests.get(h.request_id) is not h
                ):
                    return no("UNKNOWN_WAITING_PREFIX")
                n = min(h.num_tokens_with_spec, budget, s.max_model_len - 1)
                if n <= 0:
                    return no("NO_HEAD_PROGRESS")
                hit = dependent(h, 0, n)
                if not hit and not ready_other(de, h, 0, n, keys):
                    return no("OTHER_UNREADY_WAITING")
                blocks = math.ceil(min(h.num_tokens, s.max_model_len) / m.block_size)
                if m.req_to_blocks.get(h.request_id) or need + blocks > free:
                    return no("WAITING_FULL_ISL_NOT_FIT")
                need += blocks
                prefix.append(dict(request=h.request_id, c=0, n=n, need=blocks))
                budget -= n
                slots -= 1
                if hit:
                    targets.append(h.request_id)
                    break
        if not targets:
            return no("NO_CERTIFIED_WOULD_U_P")
        return dict(
            allow=True,
            reason="SOURCE_SUPPORTED_NATIVE_PREFIX_DEPENDS_ON_PENDING_E",
            targets=targets,
            D=d["D"],
            prefix=prefix,
            free=free,
            need=need,
            native_due=de.native_due,
            original_coherent_reason=coherent_reason,
            original_hold_used=bool(z.get("_bounded_head_hold_used")),
            scope="sufficient next native prefix, no allocation or schedule probe; later native packet deferred intact",
        )
    except (AttributeError, KeyError, TypeError, ValueError) as e:
        return dict(allow=False, reason="UNKNOWN_REQUIRED_STATE", detail=str(e))


def ready_other(de, r, c, n, pending):
    """No bypass: earlier original P can be text-only or already materialized."""
    for f in r.mm_features:
        p = f.mm_position
        if p.offset < c + n and c < p.offset + p.length:
            if f.modality != "image" or f.identifier in pending:
                return False
            tensor = de.r.encoder_cache.get(f.identifier)
            if tensor is None or f.identifier not in de.s.encoder_cache_manager.cached:
                return False
            # Helper tensors must have been published by finish's actual completion fence.
            if f.identifier in de.completed and de.completed[f.identifier] != id(
                tensor
            ):
                return False
    return True


def choose(de, original):
    z = de.z
    if not z:
        return original
    if z.get("_u_parallel") and z["launch"].is_set():
        from d_opportunity import executable_D

        d = executable_D(de)
        return bool(d["supported"] and d["D"])
    if original:
        return original
    cert = would_U(de)
    if cert["allow"]:
        de._u_parallel_proposal = cert
        return True
    return original


def commit_launch(de, z, D):
    cert = de._u_parallel_proposal
    assert cert and D
    z["_u_parallel"] = True
    z["fullsm_fallback"] = True
    z["fallback_needs"] = [dict(request=r) for r in cert["targets"]]
    z["_U_selected_ns"] = time.monotonic_ns()
    z["_U_prediction"] = de._u_cost_model.predict(z["sizes"])
    z["paired"] = False
    z["launch_D"] = dict(D)
    z["launch"].set()
    de._fallback_emit(
        "U_parallel_launched",
        transaction=z["id"],
        D=D,
        D_sms=z.get("_glm_dep_D_sms", int(os.environ["U_PARALLEL_D_SMS"])),
        E_sms=z.get("_glm_dep_E_sms", 112),
        certificate=cert,
        overlapping_resource_sets=z.get("_glm_dep_proof", {}).get("overlap_SM", 16) > 0,
    )


def preload():
    """Initialize resources before applying the budget."""
    import engine.demand_ed as m

    filename = m.__file__
    old = m.DemandED.__init__

    def init(de, *a, **kw):
        old(de, *a, **kw)
        de._u_parallel_proposal = None
        de._u_parallel_D_model = {}
        de.resources.roles["J", "D"] = de.resources.roles["H", "D"]
        de.resources.roles["J", "E"] = de.resources.roles["H", "E"]
        m.emit(
            "U_parallel_adapter_loaded",
            D_sms=16,
            E_sms=112,
            ordinary_D_sms=de.overlap_D_sms,
            ordinary_E_sms=de.overlap_E_sms,
            private_source=filename,
        )

    m.DemandED.__init__ = init
    return m


def finalize():
    """Keep fallback observations separate from joint profile measurements."""
    import engine.demand_ed as m

    old = m.DemandED.__init__

    def init(de, *a, **kw):
        old(de, *a, **kw)
        # Resource-only replacement; retain all existing admission/borrow/cost flow.
        de.resources.roles["J", "D"] = de.resources.roles["H", "D"]
        from resource_variant import install_on

        install_on(de, m.emit)
        de._u_actual_coherent_eligible = actual_coherent_eligible(de)
        assert de._u_actual_coherent_eligible is not None, (
            "Coherent schedule binding required"
        )
        from engine.shape_costs import EncoderCost

        joint = EncoderCost()
        update = de._u_cost_model.update

        def observe(sizes, visual, handoff, source):
            if (
                getattr(de, "_u_parallel_observing", False)
                and source == "actual_P_dependency_fallback"
            ):
                result = joint.update(
                    sizes,
                    visual,
                    "fallback_E112_joint_D" + os.environ["U_PARALLEL_D_SMS"],
                )
                m.emit(
                    "U_parallel_cost_observed",
                    sizes=sizes,
                    visual_ms=visual,
                    handoff_ms=handoff,
                    D_sms=int(os.environ["U_PARALLEL_D_SMS"]),
                    ordinary_E96_model_untouched=True,
                    U_solo_model_untouched=True,
                )
                return dict(result, excluded_from_U_solo=True)
            return update(sizes, visual, handoff, source)

        de._u_cost_model.update = observe
        finish = de.finish

        def done(*a, **kw):
            z = de.z
            de._u_parallel_observing = bool(z and z.get("_u_parallel"))
            try:
                return finish(*a, **kw)
            finally:
                de._u_parallel_observing = False

        de.finish = done
        from numerical import numerical

        de.core.u_parallel_numerical = lambda: numerical(de)
        de.core.u_parallel_finalize = lambda: dict(
            pending=de.z is not None,
            pins=len(de.pins),
            live=len(de.s.requests),
            D_sms=int(os.environ["U_PARALLEL_D_SMS"]),
            resources=de.resources.manifest,
            scope="Full-SM fallback with concurrent decode",
        )

    m.DemandED.__init__ = init
