"""Unified single-E mainline, CPU plan control only; no in-flight SM switch.

Development boundary: noD + wrong pending owner/unavailable next image fails
explicitly. Retarget support is required before claiming general completeness.
"""

import time
from .mixed_independent_p import actual_ready_independent_P
from .mixed_prelaunch_lifecycle import note_committed_defer


def plan(de, capture, observe, replan, release_owner):
    release_owner(de)
    de._u_parallel_proposal = None
    z = de.z
    had_pending_E = z is not None
    if z:
        z.pop("_v17_defer_launch", None)
    t = time.perf_counter_ns()
    p = capture(de)
    de._v17_times["plan_ms"] += (time.perf_counter_ns() - t) / 1e6
    de._v17_counts["plans"] += 1

    def count(k, n=1):
        de._v17_counts[k] = de._v17_counts.get(k, 0) + n

    def facts(p):
        o = observe(de, p)
        allp = {**o["P"], **o["R"]}
        view = dict(o, P=allp, dependent_P=[])
        ready = set(actual_ready_independent_P(de, p, view))
        observer = getattr(de, "_light_stage_observer", None)
        if observer is not None:
            observer.plan_snapshot(de, p, o, ready)
        return o, allp, ready

    def boundary_error(reason, o, allp):
        queues = {
            r.request_id: (name, i)
            for name in ("running", "waiting", "skipped_waiting")
            for i, r in enumerate(getattr(de.s, name))
        }
        pending = [f.identifier for _, f in de.z["items"]] if de.z else []
        needs = {
            rid: dict(
                missing=[
                    f.identifier
                    for f in de.s.requests[rid].mm_features
                    if de.r.encoder_cache.get(f.identifier) is None
                    or f.identifier in pending
                ],
                position=queues.get(rid),
            )
            for rid in allp
        }
        raise RuntimeError(
            "UNIFIED_MAINLINE_RETARGET_REQUIRED:"
            + repr(
                dict(
                    reason=reason,
                    pending=pending,
                    Eowner=de.z["req"].request_id if de.z else None,
                    P=needs,
                )
            )
        )

    o, allp, ready = facts(p)
    raw = dict(
        P=dict(o["P"]),
        R=dict(o["R"]),
        D=dict(o["D"]),
        encoder=dict(p.payload.encoder),
        ready_ids=sorted(ready),
        Eid=z.get("id") if z else None,
        Eowner=z["req"].request_id if z else None,
        E_running=z["launch"].is_set() if z else False,
    )
    from .global_running_protection import priority

    running_priority = priority(de, o, ready)
    protect_running_E = running_priority["protect_running_E"]
    if running_priority["owner"] is not None:
        de._v17_owner = running_priority["owner"]
        count("explicit_running_P_priority_steps")
        if o["R"]:
            count("explicit_running_P_with_R_priority_steps")
        if z and z["launch"].is_set():
            count("explicit_running_P_running_E_conflicts")
    if running_priority["recompute_original_F"]:
        count("explicit_R_preserved_original_F_steps")
    fenced = False
    action = "UNIFIED_NATIVE_NO_E"
    if z and z["launch"].is_set() and ready and not protect_running_E:
        # Not instantaneous preemption: current E completes before ready P runs.
        raw["prefence_mm_cache"] = {
            rid: [
                dict(
                    hash=f.identifier,
                    cache_nonNone=de.r.encoder_cache.get(f.identifier) is not None,
                )
                for f in de.s.requests[rid].mm_features
            ]
            for rid in allp
        }
        de.finish(force=True)
        z = de.z
        fenced = True
        p = replan(de, p, reason="unified_running_E_ready_P_fence")
        o, allp, ready = facts(p)
        count("unified_running_E_ready_P_fences")
    if ready and z and not protect_running_E:
        # Protect ready P for waiting E (or after fence, handled below).
        action = "UNIFIED_READY_P"
    elif z and (not ready or protect_running_E):
        from d_opportunity import executable_D

        evidence = executable_D(de)
        native_preempt_only = False
        if not evidence["supported"]:
            if evidence.get("reason") == "D_INCREMENT_KV_INSUFFICIENT":
                from .native_KV_pressure_recovery import recover

                p, evidence, native_preempt_only = recover(de, p, replan)
                count("correction_requests")
                count("replans")
                count("unified_KV_pressure_recoveries")
                count(
                    "unified_KV_native_preemptions", len(evidence["native_preempted"])
                )
            else:
                raise RuntimeError("UNIFIED_EXECUTABLE_D_UNSUPPORTED:" + repr(evidence))
        if native_preempt_only:
            action = "UNIFIED_NATIVE_PREEMPT_ONLY"
            z["_v17_defer_launch"] = True
            count("unified_KV_preempt_only_steps")
            if protect_running_E:
                ready = set()
                count("explicit_running_E_native_preempt_only_steps")
        elif evidence["D"]:
            action = (
                "UNIFIED_RUNNING_ED" if z["launch"].is_set() else "UNIFIED_WAITING_ED"
            )
            if protect_running_E:
                action = "EXPLICIT_RUNNING_E_D_ONLY"
                count("explicit_running_E_D_continue_steps")
                if o["P"]:
                    count("explicit_running_E_P_suppressed_steps")
                    count(
                        "explicit_running_E_raw_P_tokens_suppressed",
                        sum(o["P"].values()),
                    )
                if ready:
                    count("explicit_running_E_readyP_suppressed_steps")
                ready = (
                    set()
                )  # Do not fall through to the original ready-P protection/fence.
            if not z["launch"].is_set():
                z["_unified_initial_raw_dependent_P"] = bool(o["dependent_P"])
                z["_v17_launch_case"] = "natural_D"
                if not o["input_ready"]:
                    z["_v17_defer_launch"] = True
            limits = dict(evidence["D"])
            if dict(p.payload.members) != limits or p.payload.encoder:
                p = replan(
                    de,
                    p,
                    reason="unified_no_ready_P_D_only",
                    selected_ids=set(limits),
                    token_limits=limits,
                )
                count("correction_requests")
                count("replans")
            count("unified_D_only_steps")
            count("unified_D_only_tokens", sum(limits.values()))
            if z.get("_v17_defer_launch"):
                count("unified_prepare_defers")
        else:
            # Never push a text prefix of an unencoded P through the native plan.
            action = "UNIFIED_NO_D_FINISH_E"
            from .noD_full128 import mark

            mark(de, z)
            de.finish(force=True)
            z = de.z
            p = replan(de, p, reason="unified_no_D_E_before_P")
            o, allp, ready = facts(p)
            count("unified_no_D_finish_E")
            # Missing single-image E is validated at the concentrated fresh-plan fallback below.
    # Only noD/recovery may finish E here; then fresh readyP remains legal.
    # A completed-E fence can make its P ready; keep only actual-ready admitted P.
    if ready:
        action = "UNIFIED_READY_P"
        if set(o["R"]) & ready:
            count("unified_actual_ready_R_steps")
        owner = (
            de._v17_owner
            if de._v17_owner in ready
            else next(
                (r.request_id for r in de.s.running if r.request_id in ready), None
            )
        )
        protected = {owner} if owner else ready
        if owner is not None:
            de._v17_owner = owner
            count("unified_ready_owner_steps")
        limits = {
            rid: n
            for rid, n in p.payload.members.items()
            if rid in protected or rid in o["D"]
        }
        if dict(p.payload.members) != limits or any(
            rid not in protected for rid in p.payload.encoder
        ):
            p = replan(
                de,
                p,
                reason="unified_ready_P_protection",
                selected_ids=set(limits),
                token_limits=limits,
            )
            count("correction_requests")
            count("replans")
        if z and not z["launch"].is_set():
            z["_v17_defer_launch"] = True
            z["_mixed_protection_waiting"] = True
        count("unified_ready_P_tokens", sum(allp[r] for r in protected))
        count("unified_ready_P_steps")
    elif not z and allp and had_pending_E:
        from .single_image_native_EP_recovery import covered

        safe_native_EP, native_EP_evidence = covered(de, p, allp)
        if not safe_native_EP:
            boundary_error(
                "fresh native EP not safe: " + repr(native_EP_evidence), o, allp
            )
        action = "UNIFIED_NATIVE_EP_RECOVERY"
        count("unified_single_image_native_EP_recovery_steps")
        count(
            "unified_single_image_native_EP_missing_images",
            len(native_EP_evidence["missing"]),
        )
    samplekey = "UNIFIED_RUNNING_READY_FENCE" if fenced else action
    samples = getattr(de, "_unified_mainline_samples", [])
    samplecounts = getattr(de, "_unified_mainline_sample_counts", {})
    take = len(samples) < 30 and samplecounts.get(samplekey, 0) < 3
    if take:
        positions = {
            r.request_id: dict(queue=name, index=i)
            for name in ("running", "waiting", "skipped_waiting")
            for i, r in enumerate(getattr(de.s, name))
        }
        sample = dict(
            action=samplekey,
            raw=raw,
            after_fence_ready_ids=sorted(ready),
            positions={
                rid: positions.get(rid)
                for rid in set(raw["P"]) | set(raw["R"]) | {raw["Eowner"]}
            },
            selected_before_commit=dict(p.payload.members),
            encoder_before_commit=dict(p.payload.encoder),
            deferred=bool(z and z.get("_v17_defer_launch")),
            resource_profile=z.get("_portable_profile") if z else None,
        )
    observer = getattr(de, "_light_stage_observer", None)
    if observer is not None:
        observer.action_snapshot(action, z)
    t = time.perf_counter_ns()
    out = de._v17_engine.commit(p)
    de._v17_times["commit_ms"] += (time.perf_counter_ns() - t) / 1e6
    count("commits")
    de._v17_actions[action] = de._v17_actions.get(action, 0) + 1
    if take:
        sample["actual_committed_tokens"] = dict(out.num_scheduled_tokens)
        samples.append(sample)
        samplecounts[samplekey] = samplecounts.get(samplekey, 0) + 1
        de._unified_mainline_samples = samples
        de._unified_mainline_sample_counts = samplecounts
    recorder = getattr(de.core, "_slo_recorder", None)
    if recorder is not None:
        recorder.scheduled(out)
    if note_committed_defer(z, out.total_num_scheduled_tokens):
        count("mixed_prelaunch_progress_renewals")
    if z:
        extensions = z.get("_mixed_prelaunch_wait_extensions", 0)
        old = z.get("_mixed_prelaunch_reported_extensions", 0)
        count("mixed_prelaunch_wait_extensions", extensions - old)
        z["_mixed_prelaunch_reported_extensions"] = extensions
    release_owner(de)
    return out, False
