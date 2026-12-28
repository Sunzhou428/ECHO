"""Four-stage dispatcher. No repeated schedule for unchanged native plan.
Approved owner/three classes only; dependent legacy and tentative explicit switch.
"""

import time
import types
import os
from .v17_policy import decide
from .v20_native_plan import Unsupported


def _legacy_binding(fn, name):
    import inspect

    todo = [fn]
    seen = set()
    found = {}
    while todo:
        f = todo.pop()
        f = getattr(f, "__func__", f)
        if not inspect.isfunction(f) or id(f) in seen:
            continue
        seen.add(id(f))
        value = f.__globals__.get(name)
        if callable(value):
            found[id(value)] = value
        for cell in f.__closure__ or ():
            try:
                value = cell.cell_contents
            except ValueError:
                continue
            if inspect.isfunction(value) or inspect.ismethod(value):
                todo.append(value)
    if len(found) != 1:
        raise Unsupported("LEGACY_BINDING_NOT_UNIQUE:" + name + ":" + str(len(found)))
    return next(iter(found.values()))


def _dependent_KV_choice(total, free):
    ratio = (total - free) / total
    return dict(total=total, free=free, ratio=ratio, paired=ratio > 0.10)


def _owner_requires_pending_E(de, z):
    owner = de.s.requests.get(de._v17_owner)
    if owner is None:
        return False
    pending = {feature.identifier for _, feature in z["items"]}
    return any(
        feature.identifier in pending
        and feature.mm_position.offset + feature.mm_position.length
        > owner.num_computed_tokens
        for feature in owner.mm_features
    )


def _release_owner(de):
    rid = de._v17_owner
    r = de.s.requests.get(rid) if rid else None
    if rid and (
        r is None
        or r.status.name != "RUNNING"
        or r.num_computed_tokens >= r.num_prompt_tokens
    ):
        de._v17_owner = None
        de._v17_counts["owner_released"] += 1


def _capture_plan(de):
    enabled = getattr(de, "_v17_checkpoint_enabled", False)
    p = de._v17_engine.plan(de.s, capture_running=enabled)
    if enabled:
        de._v17_checkpoint_counts["captures_attempted"] += 1
        de._v17_checkpoint_counts["captured"] += int(
            hasattr(p.shadow, "_v17_running_checkpoint")
        )
        de._v17_checkpoint_times["capture_ms"] += (
            getattr(p.shadow, "_v17_checkpoint_capture_ns", 0) / 1e6
        )
    return p


def _legacy_decision(de):
    z = de.z
    if (
        getattr(de, "_v17_skip_overridden_judge2", False)
        and z
        and z.get("_u_parallel")
        and z["launch"].is_set()
    ):
        de._v17_counts["skipped_overridden_judge2"] += 1
        de._v17_judge2_skipped = True
        try:
            return bool(de._v17_legacy_choose(de, False))
        finally:
            de._v17_judge2_skipped = False
    return bool(de._v17_legacy_choose(de, de.borrow_D()))


def _correction_requested(de):
    value = (
        de._v17_counts.get("correction_requests", de._v17_counts.get("replans", 0)) + 1
    )
    de._v17_counts["correction_requests"] = value
    de._v17_counts["replans"] = (
        value  # Compatibility alias, NOT repeated native decisions.
    )


def _replan(de, p, *, reason, **kw):
    de._v17_replan_reasons[reason] = de._v17_replan_reasons.get(reason, 0) + 1
    t = time.perf_counter_ns()
    try:
        if getattr(de, "_v17_checkpoint_enabled", False):
            unified_prefix = False
            if reason == "unified_no_ready_P_D_only":
                from .unified_running_prefix_gate import eligible

                unified_prefix, prefix_reason = eligible(
                    de, p, kw.get("selected_ids"), kw.get("token_limits")
                )
                if not unified_prefix:
                    key = "UNIFIED_PREFIX_" + prefix_reason
                    de._v17_checkpoint_misses[key] = (
                        de._v17_checkpoint_misses.get(key, 0) + 1
                    )
            if unified_prefix or (
                reason in ("legacy_borrow", "KV10_dependency")
                and kw.get("hide_waiting")
                and set(kw.get("running_ids", ()))
                == {r.request_id for r in p.source.running}
            ):
                try:
                    result = de._v17_engine.restrict_running_checkpoint(p)
                    de._v17_checkpoint_counts["hits"] += 1
                    if unified_prefix:
                        de._v17_checkpoint_counts["unified_D_prefix_hits"] = (
                            de._v17_checkpoint_counts.get("unified_D_prefix_hits", 0)
                            + 1
                        )
                    return result
                except Unsupported as error:
                    key = str(error)
                    de._v17_checkpoint_misses[key] = (
                        de._v17_checkpoint_misses.get(key, 0) + 1
                    )
            else:
                de._v17_checkpoint_misses["NON_PREFIX_CORRECTION"] = (
                    de._v17_checkpoint_misses.get("NON_PREFIX_CORRECTION", 0) + 1
                )
            de._v17_checkpoint_counts["native_replans"] += 1
        return de._v17_engine.replan(p, **kw)
    finally:
        de._v17_times["replan_ms"] = (
            de._v17_times.get("replan_ms", 0.0) + (time.perf_counter_ns() - t) / 1e6
        )


def _observe_plan(de, p):
    s, z = de.s, de.z
    P, R, D = de.packet_kinds(p.payload.members, post_schedule=False)
    keys = {f.identifier for _, f in z["items"]} if z else set()
    dep = [
        rid
        for rid, n in P.items()
        if any(
            f.identifier in keys
            and f.mm_position.offset < s.requests[rid].num_computed_tokens + n
            and s.requests[rid].num_computed_tokens
            < f.mm_position.offset + f.mm_position.length
            for f in s.requests[rid].mm_features
        )
    ]
    runP = [r.request_id for r in s.running if r.request_id in P]
    ready = bool(z and z["ready"].is_set() and z["ready_cuda"].query())
    o = dict(
        owner_id=de._v17_owner,
        running_P=runP,
        P=P,
        R=R,
        D=D,
        encoder=p.payload.encoder,
        has_E=z is not None,
        E_running=bool(z and z["launch"].is_set()),
        dependent_P=dep,
        input_ready=ready,
        borrow_independent_enabled=de._v17_borrow_independent,
    )
    from .mixed_independent_p import actual_ready_independent_P

    o["ready_independent_P"] = (
        actual_ready_independent_P(de, p, o) if z and not z["launch"].is_set() else []
    )
    bucket = (
        ("no_E" if not z else "running_E" if z["launch"].is_set() else "waiting_E")
        + ":"
        + (
            "recompute"
            if R
            else "no_P"
            if not P
            else "independent_only"
            if not dep
            else "dependent_only"
            if len(dep) == len(P)
            else "mixed"
        )
        + (":native_E" if p.payload.encoder else ":no_native_E")
    )
    de._v17_plan_buckets[bucket] = de._v17_plan_buckets.get(bucket, 0) + 1
    return o


def _plan(de):
    from .unified_serving_plan import plan

    return plan(de, _capture_plan, _observe_plan, _replan, _release_owner)
    _release_owner(de)
    e = de._v17_engine
    s = de.s
    z = de.z
    t = time.perf_counter_ns()
    p = _capture_plan(de)
    de._v17_times["plan_ms"] += (time.perf_counter_ns() - t) / 1e6
    de._v17_counts["plans"] += 1
    o = _observe_plan(de, p)
    R = o["R"]
    dep, ready = o["dependent_P"], o["input_ready"]
    d = decide(o)
    action = d["action"]
    de._v17_actions[action] = de._v17_actions.get(action, 0) + 1
    borrow = False
    coherent = False
    if z:
        z.pop("_v17_defer_launch", None)
        if not z["launch"].is_set():
            z["_v17_launch_case"] = (
                "natural_D"
                if action == "NATURAL_ED_WAITING"
                else "dependent_waiting"
                if dep
                else "borrowed_D"
            )
    if action == "OWNER_NATIVE":
        owner = d["correction"]["owner_id"]
        if de._v17_owner is None:
            de._v17_counts["owner_selected"] += 1
        de._v17_owner = owner
        if any(
            rid != owner and not de.is_d(s.requests[rid]) for rid in p.payload.members
        ):
            p = _replan(
                de,
                p,
                reason="owner_filter",
                running_ids=[
                    r.request_id
                    for r in s.running
                    if r.request_id == owner or de.is_d(r)
                ],
                hide_waiting=True,
            )
            _correction_requested(de)
    elif action == "WAITING_MIXED_PROTECT_INDEPENDENT":
        c = d["correction"]
        z["_mixed_protection_waiting"] = True
        p = _replan(
            de,
            p,
            reason="mixed_independent_P",
            selected_ids=set(c["limits"]),
            token_limits=c["limits"],
        )
        _correction_requested(de)
        z["_v17_defer_launch"] = True
        de._u_parallel_proposal = None
        de._v17_counts["mixed_independent_P_corrections"] = (
            de._v17_counts.get("mixed_independent_P_corrections", 0) + 1
        )
        de._v17_counts["mixed_independent_P_retained"] = de._v17_counts.get(
            "mixed_independent_P_retained", 0
        ) + len(c["independent"])
        de._v17_counts["mixed_dependent_P_blocked"] = de._v17_counts.get(
            "mixed_dependent_P_blocked", 0
        ) + len(c["dependent"])
        de._v17_counts["mixed_native_D_retained"] = de._v17_counts.get(
            "mixed_native_D_retained", 0
        ) + len(o["D"])
        de._v17_counts["mixed_E_launch_deferred"] = (
            de._v17_counts.get("mixed_E_launch_deferred", 0) + 1
        )
    elif action == "NATURAL_ED_WAITING":
        if not ready:
            z["_v17_defer_launch"] = True
    elif action in ("NATIVE", "RUNNING_ED", "WAITING_INDEPENDENT_NATIVE"):
        pass
    elif (
        getattr(de, "_v17_dep_kv10", False)
        and z
        and not z["launch"].is_set()
        and dep
        and not R
    ):
        from d_opportunity import executable_D

        evidence = executable_D(de)
        if evidence["supported"] and evidence["D"]:
            if "_v17_dep_KV" not in z:
                pool = s.kv_cache_manager.block_pool
                total = pool.num_gpu_blocks
                free = pool.get_num_free_blocks()
                z["_v17_dep_KV"] = _dependent_KV_choice(total, free)
                de._v17_dep_choices.append(
                    dict(
                        transaction=z["id"],
                        request=z["req"].request_id,
                        D_count=len(evidence["D"]),
                        ready=ready,
                        **z["_v17_dep_KV"],
                    )
                )
            if z["_v17_dep_KV"]["paired"]:
                de._u_parallel_proposal = dict(
                    targets=list(dep),
                    D=evidence["D"],
                    reason="V17_KV10_DEPENDENT_FIXED112",
                    KV=z["_v17_dep_KV"],
                )
                borrow = True
                p = _replan(
                    de,
                    p,
                    reason="KV10_dependency",
                    running_ids=list(evidence["D"]),
                    hide_waiting=True,
                )
                _correction_requested(de)
            # <=10 commits the original dependency packet: force-finish marker below.
        else:
            de._v17_dep_noD += 1

    else:
        if action == "RUNNING_INDEPENDENT_BORROW":
            original = _legacy_decision(de)
            borrow = True
            de._v17_counts["independent_positive"] += 1
            de._v17_counts["independent_legacy_true"] += int(original)
            de._v17_counts["independent_forced_flips"] += int(not original)
        else:
            t = time.perf_counter_ns()
            borrow = _legacy_decision(de)
            de._v17_times["legacy_decision_ms"] += (time.perf_counter_ns() - t) / 1e6
        if borrow:
            p = _replan(
                de,
                p,
                reason="legacy_borrow",
                running_ids=[r.request_id for r in s.running if de.is_d(r)],
                hide_waiting=True,
            )
            _correction_requested(de)
        elif z:
            held, _ = de._u_actual_coherent_eligible(z)
            if held:
                p = _replan(de, p, reason="coherent_hold", hide_waiting=True)
                _correction_requested(de)
                coherent = True
    t = time.perf_counter_ns()
    out = e.commit(p)
    de._v17_times["commit_ms"] += (time.perf_counter_ns() - t) / 1e6
    de._v17_counts["commits"] += 1
    if action == "RUNNING_INDEPENDENT_BORROW" and not original:
        de._v17_counts["independent_filtered_D_tokens"] += (
            out.total_num_scheduled_tokens
        )
    if coherent:
        z["_bounded_head_hold_used"] = True
        de._v17_counts["coherent_holds"] += 1
    recorder = getattr(de.core, "_slo_recorder", None)
    if recorder is not None:
        recorder.scheduled(out)
    _release_owner(de)
    # Only a still-live continuous owner blocks a new other-request E. Native
    # completion/preemption releases ownership; the owner's required E stays legal.
    if (
        action == "OWNER_NATIVE"
        and de._v17_owner
        and z
        and not z["launch"].is_set()
        and not _owner_requires_pending_E(de, z)
    ):
        z["_v17_defer_launch"] = True
    from .mixed_prelaunch_lifecycle import note_committed_defer

    if note_committed_defer(z, out.total_num_scheduled_tokens):
        de._v17_counts["mixed_prelaunch_progress_renewals"] = (
            de._v17_counts.get("mixed_prelaunch_progress_renewals", 0) + 1
        )
    if z:
        extensions = z.get("_mixed_prelaunch_wait_extensions", 0)
        previous = z.get("_mixed_prelaunch_reported_extensions", 0)
        de._v17_counts["mixed_prelaunch_wait_extensions"] = (
            de._v17_counts.get("mixed_prelaunch_wait_extensions", 0)
            + extensions
            - previous
        )
        z["_mixed_prelaunch_reported_extensions"] = extensions
    return out, borrow


def _finish_dependency(de, z, P):
    marked = de._v17_mark_fullsm(de, z, P)
    if marked and hasattr(de, "_v17_launch_cases"):
        de._v17_launch_cases["dependent_solo128"] = (
            de._v17_launch_cases.get("dependent_solo128", 0) + 1
        )
    de.finish(force=True)


def _choose_D_cost_model(de, z, paired):
    if z and z.get("_u_parallel"):
        return de._fallback_joint_D_models[z.get("_peak_fallback_profile", "E112D16")]
    if z and z.get("_normal_adaptive") and paired:
        return de._normal_D_model
    return de.D_joint if paired else de.D_full


_DSTEP = {}


def _dstep_logger():
    """Per pure-decode-step timing log for T_D calibration (ECHO_DSTEP_LOG=1)."""
    if os.environ.get("ECHO_DSTEP_LOG") != "1":
        return None
    if "f" not in _DSTEP:
        import json as _json

        path = os.path.join(os.environ["ECHO_OUTPUT"], "DSTEP.jsonl")
        _DSTEP["f"] = open(path, "a", buffering=1)
        _DSTEP["w"] = lambda row: _DSTEP["f"].write(_json.dumps(row) + "\n")
        import atexit

        atexit.register(lambda: _DSTEP["f"].close())
    return _DSTEP["w"]


def step(self):
    import torch
    from contextlib import nullcontext

    self.collect_native_cost()
    self.finish()
    self.release_consumed()
    self.prepare()
    self._u_parallel_proposal = None
    _release_owner(self)
    if (
        self.z is None
        and self._v17_owner is None
        and all(self.is_d(r) for r in self.s.running)
    ):
        self._v17_counts["native_fused_fast"] += 1
        self._v17_fast_native = True
        try:
            return self.native_fast_step()
        finally:
            self._v17_fast_native = False
    try:
        out, borrowed = _plan(self)
    except Unsupported:
        self._v17_counts["unsupported_legacy"] += 1
        return self._v17_legacy_step()
    if not borrowed:
        self.native_due = False
    self.members = dict(out.num_scheduled_tokens)
    P, R, D = self.packet_kinds(self.members, post_schedule=True)
    P = {**P, **R}
    z = self.z
    pure = bool(D) and not P and not out.scheduled_encoder_inputs
    if z and P and z["launch"].is_set():
        self.finish(force=True)
        z = None
    if z:
        keys = {f.identifier for _, f in z["items"]}
        needs = any(
            f.identifier in keys
            and f.mm_position.offset < self.s.requests[rid].num_computed_tokens
            and self.s.requests[rid].num_computed_tokens - n
            < f.mm_position.offset + f.mm_position.length
            for rid, n in P.items()
            for f in self.s.requests[rid].mm_features
        )
        if needs:
            _finish_dependency(self, z, P)
            z = None
    if z and z["req"].request_id not in self.s.requests:
        self.finish(force=True)
        z = None
    paired = False
    if (
        z
        and pure
        and not z.get("_v17_defer_launch")
        and not z["launch"].is_set()
        and not z["ready"].is_set()
    ):
        full = self.D_full.get(self.D_key(D), 27.0)
        age = (time.monotonic_ns() - z["decision_start_ns"]) / 1e6
        hold = min(0.2 * full, max(0.0, 1.5 * self.prep_model_ms - age))
        if hold > 0:
            z["ready"].wait(hold / 1000)
    if (
        z
        and pure
        and not z.get("_v17_defer_launch")
        and z["ready"].is_set()
        and not z["launch"].is_set()
    ):
        z["ready_cuda"].synchronize()
    if z and pure:
        if z["launch"].is_set():
            paired = True
        elif (
            not z.get("_v17_defer_launch")
            and z["ready"].is_set()
            and z["ready_cuda"].query()
        ):
            if self._u_parallel_proposal:
                if hasattr(self, "_v17_select_SM"):
                    self._v17_select_SM(z, D, (112, 16))
                self._v17_commit_launch(self, z, D)
            else:
                if hasattr(self, "_v17_select_SM"):
                    self._v17_select_SM(z, D, (96, 32))
                self._v17_normal_commit(self, z, D)
                z["paired"] = True
                z["launch_D"] = dict(D)
                z["launch"].set()
            case = z.get("_v17_launch_case", "unknown")
            self._v17_launch_cases[case] = self._v17_launch_cases.get(case, 0) + 1
            paired = True
    Dkey = self.D_key(D) if pure else None
    self.phase = "D_joint" if paired else "native"
    self.selected.update(P)
    mode = (
        "J"
        if z and z.get("_u_parallel")
        else "N"
        if z and z.get("_normal_adaptive")
        else self.overlap_mode
    )
    _dlog = _dstep_logger() if pure else None
    if _dlog is not None:
        _feat = dict(
            B=len(D),
            W=len(self.s.waiting),
            S=int(sum(self.s.requests[r].num_computed_tokens for r in D)),
            N=int(sum(z["sizes"])) if z else 0,
            paired=bool(paired),
            profile=(
                z.get("_normal_selection")
                or z.get("_portable_profile")
                or ("overlap_" + str(mode))
            )
            if (z and paired)
            else "native128",
        )
        _ev0 = torch.cuda.Event(enable_timing=True)
        _ev1 = torch.cuda.Event(enable_timing=True)
    with self.resources.activate(mode, "D") if paired else nullcontext():
        if _dlog is not None:
            _ev0.record()
        output = self.core.model_executor.execute_model(out, non_block=True).result()
        if output is None:
            output = self.core.model_executor.sample_tokens(
                self.s.get_grammar_bitmask(out)
            )
        done = torch.cuda.Event()
        done.record()
        if _dlog is not None:
            _ev1.record()
    self.main.wait_event(done)
    self.core._process_aborts_queue()
    result = self.s.update_from_output(out, output)
    if pure and self.lm_entry_ns:
        actual = (time.monotonic_ns() - self.lm_entry_ns) / 1e6
        if _dlog is not None:
            try:
                _gpu = _ev0.elapsed_time(_ev1) if _ev1.query() else None
            except Exception:
                _gpu = None
            pool = self.s.kv_cache_manager.block_pool
            _dlog(
                dict(
                    _feat,
                    period_ms=actual,
                    gpu_ms=_gpu,
                    t_ns=time.monotonic_ns(),
                    KV_used=1 - pool.get_num_free_blocks() / pool.num_gpu_blocks,
                )
            )
        model = _choose_D_cost_model(self, z, paired)
        pred = model.get(Dkey, 42.0 if paired else 27.0)
        model[Dkey] = actual if Dkey not in model else 0.7 * pred + 0.3 * actual
    if P:
        self.native_due = False
    self.collect_native_cost()
    self.finish()
    self.release_consumed()
    self.prepare()
    if not self.s.has_requests():
        self.finish(force=True)
        self.release_consumed()
    self.flush_planner_stats()
    return result, bool(out.total_num_scheduled_tokens)


def _init_state(de, choose, commit_launch, normal_commit):
    de._v17_owner = None
    de._v17_borrow_independent = os.environ.get("V17_BORROW_INDEPENDENT", "0") == "1"
    de._v17_actions = {}
    de._v17_plan_buckets = {}
    de._v17_replan_reasons = {}
    de._v17_counts = {
        k: 0
        for k in [
            "plans",
            "replans",
            "correction_requests",
            "commits",
            "owner_selected",
            "owner_released",
            "coherent_holds",
            "native_fused_fast",
            "unsupported_legacy",
            "skipped_overridden_judge2",
            "independent_positive",
            "independent_legacy_true",
            "independent_forced_flips",
            "independent_filtered_D_tokens",
        ]
    }
    de._v17_times = dict(
        plan_ms=0.0, replan_ms=0.0, commit_ms=0.0, legacy_decision_ms=0.0
    )
    de._v17_legacy_choose = choose
    de._v17_commit_launch = commit_launch
    de._v17_normal_commit = normal_commit
    de._v17_legacy_step = de.step
    de._v17_mark_fullsm = _legacy_binding(de.step, "mark_if_needed")
    de._v17_dep_kv10 = os.environ.get("V17_DEP_KV10", "0") == "1"
    de._v17_dep_choices = []
    de._v17_dep_noD = 0
    de._v17_checkpoint_enabled = os.environ.get("V17_RUNNING_CHECKPOINT", "1") == "1"
    de._v17_skip_overridden_judge2 = (
        os.environ.get("V17_SKIP_OVERRIDDEN_JUDGE2", "1") == "1"
    )
    de._v17_judge2_skipped = False
    de._v17_checkpoint_counts = dict(
        captures_attempted=0, captured=0, hits=0, native_replans=0
    )
    de._v17_checkpoint_times = dict(capture_ms=0.0)
    de._v17_checkpoint_misses = {}
    de._v17_launch_cases = {}


def _install_legacy_observation(de, choose):
    de._v17_choose_stats = {}
    de._v17_choose_examples = {}
    import u_parallel as legacy

    old_would = legacy.would_U

    def record_would(d):
        result = old_would(d)
        key = "wouldU:" + result["reason"] + ":native_due=" + str(d.native_due)
        de._v17_choose_stats[key] = de._v17_choose_stats.get(key, 0) + 1
        if key not in de._v17_choose_examples:
            z = d.z
            de._v17_choose_examples[key] = dict(
                transaction=z["id"] if z else None,
                request=z["req"].request_id if z else None,
                result=result,
            )
        return result

    recorded_choose = types.FunctionType(
        choose.__code__,
        dict(choose.__globals__, would_U=record_would),
        choose.__name__,
        choose.__defaults__,
        choose.__closure__,
    )

    def record_choose(d, original):
        result = recorded_choose(d, original)
        key = (
            "original="
            + ("SKIPPED" if de._v17_judge2_skipped else str(bool(original)))
            + ":final="
            + str(bool(result))
            + ":native_due="
            + str(d.native_due)
        )
        de._v17_choose_stats[key] = de._v17_choose_stats.get(key, 0) + 1
        return result

    de._v17_legacy_choose = record_choose


def _install_finalize_metrics(de):
    final = de.core.u_parallel_finalize

    def finalized():
        r = final()
        r["running_checkpoint"] = dict(
            enabled=de._v17_checkpoint_enabled,
            counts=de._v17_checkpoint_counts,
            times=de._v17_checkpoint_times,
            misses=de._v17_checkpoint_misses,
            scope="capture_ms subset of plan_ms",
        )
        r["v17_engine_counters"] = dict(
            initial_plans=de._v17_counts["plans"],
            correction_requests=de._v17_counts.get(
                "correction_requests", de._v17_counts["replans"]
            ),
            actual_native_replans=de._v17_engine.replan_calls,
            native_decision_calls=de._v17_engine.decision_calls,
            checkpoint_hits=de._v17_checkpoint_counts["hits"],
            commits=de._v17_engine.commit_calls,
            fused_native_calls=de._v17_counts["native_fused_fast"],
            compatibility_alias="counts.replans == correction_requests, not actual_native_replans",
        )
        r["v17_dispatch"] = dict(
            launch_cases=de._v17_launch_cases,
            skip_overridden_judge2=de._v17_skip_overridden_judge2,
            counts=de._v17_counts,
            times=de._v17_times,
            actions=de._v17_actions,
            original_plan_buckets=de._v17_plan_buckets,
            unified_mainline_samples=getattr(de, "_unified_mainline_samples", []),
            replan_reasons=de._v17_replan_reasons,
            owner=de._v17_owner,
            independent_borrow_enabled=de._v17_borrow_independent,
            dependent_KV10_choices=de._v17_dep_choices,
            dependent_noD=de._v17_dep_noD,
            legacy_choose=de._v17_choose_stats,
            legacy_choose_examples=de._v17_choose_examples,
        )
        return r

    de.core.u_parallel_finalize = finalized


def install():
    from engine import demand_ed as m
    from .v17_infrastructure import attach
    from u_parallel import choose, commit_launch
    from normal_policy import normal_commit

    old = m.DemandED.__init__

    def init(de, *a, **kw):
        old(de, *a, **kw)
        attach(de)
        if not callable(getattr(de, "_u_actual_coherent_eligible", None)):
            raise Unsupported("V17_REQUIRES_INSTALLED_V16_COHERENT_BINDING")
        _init_state(de, choose, commit_launch, normal_commit)
        _install_legacy_observation(de, choose)
        _install_finalize_metrics(de)
        de.step = types.MethodType(step, de)
        if hasattr(de, "_buffer_ledger"):
            inner = de.step

            def checked_step(*args, **kwargs):
                result = inner(*args, **kwargs)
                assert de._buffer_ledger.snapshot()["output_bytes"] <= de._buffer_cap, (
                    "Complete retained producer storage exceeded helper byte cap"
                )
                return result

            de.step = checked_step

    m.DemandED.__init__ = init
