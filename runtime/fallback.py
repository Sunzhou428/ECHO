"""Prelaunch same-hash P dependency: existing fullGreen128 execution fallback."""

import threading
import time


def record_tree(value, stream):
    import torch

    if isinstance(value, torch.Tensor):
        if value.is_cuda:
            value.record_stream(stream)
    elif isinstance(value, dict):
        for x in value.values():
            record_tree(x, stream)
    elif isinstance(value, (tuple, list)):
        for x in value:
            record_tree(x, stream)


def clone_tree(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {k: clone_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clone_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(clone_tree(v) for v in value)
    return value


def mark_if_needed(de, z, P):
    if not z or z["launch"].is_set():
        return False
    keys = {f.identifier for _, f in z["items"]}
    needs = []
    for rid, q in P.items():
        r = de.s.requests[rid]
        c = r.num_computed_tokens
        for f in r.mm_features:
            if (
                f.identifier in keys
                and f.mm_position.offset < c
                and f.mm_position.offset + f.mm_position.length > c - q
            ):
                needs.append(dict(request=rid, hash=f.identifier, q=q))
    if not needs:
        return False
    z["fullsm_fallback"] = True
    z["fallback_needs"] = needs
    z["_U_selected_ns"] = time.monotonic_ns()
    z["_U_prediction"] = de._u_cost_model.predict(z["sizes"])
    de._fallback_emit(
        "fullsm_fallback_selected",
        transaction=z["id"],
        needs=needs,
        was_launched=False,
        inputs_ready=z["ready"].is_set(),
        scope="execution fallback on existing fullGreen128 U/E, not native primary",
    )
    return True


def run_fullsm(de, z, raw, args, kwargs):
    import torch

    assert not de.all_encoder_graph.enabled
    outer = torch.cuda.current_stream()
    before = de.all_encoder_graph.resource()
    assert before["sms"] == 96 and before["green"] != 0
    with de.resources.activate("U", "E"):
        actual = de.all_encoder_graph.resource()
        assert (
            actual["sms"] == 128
            and actual["green"] != 0
            and actual["green"] != before["green"]
        )
        stream = torch.cuda.current_stream()
        stream.wait_event(z["ready_cuda"])
        record_tree((args, kwargs), stream)
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        de._fallback_emit(
            "fullsm_fallback_visual_enter",
            transaction=z["id"],
            validation=z.get("validation", False),
            outer_resource=before,
            actual_resource=actual,
            boundary="actual raw visual invocation under fullGreen128; not primary",
        )
        value = raw(*args, **kwargs)  # actual visual call exactly once
        end.record()
    outer.wait_event(end)
    record_tree(value, outer)
    z["_fullsm_events"] = (begin, end)
    z["_fullsm_resource"] = actual
    return value


def install(module, enabled, UCostModel):
    cls = module.DemandED
    old_observe = cls.observe_E

    def observe(de, z, cost):
        if z.get("fullsm_fallback"):
            return dict(
                observation_model_source="fullGreen128 fallback excluded from E96 solo model",
                fallback_not_used_to_train_E96=True,
            )
        return old_observe(de, z, cost)

    cls.observe_E = observe
    old_init = cls.__init__

    def init(de, *a, **kw):
        old_init(de, *a, **kw)
        de._fallback_emit = module.emit
        de._fallback_warm_passed = False
        de._fullsm_cost_enabled = enabled
        de._u_cost_model = UCostModel()
        original_call = de.all_encoder_graph.call

        def call(*args, **kwargs):
            z = de.z
            if (
                enabled
                and threading.current_thread().name.startswith("future-E")
                and z
                and z.get("fullsm_fallback")
            ):
                assert (
                    z["launch"].is_set() and not z["paired"] and z.get("first_released")
                )
                z["_fullsm_calls"] = z.get("_fullsm_calls", 0) + 1
                assert z["_fullsm_calls"] == 1
                return run_fullsm(de, z, original_call, args, kwargs)
            return original_call(*args, **kwargs)

        de.all_encoder_graph.call = call
        original_raw = de.encoder_binding.raw

        def raw(*args, **kwargs):
            value = original_raw(*args, **kwargs)
            if (
                not de._fallback_warm_passed
                and not threading.current_thread().name.startswith("future-E")
            ):
                import torch

                assert de.z is None
                de.encoder_binding.validate_output(
                    value, int(value.shape[0]), de.encoder_binding.tower.dtype
                )
                assert de.native_events, (
                    "Original vf must have recorded native event before validation"
                )
                native_begin, native_end, native_sizes = de.native_events[-1]
                assert len(native_sizes) == 1 and native_sizes[0] == value.shape[0], (
                    "Excluded warm must be one real image, not a concatenated multi-image sum"
                )
                reference_resource = de.all_encoder_graph.resource()
                assert (
                    reference_resource["sms"] == 128
                    and reference_resource["green"] == 0
                )
                frozen_args = clone_tree(args)
                frozen_kwargs = clone_tree(kwargs)
                reference = value.detach().clone()
                ready = torch.cuda.Event()
                ready.record()

                def check():
                    torch.cuda.set_device(de.r.device)
                    with (
                        torch.inference_mode(),
                        de.resources.activate(de.overlap_mode, "E"),
                    ):
                        torch.cuda.current_stream().wait_event(ready)
                        prepared = torch.cuda.Event()
                        prepared.record()
                        z = dict(
                            id="excluded-warm", ready_cuda=prepared, validation=True
                        )
                        got = run_fullsm(
                            de, z, de.raw_visual, frozen_args, frozen_kwargs
                        )
                        done = torch.cuda.Event()
                        done.record()
                        done.synchronize()
                        return got, z

                ready.synchronize()  # excluded validation: finish reference/clone GPU work BEFORE timing U handoff
                handoff_start = time.monotonic_ns()
                got, z = de.pool.submit(check).result(timeout=60)
                handoff_ms = (time.monotonic_ns() - handoff_start) / 1e6
                U_begin, U_end = z["_fullsm_events"]
                U_ms = U_begin.elapsed_time(U_end)
                initial = de._u_cost_model.update(
                    (value.shape[0],), U_ms, handoff_ms, "excluded_warm_U_calibration"
                )
                pure_native_ms = native_begin.elapsed_time(native_end)
                de.main.wait_event(z["_fullsm_events"][1])
                record_tree(got, de.main)
                torch.testing.assert_close(got, reference)
                de.encoder_binding.validate_output(
                    got, int(value.shape[0]), reference.dtype
                )

                def check_E96_noD():
                    torch.cuda.set_device(de.r.device)
                    with (
                        torch.inference_mode(),
                        de.resources.activate(de.overlap_mode, "E"),
                    ):
                        stream = torch.cuda.current_stream()
                        stream.wait_event(ready)
                        record_tree((frozen_args, frozen_kwargs), stream)
                        before = de.all_encoder_graph.resource()
                        assert before["sms"] == 96
                        begin = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        begin.record()
                        output = de.raw_visual(*frozen_args, **frozen_kwargs)
                        end.record()
                        end.synchronize()
                        return output, begin.elapsed_time(end), end, before

                E96_value, E96_ms, E96_end, E96_resource = de.pool.submit(
                    check_E96_noD
                ).result(timeout=60)
                de.main.wait_event(E96_end)
                record_tree(E96_value, de.main)
                torch.testing.assert_close(E96_value, reference)
                E96_initial = de._e96_cost_model.update(
                    (value.shape[0],), E96_ms, "excluded_warm_pure_E96_noD_raw_event"
                )
                module.emit(
                    "E96_noD_warm_calibrated",
                    shape=list(E96_value.shape),
                    actual_ms=E96_ms,
                    actual_resource=E96_resource,
                    model=E96_initial,
                    U_timer_already_stopped=True,
                    native_event_already_recorded=True,
                    scope="single helper no D, raw visual event only; outside numerical compare/U/native timing",
                )
                de._fallback_warm_passed = True
                module.emit(
                    "fullsm_fallback_warm_passed",
                    enabled=enabled,
                    shape=list(got.shape),
                    dtype=str(got.dtype),
                    actual_resource=z["_fullsm_resource"],
                    reference="original real primary native visual, exactly once; excluded replay only",
                    E96_noD_event_ms=E96_ms,
                    E96_noD_actual_resource=E96_resource,
                    E96_noD_model_initialized=E96_initial,
                    reference_ready_before_handoff_timer=True,
                    pure_native_event_ms=pure_native_ms,
                    native_control_event_precedes_validation=True,
                    U_visual_event_ms=U_ms,
                    U_handoff_envelope_ms=handoff_ms,
                    U_model_initialized=initial,
                    reference_resource=reference_resource,
                    scope="same-shape helper-thread U validation AFTER original native vf end.record; native control sample remains pure, formal slow samples preserved",
                )
            return value

        de.encoder_binding.set_forward(raw)
        original_finish = de.finish

        def finish(*a, **kw):
            z = de.z
            result = original_finish(*a, **kw)
            if z is not None and de.z is None and z.get("fullsm_fallback"):
                assert z.get("_fullsm_calls") == 1 and "_fullsm_events" in z
                begin, end = z["_fullsm_events"]
                visual_ms = begin.elapsed_time(end)
                handoff_ms = (time.monotonic_ns() - z["_U_selected_ns"]) / 1e6
                before = z["_U_prediction"]
                after = de._u_cost_model.update(
                    z["sizes"], visual_ms, handoff_ms, "actual_P_dependency_fallback"
                )
                module.emit(
                    "fullsm_fallback_completed",
                    transaction=z["id"],
                    hashes=[f.identifier for _, f in z["items"]],
                    needs=z["fallback_needs"],
                    actual_resource=z["_fullsm_resource"],
                    U_visual_event_ms=visual_ms,
                    U_handoff_envelope_ms=handoff_ms,
                    U_model_before=before,
                    U_model_after=after,
                    U_visual_prediction_error_ms=visual_ms - before["visual_ms"]
                    if before
                    else None,
                    U_handoff_prediction_error_ms=handoff_ms
                    - before["handoff_envelope_ms"]
                    if before
                    else None,
                    scope="U event span includes launch gaps; original E96 start/end envelope includes handoff/waits; no duplicate publication",
                )
            return result

        de.finish = finish

    cls.__init__ = init
    return dict(
        fullsm_fallback_enabled=enabled,
        trigger="actual same-hash native P interval needs unlaunched pending result only",
        target="existing U/E Green128 not native primary",
        new_contexts=False,
        observation_scope="fallback does not train E96 solo model",
        requires_warm_numerical_receipt=True,
    )
