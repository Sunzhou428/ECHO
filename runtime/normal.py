"""Native normal-only resource adapter; model, units and candidates are artifacts."""

import collections


def install():
    from engine import demand_ed as m

    old = m.DemandED.__init__

    def init(de, *a, **kw):
        old(de, *a, **kw)
        import torch
        from engine.resources import current
        from banks import build_banks
        from selection import Chooser, Response, COUNTS

        kvchooser = Chooser()
        response = Response()
        banks, proof = build_banks(response.layouts)
        response.validate_banks(proof)
        de._glm_normal_banks = banks
        de._glm_normal_D_models = {p: {} for p in banks}
        de._glm_normal_E_models = {p: {} for p in banks}
        counts = collections.Counter()
        choices = []
        executions = collections.Counter()

        def feature(z, D, postcommit=True):
            lengths = [
                de.s.requests[rid].num_computed_tokens + (0 if postcommit else 1)
                for rid in D
            ]
            N = sum(z["sizes"])
            assert N == sum(r["embeds"] for r in z["image_rows"])
            return dict(
                E_connector=N,
                D_B=len(lengths),
                D_sumcontext=sum(lengths),
                D_mincontext=min(lengths),
                D_maxcontext=max(lengths),
                D_context_vector=lengths,
                E_output_width=de.encoder_binding.output_width,
                context_boundary="postcommit attention lengths"
                if postcommit
                else "next-D attention lengths from precommit+1",
            )

        def select(z, D, original):
            case = z.get("_v17_launch_case")
            if case not in ("natural_D", "borrowed_D"):
                counts["CASE_DISABLED:" + str(case)] += 1
                return
            f = feature(z, D)
            pool = de.s.kv_cache_manager.block_pool
            free = pool.get_num_free_blocks()
            total = pool.num_gpu_blocks
            kvchooser.live_used = (total - free) / total
            kvchooser.live_snapshot = dict(
                free=free, total=total, source="actual postcommit normal launch pool"
            )
            choice = kvchooser.choose(
                f["E_connector"],
                f["D_B"],
                f["D_sumcontext"],
                f["D_mincontext"],
                f["D_maxcontext"],
            )
            choice.update(paired=True)
            choice = (
                choice
                if choice.get("prediction_supported")
                else dict(
                    profile="E96D32",
                    E_SM=96,
                    D_SM=32,
                    paired=True,
                    reason="KV_OOD_LEGACY_NORMAL96_FALLBACK",
                    KV_snapshot=choice.get("KV_snapshot"),
                )
            )
            z["_v17_sm_selection"] = choice
            z["_glm_sm_choice"] = choice
            z["_glm_launch_features"] = f
            counts[choice["reason"]] += 1
            counts["profile:" + choice["profile"]] += 1
            choices.append(dict(transaction=z["id"], features=f, decision=choice))

        de._v17_select_SM = select

        def active():
            z = de.z
            return (
                z["_normal_selection"]
                if z and z.get("_normal_adaptive") and not z.get("_u_parallel")
                else None
            )

        def predicted(profile, f):
            return response.predict(
                profile, f["E_connector"], f["D_B"], f["D_sumcontext"]
            )

        call = de.all_encoder_graph.call

        def visual(*args, **kwargs):
            profile = active()
            z = de.z
            if z and not z.get("_u_parallel") and z.get("_normal_selection"):
                executions[z["_normal_selection"]] += 1
            if profile is None:
                return call(*args, **kwargs)
            outer = torch.cuda.current_stream()
            ready = torch.cuda.Event()
            ready.record()

            def record(v, s):
                if isinstance(v, torch.Tensor) and v.is_cuda:
                    v.record_stream(s)
                elif isinstance(v, dict):
                    for x in v.values():
                        record(x, s)
                elif isinstance(v, (list, tuple)):
                    for x in v:
                        record(x, s)

            with de.resources.activate("N", "E"):
                stream = torch.cuda.current_stream()
                stream.wait_event(ready)
                record((args, kwargs), stream)
                actual = current()
                assert actual["sms"] == z["_normal_E_sms"]
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                value = call(*args, **kwargs)
                end.record()
            outer.wait_event(end)
            record(value, outer)
            z["_normal_E_events"] = (begin, end)
            return value

        de.all_encoder_graph.call = visual
        observe = de.observe_E

        def observed(z, cost):
            if z.get("_normal_adaptive") and not z.get("_u_parallel"):
                profile = z["_normal_selection"]
                f = z["_glm_launch_features"]
                key = (
                    f["E_connector"],
                    f["D_B"],
                    int(f["D_sumcontext"] / f["D_B"]) // 1024,
                )
                de._glm_normal_E_models[profile][key] = cost
                return dict(
                    observation_model_source="normal:" + profile,
                    original_E96_models_untouched=True,
                )
            return observe(z, cost)

        de.observe_E = observed
        original_predict = de.predict_E

        def predict_E(z, paired=True):
            if not z.get("_normal_adaptive") or z.get("_u_parallel"):
                return original_predict(z, paired)
            profile = z["_normal_selection"]
            f = z["_glm_launch_features"]
            cost = predicted(profile, f) if paired else None
            value = (
                cost["E_ms"]
                if cost
                else response.solo_predict(profile, f["E_connector"])
            )
            return original_predict(z, paired) if value is None else value

        de.predict_E = predict_E
        original_solo = de._e96_cost_model

        class Solo:
            @property
            def values(self):
                return original_solo.values

            def update(self, *a, **kw):
                return original_solo.update(*a, **kw)

            def predict(self, sizes):
                p = active()
                if p is None:
                    return original_solo.predict(sizes)
                value = response.solo_predict(p, sum(sizes))
                return (
                    original_solo.predict(sizes)
                    if value is None
                    else dict(
                        noD_ms=value,
                        method="artifact_actual_normal_profile_noD",
                        profile=p,
                    )
                )

        de._e96_cost_model = Solo()
        full = de.D_full
        joint = de.D_joint

        class Full(dict):
            def __contains__(self, k):
                return k in full

            def __setitem__(self, k, v):
                full[k] = v

            def get(self, k, default=None):
                if k in full:
                    return full.get(k)
                f = getattr(de, "_glm_borrow_features", None)
                value = (
                    response.native_D_predict(f["D_B"], f["D_sumcontext"])
                    if active() and f
                    else None
                )
                return full.get(k, default) if value is None else value

        class Joint(dict):
            def __contains__(self, k):
                return k in joint

            def __setitem__(self, k, v):
                joint[k] = v

            def get(self, k, default=None):
                p = active()
                f = getattr(de, "_glm_borrow_features", None)
                if p and f:
                    cost = predicted(p, f)
                    return de._glm_normal_D_models[p].get(
                        k, cost["D_ms"] if cost else joint.get(k, default)
                    )
                return joint.get(k, default)

        de.D_full = Full()
        de.D_joint = Joint()
        guard = de.borrow_D

        def borrow():
            p = active()
            z = de.z
            if p is None:
                return guard()
            D = {
                r.request_id: 1
                for r in de.s.running
                if de.is_d(r) and r.num_tokens_with_spec > r.num_computed_tokens
            }
            if not D:
                return False
            f = feature(z, D, False)
            pr = predicted(p, f)
            if (
                f["D_mincontext"] / (f["D_sumcontext"] / f["D_B"])
                < response.model["context_vector_domain"]["min_mean_ratio"]
                or f["D_maxcontext"] / (f["D_sumcontext"] / f["D_B"])
                > response.model["context_vector_domain"]["max_mean_ratio"]
            ):
                counts["borrow:OUTSIDE_VECTOR"] += 1
                return False
            if pr is None:
                counts["borrow:UNKNOWN_PROFILE_PERIOD_COST"] += 1
                return False
            if response.solo_predict(p, f["E_connector"]) is None:
                counts["borrow:UNKNOWN_PROFILE_SOLO_COST"] += 1
                return False
            if response.native_D_predict(f["D_B"], f["D_sumcontext"]) is None:
                counts["borrow:UNKNOWN_NATIVE_D_COST"] += 1
                return False
            de._glm_borrow_features = f
            try:
                return de._glm_resource_cost_borrow()
            finally:
                de._glm_borrow_features = None

        de.borrow_D = borrow
        final = de.core.u_parallel_finalize

        def done():
            r = final()
            r["max_cost_usage"] = dict(COUNTS)
            r["glm_normal_dynamic"] = dict(
                counts=dict(counts),
                choices=choices,
                actual_normal_E_calls=dict(executions),
                actual_banks=proof,
            )
            return r

        de.core.u_parallel_finalize = done

    m.DemandED.__init__ = init
