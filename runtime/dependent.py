"""Activate a Green Context for a waiting image with a decode dependency."""

import collections
from selection import Chooser, Response


def install():
    from engine import demand_ed as m

    original_init = m.DemandED.__init__

    def init(de, *args, **kwargs):
        original_init(de, *args, **kwargs)
        from engine.shape_costs import EncoderCost

        chooser = Chooser()
        response = Response()
        finish = de.finish

        def finish_observed(*args, **kwargs):
            de._glm_dep_observation_z = de.z
            try:
                return finish(*args, **kwargs)
            finally:
                de._glm_dep_observation_z = None

        de.finish = finish_observed
        banks = de._glm_normal_banks
        proof = {
            p: dict(
                E_SM=e,
                D_SM=d,
                overlap_SM=o,
                resources=[
                    dict(
                        role=r,
                        green=int(banks[p][r][0]),
                        stream=int(banks[p][r][1].cuda_stream),
                        actual_SM=banks[p][r][2],
                    )
                    for r in ("E", "D")
                ],
            )
            for p, (e, d, o) in response.layouts.items()
        }
        counts, choices = collections.Counter(), []
        E_models = {p: EncoderCost() for p in response.layouts}

        def features(z, D, postcommit=True):
            lengths = [
                de.s.requests[r].num_computed_tokens + (0 if postcommit else 1)
                for r in D
            ]
            return dict(
                E_connector=sum(z["sizes"]),
                D_B=len(lengths),
                D_sumcontext=sum(lengths),
                D_mincontext=min(lengths),
                D_maxcontext=max(lengths),
                D_context_vector=lengths,
                context_boundary="postcommit"
                if postcommit
                else "next_D_precomputed_plus1",
            )

        def prediction(z, f):
            return response.predict(
                z["_glm_dep_profile"], f["E_connector"], f["D_B"], f["D_sumcontext"]
            )

        previous_select = de._v17_select_SM

        def select(z, D, original):
            if z.get("_v17_launch_case") != "dependent_waiting":
                return previous_select(z, D, original)
            if z["launch"].is_set() or not D:
                raise RuntimeError(
                    "Dependent SM selection requires unlaunched E and executable D"
                )
            if z.get("_surface_dependency"):
                return
            f = features(z, D)
            pool = de.s.kv_cache_manager.block_pool
            free = pool.get_num_free_blocks()
            total = pool.num_gpu_blocks
            chooser.live_used = (total - free) / total
            chooser.live_snapshot = dict(
                free=free,
                total=total,
                source="actual scheduler pool immediately before image SM choice",
            )
            choice = chooser.choose(
                f["E_connector"],
                f["D_B"],
                f["D_sumcontext"],
                f["D_mincontext"],
                f["D_maxcontext"],
            )
            choice = dict(choice)
            if not choice.get("prediction_supported", False):
                choice.update(
                    profile="E104D24_overlap0",
                    E_SM=104,
                    D_SM=24,
                    overlap_SM=0,
                    reason="KV_OOD_LEGACY_DEP10424_FALLBACK",
                )
            choice.pop("predictions", None)
            choice.pop("feasible_profiles", None)
            p = choice["profile"]
            if choice.get("E_ms") is not None:
                z["E_prediction_ms"] = choice["E_ms"]
            if p not in banks:
                raise RuntimeError("Chooser returned an unmeasured physical profile")
            e, d, o = response.layouts[p]
            z.update(
                _surface_dependency=True,
                _glm_dep_profile=p,
                _glm_dep_E_sms=e,
                _glm_dep_D_sms=d,
                _glm_dep_proof=proof[p],
                _glm_dep_features=f,
                _glm_dep_choice=choice,
                _peak_fallback_profile="dependent:" + p,
                _glm_dep_cost_key="dependent:" + p,
            )
            for role in ("E", "D"):
                de.resources.roles["J", role] = banks[p][role]
            counts["selection:" + choice["reason"]] += 1
            counts["selected:" + p] += 1
            choices.append(dict(transaction=z["id"], features=f, decision=choice))

        de._v17_select_SM = select

        def current_features(p):
            z = de.z
            if (
                not z
                or not z.get("_surface_dependency")
                or z.get("_glm_dep_profile") != p
            ):
                return None
            D = {
                r.request_id: 1
                for r in de.s.running
                if de.is_d(r) and r.num_tokens_with_spec > r.num_computed_tokens
            }
            return features(z, D, False) if D else None

        for p in response.layouts:

            class Joint(dict):
                def get(self, key, default=None, profile=p):
                    if key in self:
                        counts["D_exact_online_complete_host"] += 1
                        return super().get(key)
                    f = current_features(profile)
                    value = (
                        response.predict(
                            profile, f["E_connector"], f["D_B"], f["D_sumcontext"]
                        )
                        if f
                        else None
                    )
                    if value:
                        counts["D_offline_period_prior"] += 1
                        return value["D_ms"]
                    counts["D_unknown_original_numeric_default"] += 1
                    return default

            de._fallback_joint_D_models["dependent:" + p] = Joint()

        previous_E = de.predict_E

        def predict_E(z, paired=True):
            p = z.get("_glm_dep_profile")
            if paired and z.get("_surface_dependency"):
                f = current_features(p) or z["_glm_dep_features"]
                value = prediction(z, f)
                if value:
                    counts["E_offline_actual_profile_prior"] += 1
                    return value["E_ms"]
                launch = z.get("_glm_dep_choice", {}).get("E_ms")
                if launch is not None:
                    counts["E_same_profile_launch_prediction"] += 1
                    return launch
                counts["E_unknown_original_fallback"] += 1
            return previous_E(z, paired)

        de.predict_E = predict_E
        previous_update = de._u_cost_model.update

        def update(sizes, visual, handoff, source):
            z = getattr(de, "_glm_dep_observation_z", None)
            if (
                z
                and z.get("_surface_dependency")
                and source == "actual_P_dependency_fallback"
            ):
                p = z["_glm_dep_profile"]
                return dict(
                    E_models[p].update(sizes, visual, "dependent:" + p),
                    excluded_from_U_solo=True,
                    actual_profile=p,
                )
            return previous_update(sizes, visual, handoff, source)

        de._u_cost_model.update = update
        final = de.core.u_parallel_finalize

        def done():
            out = final()
            out["glm_dependency_surface"] = dict(
                choices=choices, actual_E_calls=dict(de._glm_dep_actual_E_calls)
            )
            return out

        de.core.u_parallel_finalize = done

    m.DemandED.__init__ = init
