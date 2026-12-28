"""Only dependent fallback resource changes; retain original H112/16 control bank."""

import collections


def install_on(de, emit):
    import torch
    from cuda.bindings import driver as drv
    from engine.resources import ck

    full = ck(
        drv.cuDeviceGetDevResource(0, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM)
    )
    groups, n, rest = ck(drv.cuDevSmResourceSplitByCount(16, full, 0, 8))
    assert n == 16 and int(full.sm.smCount) == 128
    proof = []
    for role, ids in [("E", list(range(14))), ("D", list(range(12, 16)))]:
        desc = ck(drv.cuDevResourceGenerateDesc([groups[i] for i in ids], len(ids)))
        g = ck(drv.cuGreenCtxCreate(desc, 0, 1))
        h = ck(drv.cuGreenCtxStreamCreate(g, 1, 0))
        actual = ck(
            drv.cuGreenCtxGetDevResource(
                g, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
            )
        )
        assert int(actual.sm.smCount) == len(ids) * 8 and int(
            ck(drv.cuStreamGetGreenCtx(h))
        ) == int(g)
        de.resources.roles["J", role] = (
            g,
            torch.cuda.ExternalStream(int(h), device=0),
            len(ids) * 8,
        )
        row = dict(
            mode="J_shared16",
            role=role,
            green=int(g),
            driver_green_id=int(ck(drv.cuGreenCtxGetId(g))),
            stream=int(h),
            sms=len(ids) * 8,
            source_groups=ids,
            parent="ONE_ACTUAL_16x8",
            overlap_groups=[12, 13],
            overlap_SM=16,
        )
        proof.append(row)
        de.resources.manifest.append(row)
    de._shared_resource_proof = proof
    de._shared_actual_E_calls = 0
    de._glm_dep_actual_E_calls = getattr(
        de, "_glm_dep_actual_E_calls", collections.Counter()
    )
    fn = de.all_encoder_graph.call
    ns = fn.__globals__
    original = ns["run_fullsm"]
    record_tree = ns["record_tree"]

    def run(de, z, raw, args, kwargs):
        if not z.get("_u_parallel"):
            return original(de, z, raw, args, kwargs)
        z["_peak_fallback_profile"] = z.get("_glm_dep_cost_key", "E112D32shared16")
        de._shared_actual_E_calls += int(
            z.get("_glm_dep_profile", "E112D32_shared16") == "E112D32_shared16"
        )
        de._glm_dep_actual_E_calls[z.get("_glm_dep_profile", "E112D32_shared16")] += 1
        outer = torch.cuda.current_stream()
        with de.resources.activate("J", "E"):
            actual = de.all_encoder_graph.resource()
            assert (
                actual["sms"] == z.get("_glm_dep_E_sms", 112)
                and actual["green"] == de.resources.roles["J", "E"][0].__int__()
            )
            stream = torch.cuda.current_stream()
            stream.wait_event(z["ready_cuda"])
            record_tree((args, kwargs), stream)
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            value = raw(*args, **kwargs)
            end.record()
        outer.wait_event(end)
        record_tree(value, outer)
        z["_fullsm_events"] = (begin, end)
        z["_fullsm_resource"] = actual
        emit(
            "fallback_ED_visual_enter",
            transaction=z["id"],
            actual_E_resource=actual,
            D_resource=z.get("_glm_dep_proof", {}).get("resources", [{}, proof[1]])[1],
            overlap_SM=z.get("_glm_dep_proof", {}).get("overlap_SM", 16),
            resource_only_variant=True,
        )
        return value

    ns["run_fullsm"] = run
    emit(
        "fallback_ED_resource_resolver_loaded",
        E_sms=112,
        D_sms=32,
        overlap_SM=16,
        actual_shared_proof=proof,
        original_H112D16_preserved=True,
        ordinary_E96D32_unchanged=True,
    )
