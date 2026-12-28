"""Physical banks for the measured GLM launch-only SM surface.

No scheduling, cost prediction or selection policy lives here. All profiles use
one actual 16x8-SM parent; each fixed E width shares its Green context and stream
across overlap choices. CUDA imports happen only at bank creation.
"""

from __future__ import annotations


def surface_layouts():
    return {
        f"E{e}D{128 - e + o}_overlap{o}": (e, 128 - e + o, o)
        for e in (64, 72, 80, 88, 96, 104, 112, 120)
        for o in (0, 8, 16)
    }


def group_layout(e: int, d: int, overlap: int):
    if min(e, d) <= 0 or any(x % 8 for x in (e, d, overlap)):
        raise ValueError("Profiles require positive E/D and 8-SM granularity")
    if e + d - overlap != 128:
        raise ValueError("Profiles must cover exactly one physical128 parent")
    E = list(range(e // 8))
    D = list(range(16 - d // 8, 16))
    if min(E + D) < 0 or max(E + D) >= 16:
        raise ValueError("Profile outside physical128 parent")
    if len(set(E) & set(D)) * 8 != overlap:
        raise ValueError("Physical overlap mismatch")
    return {"E": E, "D": D}


def build_banks(layouts=None):
    import torch
    from cuda.bindings import driver as drv
    from engine.resources import ck

    layouts = surface_layouts() if layouts is None else layouts
    full = ck(
        drv.cuDeviceGetDevResource(0, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM)
    )
    groups, count, _ = ck(drv.cuDevSmResourceSplitByCount(16, full, 0, 8))
    if count != 16 or int(full.sm.smCount) != 128:
        raise RuntimeError("GLM measured surface requires an actual128-SM GPU")
    banks, proof, e_cache = {}, {}, {}
    for name, (e, d, overlap) in layouts.items():
        ids = group_layout(e, d, overlap)
        banks[name], rows = {}, []
        for role, sms in (("E", e), ("D", d)):
            if role == "E" and e in e_cache:
                g, stream, _ = e_cache[e]
                handle = drv.CUstream(stream.cuda_stream)
            else:
                desc = ck(
                    drv.cuDevResourceGenerateDesc(
                        [groups[i] for i in ids[role]], len(ids[role])
                    )
                )
                g = ck(drv.cuGreenCtxCreate(desc, 0, 1))
                handle = ck(drv.cuGreenCtxStreamCreate(g, 1, 0))
                stream = torch.cuda.ExternalStream(int(handle), device=0)
            actual = ck(
                drv.cuGreenCtxGetDevResource(
                    g, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
                )
            )
            if int(actual.sm.smCount) != sms or int(
                ck(drv.cuStreamGetGreenCtx(handle))
            ) != int(g):
                raise RuntimeError(
                    "Actual Green resource differs from requested profile"
                )
            banks[name][role] = (g, stream, sms)
            if role == "E":
                e_cache[e] = banks[name][role]
            rows.append(
                dict(
                    role=role,
                    actual_SM=sms,
                    green=int(g),
                    stream=int(handle),
                    driver_green_id=int(ck(drv.cuGreenCtxGetId(g))),
                    source_groups=ids[role],
                )
            )
        proof[name] = dict(
            E_SM=e,
            D_SM=d,
            overlap_SM=overlap,
            overlap_groups=sorted(set(ids["E"]) & set(ids["D"])),
            same_parent="ONE actual16x8 descriptor",
            resources=rows,
        )
    return banks, proof
