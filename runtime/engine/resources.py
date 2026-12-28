"""Known Green actuator from §147 full_control; fixed U/G, not a new scheduler."""

from contextlib import contextmanager
import torch
from cuda.bindings import driver as drv


def ck(result):
    if result[0] != drv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(str(result[0]))
    return result[1] if len(result) == 2 else result[1:]


def current():
    stream = int(torch.cuda.current_stream().cuda_stream)
    handle = ck(drv.cuStreamGetGreenCtx(drv.CUstream(stream)))
    green = int(handle) if handle is not None else 0
    res = (
        ck(
            drv.cuGreenCtxGetDevResource(
                handle, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
            )
        )
        if green
        else ck(
            drv.cuDeviceGetDevResource(0, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM)
        )
    )
    return dict(stream=stream, green=green, sms=int(res.sm.smCount))


class Resources:
    def __init__(self):
        full = ck(
            drv.cuDeviceGetDevResource(0, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM)
        )
        assert int(full.sm.smCount) == 128
        banks = [("U", "D", full), ("U", "E", full)]
        # Preserve legacy U/G/H residency; I is allocated only when explicitly selected.
        from .partition import overlap_spec

        selected, d_sms, e_sms = overlap_spec()
        assert d_sms + e_sms == 128
        splits = [("G", 32), ("H", 16)]
        if selected == "I":
            splits.append(("I", d_sms))
        for mode, d_sms in splits:
            groups, n, rest = ck(drv.cuDevSmResourceSplitByCount(1, full, 0, d_sms))
            assert n == 1 and [int(groups[0].sm.smCount), int(rest.sm.smCount)] == [
                d_sms,
                128 - d_sms,
            ]
            banks.extend([(mode, "D", groups[0]), (mode, "E", rest)])
        self.roles = {}
        self.manifest = []
        for mode, role, res in banks:
            desc = ck(drv.cuDevResourceGenerateDesc([res], 1))
            g = ck(drv.cuGreenCtxCreate(desc, 0, 1))
            s = ck(drv.cuGreenCtxStreamCreate(g, 1, 0))
            actual = ck(
                drv.cuGreenCtxGetDevResource(
                    g, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
                )
            )
            assert int(actual.sm.smCount) == int(res.sm.smCount)
            assert int(ck(drv.cuStreamGetGreenCtx(s))) == int(g)
            st = torch.cuda.ExternalStream(int(s), device=0)
            assert st.priority == 0
            self.roles[mode, role] = (g, st, int(actual.sm.smCount))
            self.manifest.append(
                dict(
                    mode=mode,
                    role=role,
                    green=int(g),
                    stream=int(s),
                    sms=int(actual.sm.smCount),
                )
            )

    def stream(self, mode, role):
        return self.roles[mode, role][1]

    @contextmanager
    def activate(self, mode, role):
        g, stream, sm = self.roles[mode, role]
        ck(drv.cuCtxPushCurrent(ck(drv.cuCtxFromGreenCtx(g))))
        try:
            with torch.cuda.stream(stream):
                yield
        finally:
            ck(drv.cuCtxPopCurrent())
