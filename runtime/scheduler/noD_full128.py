"""Restore existing fullGreen128 no-D route BEFORE launch, never reconfigure in-flight E."""

import time


def mark(de, z):
    if z["launch"].is_set():
        return False
    if not getattr(de, "_fullsm_cost_enabled", False):
        raise RuntimeError("UNIFIED_NO_D_FULL128_FALLBACK_NOT_INSTALLED")
    # Explicit current pending image ownership, not invented post-schedule frontiers.
    needs = [
        dict(
            request=z["req"].request_id,
            hash=f.identifier,
            image=i,
            reason="supported_no_executable_D_before_launch",
        )
        for i, f in z["items"]
    ]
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
        reason="UNIFIED_SUPPORTED_NO_D_PRECOMMIT",
        scope="Existing fullGreen128 U/E execution+cost route; no synthetic post-schedule computed tokens",
    )
    de._v17_counts["unified_noD_prelaunch_full128"] = (
        de._v17_counts.get("unified_noD_prelaunch_full128", 0) + 1
    )
    de._v17_launch_cases["unified_noD_solo128"] = (
        de._v17_launch_cases.get("unified_noD_solo128", 0) + 1
    )
    return True
