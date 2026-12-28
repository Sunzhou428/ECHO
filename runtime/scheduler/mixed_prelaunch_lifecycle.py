"""Progress-aware PRELAUNCH wait; no change to launch/cancel/SM policy."""

import time


def wait_for_launch(z, timeout=30.0, clock=time.monotonic_ns):
    while not z["launch"].wait(timeout):
        stamp = z.get("_mixed_prelaunch_progress_ns")
        age = (clock() - stamp) / 1e9 if stamp is not None else None
        if (
            not z.get("_mixed_protection_waiting")
            or age is None
            or not 0 <= age < timeout
        ):
            raise TimeoutError(
                "Future E release missing: no committed protected-defer progress"
            )
        z["_mixed_prelaunch_wait_extensions"] = (
            z.get("_mixed_prelaunch_wait_extensions", 0) + 1
        )


def note_committed_defer(z, total_tokens, clock=time.monotonic_ns):
    if (
        z
        and z.get("_mixed_protection_waiting")
        and z.get("_v17_defer_launch")
        and not z["launch"].is_set()
        and total_tokens > 0
    ):
        z["_mixed_prelaunch_progress_ns"] = clock()
        return True
    return False
