"""Staged cancellation helpers for NOT-YET-LAUNCHED visual transactions.

Caller must join the producer first, then synchronize its preparation event;
use only when the selected native scheduler packet contains no P/encoder input.
No restoration of previously evicted unrelated cache entries is attempted.
"""


class PrefetchCancelled(Exception):
    pass


def rollback_unmaterialized(manager, runner_cache, rows, request_id):
    """Remove exact new reservations, never preexisting/shared/materialized ones.

    Validation is all-or-nothing BEFORE mutating. `rows` must carry
    preexisting=False captured before original allocation, i/feature/pin/embeds.
    Cache hits acquired by OTHER owners make rollback unsafe and must fail.
    """
    seen = set()
    total = 0
    for row in rows:
        key = row["feature"].identifier
        if key in seen:
            raise RuntimeError("duplicate reservation")
        seen.add(key)
        allowed = {request_id, row["pin"].request_id}
        if row["preexisting"] or key in runner_cache or key in manager.freeable:
            raise RuntimeError("not an unmaterialized new reservation")
        if key not in manager.cached or manager.cached[key] != allowed:
            raise RuntimeError("reservation has foreign refs or is missing")
        total += row["embeds"]
    if (
        manager.num_free_slots + total > manager.cache_size
        or manager.num_freeable_slots + total > manager.cache_size
    ):
        raise RuntimeError("invalid capacity rollback")
    for row in rows:
        del manager.cached[row["feature"].identifier]
    manager.num_free_slots += total
    manager.num_freeable_slots += total
    # No freed hash appended: encoder tensor was never published. Existing
    # manager.freed list for unrelated evictions remains intact for next packet.
