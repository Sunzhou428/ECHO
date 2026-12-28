"""Isolated native RUNNING-phase savepoint; no true scheduler rollback.

Narrow fast correction only: original running requests are synchronous one-token D,
no preemption/encoder/spec in that prefix, and original WAITING has not run yet.
Snapshots own mutable data; subsequent WAITING writes may not change the snapshot.
"""

from collections import defaultdict, deque
from types import SimpleNamespace
import time
from .v20_mirror_cow import OverlayList

_FIELDS = ("num_computed_tokens", "status", "num_preemptions", "is_prefill_chunk")


def overlay(value):
    if not isinstance(value, OverlayList):
        return list(value)
    result = OverlayList(value.base, value.wrap)
    result.tail = list(value.tail)
    return result


def capture(q, local):
    start = time.perf_counter_ns()
    try:
        return _capture(q, local)
    finally:
        q._v17_checkpoint_capture_ns = time.perf_counter_ns() - start


def _capture(q, local):
    running = list(q.running)
    if (
        local["preempted_reqs"]
        or local["scheduled_encoder_inputs"]
        or local["scheduled_spec_decode_tokens"]
    ):
        return
    if any(
        r.num_computed_tokens < max(r.num_prompt_tokens, r.num_tokens - 1)
        or r.num_tokens_with_spec - r.num_computed_tokens != 1
        or r.spec_token_ids
        for r in running
    ):
        return
    # Restrict the prefix to ordinary D; no resumed/recomputed P can be hidden here.
    if any(
        r.status.name != "WAITING" or r.num_computed_tokens
        for r in deque.__iter__(q.waiting)
    ):
        return
    if q.skipped_waiting:
        return
    factory = q._v20_cow_factory
    requests = q._v16_request_factory
    nodes = dict(factory.nodes)
    reqs = dict(requests.nodes)
    request_state = {
        rid: (
            {k: getattr(r, k) for k in _FIELDS},
            list(r.events),
            list(r.spec_token_ids),
            r.prefill_stats,
        )
        for rid, r in reqs.items()
    }
    managers = []
    for m in q.kv_cache_manager.coordinator.single_type_managers:
        managers.append(
            (
                {rid: overlay(b) for rid, b in m.req_to_blocks.items()},
                dict(m.num_cached_block),
                overlay(m.new_block_ids),
            )
        )
    ec = q.encoder_cache_manager
    state = dict(
        nodes=nodes,
        locals={k: dict(v._local) for k, v in nodes.items()},
        reqs=reqs,
        request_state=request_state,
        running=running,
        managers=managers,
        free=q.kv_cache_manager.block_pool.get_num_free_blocks(),
        encoder=(
            {k: set(v) for k, v in ec.cached.items()},
            ec.freeable.copy(),
            list(ec.freed),
            ec.num_free_slots,
            ec.num_freeable_slots,
        ),
    )
    state["payload"] = SimpleNamespace(
        members=dict(local["num_scheduled_tokens"]),
        encoder={},
        preempted=set(),
        finished=set(q.finished_req_ids),
        free_encoder=list(ec.freed),
        new_reqs=[],
        running_reqs=list(local["scheduled_running_reqs"]),
        resumed_reqs=[],
        blocks=dict(local["req_to_new_blocks"]),
        spec={},
        total=sum(local["num_scheduled_tokens"].values()),
        prev=set(q.prev_step_scheduled_req_ids),
        precomputed={
            r.request_id: r.num_computed_tokens for r in local["scheduled_running_reqs"]
        },
    )
    q._v17_running_checkpoint = state


def restore(q):
    """Restore only isolated COW metadata to the independent pre-WAITING savepoint."""
    state = q._v17_running_checkpoint
    factory = q._v20_cow_factory
    requests = q._v16_request_factory
    for key, node in factory.nodes.items():
        if key not in state["nodes"]:
            node._local.clear()
    factory.nodes = dict(state["nodes"])
    for key, node in factory.nodes.items():
        node._local.clear()
        node._local.update(state["locals"][key])
    requests.nodes = dict(state["reqs"])
    for rid, r in requests.nodes.items():
        fields, events, spec, stats = state["request_state"][rid]
        for name, value in fields.items():
            setattr(r, name, value)
        r.events = list(events)
        r.spec_token_ids = list(spec)
        r.prefill_stats = stats
    for m, (blocks, cached, newids) in zip(
        q.kv_cache_manager.coordinator.single_type_managers, state["managers"]
    ):
        m.req_to_blocks = defaultdict(
            list, {rid: overlay(value) for rid, value in blocks.items()}
        )
        m.num_cached_block = dict(cached)
        m.new_block_ids = overlay(newids)
    q.kv_cache_manager.block_pool.free_block_queue.num_free_blocks = state["free"]
    ec = q.encoder_cache_manager
    cached, freeable, freed, free, freeable_n = state["encoder"]
    ec.cached = {k: set(v) for k, v in cached.items()}
    ec.freeable = freeable.copy()
    ec.freed = []
    ec.num_free_slots = free
    ec.num_freeable_slots = freeable_n
    from vllm.v1.core.sched.request_queue import create_request_queue

    q.running = list(state["running"])
    q.waiting = create_request_queue(q.policy)
    q.skipped_waiting = create_request_queue(q.policy)
    p = state["payload"]
    q.prev_step_scheduled_req_ids = set(p.members)
    q._update_after_schedule(
        SimpleNamespace(
            num_scheduled_tokens=p.members, has_structured_output_requests=False
        )
    )
    del q._v17_running_checkpoint
    return p
