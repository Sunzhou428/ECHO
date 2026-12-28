"""v2.0 native-plan core (not historical image-prefill v2).

Runs the SAME installed Scheduler.schedule implementation on isolated CPU metadata.
Not installed into any serving entry until explicit integration/validation.
Supported synchronous FCFS, single FullAttention, prefix/cache events/connectors/
structured/spec/streaming off. Unsupported is an explicit result, never no-dependency.
"""

import copy
import hashlib
import inspect
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path


class Unsupported(RuntimeError):
    pass


@dataclass
class Preview:
    supported: bool
    packet: dict = field(default_factory=dict)
    reason: str = ""
    clone_ms: float = 0.0
    schedule_ms: float = 0.0
    source_sha256: str = ""
    timings: dict = field(default_factory=dict)


class ForbiddenService:
    def __getattr__(self, key):
        raise Unsupported("Mirror reached disabled service: " + key)


def packet(out, compact=True):
    if compact:
        return dict(
            members=dict(out.num_scheduled_tokens),
            encoder={k: list(v) for k, v in out.scheduled_encoder_inputs.items()},
            preempted=sorted(out.preempted_req_ids or []),
        )
    return dict(
        members=dict(out.num_scheduled_tokens),
        encoder={k: list(v) for k, v in out.scheduled_encoder_inputs.items()},
        preempted=sorted(out.preempted_req_ids or []),
        finished=sorted(out.finished_req_ids or []),
        free_encoder=sorted(out.free_encoder_mm_hashes or []),
        common_prefix=list(out.num_common_prefix_blocks),
        new_blocks={
            x.req_id: [list(b) for b in x.block_ids] for x in out.scheduled_new_reqs
        },
        cached_blocks={
            rid: None if blocks is None else [list(b) for b in blocks]
            for rid, blocks in zip(
                out.scheduled_cached_reqs.req_ids,
                out.scheduled_cached_reqs.new_block_ids,
            )
        },
        cached_computed=list(out.scheduled_cached_reqs.num_computed_tokens),
    )


def mutable_state(s):
    pool = s.kv_cache_manager.block_pool
    ec = s.encoder_cache_manager
    man = s.kv_cache_manager.coordinator.single_type_managers[0]
    return (
        tuple(r.request_id for r in s.running),
        tuple(r.request_id for r in s.waiting),
        tuple(r.request_id for r in s.skipped_waiting),
        tuple(
            (
                k,
                r.num_computed_tokens,
                r.status.name,
                r.num_preemptions,
                tuple(r.spec_token_ids),
                len(r.events),
                r.is_prefill_chunk,
                repr(r.prefill_stats),
            )
            for k, r in s.requests.items()
        ),
        tuple(
            (
                b.ref_cnt,
                b.is_null,
                b.block_hash,
                id(b.prev_free_block),
                id(b.next_free_block),
            )
            for b in pool.blocks
        ),
        pool.get_num_free_blocks(),
        id(pool.free_block_queue.fake_free_list_head.next_free_block),
        id(pool.free_block_queue.fake_free_list_tail.prev_free_block),
        tuple(
            (k, tuple(b.block_id for b in blocks))
            for k, blocks in man.req_to_blocks.items()
        ),
        tuple((k, tuple(sorted(v))) for k, v in ec.cached.items()),
        tuple(ec.freeable.items()),
        tuple(ec.freed),
        ec.num_free_slots,
        ec.num_freeable_slots,
        tuple(sorted(s.finished_req_ids)),
        tuple(sorted(s.prev_step_scheduled_req_ids)),
    )


class NativeMirror:
    def __init__(
        self,
        expected_source_sha256="41ff2e524c90d9aa72b72cd77492eb62ee2a729a773bd8233e970f39abbb5983",
    ):
        self.expected_sha = expected_source_sha256
        self._block_clones = {}
        self._busy = False
        self._source_pool = None
        self._shadow_nodes = []
        self._source_sha = None
        self._schedule_code = None
        self._validated_scheduler = None
        self._request_contracts = {}
        self._last_hash_ms = 0.0

    def supported(self, s, audit=False):
        self._last_hash_ms = 0.0
        if self._validated_scheduler is s and not audit:
            from vllm.v1.core.sched.scheduler import Scheduler

            if Scheduler.schedule.__code__ is not self._schedule_code:
                raise Unsupported("SCHEDULER_CODE_CHANGED")
            self._validate_requests(s, False)
            return self._source_sha
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
        from vllm.v1.kv_cache_interface import FullAttentionSpec
        from vllm.v1.core.sched.scheduler import Scheduler

        if type(s) is not Scheduler:
            raise Unsupported("SCHEDULER_CLASS")
        cfg = s.vllm_config
        man = s.kv_cache_manager.coordinator.single_type_managers
        if (
            getattr(s.policy, "value", s.policy) != "fcfs"
            or s.kv_cache_manager.enable_caching
        ):
            raise Unsupported("FCFS_PREFIXOFF_REQUIRED")
        if (
            len(man) != 1
            or type(man[0]) is not FullAttentionManager
            or type(man[0].kv_cache_spec) is not FullAttentionSpec
        ):
            raise Unsupported("SINGLE_FULL_ATTENTION_REQUIRED")
        if (
            s.connector is not None
            or s.ec_connector is not None
            or s.lora_config is not None
            or cfg.speculative_config is not None
        ):
            raise Unsupported("CONNECTOR_LORA_SPEC")
        if (
            s.scheduler_config.async_scheduling
            or s.num_lookahead_tokens
            or s.use_eagle
            or s.use_pp
            or s.need_mamba_block_aligned_split
            or s.is_encoder_decoder
        ):
            raise Unsupported("ASYNC_DISTRIBUTED_HYBRID")
        if (
            s.enable_kv_cache_events
            or s.kv_metrics_collector is not None
            or s.perf_metrics is not None
            or s.enable_return_routed_experts
        ):
            raise Unsupported("EVENT_METRICS_ROUTED")
        if s.dcp_world_size != 1 or s.pcp_world_size != 1:
            raise Unsupported("CONTEXT_PARALLEL")
        self._validate_requests(s, audit)
        # Frozen source verified once; the loaded native code object cannot silently
        # change. Avoid reading/hashing the whole scheduler source on every step.
        code = Scheduler.schedule.__code__
        if self._source_sha is None:
            hash_start = time.perf_counter_ns()
            sha = hashlib.sha256(
                Path(inspect.getfile(Scheduler)).read_bytes()
            ).hexdigest()
            self._last_hash_ms = (time.perf_counter_ns() - hash_start) / 1e6
            if self.expected_sha and sha != self.expected_sha:
                raise Unsupported("SCHEDULER_SOURCE_MISMATCH")
            self._source_sha = sha
            self._schedule_code = code
        elif code is not self._schedule_code:
            raise Unsupported("SCHEDULER_CODE_CHANGED")
        self._validated_scheduler = s
        return self._source_sha

    def _validate_requests(self, s, audit):
        from vllm.v1.request import RequestStatus

        allowed = (
            RequestStatus.RUNNING,
            RequestStatus.WAITING,
            RequestStatus.PREEMPTED,
        )
        cache = self._request_contracts
        for r in s.requests.values():
            if r.status not in allowed or r.num_output_placeholders:
                raise Unsupported("REQUEST_STATUS_OR_FEATURE")
            key = id(r)
            if audit or key not in cache:
                if (
                    r.structured_output_request is not None
                    or r.resumable
                    or r.streaming_queue is not None
                    or r.lora_request is not None
                ):
                    raise Unsupported("REQUEST_STATUS_OR_FEATURE")
                cache[key] = weakref.ref(
                    r, lambda _, key=key, cache=cache: cache.pop(key, None)
                )

    def _clone(self, s):
        from .v20_mirror_cow import clone_scheduler

        return clone_scheduler(s, ForbiddenService)

    def preview(
        self,
        s,
        running_ids=None,
        waiting_ids=None,
        audit=False,
        compact=True,
        profile=False,
    ):
        if self._busy:
            return Preview(False, reason="NON_REENTRANT_MIRROR")
        self._busy = True
        try:
            tt = time.perf_counter_ns()
            sha = self.supported(s, audit=audit)
            support_ms = (time.perf_counter_ns() - tt) / 1e6
            tt = time.perf_counter_ns()
            before = mutable_state(s) if audit else None
            audit_ms = (time.perf_counter_ns() - tt) / 1e6 if audit else 0.0
            t = time.perf_counter_ns()
            mirror = self._clone(s)
            clone_ms = (time.perf_counter_ns() - t) / 1e6
            if running_ids is not None:
                mirror.running = [mirror.requests[x] for x in running_ids]
            if waiting_ids is not None:
                from vllm.v1.core.sched.request_queue import create_request_queue

                mirror.waiting = create_request_queue(mirror.policy)
                for rid in waiting_ids:
                    mirror.waiting.add_request(mirror.requests[rid])
                mirror.skipped_waiting = create_request_queue(mirror.policy)
            from vllm.v1.core.sched.scheduler import Scheduler

            t = time.perf_counter_ns()
            out = Scheduler.schedule(mirror)
            elapsed = (time.perf_counter_ns() - t) / 1e6
            tt = time.perf_counter_ns() if profile else 0
            result = packet(out, compact=compact)
            encode_ms = (time.perf_counter_ns() - tt) / 1e6 if profile else 0.0
            tt = time.perf_counter_ns() if profile else 0
            mirror._v20_cow_factory.dispose()
            dispose_ms = (time.perf_counter_ns() - tt) / 1e6 if profile else 0.0
            if audit:
                tt = time.perf_counter_ns()
                unchanged = mutable_state(s) == before
                audit_ms += (time.perf_counter_ns() - tt) / 1e6
                if not unchanged:
                    raise AssertionError("LIVE_STATE_MUTATED_BY_MIRROR")
            timing = (
                dict(
                    support_ms=support_ms,
                    hash_ms=self._last_hash_ms,
                    clone_ms=clone_ms,
                    native_schedule_including_output_ms=elapsed,
                    compact_encoding_ms=encode_ms if compact else 0.0,
                    full_signature_ms=0.0 if compact else encode_ms,
                    dispose_ms=dispose_ms,
                    audit_ms=audit_ms,
                    log_ms=0.0,
                )
                if profile
                else {}
            )
            return Preview(
                True,
                result,
                clone_ms=clone_ms,
                schedule_ms=elapsed,
                source_sha256=sha,
                timings=timing,
            )
        except Unsupported as e:
            return Preview(False, reason=str(e))
        except (TypeError, copy.Error, RecursionError) as e:
            return Preview(
                False, reason="ISOLATION_UNSUPPORTED:" + type(e).__name__ + ":" + str(e)
            )
        finally:
            self._busy = False


@dataclass
class Decision:
    action: str
    owner: str | None = None
    reason: str = ""
    category: str = ""


class Classifier:
    """Observation classification + explicit plug-in API. DEFAULT ACTION IS LEGACY.

    No owner/112/KV threshold policy is enabled by this infrastructure module.
    A policy callback must be explicitly provided by a future approved integration.
    """

    def __init__(self, policy=None):
        self.policy = policy

    def decide(
        self,
        *,
        supported,
        has_E,
        E_running,
        packet_P,
        running_P,
        dependent_P,
        D,
        **metadata,
    ):
        if not supported:
            return Decision(
                "LEGACY_UNSUPPORTED",
                reason="unsupported native mirror",
                category="UNSUPPORTED",
            )
        packet_kind = (
            "PD" if packet_P and D else "P" if packet_P else "D" if D else "EMPTY"
        )
        category = (
            "RUNNING_E_" + packet_kind
            if E_running
            else "WAITING_E_" + packet_kind
            if has_E
            else "NO_HELPER_" + packet_kind
        )
        if has_E and not E_running and packet_P:
            category += "_DEPENDENT" if dependent_P else "_INDEPENDENT"
        if E_running and packet_P:
            category += "_POLICY_PENDING"
        observation = dict(
            category=category,
            supported=supported,
            has_E=has_E,
            E_running=E_running,
            packet_P=packet_P,
            running_P=running_P,
            dependent_P=dependent_P,
            D=D,
            **metadata,
        )
        if self.policy is not None:
            return self.policy(observation)
        return Decision(
            "LEGACY_V16",
            reason="No branch policy opt-in; use existing configured v1.6 execution",
            category=category,
        )


@dataclass
class PreparedNative:
    preview: Preview
    running_ids: list | None
    waiting_ids: list | None
    live_state: tuple
    committed: bool = False


class NativeTransaction:
    """Prepare on mirror; commit same native code ONCE against the unchanged live state.

    This API schedules CPU metadata only. Executor/E readiness/publication stay outside.
    Returned plans are non-reentrant and must be consumed before another engine step.
    """

    def __init__(self, mirror=None):
        self.mirror = mirror or NativeMirror()

    def prepare(self, s, running_ids=None, waiting_ids=None):
        if waiting_ids or (running_ids is not None and waiting_ids is None):
            raise Unsupported(
                "Commit views support hidden waiting only; no partial waiting admission"
            )
        state = mutable_state(s)
        p = self.mirror.preview(s, running_ids, waiting_ids, audit=True, compact=False)
        return PreparedNative(p, running_ids, waiting_ids, state)

    def commit(self, s, plan):
        if plan.committed:
            raise RuntimeError("REAL_SCHEDULE_ALREADY_COMMITTED")
        if not plan.preview.supported:
            raise Unsupported(plan.preview.reason)
        if mutable_state(s) != plan.live_state:
            raise RuntimeError("LIVE_STATE_CHANGED_SINCE_PREVIEW")
        plan.committed = True
        from vllm.v1.core.sched.scheduler import Scheduler
        from vllm.v1.core.sched.request_queue import create_request_queue

        saved = None
        if plan.running_ids is not None or plan.waiting_ids is not None:
            saved = (s.running, s.waiting, s.skipped_waiting)
            if plan.running_ids is not None:
                s.running = [s.requests[x] for x in plan.running_ids]
            if plan.waiting_ids is not None:
                s.waiting = create_request_queue(s.policy)
                s.skipped_waiting = create_request_queue(s.policy)
                for rid in plan.waiting_ids:
                    s.waiting.add_request(s.requests[rid])
        try:
            out = Scheduler.schedule(s)
        finally:
            if saved:
                oldrun, oldwait, oldskip = saved
                retained = {r.request_id for r in s.running}
                moved = {
                    r.request_id for r in list(s.waiting) + list(s.skipped_waiting)
                }
                visible = (
                    set(plan.running_ids)
                    if plan.running_ids is not None
                    else {r.request_id for r in oldrun}
                )
                s.running = [
                    r
                    for r in oldrun
                    if r.request_id in s.requests
                    and (r.request_id in retained or r.request_id not in visible)
                    and r.request_id not in moved
                ]
                oldwait.prepend_requests(s.waiting)
                oldskip.prepend_requests(s.skipped_waiting)
                s.waiting, s.skipped_waiting = oldwait, oldskip
        if packet(out, compact=False) != plan.preview.packet:
            raise AssertionError("MIRROR_REAL_PACKET_MISMATCH")
        return out
