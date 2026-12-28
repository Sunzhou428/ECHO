"""Current-domain native decision prefix + deferred IPC packing + touched-state commit.
Current supported-domain serving API. Native decision source is extracted verbatim;
no true KV allocator is called during plan. No-correction commits without reschedule.
"""

import inspect
import textwrap
import types
from dataclasses import dataclass
from .v20_native_plan import NativeMirror, Unsupported
from .v20_mirror_cow import CowBlock, OverlayList


@dataclass
class Plan:
    shadow: object
    payload: object
    epoch: int
    source: object
    hide_waiting: bool = False
    visible: object = None
    committed: bool = False
    invalidated: bool = False
    stamps: object = None
    pool_free: int = 0
    selected_waiting: object = None


class NativePlanEngine:
    def __init__(self):
        self.validator = NativeMirror()
        self.decision_calls = 0
        self.commit_calls = 0
        self._decision = None
        self.on_committed = None
        self.replan_calls = 0

    def _compile(self):
        from vllm.v1.core.sched.scheduler import Scheduler

        module = __import__(Scheduler.__module__, fromlist=["x"])
        src = textwrap.dedent(inspect.getsource(Scheduler.schedule))
        marker = "    # Get the longest common prefix among all requests in the running queue."
        assert marker in src
        src = src.split(marker)[0].replace(
            "def schedule(", "def native_decision_prefix(", 1
        )
        boundary = "    # Record the LoRAs in scheduled_running_reqs"
        assert src.count(boundary) == 1
        src = src.replace(
            boundary,
            "    if getattr(self, '_v17_capture_running', False):\n        self._v17_capture_running(self, locals())\n"
            + boundary,
        )
        # Bound both running and waiting allocations BEFORE encoder/KV admission.
        import re

        pattern = r"(?m)^( +)num_new_tokens = min\(num_new_tokens, token_budget\)$"
        assert len(re.findall(pattern, src)) == 2
        src = re.sub(
            pattern,
            lambda m: (
                m.group(0)
                + "\n"
                + m.group(1)
                + "num_new_tokens = min(num_new_tokens, getattr(self, '_v17_token_limits', {}).get(request.request_id, num_new_tokens))"
            ),
            src,
        )
        src += """    payload = SimpleNamespace(members=num_scheduled_tokens, encoder=scheduled_encoder_inputs, preempted={r.request_id for r in preempted_reqs}, finished=set(self.finished_req_ids), free_encoder=self.encoder_cache_manager.get_freed_mm_hashes(), new_reqs=scheduled_new_reqs, running_reqs=scheduled_running_reqs, resumed_reqs=scheduled_resumed_reqs, blocks=req_to_new_blocks, spec=scheduled_spec_decode_tokens, total=total_num_scheduled_tokens, prev=set(self.prev_step_scheduled_req_ids), precomputed={r.request_id:r.num_computed_tokens for r in scheduled_new_reqs+scheduled_running_reqs+scheduled_resumed_reqs})
    self.prev_step_scheduled_req_ids = set(num_scheduled_tokens)
    minimal = SimpleNamespace(num_scheduled_tokens=num_scheduled_tokens, has_structured_output_requests=False)
    self._update_after_schedule(minimal)
    return payload
"""
        ns = dict(vars(module))
        ns["SimpleNamespace"] = types.SimpleNamespace
        exec(
            compile(
                src, inspect.getfile(Scheduler) + ":v17-native-decision-prefix", "exec"
            ),
            ns,
        )
        self._decision = ns["native_decision_prefix"]

    def plan(
        self,
        s,
        *,
        running_ids=None,
        hide_waiting=False,
        capture_running=False,
        selected_ids=None,
        token_limits=None,
    ):
        if selected_ids is not None and (running_ids is not None or hide_waiting):
            raise Unsupported("MIXED_CONSTRAINT_CONFLICT")
        if running_ids is not None and not hide_waiting:
            raise Unsupported("RUNNING_CONSTRAINT_REQUIRES_HIDE_WAITING")
        if "_update_after_schedule" in vars(s) and self.on_committed is None:
            raise Unsupported("INSTANCE_OBSERVER_REQUIRES_EXPLICIT_COMMIT_ADAPTER")
        self.validator.supported(s)
        if s.use_v2_model_runner or s.needs_kv_cache_zeroing:
            raise Unsupported("PLAN_PROTOTYPE_OUTPUT_DOMAIN")
        if self._decision is None:
            self._compile()
        q = self.validator._clone(s)
        if capture_running:
            from .v17_running_checkpoint import capture

            q._v17_capture_running = capture
        else:
            q._v17_capture_running = None
        if running_ids is not None:
            visible = set(running_ids)
            q.running = [r for r in q.running if r.request_id in visible]
        else:
            visible = None
        if hide_waiting:
            from vllm.v1.core.sched.request_queue import create_request_queue

            q.waiting = create_request_queue(s.policy)
            q.skipped_waiting = create_request_queue(s.policy)
        if selected_ids is not None:
            from vllm.v1.core.sched.request_queue import create_request_queue

            selected_ids = set(selected_ids)
            q.running = [r for r in q.running if r.request_id in selected_ids]
            for name in ("waiting", "skipped_waiting"):
                old = list(getattr(q, name))
                queue = create_request_queue(s.policy)
                for r in old:
                    if r.request_id in selected_ids:
                        queue.add_request(r)
                setattr(q, name, queue)
            q._v17_token_limits = dict(token_limits)
        self.decision_calls += 1
        p = self._decision(q)
        plan = Plan(q, p, getattr(s, "_v17_plan_epoch", 0), s, hide_waiting, visible)
        plan.selected_waiting = set(selected_ids) if selected_ids is not None else None
        if selected_ids is not None:
            from .mixed_independent_p import validate_packet

            validate_packet(p.members, token_limits)
        plan.stamps = {
            rid: self.request_stamp(s.requests[rid])
            for rid in q._v16_request_factory.nodes
        }
        plan.pool_free = s.kv_cache_manager.block_pool.get_num_free_blocks()
        return plan

    def request_stamp(self, r):
        return (
            id(r),
            r.num_computed_tokens,
            r.status,
            r.num_tokens,
            len(r.spec_token_ids),
            r.num_output_placeholders,
            r.num_preemptions,
        )

    def invalidate(self, s):
        s._v17_plan_epoch = getattr(s, "_v17_plan_epoch", 0) + 1

    def install_lifecycle(self, s):
        if getattr(s, "_v17_lifecycle_installed", False):
            return
        for name in ("add_request", "update_from_output", "finish_requests"):
            old = getattr(s, name)

            def wrapped(*a, _old=old, **kw):
                result = _old(*a, **kw)
                self.invalidate(s)
                return result

            setattr(s, name, wrapped)
        s._v17_lifecycle_installed = True

    def replan(self, old, **constraints):
        self.replan_calls += 1
        if old.committed or old.invalidated:
            raise RuntimeError("PLAN_ALREADY_COMMITTED_OR_DISCARDED")
        s = old.source
        old.shadow._v20_cow_factory.dispose()
        old.invalidated = True
        return self.plan(s, **constraints)

    def restrict_running_checkpoint(self, old):
        if old.committed or old.invalidated:
            raise RuntimeError("PLAN_ALREADY_COMMITTED_OR_DISCARDED")
        if old.payload.preempted or not hasattr(old.shadow, "_v17_running_checkpoint"):
            raise Unsupported("RUNNING_CHECKPOINT_UNSUPPORTED")
        from .v17_running_checkpoint import restore

        p = restore(old.shadow)
        old.invalidated = True
        new = Plan(
            old.shadow,
            p,
            old.epoch,
            old.source,
            True,
            {r.request_id for r in old.source.running},
        )
        new.stamps = dict(old.stamps)
        new.pool_free = old.pool_free
        return new

    def _output(self, q, p):
        from vllm.v1.core.sched.output import SchedulerOutput, NewRequestData

        ids = q.prev_step_scheduled_req_ids
        q.prev_step_scheduled_req_ids = p.prev
        post = {
            r.request_id: r.num_computed_tokens
            for r in p.new_reqs + p.running_reqs + p.resumed_reqs
        }
        try:
            for r in p.new_reqs + p.running_reqs + p.resumed_reqs:
                r.num_computed_tokens = p.precomputed[r.request_id]
            new = [
                NewRequestData.from_request(r, p.blocks[r.request_id].get_block_ids())
                for r in p.new_reqs
            ]
            cached = q._make_cached_request_data(
                p.running_reqs, p.resumed_reqs, p.members, p.spec, p.blocks
            )
        finally:
            q.prev_step_scheduled_req_ids = ids
            for r in p.new_reqs + p.running_reqs + p.resumed_reqs:
                r.num_computed_tokens = post[r.request_id]
        common = (
            q.kv_cache_manager.get_num_common_prefix_blocks(q.running[0].request_id)
            if q.running
            else [0] * len(q.kv_cache_config.kv_cache_groups)
        )
        return SchedulerOutput(
            scheduled_new_reqs=new,
            scheduled_cached_reqs=cached,
            num_scheduled_tokens=p.members,
            total_num_scheduled_tokens=p.total,
            scheduled_spec_decode_tokens=p.spec,
            scheduled_encoder_inputs=p.encoder,
            num_common_prefix_blocks=common,
            preempted_req_ids=p.preempted,
            finished_req_ids=p.finished,
            free_encoder_mm_hashes=p.free_encoder,
            new_block_ids_to_zero=None,
        )

    def commit(self, plan):
        s = plan.source
        q = plan.shadow
        if plan.committed or plan.invalidated:
            raise RuntimeError("DOUBLE_OR_DISCARDED_COMMIT")
        if getattr(s, "_v17_plan_epoch", 0) != plan.epoch:
            raise RuntimeError("STALE_PLAN")
        if s.kv_cache_manager.block_pool.get_num_free_blocks() != plan.pool_free or any(
            rid not in s.requests or self.request_stamp(s.requests[rid]) != stamp
            for rid, stamp in plan.stamps.items()
        ):
            raise RuntimeError("STALE_TOUCHED_STATE")
        # Pack IPC exactly once, after the chosen native decision; no native redecision.
        out = self._output(q, plan.payload)
        factory = q._v20_cow_factory

        def true(b):
            return b._source if isinstance(b, CowBlock) else b

        for b in factory.nodes.values():
            for name, value in b._local.items():
                setattr(b._source, name, true(value))
        s.kv_cache_manager.block_pool.free_block_queue.num_free_blocks = (
            q.kv_cache_manager.block_pool.free_block_queue.num_free_blocks
        )
        for m, shadow in zip(
            s.kv_cache_manager.coordinator.single_type_managers,
            q.kv_cache_manager.coordinator.single_type_managers,
        ):
            for rid in list(m.req_to_blocks):
                if rid not in shadow.req_to_blocks:
                    del m.req_to_blocks[rid]
            for rid, blocks in shadow.req_to_blocks.items():
                if (
                    isinstance(blocks, OverlayList)
                    and rid in m.req_to_blocks
                    and blocks.base is m.req_to_blocks[rid]
                ):
                    if blocks.tail:
                        m.req_to_blocks[rid].extend(true(b) for b in blocks.tail)
                else:
                    m.req_to_blocks[rid] = [true(b) for b in blocks]
            m.num_cached_block.clear()
            m.num_cached_block.update(shadow.num_cached_block)
            if (
                isinstance(shadow.new_block_ids, OverlayList)
                and shadow.new_block_ids.base is m.new_block_ids
            ):
                if shadow.new_block_ids.tail:
                    m.new_block_ids.extend(shadow.new_block_ids.tail)
            else:
                m.new_block_ids = list(shadow.new_block_ids)
        for rid, r in q._v16_request_factory.nodes.items():
            source = s.requests[rid]
            # Native schedule/_preempt_request/_update_after_schedule write only these
            # Request fields in the guarded synchronous FCFS domain. Immutable model,
            # prompt, sampling and multimodal metadata remain shared read-only.
            for name in (
                "num_computed_tokens",
                "status",
                "num_preemptions",
                "is_prefill_chunk",
            ):
                value = getattr(r, name)
                if value != getattr(source, name):
                    setattr(source, name, value)
            source.events = list(r.events)
            source.spec_token_ids = list(r.spec_token_ids)
            source.prefill_stats = r.prefill_stats
        ec = s.encoder_cache_manager
        ce = q.encoder_cache_manager
        ec.cached = {k: set(v) for k, v in ce.cached.items()}
        ec.freeable = ce.freeable.copy()
        ec.freed = list(ce.freed)
        ec.num_free_slots = ce.num_free_slots
        ec.num_freeable_slots = ce.num_freeable_slots
        oldrun = list(s.running)
        oldwait = list(s.waiting)
        oldskip = list(s.skipped_waiting)
        ids = [r.request_id for r in q.running]
        waiting = [r.request_id for r in q.waiting]
        skipped = [r.request_id for r in q.skipped_waiting]
        if plan.selected_waiting is not None:
            from .mixed_independent_p import merge_queues

            ids, waiting, skipped = merge_queues(
                [r.request_id for r in oldrun],
                [r.request_id for r in oldwait],
                [r.request_id for r in oldskip],
                ids,
                waiting,
                skipped,
                plan.selected_waiting,
            )
        if plan.visible is not None and plan.hide_waiting:
            retained = set(ids)
            moved = set(waiting + skipped)
            ids = [
                r.request_id
                for r in oldrun
                if (r.request_id in retained or r.request_id not in plan.visible)
                and r.request_id not in moved
            ]
        s.running = [s.requests[rid] for rid in ids]
        from vllm.v1.core.sched.request_queue import create_request_queue

        s.waiting = create_request_queue(s.policy)
        s.skipped_waiting = create_request_queue(s.policy)
        if plan.hide_waiting:
            waiting += [r.request_id for r in oldwait]
            skipped += [r.request_id for r in oldskip]
        for rid in waiting:
            s.waiting.add_request(s.requests[rid])
        for rid in skipped:
            s.skipped_waiting.add_request(s.requests[rid])
        s.prev_step_scheduled_req_ids = set(q.prev_step_scheduled_req_ids)
        s.finished_req_ids = set(q.finished_req_ids)
        s._v17_plan_epoch = plan.epoch + 1
        plan.committed = True
        self.commit_calls += 1
        if self.on_committed is not None:
            self.on_committed(dict(plan.payload.precomputed), out)
        factory.dispose()
        return out
