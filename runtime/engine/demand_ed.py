"""Demand-driven E preparation plus bounded native D borrowing before P.
First structural candidate; 60ms deferral bound is not a fitted optimal policy.
"""

import importlib.abc
import importlib.machinery
import os
import sys
import time
import threading
import math
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, contextmanager

from u_parallel import choose, commit_launch
from fallback import mark_if_needed
from costs import select_solo, planning_k0
from .buffer_ledger import capacity_candidates as buffer_candidates


def capacity_candidates(de):
    return buffer_candidates(de, de._buffer_ledger, de._buffer_emit)


def emit(event, **kw):
    if "error" in event.lower() or "failed" in event.lower():
        print(event, kw, file=sys.stderr)


class DemandED:
    def __init__(self, core):
        import torch
        from .resources import Resources, current
        from vllm.v1.executor.uniproc_executor import UniProcExecutor

        self.core = core
        self.s = core.scheduler
        self.r = core.model_executor.driver_worker.worker.model_runner
        self.mode = os.environ["ECHO_ED_MODE"]
        self.native_step = core.step
        from .partition import overlap_spec

        self.overlap_mode, self.overlap_D_sms, self.overlap_E_sms = overlap_spec()
        assert type(core.model_executor) is UniProcExecutor and core.batch_queue is None
        assert (
            core.vllm_config.model_config.enforce_eager
            and not core.vllm_config.lora_config
        )
        self.resources = Resources()
        self.main = torch.cuda.current_stream()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="future-E")
        self.request_lookahead = os.environ.get("ECHO_ED_REQUEST_LOOKAHEAD", "0") == "1"
        self.prepare_reasons = {}
        self.cache_hits = 0
        self.fast_steps = 0
        self.fast_D_stats = {}
        self.observed_P = set()
        self.observed_pure = False
        self.observed_D_key = None
        self.native_model = {}
        self.native_events = []
        self.native_keys = []
        self.native_sizes = {}
        self.E_model = {}
        self.D_full = {}
        self.D_joint = {}
        self.prep_model_ms = 4.0
        self.lm_entry_ns = 0
        self.native_due = False
        self.z = None
        self.seq = 0
        self.phase = "native"
        self.members = {}
        self.selected = set()
        self.completed = {}
        self.pins = {}
        # Compatibility names are aliases to native vLLM0.22 APIs, not a second KV manager.
        self.s._echo_allocate_slots_traced = self.s.kv_cache_manager.allocate_slots
        self.s._echo_local_encoder_prefetched_req_ids = set()
        select = self.r._batch_mm_inputs_from_scheduler

        def mm_select(out):
            if getattr(out, "future_features", None) is not None:
                req, items = out.future_features
                return (
                    [f.identifier for i, f in items],
                    [(f.modality, f.data) for i, f in items],
                    [(req.request_id, f.mm_position) for i, f in items],
                )
            if getattr(out, "future_feature", None) is not None:
                req, i, f = out.future_feature
                return (
                    [f.identifier],
                    [(f.modality, f.data)],
                    [(req.request_id, f.mm_position)],
                )
            ans = select(out)
            if ans[0] and self.mode == "stock":
                emit(
                    "native_E_inputs",
                    hashes=ans[0],
                    encoder_inputs=out.scheduled_encoder_inputs,
                )
                return ans
            if ans[0]:
                self.native_keys = list(ans[0])
                self.native_sizes = {
                    self.s.requests[rid].mm_features[i].identifier: self.s.requests[
                        rid
                    ].get_num_encoder_embeds(i)
                    for rid, indices in out.scheduled_encoder_inputs.items()
                    for i in indices
                }
                emit(
                    "native_E_inputs",
                    hashes=ans[0],
                    encoder_inputs=out.scheduled_encoder_inputs,
                )
            return ans

        self.r._batch_mm_inputs_from_scheduler = mm_select
        from .model_binding import bind_encoder

        self.encoder_binding = bind_encoder(
            self.r.model, core.vllm_config.model_config.hf_config.model_type
        )
        visual = self.encoder_binding.raw
        lm = self.r.model.forward
        self.raw_visual = visual
        from .encoder_graph import EagerEncoder

        self.all_encoder_graph = EagerEncoder(visual)

        def vf(*a, **kw):
            if threading.current_thread().name.startswith("future-E"):
                z = self.z
                if not z.get("first_released", False):
                    z["ready_cuda"].record()
                    z["prepared_ns"] = time.monotonic_ns()
                    actual_prep = (z["prepared_ns"] - z["decision_start_ns"]) / 1e6
                    self.prep_model_ms = 0.7 * self.prep_model_ms + 0.3 * actual_prep
                    z["ready"].set()
                    emit(
                        "future_E_prepared",
                        transaction=z["id"],
                        request=z["req"].request_id,
                        image=z["i"],
                        group_images=[j for j, _ in z["items"]],
                    )
                    if not z["launch"].wait(30):
                        raise TimeoutError("Future E release missing")
                    if z.get("cancel_requested"):
                        from .prelaunch_cancel import PrefetchCancelled

                        raise PrefetchCancelled()
                    if z["paired"]:
                        z["barrier"].wait(30)
                    z["launch_host_ns"] = time.monotonic_ns()
                    z["start"].record()
                    z["first_released"] = True
                grouped = self.mode == "frontier_group_call"
                if grouped:
                    grid = kw.get("grid_thw", a[1] if len(a) > 1 else None)
                    count = len(
                        grid
                    )  # Qwen may pass a tensor; GLM's DP vision wrapper passes a list.
                    rows = z["image_rows"][
                        z["visual_cursor"] : z["visual_cursor"] + count
                    ]
                    assert len(rows) == count
                    z["visual_cursor"] += count
                else:
                    rows = [z["current_row"]]
                for row in rows:
                    emit(
                        "frontier_image_visual_entry",
                        transaction=row["id"],
                        group=z["id"],
                        request=z["req"].request_id,
                        image=row["i"],
                        group_paired=z["paired"],
                        boundary="member of shared visual batch"
                        if grouped
                        else "single-image visual call",
                    )
                    if z["paired"]:
                        emit(
                            "future_E_launched",
                            transaction=row["id"],
                            request=z["req"].request_id,
                            image=row["i"],
                            D=z.get("launch_D", {}),
                            computed=z["req"].num_computed_tokens,
                            group=z["id"],
                            boundary="shared_visual_batch_entry"
                            if grouped
                            else "actual_visual_entry_not_proof_of_full_GPU_overlap",
                        )
                    row["start"].record()
            res = current()
            emit("E_submit", phase=self.phase, expected_sms=res["sms"], resource=res)
            native = (
                self.mode != "stock"
                and not threading.current_thread().name.startswith("future-E")
            )
            if native:
                grid = kw.get("grid_thw", a[1] if len(a) > 1 else None)
                n = len(grid) if grid is not None else len(self.native_keys)
                keys = self.native_keys[:n]
                self.native_keys = self.native_keys[n:]
                sizes = tuple(self.native_sizes[k] for k in keys)
                assert len(sizes) == n, "Native visual geometry/sample join"
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
            ans = self.all_encoder_graph.call(*a, **kw)
            if native:
                end.record()
                self.native_events.append((begin, end, sizes))
            return ans

        def lf(*a, **kw):
            z = self.z
            if self.phase == "D_joint" and z and z["paired"] and not z["D_entered"]:
                z["D_entered"] = True
                z["barrier"].wait(30)
            # Runs on main thread before language forward GPU work. Future input
            # preparation can overlap this batch; the helper's visual launch still
            # waits for the next explicit execution decision.
            if self.mode != "stock" and self.z is None:
                self.prepare()
            res = current()
            expected = (
                int(z["_glm_dep_D_sms"])
                if z and z.get("_glm_dep_profile") and self.phase == "D_joint"
                else int(z["_normal_D_sms"])
                if z and z.get("_normal_adaptive") and self.phase == "D_joint"
                else int(os.environ["U_PARALLEL_D_SMS"])
                if getattr(self, "_u_numerical", False)
                or (z and z.get("_u_parallel") and self.phase == "D_joint")
                else self.overlap_D_sms
                if self.phase == "D_joint"
                else 128
            )
            assert res["sms"] == expected, (res, expected)
            self.lm_entry_ns = time.monotonic_ns()
            emit(
                "LM_submit",
                phase=self.phase,
                members=self.members,
                expected_sms=expected,
                resource=res,
            )
            return lm(*a, **kw)

        self.encoder_binding.set_forward(vf)
        self.r.model.forward = lf
        gather = self.r._gather_mm_embeddings

        def consume(out, shift_computed_tokens=0):
            items = []
            for rid, q in out.num_scheduled_tokens.items():
                r = self.r.requests[rid]
                c = r.num_computed_tokens + shift_computed_tokens
                for f in r.mm_features:
                    if (
                        f.identifier in self.completed
                        and f.mm_position.offset < c + q
                        and f.mm_position.offset + f.mm_position.length > c
                    ):
                        assert self.completed[f.identifier] == id(
                            self.r.encoder_cache[f.identifier]
                        )
                        items.append(dict(request=rid, hash=f.identifier))
            ans = gather(out, shift_computed_tokens)
            if items:
                emit("future_E_consumed", items=items)
            return ans

        self.r._gather_mm_embeddings = consume
        update = self.r._update_states

        def states(out):
            for key in out.free_encoder_mm_hashes:
                self.completed.pop(key, None)
            for rid, indices in out.scheduled_encoder_inputs.items():
                req = self.s.requests.get(rid)
                if req:
                    for i in indices:
                        self.completed.pop(req.mm_features[i].identifier, None)
            return update(out)

        self.r._update_states = states
        free = self.s.encoder_cache_manager.free

        def owner_free(req):
            pins = [
                key
                for key, (r, i, pin) in self.pins.items()
                if r.request_id == req.request_id
            ]
            if pins:
                emit("future_E_owner_unref", request=req.request_id, pinned_hashes=pins)
            return free(req)

        self.s.encoder_cache_manager.free = owner_free
        commit = self.s._update_after_schedule

        def observe_commit(out):
            if self.mode != "stock":
                self.members = dict(out.num_scheduled_tokens)
                p, r, d = self.packet_kinds(self.members, post_schedule=False)
                pp = set(p) | set(r)
                self.selected.update(pp)
                self.observed_P = pp
                self.observed_pure = (
                    bool(self.members) and not pp and not out.scheduled_encoder_inputs
                )
                self.observed_D_key = (
                    self.D_key(self.members) if self.observed_pure else None
                )
            emit(
                "scheduler_commit",
                members=out.num_scheduled_tokens,
                computed={
                    rid: self.s.requests[rid].num_computed_tokens
                    for rid in out.num_scheduled_tokens
                },
                encoder_inputs=out.scheduled_encoder_inputs,
                preempted=list(out.preempted_req_ids or []),
            )
            return commit(out)

        self.s._update_after_schedule = observe_commit
        c = core.vllm_config
        emit(
            "loaded",
            overlap_partition=os.environ.get("ECHO_OVERLAP_PARTITION", "d16_e112"),
            overlap_D_sms=self.overlap_D_sms,
            overlap_E_sms=self.overlap_E_sms,
            all_encoder_graph=self.all_encoder_graph.enabled,
            encoder_budget=self.s.max_num_encoder_input_tokens,
            encoder_cache_slots=self.s.encoder_cache_manager.num_free_slots,
            request_lookahead=self.request_lookahead,
            torch_threads=torch.get_num_threads(),
            torch_interop_threads=torch.get_num_interop_threads(),
            omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
            mkl_num_threads=os.environ.get("MKL_NUM_THREADS"),
            executor=type(core.model_executor).__name__,
            runtime=__file__,
            worker_pid=os.getpid(),
            scheduler_pid=os.getpid(),
            resources=self.resources.manifest,
            blocks=c.cache_config.num_gpu_blocks,
            budget=self.s.max_num_scheduled_tokens,
            maxseq=self.s.max_num_running_reqs,
            visibility=os.environ.get("CUDA_VISIBLE_DEVICES"),
            global_encode_env=os.environ.get(
                "ECHO_ASYNC_PREFILL_GLOBAL_ENCODE_MAX_INFLIGHT"
            ),
            no_future_helper=False,
            mps_pipe=os.environ["CUDA_MPS_PIPE_DIRECTORY"],
        )

    def is_d(self, r):
        return r.num_computed_tokens >= max(r.num_prompt_tokens, r.num_tokens - 1)

    def is_output_recompute(self, r):
        return r.num_prompt_tokens <= r.num_computed_tokens < r.num_tokens - 1

    def packet_kinds(self, members, *, post_schedule):
        P = {}
        R = {}
        D = {}
        for rid, q in members.items():
            r = self.s.requests[rid]
            c = r.num_computed_tokens - (q if post_schedule else 0)
            if c < r.num_prompt_tokens:
                P[rid] = q
            elif q == 1 and c >= max(r.num_prompt_tokens, r.num_tokens - 1):
                D[rid] = q
            else:
                R[rid] = q
        return P, R, D

    def prepare_reason(self, reason):
        self.prepare_reasons[reason] = self.prepare_reasons.get(reason, 0) + 1

    def prepare(self):
        import torch

        if self.z:
            return
        if not any(
            self.is_d(r) and r.num_tokens_with_spec > r.num_computed_tokens
            for r in self.s.running
        ):
            self.prepare_reason("noD")
            return
        manager = self.s.encoder_cache_manager
        # Native order, earliest unencoded future image; one pending image bounds lookahead.
        candidates = capacity_candidates(self)
        for queue_index, r in enumerate(candidates):
            emit(
                "buffer_candidate",
                request=r.request_id,
                candidate_frontier_index=queue_index,
                reason="considered",
            )
            # Multiple producer owners are constrained by full storage bytes and native refs, not owner count.
            if self.is_d(r):
                continue
            c = r.num_computed_tokens
            from .lookahead import consumption_group

            virtual_start, end, items = consumption_group(
                r,
                manager.cached,
                self.s.max_num_scheduled_tokens,
                self.request_lookahead,
            )
            items = items[
                :1
            ]  # Explicit current helper=1 contract, independent of owner count.
            if not items:
                self.prepare_reason("noFutureGroup")
                continue
            assert len({f.identifier for _, f in items}) == len(items), (
                "Unique frozen D8 image hashes required"
            )
            sizes = [r.get_num_encoder_embeds(i) for i, _ in items]
            admission = self._buffer_ledger.allow(r, items)
            if not admission["allow"]:
                emit(
                    "buffer_candidate",
                    request=r.request_id,
                    candidate_frontier_index=queue_index,
                    reason=admission["reason"],
                    usage=admission["usage"],
                )
                self.prepare_reason("buffer_" + admission["reason"])
                return
            # Reserve the complete next-consumption group plus native one-image headroom.
            if manager.num_freeable_slots < sum(sizes) + max(sizes):
                gap = None
                plan_event = "native_gap_cache_plan"
                if os.environ.get("ECHO_NATIVE_GAP_HEADROOM", "0") == "1":
                    from .native_gap import can_share_single_head_group

                    gap = can_share_single_head_group(
                        self.s, r, items, self.is_d, manager.num_freeable_slots
                    )
                    if gap is not None:
                        gap = dict(gap, proof_kind="native_blocked_prediction")
                if (
                    gap is None
                    and os.environ.get("ECHO_HEAD_OWNED_HANDOFF", "0") == "1"
                ):
                    from .head_owned_handoff import head_owned_loan

                    gap = head_owned_loan(self, r, items, manager.num_freeable_slots)
                    plan_event = "head_owned_handoff_plan"
                if gap is None:
                    self.prepare_reason("cache_headroom")
                    return
                emit(
                    plan_event,
                    **gap,
                    group_slots=sum(sizes),
                    spare_image_slots_waived=max(sizes),
                    encoder_freeable_slots=manager.num_freeable_slots,
                )

            image_rows = []
            for (i, f), n in zip(items, sizes):
                if not manager.can_allocate(
                    r, i, self.s.max_num_encoder_input_tokens, 0
                ):
                    raise RuntimeError(
                        "Frontier group allocation disagrees with freeable headroom"
                    )
                preexisting = f.identifier in manager.cached
                manager.allocate(r, i)
                self.seq += 1
                pin = SimpleNamespace(
                    request_id=f"future-producer:{os.getpid()}:{self.seq}",
                    mm_features=r.mm_features,
                    get_num_encoder_embeds=r.get_num_encoder_embeds,
                )
                manager.cached[f.identifier].add(pin.request_id)
                if os.environ.get("ECHO_COHERENT_VISUAL_ADMISSION", "0") == "1":
                    self.s._echo_coherent_producer_pins[pin.request_id] = (
                        f.identifier,
                        r.request_id,
                    )
                image_rows.append(
                    dict(
                        id=self.seq,
                        i=i,
                        feature=f,
                        pin=pin,
                        preexisting=preexisting,
                        embeds=n,
                        start=torch.cuda.Event(enable_timing=True),
                        end=torch.cuda.Event(enable_timing=True),
                    )
                )
                emit(
                    "future_E_reserved",
                    transaction=self.seq,
                    request=r.request_id,
                    image=i,
                    computed=c,
                    previously_selected_P=r.request_id in self.selected,
                    waiting=r not in self.s.running,
                    language_blocks=self.s.kv_cache_manager.get_blocks(
                        r.request_id
                    ).get_block_ids(),
                    embeds=n,
                )
            emit(
                "buffer_candidate",
                request=r.request_id,
                candidate_frontier_index=queue_index,
                reason="selected",
                hashes=[f.identifier for _, f in items],
                usage=admission["usage"],
                proposed=admission["proposed"],
            )
            row = image_rows[0]
            i, f = items[0]
            self.z = z = dict(
                id=row["id"],
                req=r,
                i=i,
                feature=f,
                pin=row["pin"],
                items=items,
                image_rows=image_rows,
                ready=threading.Event(),
                launch=threading.Event(),
                ready_cuda=torch.cuda.Event(),
                end=torch.cuda.Event(enable_timing=True),
                start=torch.cuda.Event(enable_timing=True),
                paired=False,
                D_entered=False,
                barrier=threading.Barrier(2),
                reserved_computed=c,
                decision_start_ns=time.monotonic_ns(),
                deferred_D=0,
                sizes=tuple(sizes),
            )
            z["E_prediction_ms"] = self.predict_E(z)
            from vllm.config import set_current_vllm_config

            z["scope"] = set_current_vllm_config(self.core.vllm_config)
            z["scope"].__enter__()
            z["registered"] = torch.cuda.Event()
            z["registered"].record(self.main)
            emit(
                "frontier_group_reserved",
                transaction=z["id"],
                request=r.request_id,
                computed=c,
                end=end,
                images=[i for i, _ in items],
                transaction_ids=[v["id"] for v in image_rows],
                request_lookahead=self.request_lookahead,
                virtual_start=virtual_start,
                real_computed=c,
                image_offsets=[f.mm_position.offset for _, f in items],
                beyond_real_budget=[
                    i
                    for i, f in items
                    if f.mm_position.offset >= c + self.s.max_num_scheduled_tokens
                ],
            )
            z["future"] = self.pool.submit(self.encode, z)
            return

    def encode(self, z):
        import torch
        from vllm.forward_context import set_forward_context

        torch.cuda.set_device(self.r.device)
        try:
            with (
                torch.inference_mode(),
                self.resources.activate(self.overlap_mode, "E"),
            ):
                torch.cuda.current_stream().wait_event(z["registered"])
                if self.mode == "frontier_group_call":
                    z["visual_cursor"] = 0
                    packet = SimpleNamespace(
                        future_features=(z["req"], z["items"]),
                        scheduled_encoder_inputs={
                            z["req"].request_id: [i for i, f in z["items"]]
                        },
                        num_scheduled_tokens={},
                    )
                    with set_forward_context(None, self.core.vllm_config):
                        self.r._execute_mm_encoder(packet)
                    assert z["visual_cursor"] == len(z["image_rows"])
                    for row in z["image_rows"]:
                        row["end"].record()
                else:
                    for row in z["image_rows"]:
                        i, f = row["i"], row["feature"]
                        packet = SimpleNamespace(
                            future_feature=(z["req"], i, f),
                            scheduled_encoder_inputs={z["req"].request_id: [i]},
                            num_scheduled_tokens={},
                        )
                        z["current_row"] = row
                        with set_forward_context(None, self.core.vllm_config):
                            self.r._execute_mm_encoder(packet)
                        row["end"].record()
                z["end"].record()
        except BaseException as exc:
            from .prelaunch_cancel import PrefetchCancelled

            if isinstance(exc, PrefetchCancelled):
                z["cancelled"] = True
                return
            z["barrier"].abort()
            raise

    def cancel_prelaunch(self, z, reason):
        # Only the main scheduler thread controls launch/cancel, so check/set is serialized.
        assert not z["launch"].is_set() and self.z is z
        z["cancel_requested"] = True
        z["launch"].set()
        z["future"].result(timeout=60)
        assert z.get("cancelled") and not z.get("first_released")
        z[
            "ready_cuda"
        ].synchronize()  # complete producer preparation before releasing refs
        from .prelaunch_cancel import rollback_unmaterialized

        rollback_unmaterialized(
            self.s.encoder_cache_manager,
            self.r.encoder_cache,
            z["image_rows"],
            z["req"].request_id,
        )
        for row in z["image_rows"]:
            if os.environ.get("ECHO_COHERENT_VISUAL_ADMISSION", "0") == "1":
                self.s._echo_coherent_producer_pins.pop(row["pin"].request_id, None)
        z["scope"].__exit__(None, None, None)
        self.z = None
        emit(
            "future_E_cancelled_prelaunch",
            transaction=z["id"],
            reason=reason,
            request=z["req"].request_id,
            hashes=[row["feature"].identifier for row in z["image_rows"]],
            images=len(z["items"]),
            actual_encoding=False,
        )

    def finish(self, force=False):
        z = self.z
        if not z:
            return
        if not z["launch"].is_set():
            if not force:
                return
            z["paired"] = False
            z["launch"].set()
            emit(
                "future_E_solo",
                transaction=z["id"],
                reason="native_P_requires_pending_embedding_or_shutdown",
                group_images=len(z["items"]),
            )
        if not force and (not z["future"].done() or not z["end"].query()):
            return
        z["future"].result(timeout=60)
        z["end"].synchronize()
        self.main.wait_event(z["end"])
        key = z["feature"].identifier
        actual_E = z["start"].elapsed_time(z["end"])
        cost_fields = self.observe_E(z, actual_E)
        emit(
            "frontier_cost_observed",
            transaction=z["id"],
            sizes=z["sizes"],
            paired=z["paired"],
            predicted_joint_ms=z["E_prediction_ms"],
            actual_group_ms=actual_E,
            **cost_fields,
            signed_error_ms=actual_E - z["E_prediction_ms"] if z["paired"] else None,
            boundary="CUDA group span; joint prediction scored only for actual paired plan",
        )
        for row in z["image_rows"]:
            key = row["feature"].identifier
            self.completed[key] = id(self.r.encoder_cache[key])
            emit(
                "future_E_completed",
                transaction=row["id"],
                request=z["req"].request_id,
                image=row["i"],
                hash=key,
                paired=z["paired"],
                E_forward_ms=None
                if self.mode == "frontier_group_call"
                else row["start"].elapsed_time(row["end"]),
                group=z["id"],
                timing_boundary="shared group cost only; no per-image attribution"
                if self.mode == "frontier_group_call"
                else "single-image CUDA span",
            )
            self.pins[key] = (z["req"], row["i"], row["pin"])
        z["scope"].__exit__(None, None, None)
        self.z = None
        self.native_due = True

    def observe_E(self, z, actual_E):
        k = (z["sizes"], bool(z["paired"]))
        self.E_model[k] = (
            actual_E
            if k not in self.E_model
            else 0.7 * self.E_model[k] + 0.3 * actual_E
        )
        return {}

    def release_consumed(self):
        for key, (req, i, pin) in list(self.pins.items()):
            f = req.mm_features[i].mm_position
            current = self.s.requests.get(req.request_id)
            if current is None or current.num_computed_tokens >= f.offset + f.length:
                self.s.encoder_cache_manager.free_encoder_input(pin, i)
                if os.environ.get("ECHO_COHERENT_VISUAL_ADMISSION", "0") == "1":
                    self.s._echo_coherent_producer_pins.pop(pin.request_id, None)
                emit(
                    "future_E_pin_released",
                    request=req.request_id,
                    image=i,
                    hash=key,
                    canceled=current is None,
                )
                del self.pins[key]

    @contextmanager
    def demand_window(self):
        # Filter BEFORE native schedule commits anything: no split/rollback of an
        # already committed PD plan. Preserve P KV and native queue ordering.
        from vllm.v1.core.sched.request_queue import create_request_queue

        s = self.s
        running, waiting, skipped = s.running, s.waiting, s.skipped_waiting
        assert not any(self.is_output_recompute(r) for r in running), (
            "Output recompute must retain native service"
        )
        s.running = [r for r in running if self.is_d(r)]
        s.waiting = create_request_queue(s.policy)
        s.skipped_waiting = create_request_queue(s.policy)
        try:
            yield
        finally:
            retained = {r.request_id for r in s.running}
            moved = {r.request_id for r in list(s.waiting) + list(s.skipped_waiting)}
            s.running = [
                r
                for r in running
                if r.request_id in s.requests
                and (r.request_id in retained or not self.is_d(r))
                and r.request_id not in moved
            ]
            waiting.prepend_requests(s.waiting)
            skipped.prepend_requests(s.skipped_waiting)
            s.waiting, s.skipped_waiting = waiting, skipped

    def ready_prefix_P(self):
        # Current executable prefix, not whole-request visual readiness. Pending
        # producer reservations are logical cache hits but not usable embeddings.
        ready = []
        pending = {f.identifier for _, f in self.z["items"]} if self.z else set()
        for r in self.s.running:
            if self.is_d(r):
                continue
            c = r.num_computed_tokens
            if r.num_tokens_with_spec <= c:
                continue
            blocked = False
            for f in r.mm_features:
                pos = f.mm_position
                if (
                    pos.offset < c + self.s.max_num_scheduled_tokens
                    and c < pos.offset + pos.length
                ):
                    blocked = (
                        f.identifier in pending
                        or f.identifier not in self.s.encoder_cache_manager.cached
                    )
                    if blocked:
                        break
            if not blocked:
                ready.append(r.request_id)
        return ready

    def collect_native_cost(self):
        pending = []
        for begin, end, sizes in self.native_events:
            if end.query():
                actual = begin.elapsed_time(end)
                prior = self.native_model.get(sizes)
                self.native_model[sizes] = (
                    actual if prior is None else 0.7 * prior + 0.3 * actual
                )
                emit(
                    "native_cost_observed",
                    sizes=sizes,
                    actual_ms=actual,
                    predicted_ms=prior,
                    boundary="native128 visual CUDA span incl launch gaps, no explicit sync",
                )
            else:
                pending.append((begin, end, sizes))
        self.native_events = pending

    def predict_E(self, z, paired=True):
        key = (z["sizes"], bool(paired))
        # Embedding work distinguishes a large C0 image from a small D8 image.
        # These are startup priors, not a cross-model universal law.
        prior = (0.046 if paired else 0.032) * sum(z["sizes"]) + 2.0 * max(
            0, len(z["sizes"]) - 1
        )
        return self.E_model.get(key, prior)

    def D_key(self, ids):
        reqs = [self.s.requests[rid] for rid in ids if rid in self.s.requests]
        context = sum(r.num_computed_tokens for r in reqs) / max(1, len(reqs))
        return (len(reqs), int(context) // 1024)

    def borrow_D(self):
        z = self.z
        if not z or self.native_due:
            return False
        if any(self.is_output_recompute(r) for r in self.s.running):
            return False
        ready_P = self.ready_prefix_P()
        if ready_P:
            emit(
                "demand_P_protected",
                transaction=z["id"],
                ready_P=ready_P,
                request=z["req"].request_id,
                reason="native_budget_prefix_ready",
            )
            return False
        ds = [
            r
            for r in self.s.running
            if self.is_d(r) and r.num_tokens_with_spec > r.num_computed_tokens
        ]
        if not ds:
            return False
        ids = [r.request_id for r in ds]
        key = self.D_key(ids)
        full = self.D_full.get(key, 27.0)
        joint = self.D_joint.get(key, 42.0)
        E = self.predict_E(z)
        alternative = select_solo(self, z, planning_k0)
        solo = alternative["ms"]
        if solo is None:
            emit(
                "inflight_cost_unknown",
                transaction=z["id"],
                sizes=z["sizes"],
                borrow=False,
                source=alternative["source"],
            )
            return False
        elapsed = (
            (time.monotonic_ns() - z["launch_host_ns"]) / 1e6
            if z.get("launch_host_ns")
            else 0.0
        )
        fraction = max(0.0, min(1.0, 1.0 - elapsed / max(E, 1e-3)))
        remaining = E * fraction
        remaining_solo = solo * fraction
        # A multi-image group can amortize E slowdown across several D steps.
        # Only commit ONE step; future decode availability is rechecked each round.
        K = sorted(
            {
                0,
                max(1, math.floor(remaining / max(joint, 1e-3))),
                max(1, math.ceil(remaining / max(joint, 1e-3))),
            }
        )
        waiting_count = len(self.s.waiting) + sum(
            not self.is_d(r) for r in self.s.running
        )
        weight = max(1, waiting_count)
        candidates = []
        for k in K:
            finish = remaining_solo if k == 0 else max(remaining, k * joint)
            gain = 0.0 if k == 0 else remaining_solo + k * full - finish
            delay = max(0.0, finish - remaining_solo)
            score = weight * gain - delay
            candidates.append(
                dict(
                    D_steps=k,
                    finish_ms=finish,
                    net_service_gain_ms=gain,
                    P_delay_ms=delay,
                    queue_score=score,
                )
            )
        choice = max(
            candidates,
            key=lambda c: (c["queue_score"], -c["P_delay_ms"], -c["D_steps"]),
        )
        allow = (
            choice["D_steps"] > 0
            and choice["net_service_gain_ms"] > 0
            and choice["queue_score"] > 0
        )
        emit(
            "cost_plan_decision",
            transaction=z["id"],
            request=z["req"].request_id,
            E_joint_ms=E,
            E_solo_ms=solo,
            E_remaining_ms=remaining,
            E_solo_remaining_ms=remaining_solo,
            D_full_ms=full,
            D_joint_ms=joint,
            waiting_P_count=waiting_count,
            candidates=candidates,
            choice=choice,
            borrow=allow,
            D_key=key,
            enable_inflight_cost=self._enable_inflight_cost,
            k0_source=alternative["source"],
            k0_reason=alternative["reason"],
            U_model=alternative["U_model"],
            E96_noD_model=alternative["E96_model"],
            k0_prefix=alternative["prefix"],
            progress_scope="original host elapsed divided by predicted joint duration; not observed GPU progress",
            prepared=z["ready"].is_set(),
            launched=z["launch"].is_set(),
            boundary="rolling finite-horizon queue-weighted service proxy; future D and packing uncertain; no global optimality or TPOT guarantee",
        )
        if allow:
            z["deferred_D"] += 1
            emit(
                "demand_window_decision",
                transaction=z["id"],
                request=z["req"].request_id,
                image=z["i"],
                decode_requests=ids,
                reason="predicted_net_service_and_P_delay",
                target_computed=z["req"].num_computed_tokens,
                target_offset=z["feature"].mm_position.offset,
                ready_P=ready_P,
            )
        return allow

    def flush_planner_stats(self):
        if not self.s.has_requests() and self.prepare_reasons:
            emit(
                "prepare_reason_summary",
                request_lookahead=self.request_lookahead,
                counts=self.prepare_reasons,
            )
            self.prepare_reasons = {}
        if not self.s.has_requests() and (self.fast_steps or self.cache_hits):
            emit(
                "planner_phase_summary",
                fast_native_steps=self.fast_steps,
                negative_cache_hits=self.cache_hits,
                D_native_error_stats={str(k): v for k, v in self.fast_D_stats.items()},
                boundary="online selected native service observations, not heldout",
            )
            self.fast_steps = 0
            self.cache_hits = 0
            self.fast_D_stats = {}

    def native_fast_step(self):
        self.observed_P = set()
        self.observed_pure = False
        self.observed_D_key = None
        self.lm_entry_ns = 0
        self.members = {}
        self.phase = "native"
        result = self.native_step()
        self.fast_steps += 1
        if self.observed_P:
            self.native_due = False
        if self.observed_pure and self.lm_entry_ns:
            key = self.observed_D_key
            actual = (time.monotonic_ns() - self.lm_entry_ns) / 1e6
            pred = self.D_full.get(key, 27.0)
            error = actual - pred
            self.D_full[key] = (
                actual if key not in self.D_full else 0.7 * pred + 0.3 * actual
            )
            v = self.fast_D_stats.setdefault(
                key,
                dict(n=0, sum_error_ms=0.0, sum_abs_error_ms=0.0, max_abs_error_ms=0.0),
            )
            v["n"] += 1
            v["sum_error_ms"] += error
            v["sum_abs_error_ms"] += abs(error)
            v["max_abs_error_ms"] = max(v["max_abs_error_ms"], abs(error))
        self.collect_native_cost()
        self.release_consumed()
        self.prepare()
        if not self.s.has_requests():
            self.finish(force=True)
            self.release_consumed()
        self.flush_planner_stats()
        return result

    def step(self):
        import torch

        if self.mode == "stock":
            self.phase = "native"
            result = self.native_step()
            return result
        self.collect_native_cost()
        self.finish()
        self.release_consumed()
        self.prepare()
        self._u_parallel_proposal = None
        if self.z is None:
            return self.native_fast_step()
        borrowed = choose(self, self.borrow_D())
        with self.demand_window() if borrowed else nullcontext():
            out = self.s.schedule()
        if not borrowed:
            self.native_due = False
        self.members = dict(out.num_scheduled_tokens)
        P, R, D = self.packet_kinds(self.members, post_schedule=True)
        emit("native_plan", P=P, R=R, D=D, encoder_inputs=out.scheduled_encoder_inputs)
        # Both prompt and output re-prefill are native full-SM protected service.
        P = {**P, **R}
        z = self.z
        pure = bool(D) and not P and not out.scheduled_encoder_inputs
        if pure:
            assert all(q == 1 for q in D.values())
        if z and P and z["launch"].is_set():
            dispatch = getattr(self, "layer_dispatch", None)
            if dispatch is not None and not dispatch.packet_needs_embedding(z, P):
                # The already scheduled native P/R is independent of this producer.
                # Drain only the current segment, retaining its unpublished checkpoint.
                dispatch.park_for_P(z, P)
            else:
                self.finish(force=True)
                z = None
        # Native scheduler may hit the logically reserved cache. Never expose unready tensors.
        if z:
            keys = {f.identifier for _, f in z["items"]}
            needs = any(
                f.identifier in keys
                and f.mm_position.offset < self.s.requests[rid].num_computed_tokens
                and f.mm_position.offset + f.mm_position.length
                > self.s.requests[rid].num_computed_tokens - q
                for rid, q in P.items()
                for f in self.s.requests[rid].mm_features
            )
            if needs:
                mark_if_needed(self, z, P)
                self.finish(force=True)
                z = None
        if z and z["req"].request_id not in self.s.requests:
            self.finish(force=True)
            z = None
        paired = False
        if z and pure and not z["launch"].is_set() and not z["ready"].is_set():
            full = self.D_full.get(self.D_key(D), 27.0)
            age = (time.monotonic_ns() - z["decision_start_ns"]) / 1e6
            hold = min(0.2 * full, max(0.0, 1.5 * self.prep_model_ms - age))
            t = time.monotonic_ns()
            if hold > 0:
                z["ready"].wait(hold / 1000)
            emit(
                "input_ready_coformation",
                transaction=z["id"],
                predicted_prep_ms=self.prep_model_ms,
                hold_budget_ms=hold,
                actual_host_wait_ms=(time.monotonic_ns() - t) / 1e6,
                ready=z["ready"].is_set(),
            )
        if z and pure and z["ready"].is_set() and not z["launch"].is_set():
            z["ready_cuda"].synchronize()
        if z and pure:
            if z["launch"].is_set():
                paired = True
            elif z["ready"].is_set() and z["ready_cuda"].query():
                if getattr(self, "_u_parallel_proposal", None):
                    commit_launch(self, z, D)
                    paired = True
                else:
                    z["paired"] = True
                    z["launch_D"] = dict(D)
                    z["launch"].set()
                    paired = True
                z["launch_D"] = dict(D)
                emit(
                    "frontier_group_released",
                    transaction=z["id"],
                    request=z["req"].request_id,
                    images=[i for i, _ in z["items"]],
                    D=D,
                )
        Dkey = self.D_key(D) if pure else None
        self.phase = "D_joint" if paired else "native"
        if (
            paired
            and not z.get("_u_parallel")
            and getattr(self, "layer_dispatch", None) is not None
        ):
            self.layer_dispatch.offer(z)
        self.selected.update(P)
        with (
            self.resources.activate(
                ("J" if z and z.get("_u_parallel") else self.overlap_mode), "D"
            )
            if paired
            else nullcontext()
        ):
            output = self.core.model_executor.execute_model(
                out, non_block=True
            ).result()
            if output is None:
                output = self.core.model_executor.sample_tokens(
                    self.s.get_grammar_bitmask(out)
                )
            done = torch.cuda.Event()
            done.record()
        self.main.wait_event(done)
        self.core._process_aborts_queue()
        result = self.s.update_from_output(out, output)
        emit("output_applied", phase=self.phase, members=self.members)
        if pure and self.lm_entry_ns:
            actual_D = (time.monotonic_ns() - self.lm_entry_ns) / 1e6
            model = (
                self._u_parallel_D_model
                if z and z.get("_u_parallel")
                else self.D_joint
                if paired
                else self.D_full
            )
            pred = model.get(Dkey, 42.0 if paired else 27.0)
            model[Dkey] = (
                actual_D if Dkey not in model else 0.7 * model[Dkey] + 0.3 * actual_D
            )
            emit(
                "D_cost_observed",
                D_key=Dkey,
                paired=paired,
                predicted_ms=pred,
                actual_ms=actual_D,
                signed_error_ms=actual_D - pred,
                boundary="LM host entry to output update, not GPU-only",
            )
        if P:
            if self.native_due:
                emit(
                    "P_service_protection_satisfied",
                    requests=list(P),
                    boundary="successful_batch_containing_scheduled_P_update_invoked; no_cancel_fixed_flow",
                )
            self.native_due = False
        self.collect_native_cost()
        self.finish()
        self.release_consumed()
        self.prepare()
        if not self.s.has_requests():
            self.finish(force=True)
            self.release_consumed()
        self.flush_planner_stats()
        return result, bool(out.total_num_scheduled_tokens)


def patch(module):
    cls = module.EngineCore
    old = cls.__init__

    def init(self, *a, **kw):
        old(self, *a, **kw)
        self._demand_ed = DemandED(self)
        self.step_fn = self._demand_ed.step

    cls.__init__ = init


class Loader(importlib.abc.Loader):
    def __init__(self, base):
        self.base = base

    def create_module(self, spec):
        return (
            self.base.create_module(spec)
            if hasattr(self.base, "create_module")
            else None
        )

    def exec_module(self, module):
        self.base.exec_module(module)
        if module.__name__ == "vllm.forward_context":
            from . import thread_context

            thread_context.patch(module)
        else:
            patch(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name not in ("vllm.v1.engine.core", "vllm.forward_context"):
            return
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec:
            spec.loader = Loader(spec.loader)
        return spec

    def install(self):
        pass


def install():
    sys.meta_path.insert(0, Finder())
