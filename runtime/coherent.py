"""One native-schedule head hold per already-admitted transaction.

No recompile, allocator call, extra schedule or E launch. Not free service:
records withheld head/unused token budget for explicit latency accounting.
"""

from types import SimpleNamespace


def install(de, *, emit, queue_factory=None):
    if getattr(de, "_bounded_coherent_head_admission", False):
        raise RuntimeError("Already installed")
    s = de.s
    old = s.schedule

    def factory():
        if queue_factory is not None:
            return queue_factory()
        from vllm.v1.core.sched.request_queue import create_request_queue

        return create_request_queue(s.policy)

    def state(z):
        if not z:
            return None
        req = z["req"]
        return dict(
            transaction=z["id"],
            request=req.request_id,
            computed=req.num_computed_tokens,
            ready=z["ready"].is_set(),
            launched=z["launch"].is_set(),
            hold_used=bool(z.get("_bounded_head_hold_used")),
            cancelled=bool(z.get("cancel_requested")),
            registered=s.requests.get(req.request_id) is req,
        )

    def eligible(z):
        if not z:
            return False, "no_transaction"
        r = z["req"]
        if z.get("_bounded_head_hold_used"):
            return False, "already_used"
        if z.get("cancel_requested") or z.get("cancelled"):
            return False, "cancelled"
        if getattr(de, "native_due", False):
            return False, "native_due_protected"
        if s.requests.get(r.request_id) is not r:
            return False, "owner_not_live"
        if next(iter(s.waiting), None) is not r:
            return False, "not_fifo_waiting_head"
        if r.num_computed_tokens != 0 or r.request_id in de.selected:
            return False, "already_selected_or_progressed"
        if z["launch"].is_set():
            return False, "already_launched"
        if not z["ready"].is_set():
            return False, "inputs_not_ready"
        if not z.get("ready_cuda") or not z["ready_cuda"].query():
            return False, "inputs_cuda_not_ready"
        if any(de.is_output_recompute(r) for r in s.running):
            return False, "output_recompute_protected"
        ready = set(de.ready_prefix_P())
        oldP = [
            r
            for r in s.running
            if r.request_id in ready and r.num_computed_tokens < r.num_prompt_tokens
        ]
        if not oldP:
            return False, "no_other_ready_running_P"
        return True, oldP

    def schedule(*a, **kw):
        z = de.z
        allow, reason = eligible(z)
        if not allow:
            out = old(*a, **kw)
            if (
                z
                and z.get("_bounded_head_hold_used")
                and not z.get("_bounded_head_followup_logged")
            ):
                z["_bounded_head_followup_logged"] = True
                emit(
                    "bounded_coherent_head_followup",
                    **state(z),
                    reason=reason,
                    own_scheduled_tokens=out.num_scheduled_tokens.get(
                        z["req"].request_id, 0
                    ),
                    members=dict(out.num_scheduled_tokens),
                    boundary="next native packet only; existing native/encoder receipts identify later U/launch/firstP",
                )
            return out
        oldP = reason
        before = state(z)
        oldPstate = [
            dict(
                request=x.request_id,
                computed=x.num_computed_tokens,
                prompt=x.num_prompt_tokens,
            )
            for x in oldP
        ]
        waiting, skipped = s.waiting, s.skipped_waiting
        temporary_waiting, temporary_skipped = factory(), factory()
        z["_bounded_head_hold_used"] = (
            True  # consume before original call, including exception
        )
        emit(
            "bounded_coherent_head_hold",
            **before,
            old_running_P=oldPstate,
            hidden_waiting_count=len(waiting),
            hidden_skipped_count=len(skipped),
            withheld_waiting=[x.request_id for x in waiting],
            withheld_skipped=[x.request_id for x in skipped],
            withheld_waiting_count=len(waiting),
            withheld_skipped_count=len(skipped),
            boundary="one schedule hides waiting only; running P/D not filtered; new head latency/unused budget charged",
        )
        s.waiting, s.skipped_waiting = temporary_waiting, temporary_skipped
        out = None
        error = None
        try:
            out = old(
                *a, **kw
            )  # original exactly once; native running/alloc/progress intact
            return out
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            # Native may prepend newly preempted running requests to its temporary queues.
            # Preserve that native order ahead of the original FIFO; never undo progress.
            new_waiting = list(s.waiting)
            new_skipped = list(s.skipped_waiting)
            waiting.prepend_requests(new_waiting)
            skipped.prepend_requests(new_skipped)
            s.waiting, s.skipped_waiting = waiting, skipped
            tokens = sum(out.num_scheduled_tokens.values()) if out is not None else None
            emit(
                "bounded_coherent_head_hold_result",
                **state(z),
                old_running_P=oldPstate,
                members=dict(out.num_scheduled_tokens) if out is not None else None,
                scheduled_tokens=tokens,
                unused_token_budget=max(0, s.max_num_scheduled_tokens - tokens)
                if tokens is not None
                else None,
                prepended_waiting=[x.request_id for x in new_waiting],
                prepended_skipped=[x.request_id for x in new_skipped],
                error=error,
            )

    s.schedule = schedule
    de._bounded_coherent_head_admission = True
    return SimpleNamespace(original_schedule=old, schedule=schedule)
