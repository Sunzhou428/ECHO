"""Measure work on completed requests, excluding warm-up."""

from echo_method.weight import WorkRatio

work = WorkRatio()


def attach(de):
    from vllm.v1.core.sched.scheduler import Scheduler
    from selection import COUNTS

    active = False
    original = Scheduler._free_request

    def free(scheduler, request, *args, **kwargs):
        if (
            scheduler is de.s
            and active
            and not getattr(request, "_echo_counted", False)
            and request.status.name
            in ("FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED", "FINISHED_REPETITION")
            and request.num_output_tokens > 0
        ):
            tokens = sum(
                request.get_num_encoder_embeds(i)
                for i in range(len(request.mm_features))
            )
            work.observe(tokens, request.num_output_tokens)
            request._echo_counted = True
        return original(scheduler, request, *args, **kwargs)

    Scheduler._free_request = free

    def begin():
        nonlocal active
        if de.s.has_requests() or de.z is not None or not de._fallback_warm_passed:
            raise RuntimeError("Warm-up did not complete")
        work.reset()
        COUNTS.clear()
        active = True

    def finish():
        result = de.core.u_parallel_finalize()
        if result["pending"] or result["live"] or result["pins"]:
            raise RuntimeError("Outstanding requests or encoder reservations")
        normal = result["glm_normal_dynamic"]
        dependent = result["glm_dependency_surface"]
        return dict(
            completed=work.n,
            weight=work.w,
            predictions=COUNTS["joint_predictions"],
            normal=normal["actual_normal_E_calls"],
            dependent=dependent["actual_E_calls"],
        )

    de.core.echo_begin = begin
    de.core.echo_finish = finish
