"""Infrastructure-only v16 adapter: retain policy, replace raw native decision seam.
No source-string patching or global Scheduler monkeypatch. Closure chain is rebuilt
once, preserving coherent/window/SLO wrappers; explicit observer uses precomputed.
"""

import inspect
import types
import time
import os
from .v17_native_plan import NativePlanEngine
from .v20_native_plan import Unsupported


def _cell(value):
    return (lambda: value).__closure__[0]


def attach(de):
    from vllm.v1.core.sched.scheduler import Scheduler

    engine = NativePlanEngine()
    s = de.s
    enabled = os.environ.get("V17_PLAN_COMMIT", "1") == "1"
    stats = dict(
        enabled=enabled,
        calls=0,
        plans=0,
        commits=0,
        fallbacks=0,
        plan_ms=0.0,
        commit_ms=0.0,
        native_ms=0.0,
        replacements=0,
    )
    if os.environ.get("ECHO_WAITING_PRESTEP") == "1":
        raise Unsupported("WAITING_PRESTEP_NOT_SUPPORTED")

    def observed(pre, out):
        de.members = dict(out.num_scheduled_tokens)
        P = set()
        for rid, n in de.members.items():
            r = s.requests[rid]
            c = pre[rid]
            if c < r.num_prompt_tokens or not (
                n == 1 and c >= max(r.num_prompt_tokens, r.num_tokens - 1)
            ):
                P.add(rid)
        de.selected.update(P)
        de.observed_P = P
        de.observed_pure = (
            bool(de.members) and not P and not out.scheduled_encoder_inputs
        )
        de.observed_D_key = (
            (len(de.members), int(sum(pre.values()) / max(1, len(pre))) // 1024)
            if de.observed_pure
            else None
        )
        de._fallback_emit(
            "scheduler_commit",
            members=de.members,
            computed=pre,
            encoder_inputs=out.scheduled_encoder_inputs,
            preempted=list(out.preempted_req_ids or []),
        )

    engine.on_committed = observed
    engine.install_lifecycle(s)

    def planned(self, *a, **kw):
        stats["calls"] += 1
        if not enabled or getattr(de, "_v17_fast_native", False):
            t = time.perf_counter_ns()
            out = Scheduler.schedule(self, *a, **kw)
            stats["native_ms"] += (time.perf_counter_ns() - t) / 1e6
            engine.invalidate(self)
            return out
        try:
            t = time.perf_counter_ns()
            p = engine.plan(self)
            stats["plans"] += 1
            stats["plan_ms"] += (time.perf_counter_ns() - t) / 1e6
            t = time.perf_counter_ns()
            out = engine.commit(p)
            stats["commit_ms"] += (time.perf_counter_ns() - t) / 1e6
            stats["commits"] += 1
            return out
        except Unsupported:
            stats["fallbacks"] += 1
            out = Scheduler.schedule(self, *a, **kw)
            engine.invalidate(self)
            return out

    replacement = types.MethodType(planned, s)
    memo = {}

    def graft(fn):
        if (
            inspect.ismethod(fn)
            and fn.__self__ is s
            and fn.__func__ is Scheduler.schedule
        ):
            stats["replacements"] += 1
            return replacement
        if inspect.ismethod(fn):
            return fn
        if not inspect.isfunction(fn) or fn.__closure__ is None:
            return fn
        if id(fn) in memo:
            return memo[id(fn)]
        memo[id(fn)] = fn
        values = []
        changed = False
        for cell in fn.__closure__:
            try:
                value = cell.cell_contents
            except ValueError:
                values.append(cell)
                continue
            new = graft(value)
            values.append(_cell(new) if new is not value else cell)
            changed |= new is not value
        if not changed:
            return fn
        ans = types.FunctionType(
            fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, tuple(values)
        )
        ans.__kwdefaults__ = fn.__kwdefaults__
        ans.__dict__.update(fn.__dict__)
        memo[id(fn)] = ans
        return ans

    original = s.schedule
    s.schedule = graft(original)
    if stats["replacements"] != 1:
        raise Unsupported(
            "NATIVE_SCHEDULE_SEAM_NOT_UNIQUE:" + str(stats["replacements"])
        )
    final = de.core.u_parallel_finalize

    def finalized():
        r = final()
        r["native_plan_infrastructure"] = dict(
            stats,
            decision_calls=engine.decision_calls,
            commit_calls=engine.commit_calls,
            replan_calls=engine.replan_calls,
            scope="Native decision seam only; outer dispatcher and policy metrics reported separately",
        )
        return r

    de.core.u_parallel_finalize = finalized
    de._v17_engine = engine
    de._v17_infrastructure_stats = stats
    return stats


def install():
    from engine import demand_ed as m

    old = m.DemandED.__init__

    def init(de, *a, **kw):
        old(de, *a, **kw)
        attach(de)

    m.DemandED.__init__ = init
