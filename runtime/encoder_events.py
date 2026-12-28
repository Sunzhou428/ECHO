"""Record existing observed CUDA-event E scalars; no new event/query/sync."""

import os
import json
from pathlib import Path


def apply(de):
    formal = [False]
    seen = set()
    path = Path(os.environ["ECHO_OUTPUT"]) / "E_EVENT_SCALARS.jsonl"

    def record(z, visual, handoff, source):
        if not formal[0] or not z:
            return
        key = (z["id"], z["req"].request_id)
        if key in seen:
            return
        seen.add(key)
        row = dict(
            profile=z.get("_glm_dep_profile", z.get("_normal_selection", "original")),
            E_connector_tokens=sum(z["sizes"]),
            visual_GPU_event_ms=float(visual),
            source=source,
        )
        with path.open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    old = de.observe_E

    def observe(z, cost):
        r = old(z, cost)
        if not z.get("fullsm_fallback"):
            record(z, cost, None, "original_observe_E")
        return r

    de.observe_E = observe
    oldupdate = de._u_cost_model.update

    def update(sizes, visual, handoff, source):
        z = getattr(de, "_glm_dep_observation_z", None) or de.z
        r = oldupdate(sizes, visual, handoff, source)
        if source == "actual_P_dependency_fallback":
            record(z, visual, handoff, source)
        return r

    de._u_cost_model.update = update
    begin = de.core.echo_begin

    def start(*a, **kw):
        r = begin(*a, **kw)
        formal[0] = True
        return r

    de.core.echo_begin = start
