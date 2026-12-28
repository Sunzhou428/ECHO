"""Pure packet constraints/queue merge for waiting-E mixed protection."""


def constraints(observation, members):
    if (
        observation.get("E_running")
        or observation.get("owner_id") is not None
        or observation.get("running_P")
    ):
        return None
    # Recompute remains outside this narrowly approved correction.
    if observation.get("R") or not observation.get("has_E"):
        return None
    dep = set(observation.get("dependent_P", ()))
    independent = (set(observation.get("P", ())) - dep) & set(
        observation.get("ready_independent_P", ())
    )
    if not dep or not independent:
        return None
    keep = independent | set(observation.get("D", ()))
    return dict(
        independent=independent,
        dependent=dep,
        limits={rid: members[rid] for rid in members if rid in keep},
    )


def validate_packet(members, limits):
    if dict(members) != dict(limits):
        raise RuntimeError("MIXED_PROTECTION_NATIVE_RETENTION_OR_TOKEN_MISMATCH")


def merge_queues(oldrun, oldwait, oldskip, run, wait, skip, visible):
    """Keep hidden requests, original queue order, native transitions for selected."""
    visible = set(visible)
    rs, ws, ss = set(run), set(wait), set(skip)
    running = [r for r in oldrun if r not in visible or r in rs]
    running += [r for r in run if r not in set(oldrun)]
    waiting = [r for r in wait if r not in set(oldwait)]
    waiting += [r for r in oldwait if r not in visible or r in ws]
    skipped = [r for r in skip if r not in set(oldskip)]
    skipped += [r for r in oldskip if r not in visible or r in ss]
    flat = running + waiting + skipped
    if len(flat) != len(set(flat)) or set(flat) != set(oldrun + oldwait + oldskip):
        raise RuntimeError("MIXED_PROTECTION_QUEUE_PARTITION_MISMATCH")
    return running, waiting, skipped


def actual_ready_independent_P(de, plan, observation):
    """Conservative request-image readiness, never logical encoder reservations.

    Native runner cache contains already-published embeddings from previous
    native execution. Current helper keys remain excluded even if prepopulated.
    Require every request image (not just this chunk's text prefix) to be ready.
    """
    dep = set(observation.get("dependent_P", ()))
    pending = {f.identifier for _, f in de.z["items"]} if de.z else set()
    cache = de.r.encoder_cache
    ready = []
    for rid in observation.get("P", {}):
        if rid in dep:
            continue
        req = de.s.requests[rid]
        scheduled = set(plan.payload.encoder.get(rid, ()))
        ok = True
        for i, feature in enumerate(req.mm_features):
            pos = getattr(feature, "mm_position", None)
            if pos is not None and req.num_computed_tokens >= pos.offset + pos.length:
                continue  # Already consumed through actual prior native computation.
            key = feature.identifier
            if (
                i in scheduled
                or key in pending
                or key not in cache
                or cache[key] is None
            ):
                ok = False
                break
            # Published helper values must still have the recorded object identity.
            completed = getattr(de, "completed", {})
            if key in completed and completed[key] != id(cache[key]):
                ok = False
                break
        if ok:
            ready.append(rid)
    return ready
