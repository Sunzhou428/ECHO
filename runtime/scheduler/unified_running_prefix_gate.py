"""No predictor: eligibility for existing native RUNNING savepoint reuse."""


def eligible(de, old, selected_ids, token_limits):
    if old.committed or old.invalidated:
        return False, "PLAN_NOT_LIVE"
    if getattr(de, "_v17_owner", None) is not None:
        return False, "HAS_OWNER"
    if old.payload.preempted:
        return False, "OLD_PREEMPTED"
    state = getattr(old.shadow, "_v17_running_checkpoint", None)
    if state is None:
        return False, "NO_PREFIX_CAPTURE"
    running = list(old.source.running)
    ids = {r.request_id for r in running}
    if not ids or set(selected_ids or ()) != ids:
        return False, "NOT_FULL_RUNNING_SET"
    limits = dict(token_limits or {})
    if set(limits) != ids or any(n != 1 for n in limits.values()):
        return False, "NOT_ONE_TOKEN_LIMITS"
    if any(
        not de.is_d(r) or r.num_tokens_with_spec - r.num_computed_tokens != 1
        for r in running
    ):
        return False, "RUNNING_NOT_SYNC_D"
    _, R, _ = de.packet_kinds(old.payload.members, post_schedule=False)
    if R:
        return False, "ORIGINAL_HAS_R"
    p = state["payload"]
    if dict(p.members) != limits or set(p.precomputed) != ids:
        return False, "PREFIX_TOKEN_MISMATCH"
    if p.encoder or p.spec or p.preempted or p.new_reqs or p.resumed_reqs:
        return False, "PREFIX_NOT_PURE_RUNNING_D"
    if {r.request_id for r in p.running_reqs} != ids:
        return False, "PREFIX_RUNNING_MEMBERS_MISMATCH"
    return True, "EXACT_ALL_RUNNING_D_PREFIX"
