"""Normal KV pressure uses native preemption, never fabricated D or noD=unsupported."""


def recover(de, old, replan):
    ids = [r.request_id for r in old.source.running if de.is_d(r)]
    if not ids:
        raise RuntimeError("UNIFIED_KV_RECOVERY_NO_RUNNING_D")
    # No selected_ids/token_limits/checkpoint: native may preempt and return subset.
    p = replan(
        de, old, reason="unified_KV_pressure_native", running_ids=ids, hide_waiting=True
    )
    allowed = set(ids)
    members = dict(p.payload.members)
    preempted = set(p.payload.preempted)
    if (
        p.payload.encoder
        or set(members) - allowed
        or preempted - allowed
        or any(n != 1 for n in members.values())
    ):
        raise RuntimeError("UNIFIED_KV_RECOVERY_NOT_NATIVE_PURE_D")
    P, R, D = de.packet_kinds(members, post_schedule=False)
    if P or R or dict(D) != members:
        raise RuntimeError("UNIFIED_KV_RECOVERY_P_OR_R_LEAK")
    if not members and not preempted:
        raise RuntimeError(
            "UNIFIED_KV_RECOVERY_NO_PROGRESS: no executable D and no native preemption"
        )
    return (
        p,
        dict(
            supported=True,
            D=members,
            reason="NATIVE_KV_PREEMPT_RECOVERY",
            native_preempted=sorted(preempted),
        ),
        not bool(members),
    )
