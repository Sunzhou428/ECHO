"""No speculative ready claim: accept only native scheduled E covering missing single image."""


def covered(de, plan, P):
    if de.z is not None:
        return False, dict(reason="PENDING_E_NOT_CLEARED")
    if not P:
        return False, dict(reason="NO_P")
    if set(plan.payload.encoder) - set(P):
        return False, dict(reason="UNRELATED_NATIVE_ENCODER_WORK")
    missing = []
    for rid, n in P.items():
        r = de.s.requests[rid]
        features = r.mm_features
        if len(features) != 1:
            return False, dict(
                reason="SINGLE_IMAGE_SCOPE_ONLY", request=rid, images=len(features)
            )
        f = features[0]
        pos = f.mm_position
        c = r.num_computed_tokens
        value = de.r.encoder_cache.get(f.identifier)
        published = value is not None and (
            f.identifier not in getattr(de, "completed", {})
            or de.completed[f.identifier] == id(value)
        )
        if c >= pos.offset + pos.length or published:
            continue
        if not (n > 0 and pos.offset < c + n and c < pos.offset + pos.length):
            return False, dict(
                reason="MISSING_IMAGE_OUTSIDE_P_INTERVAL",
                request=rid,
                computed=c,
                tokens=n,
                image=[pos.offset, pos.offset + pos.length],
            )
        if 0 not in plan.payload.encoder.get(rid, []):
            return False, dict(
                reason="MISSING_IMAGE_NOT_NATIVE_SCHEDULED",
                request=rid,
                hash=f.identifier,
            )
        missing.append(
            dict(
                request=rid,
                hash=f.identifier,
                encoder_index=0,
                computed=c,
                tokens=n,
                image=[pos.offset, pos.offset + pos.length],
            )
        )
    if not missing:
        return False, dict(reason="NO_MISSING_IMAGE_PROVEN")
    return True, dict(reason="NATIVE_E_COVERS_SINGLE_IMAGE_BEFORE_P", missing=missing)
