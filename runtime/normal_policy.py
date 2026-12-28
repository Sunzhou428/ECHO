"""Commit the artifact-selected normal bank exactly once; no scheduling policy."""


def normal_commit(de, z, D):
    if "_normal_selection" in z:
        return
    choice = z.get(
        "_glm_sm_choice",
        dict(profile="E96D32", E_SM=96, D_SM=32, overlap_SM=0, reason="CASE_DISABLED"),
    )
    profile = choice["profile"]
    changed = profile != "E96D32"
    z.update(
        _normal_selection=profile,
        _normal_adaptive=changed,
        _normal_E_sms=choice["E_SM"],
        _normal_D_sms=choice["D_SM"],
    )
    if changed:
        for role in ["E", "D"]:
            de.resources.roles["N", role] = de._glm_normal_banks[profile][role]
        de._normal_D_model = de._glm_normal_D_models[profile]
    de._normal_counts[profile] = de._normal_counts.get(profile, 0) + 1
    if changed and choice.get("E_ms") is not None:
        z["E_prediction_ms"] = choice["E_ms"]
    de._fallback_emit(
        "glm_normal_SM_selected",
        transaction=z["id"],
        request=z["req"].request_id,
        features=z.get("_glm_launch_features"),
        decision=choice,
        changed=changed,
        commit_once=True,
    )
