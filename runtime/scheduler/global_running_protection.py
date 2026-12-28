"""Explicit running-P > running-E conflict arbitration, no scheduling/probing."""


def priority(de, o, ready):
    running_prompt = [
        r.request_id
        for r in de.s.running
        if r.num_computed_tokens < r.num_prompt_tokens
    ]
    runnable = [rid for rid in running_prompt if rid in o["P"] and rid in ready]
    owner = de._v17_owner if de._v17_owner in runnable else next(iter(runnable), None)
    z = de.z
    running_E = bool(z and z["launch"].is_set())
    # R is not running prompt. Preserve the existing F recompute safety path.
    protect_E = bool(running_E and owner is None and not o["R"])
    return dict(
        owner=owner,
        running_prompt_ids=running_prompt,
        native_ready_running_prompt_ids=runnable,
        protect_running_E=protect_E,
        recompute_original_F=bool(o["R"]),
    )
