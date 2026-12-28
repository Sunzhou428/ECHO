"""Pure v1.7 classification. No scheduler calls, cost evaluation or state mutation.

Inputs are facts from the unfiltered native plan. Callers validate owner lifecycle
and derive dependency from the planned token interval, not whole-request labels.
Only explicit correction requests permit a second native decision.
"""


def decide(o):
    """Return action + optional queue constraint; execution/fences stay in dispatcher.

    owner_id is a validated continuing prefill owner (or None). running_P contains
    native-selected running prefills in original order. P/R/D/encoder are mappings.
    correction keeps ALL running D, not just D selected by the original packet.
    """
    P, R, D = o.get("P", {}), o.get("R", {}), o.get("D", {})
    encoder = o.get("encoder", {})
    owner = o.get("owner_id")
    running_P = o.get("running_P", [])
    if owner is None and running_P:
        owner = running_P[0]
    if owner is not None:
        # Corrections may be unnecessary if no other P/waiting can enter. The
        # dispatcher tests that against the original view and reuses its plan.
        return dict(
            action="OWNER_NATIVE",
            owner_id=owner,
            correction=dict(
                owner_id=owner, keep_all_D=True, hide_other_P=True, hide_waiting=True
            ),
            launch_E=False,
            allow_required_owner_E=True,
            reason="Continue selected running prefill before future E/P",
        )
    if not o.get("has_E", False):
        return dict(
            action="NATIVE",
            correction=None,
            reason="No pending helper; reuse native plan",
        )
    from .mixed_independent_p import constraints

    mixed = constraints(o, {**P, **R, **D})
    if mixed is not None:
        return dict(
            action="WAITING_MIXED_PROTECT_INDEPENDENT",
            correction=mixed,
            launch_E=False,
            reason="Protect native-admitted independent P before pending E",
        )
    running = o.get("E_running", False)
    if D and not P and not R and not encoder:
        return dict(
            action="RUNNING_ED" if running else "NATURAL_ED_WAITING",
            correction=None,
            launch_E=not running and bool(o.get("input_ready")),
            defer_unready_E=not running and not bool(o.get("input_ready")),
            reason="Native pure D; no queue filtering required",
        )
    dependent = set(o.get("dependent_P", []))
    if P and not R and not dependent:
        if not running:
            return dict(
                action="WAITING_INDEPENDENT_NATIVE",
                correction=None,
                launch_E=False,
                reason="Entire planned P is independent of helper",
            )
        if o.get("borrow_independent_enabled", False) and D and not encoder:
            return dict(
                action="RUNNING_INDEPENDENT_BORROW",
                correction=dict(keep_all_D=True, hide_all_P=True, hide_waiting=True),
                launch_E=False,
                reason="Explicit optional independent-P borrowing",
            )
    return dict(
        action="LEGACY_V16",
        correction=None,
        reason="Dependent/mixed/recompute or branch not yet adopted",
    )
