"""E/D SM-split selection rule.

One decision is made per encode launch. The rule sees the predicted rows for
every admissible layout plus four scalars:

    N   encode tokens of this launch      (fixed by the image)
    B   decode batch already running      (images that finished encoding)
    w   measured encode/output work ratio (sum of completed encoder tokens /
                                           sum of completed output tokens)
    u   KV occupancy in [0, 1]

Score of a layout is the weighted sum of the two service rates that the two
partitions can sustain in parallel during the encode window:

    score = N / T_E + w * B / T_D_period

In encoder-equivalent tokens per millisecond: the encoder finishes its share of this
launch while the decoder drains the running batch at the speed the chosen SM
split leaves it.

Around that peak the rule applies two, 95%-protected corrections:

  u < 0.5   KV is not the constraint, so the encode (TTFT) may be bought.
            Take the layout one 8-SM step larger on E, only if it is faster
            on encode and keeps >=95% of the peak score.
  u > 0.8   KV is nearly exhausted, so decode speed is the release rate.
            Take the layout that minimises T_D_period among those with a
            smaller E (hence larger D) and >=95% of the peak score.

The 95% band is what stops the correction from trading away throughput for a
marginal latency gain; it is a single scalar and has no per-model constants.

"""

from __future__ import annotations

import math
import re

KV_LOW = 0.5
KV_HIGH = 0.8
SCORE_FLOOR = 0.95
PROFILE_RE = re.compile(r"E(\d+)D(\d+)")


def _sm(profile: str, letter: str) -> int:
    m = PROFILE_RE.match(profile)
    if m is None:
        raise ValueError("unparsable profile %r" % (profile,))
    return int(m.group(1)) if letter == "E" else int(m.group(2))


def build_rows(predictions, w, N, B):
    """Attach SM counts and the score to each predicted row; drop unusable ones."""
    out = []
    for v in predictions:
        z = dict(v)
        e = int(z.get("E_SM") or _sm(z["profile"], "E"))
        te, td = z.get("E_ms"), z.get("D_period_ms")
        if e < 64 or not all(math.isfinite(x) and x > 0 for x in (N, B, te, td)):
            continue
        z.update(E_SM=e, D_SM=int(z.get("D_SM") or _sm(z["profile"], "D")))
        z["score"] = N / te + w * B / td
        out.append(z)
    return out


def _kv_correct(rows, center, u):
    """The two 95%-protected corrections, identical for every selection policy."""
    chosen, direction, reason = center, "neutral", None
    if u < KV_LOW:
        budget = [
            z
            for z in rows
            if z["E_SM"] == center["E_SM"] + 8
            and z["E_ms"] < center["E_ms"]
            and z["score"] >= SCORE_FLOOR * center["score"]
        ]
        chosen = min(
            [center] + budget,
            key=lambda z: (z["E_ms"], -z["score"], -z["E_SM"], z["profile"]),
        )
        direction = "E"
        if chosen is not center:
            reason = "KV_LOW_PROTECTED_E"
    elif u > KV_HIGH:
        budget = [
            z
            for z in rows
            if z["E_SM"] < center["E_SM"]
            and z["score"] >= SCORE_FLOOR * center["score"]
        ]
        chosen = min(
            [center] + budget,
            key=lambda z: (z["D_period_ms"], z["E_ms"], -z["E_SM"], z["profile"]),
        )
        direction = "D"
        if chosen is not center:
            reason = "KV_HIGH_PROTECTED_D"
    return chosen, direction, reason


def choose(predictions, N, B, w, u):
    """Return the chosen layout. `predictions` are the rows from surface.rows_for."""
    rows = build_rows(predictions, w, N, B)
    if not rows:
        return dict(supported=False, reason="COST_OOD_OR_INVALID")

    center = max(rows, key=lambda z: (z["score"], -z["E_ms"], z["E_SM"], z["profile"]))
    chosen, direction, reason = _kv_correct(rows, center, u)
    return dict(
        chosen,
        supported=True,
        reason=reason or "WEIGHTED_SUM_PEAK",
        direction=direction,
        center_profile=center["profile"],
        center_score=center["score"],
        score_ratio_to_center=chosen["score"] / center["score"]
        if center["score"]
        else None,
        changed=chosen["profile"] != center["profile"],
        kv_used_ratio=u,
        weight=w,
    )
