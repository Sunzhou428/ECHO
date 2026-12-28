"""Run the full decision loop offline, without a GPU.

Input is a trace of encode launches. Each line describes one launch:

    {"N": 4819, "B": 8, "S": 24000, "u": 0.42,
     "output_tokens": 500, "done_encoder_tokens": 4819}

`N` is the number of encoder embed (connector) tokens for one image, which is
what the fitted bundles are domain-limited on (1–6110), not ViT patches.

`B` and `S` are the decode batch and summed context at the moment of the
launch; `u` is KV occupancy. `done_encoder_tokens` / `output_tokens` are the
counters of the request that finished on this step and feed w. Fields other
than N, B, S, u may be omitted, in which case w keeps its current value.

    python -m echo_method.replay --bundle configs/default.json trace.jsonl

The output is one decision per launch plus a summary of which axis fired.
This reproduces the selection the serving run would make from the same
features, so it can be used to check the method on someone else's trace
without a 4090.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

from . import policy, surface
from .weight import WorkRatio


def replay(events, bundle, w_init=1.0):
    ratio = WorkRatio()
    ratio.w = w_init
    out = []
    counts = collections.Counter()
    for ev in events:
        N, B, S, u = ev["N"], ev["B"], ev["S"], ev["u"]
        preds = surface.rows_for(bundle, N, B, S)
        d = policy.choose(preds, N, B, ratio.w, u)
        d = dict(d, N=N, B=B, S=S, u=u, w=ratio.w)
        out.append(d)
        counts[d.get("reason", "UNSUPPORTED")] += 1
        if ev.get("output_tokens"):
            ratio.observe(ev.get("done_encoder_tokens", N), ev["output_tokens"])
    return out, counts, ratio


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bundle", required=True)
    ap.add_argument("trace")
    ap.add_argument("--out", default="-")
    ap.add_argument(
        "--w-init",
        type=float,
        default=1.0,
        help="w used before the first completion (default 1.0)",
    )
    a = ap.parse_args(argv)

    bundle = surface.load_bundle(a.bundle)
    with open(a.trace) as f:
        events = [json.loads(line) for line in f if line.strip()]
    decisions, counts, ratio = replay(events, bundle, a.w_init)

    payload = dict(
        n=len(decisions),
        reasons=dict(counts),
        profiles=dict(collections.Counter(d.get("profile") for d in decisions)),
        weight=ratio.report(),
        decisions=decisions,
    )
    text = json.dumps(payload, indent=1)
    if a.out == "-":
        sys.stdout.write(text + "\n")
    else:
        Path(a.out).write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
