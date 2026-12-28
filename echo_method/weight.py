"""Online measurement of the encode/output work ratio w.

w is not a constant and not a guess. For every request that completes, count
the encoder embed tokens it consumed (E) and the output tokens it produced
(Output), and take the running ratio

    w = sum(E) / sum(Output)

Only taken from requests that finished normally and produced output; aborted,
zero-output and length-capped-at-zero requests are skipped because their ratio
is undefined. w therefore tracks the served workload itself: a workload that
asks for longer answers lowers w, a workload with longer images raises it.

The serving hook recomputes w on each completion (`online.py`); the
class below is the same accumulator with the vLLM bookkeeping factored out.
"""

from __future__ import annotations

W_INITIAL = 1.0


class WorkRatio:
    def __init__(self):
        self.reset()

    def reset(self):
        self.n = 0
        self.sum_e = 0
        self.sum_output = 0
        self.w = W_INITIAL

    def observe(self, encoder_tokens: int, output_tokens: int) -> float:
        """Record one normally-finished request and return the updated w."""
        if output_tokens <= 0:
            return self.w
        self.n += 1
        self.sum_e += int(encoder_tokens)
        self.sum_output += int(output_tokens)
        self.w = self.sum_e / self.sum_output
        return self.w

    def report(self) -> dict:
        return dict(
            n=self.n,
            w=self.w,
            sum_E=self.sum_e,
            sum_output=self.sum_output,
            definition="cumulative completed encoder tokens / cumulative completed output tokens",
        )
