"""KV occupancy as the second decision axis.

The policy switches on occupancy u, the fraction of the KV pool currently
held. In serving this is read straight from the block pool after the launch
is committed, so it reflects what is actually resident rather than a model of
it:

    u = (num_gpu_blocks - num_free_blocks) / num_gpu_blocks

Two thresholds are meaningful, and they are the only KV constants in the
method:

    u < 0.5   the pool can absorb this launch's images and the ones behind
              them; decode speed is not the release rate, so encode speed
              may be traded for.
    u > 0.8   the pool is close to refusing admission; completion rate is
              what frees KV, so decode period becomes the objective.

Between the two the weighted-sum peak is used unchanged. The band is wide on
purpose: inside it neither pressure is binding, and a correction there only
buys noise.
"""

from __future__ import annotations

from dataclasses import dataclass

LOW = 0.5
HIGH = 0.8


@dataclass
class Occupancy:
    free_blocks: int
    total_blocks: int
    block_size: int = 16

    @property
    def used_ratio(self) -> float:
        return (self.total_blocks - self.free_blocks) / self.total_blocks

    @property
    def free_tokens(self) -> int:
        return self.free_blocks * self.block_size

    @property
    def total_tokens(self) -> int:
        return self.total_blocks * self.block_size


def pressure(u: float) -> str:
    if u < LOW:
        return "low"
    if u > HIGH:
        return "high"
    return "neutral"
