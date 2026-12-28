"""ECHO: per-image encoder/decoder SM partitioning.

The method has four parts, each a module here:

    surface   fitted cost model  -> T_E, T_D_period for every admissible layout
    weight    online measurement -> w, the encode/output work ratio
    kv        live occupancy     -> u, the KV pressure axis
    policy    the decision rule  -> one layout per encode launch

`replay.py` runs all four over a recorded or synthetic workload without a GPU.
"""

from . import kv, policy, surface, weight

__all__ = ["surface", "policy", "weight", "kv"]
__version__ = "1.0.0"
