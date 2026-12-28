"""Fixed Green banks; experimental I64/64 or I96/32 selected per worker."""

import os


def overlap_spec(name=None):
    name = (
        os.environ.get("ECHO_OVERLAP_PARTITION", "d16_e112") if name is None else name
    )
    choices = {
        "d16_e112": ("H", 16, 112),
        "d32_e96": ("G", 32, 96),
        "d64_e64": ("I", 64, 64),
        "d96_e32": ("I", 96, 32),
    }
    if not isinstance(name, str) or name not in choices:
        raise ValueError("Unknown fixed overlap partition")
    return choices[name]
