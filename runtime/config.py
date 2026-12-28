"""The GLM adapter only accepts refits of the supported eight joint profiles."""

import json
import math
import os
from pathlib import Path

EXTRA_WORKSPACE_BYTES = 770005504
DEFAULT = Path(__file__).resolve().parents[1] / "configs/default.json"


def load(path):
    reference = json.loads(DEFAULT.read_text())
    config = json.loads(Path(path).read_text())
    for key in ("signature", "domain", "overlap_SM", "connections", "runtime"):
        if config.get(key) != reference[key]:
            raise ValueError(f"Unsupported GLM runtime configuration: {key}")
    if config["models"].keys() != reference["models"].keys():
        raise ValueError("Expected all eight overlap-8 profiles")
    for name, model in config["models"].items():
        for field, size in [("E_ms", 3), ("GPU_max_coefficients", 5)]:
            values = model[field]
            if len(values) != size or not all(math.isfinite(v) for v in values):
                raise ValueError(f"Bad coefficients: {name}/{field}")
        if model["gap_coefficients"] != [0] * 4:
            raise ValueError("Decode periods already include gaps")
    return config


CONFIG = load(os.environ.get("ECHO_CONFIG", DEFAULT))
