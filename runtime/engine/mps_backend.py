"""Opt-in MPS UUID compatibility and ownership checks; no SM quota policy."""

import importlib.abc
import importlib.machinery
import json
import os


def map_visibility():
    mapping = json.loads(os.environ["RUNTIME_V2_MPS_MAP"])
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not raw:
        return  # CPU-only CLI --help / proxy has no assigned CUDA device.
    current = raw.split(",")
    if any(x not in mapping and x not in mapping.values() for x in current):
        raise RuntimeError(
            "MPS visibility escaped owned GPU UUID map: " + repr(current)
        )
    original = {v: k for k, v in mapping.items()}
    os.environ["RUNTIME_LANE_ID"] = ",".join(original.get(x, x) for x in current)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(mapping.get(x, x) for x in current)


class Loader(importlib.abc.Loader):
    def __init__(self, base):
        self.base = base

    def create_module(self, spec):
        return (
            self.base.create_module(spec)
            if hasattr(self.base, "create_module")
            else None
        )

    def exec_module(self, module):
        self.base.exec_module(module)

        def physical(cls, device_id):
            raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            if not raw:
                return device_id
            values = raw.split(",")
            value = values[device_id]
            reverse = {
                v: int(k)
                for k, v in json.loads(os.environ["RUNTIME_V2_MPS_MAP"]).items()
            }
            return reverse[value] if value in reverse else int(value)

        module.Platform.device_id_to_physical_device_id = classmethod(physical)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name != "vllm.platforms.interface":
            return
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec:
            spec.loader = Loader(spec.loader)
        return spec


def install():
    import sys

    # CPU-only proxy may have no visibility; platform hook is only needed in workers.
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        map_visibility()
    sys.meta_path.insert(0, Finder())
