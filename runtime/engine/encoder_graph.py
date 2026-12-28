"""Eager visual forward and CUDA resource checks shared by the launch hooks."""

import inspect


class EagerEncoder:
    enabled = False

    def __init__(self, raw):
        self.raw = raw
        self.accepts_metadata = "encoder_metadata" in inspect.signature(raw).parameters

    def call(self, x, grid_thw, encoder_metadata=None):
        if self.accepts_metadata:
            return self.raw(x, grid_thw, encoder_metadata=encoder_metadata)
        if encoder_metadata is not None:
            raise ValueError("This encoder does not support encoder_metadata")
        return self.raw(x, grid_thw)

    def resource(self):
        from .resources import current, ck, drv

        a = current()
        a["context"] = int(ck(drv.cuCtxGetCurrent()))
        return a
