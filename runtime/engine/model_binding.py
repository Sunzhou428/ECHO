"""Explicit native model interfaces; never alias/register another torch module.

The connector/cache output width includes all model-required features (e.g.
Qwen3-VL DeepStack), not just the language model hidden size. Binding the visual
tower does not make its Graph interface or execution costs interchangeable.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class EncoderBinding:
    model_type: str
    attribute: str
    tower: object
    output_width: int

    @property
    def raw(self):
        return self.tower.forward

    def set_forward(self, forward):
        self.tower.forward = forward

    def bytes_per_embed(self, dtype):
        import torch

        return self.output_width * torch.empty((), dtype=dtype).element_size()

    def validate_output(self, value, embeds, dtype=None):
        """Validate the *complete* native cache tensor, without allocating GPU work."""
        import torch

        if not isinstance(value, torch.Tensor):
            raise TypeError("Expected one complete native encoder cache tensor")
        if type(embeds) is not int or embeds <= 0:
            raise ValueError("Positive connector/embed token count required")
        if tuple(value.shape) != (embeds, self.output_width):
            raise ValueError(
                "Native encoder cache shape differs from model contract: "
                f"{tuple(value.shape)} != {(embeds, self.output_width)}"
            )
        if dtype is not None and value.dtype != dtype:
            raise ValueError("Native encoder cache dtype differs from reserved dtype")
        return value.numel() * value.element_size()


def bind_encoder(model, model_type=None):
    """Resolve only audited native interfaces; do not guess from arbitrary names."""
    if model_type is None:
        model_type = getattr(getattr(model, "config", None), "model_type", None)
    attributes = {"qwen3_vl": "visual", "glm_ocr": "visual", "dots_ocr": "vision_tower"}
    if model_type not in attributes:
        raise ValueError(f"Unaudited native encoder model type: {model_type!r}")
    name = attributes[model_type]
    tower = getattr(model, name, None)
    if tower is None or not callable(getattr(tower, "forward", None)):
        raise ValueError(f"Expected native {model_type}.{name}.forward")
    width = getattr(tower, "out_hidden_size", None)
    if type(width) is not int or width <= 0:
        raise ValueError("Native tower must declare its complete output width")
    return EncoderBinding(model_type, name, tower, width)


def tensor_storage_report(values):
    """Logical bytes and unique retained storage bytes are different quantities.

    Split views may retain an entire multi-image batch; count each backing
    storage once, including its unselected base, not once per view. This is an
    observation helper, not an allocator/eviction policy or CUDA peak measure.
    """
    import torch

    storages = {}
    logical_bytes = 0
    tensors = 0

    def visit(value):
        nonlocal logical_bytes, tensors
        if isinstance(value, torch.Tensor):
            if value.layout != torch.strided:
                raise ValueError("Only audited dense encoder output storage supported")
            storage = value.untyped_storage()
            key = (str(value.device), storage.data_ptr())
            size = storage.nbytes()
            if key in storages and storages[key] != size:
                raise RuntimeError("Backing storage size changed during accounting")
            storages[key] = size
            logical_bytes += value.numel() * value.element_size()
            tensors += 1
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        else:
            raise TypeError("Encoder outputs must contain only tensors/containers")

    visit(values)
    return dict(
        logical_bytes=logical_bytes,
        retained_storage_bytes=sum(storages.values()),
        unique_storages=len(storages),
        tensors=tensors,
    )
