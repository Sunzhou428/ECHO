import hashlib
import pathlib


def signature(r):
    import torch
    import vllm

    model = r.vllm_config.model_config
    path = pathlib.Path(model.model)
    props = torch.cuda.get_device_properties(r.device)
    backends = sorted(
        {
            type(layer.impl).__name__
            for layer in r.vllm_config.compilation_config.static_forward_context.values()
            if hasattr(layer, "impl")
        }
    )
    return dict(
        model_config_sha256=hashlib.sha256(
            (path / "config.json").read_bytes()
        ).hexdigest(),
        model_type=model.hf_config.model_type,
        GPU_name=props.name,
        compute_capability=[props.major, props.minor],
        total_SM=props.multi_processor_count,
        precision=str(model.dtype),
        attention_backend=backends,
        torch=str(torch.__version__),
        vllm=str(vllm.__version__),
        resource_layout={
            "native": "primary128",
            "U": "Green128",
            "ordinary": "disjoint96/32",
            "fallback": "disjoint112/16",
            "helper": 1,
            "group_SM": 8,
        },
    )
