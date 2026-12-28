"""Install hooks in both the parent and spawned vLLM engine before importing EngineCore."""

import asyncio
import json
import os
import sys
from pathlib import Path


def install():
    from engine import mps_backend

    mps_backend.install()
    from engine import demand_ed as m
    import u_parallel
    import capacity
    import coherent
    import normal
    import dependent
    import online
    from scheduler import v17_dispatch

    u_parallel.preload()
    capacity.install()
    previous = m.DemandED.__init__

    def init(de, *a, **kw):
        previous(de, *a, **kw)
        coherent.install(de, emit=m.emit)

    m.DemandED.__init__ = init
    m.install()
    u_parallel.finalize()
    capacity.install_costs()
    v17_dispatch.install()
    normal.install()
    dependent.install()
    original = m.DemandED.__init__

    def attach(de, *a, **kw):
        original(de, *a, **kw)
        online.attach(de)
        if os.environ.get("ECHO_FIXED_PROFILE"):
            from encoder_events import apply

            apply(de)

    m.DemandED.__init__ = attach

    from config import CONFIG
    from vllm.v1.core import encoder_cache_manager as budget

    limits = CONFIG["runtime"]["budget"]

    compute = budget.compute_mm_encoder_budget

    def covered(config, maxima):
        n, cache = compute(config, maxima)
        return max(n, limits["encoder_compute_tokens"]), cache

    budget.compute_mm_encoder_budget = covered
    loaded = sys.modules.get("vllm.multimodal.encoder_budget")
    if loaded is not None:
        loaded.compute_mm_encoder_budget = covered
    from engine import encoder_cache_capacity

    encoder_cache_capacity.install(limits["encoder_cache_slots"])


async def serve(model, paths):
    from PIL import Image
    from transformers import AutoProcessor
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    from config import CONFIG

    image_id = json.loads((Path(model) / "config.json").read_text())["image_token_id"]
    limit = CONFIG["runtime"]["budget"]["encoder_compute_tokens"]
    processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    prompt = processor.apply_chat_template(
        [
            dict(
                role="user",
                content=[
                    dict(type="image"),
                    dict(type="text", text="Text Recognition:"),
                ],
            )
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    requests = []
    for path in paths:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        inputs = processor(text=[prompt], images=rgb, return_tensors="pt")
        tokens = int((inputs["input_ids"] == image_id).sum())
        if not 1 <= tokens <= limit:
            raise ValueError(f"Expected 1–{limit} image tokens, got {tokens}: {path}")
        if inputs["input_ids"].shape[-1] + 8192 > 24576:
            raise ValueError(f"Prompt exceeds the context window: {path}")
        requests.append(dict(prompt=prompt, multi_modal_data={"image": rgb}))
    args = AsyncEngineArgs(
        model=model,
        dtype="bfloat16",
        enforce_eager=True,
        async_scheduling=False,
        max_model_len=24576,
        max_num_batched_tokens=2048,
        max_num_seqs=128,
        gpu_memory_utilization=0.9,
        limit_mm_per_prompt={"image": 1},
        enable_prefix_caching=False,
        seed=0,
        worker_extension_cls="worker.Worker",
    )
    llm = AsyncLLM.from_engine_args(args)
    try:
        proof = await llm.collective_rpc("inspect_glm")
        assert proof[0]["KV_blocks"] > 0

        async def generate(i, request):
            params = SamplingParams(
                temperature=0,
                max_tokens=32 if i < 0 else 8192,
                seed=0,
                output_kind=RequestOutputKind.DELTA,
            )
            text = []
            reason = None
            async for output in llm.generate(request, params, request_id=f"echo-{i}"):
                if output.outputs:
                    part = output.outputs[0]
                    text.append(part.text)
                    reason = part.finish_reason
            if reason not in ("stop", "length", "repetition"):
                raise RuntimeError(f"Request {i}: {reason}")
            return "".join(text), reason

        rpc = llm.engine_core.call_utility_async
        for i in range(2):
            await generate(-i - 1, requests[i % len(requests)])
        check = await rpc("u_parallel_numerical")
        assert check["passed"]
        await rpc("echo_begin")
        results = await asyncio.gather(
            *(generate(i, r) for i, r in enumerate(requests))
        )
        summary = await rpc("echo_finish")
        if summary["completed"] != len(paths):
            raise RuntimeError(f"Incomplete batch: {summary}")
        if not os.environ.get("ECHO_FIXED_PROFILE"):
            for path, (text, reason) in zip(paths, results):
                print(f"\n--- {Path(path).name} ({reason}) ---\n{text}")
        print("ECHO:", json.dumps(summary), flush=True)
    finally:
        llm.shutdown()


if __name__ in ("__main__", "__mp_main__"):
    install()
if __name__ == "__main__":
    asyncio.run(serve(sys.argv[1], sys.argv[2:]))
