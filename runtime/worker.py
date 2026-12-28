import os
from config import CONFIG, EXTRA_WORKSPACE_BYTES
from vllm.v1.worker.gpu_worker import Worker as NativeWorker

_native_budget = NativeWorker.determine_available_memory


def _method_budget(self):
    return (
        _native_budget(self)
        - CONFIG["runtime"]["budget"]["helper_buffer_bytes"]
        - EXTRA_WORKSPACE_BYTES
    )


NativeWorker.determine_available_memory = _method_budget


class Worker:
    def inspect_glm(self):
        from engine.model_binding import bind_encoder

        r = self.model_runner
        b = bind_encoder(r.model, "glm_ocr")
        spec = self.get_kv_cache_spec()
        first = next(iter(spec.values()))
        return dict(
            pid=os.getpid(),
            weights_bytes=r.model_memory_usage,
            available_kv_bytes=self.available_kv_cache_memory_bytes,
            KV_blocks=self.cache_config.num_gpu_blocks,
            block_bytes=first.page_size_bytes * len(spec),
            encoder_compute=r.mm_budget.encoder_compute_budget,
            encoder_cache=r.mm_budget.encoder_cache_size,
            model_type=b.model_type,
            output_width=b.output_width,
        )
