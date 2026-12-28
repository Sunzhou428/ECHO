"""GLM same-input probe: native repeat -> fixed input native/Green repeats."""

import os


def numerical(a):
    import torch
    from vllm.config import set_current_vllm_config, CUDAGraphMode
    from engine.demand_ed import emit

    r = a.r
    assert not a.s.requests and not r.input_batch.num_reqs
    backups = []
    tables = []
    seen = set()
    input_backup = r.inputs_embeds.gpu[:8].clone()
    evidence = []

    def snapshot(v):
        return tuple(x.detach().cpu().clone() for x in v)

    def close(x, y):
        for u, v in zip(x, y):
            torch.testing.assert_close(u, v)

    def delta(x, y):
        return max(float((u.float() - v.float()).abs().max()) for u, v in zip(x, y))

    try:
        torch.cuda.synchronize()
        for layer in r.vllm_config.compilation_config.static_forward_context.values():
            values = getattr(layer, "kv_cache", [])
            values = [values] if isinstance(values, torch.Tensor) else values
            for x in values:
                if not isinstance(x, torch.Tensor) or not x.numel():
                    continue
                assert (
                    type(layer.impl).__name__ == "FlashAttentionImpl"
                    and x.ndim == 5
                    and x.shape[0] == 2
                )
                key = x.data_ptr()
                if key in seen:
                    continue
                seen.add(key)
                view = x[:, 0]
                backups.append((view, view.clone()))
                view.zero_()
        for table in r.input_batch.block_table.block_tables:
            assert not table.num_blocks_per_row.any()
            tables.append(
                (table, table.block_table.cpu.clone(), table.block_table.gpu.clone())
            )
            table.clear()
        with torch.inference_mode(), set_current_vllm_config(r.vllm_config):
            fixed = (
                r.model.embed_input_ids(
                    torch.ones(8, dtype=torch.long, device=r.device)
                )
                .detach()
                .clone()
            )

            def run(kw, green=False, restore=True):
                from contextlib import nullcontext

                a._u_numerical = green
                with a.resources.activate("J", "D") if green else nullcontext():
                    if restore:
                        r.inputs_embeds.gpu[:8].copy_(fixed)
                    value = snapshot(
                        r._dummy_run(
                            8,
                            cudagraph_runtime_mode=CUDAGraphMode.NONE,
                            force_attention=True,
                            allow_microbatching=False,
                            **kw,
                        )
                    )
                    torch.cuda.synchronize()
                    return value

            # Deliberately reproduce old utility input omission only as a diagnostic,
            # never treat its unequal-input mismatch as a resource correctness verdict.
            x = run({}, restore=True)
            after = r.inputs_embeds.gpu[:8].clone()
            y = run({}, restore=False)
            diag = dict(
                native_unrestored_repeat_maxabs=delta(x, y),
                input_buffer_mutation_maxabs=float(
                    (after.float() - fixed.float()).abs().max()
                ),
            )
            emit("glm_numeric_native_repeat_diagnostic", **diag)
            for kind, kw in [
                ("P", {}),
                ("PD", {"create_mixed_batch": True}),
                ("D", {"uniform_decode": True}),
            ]:
                ref = run(kw)
                ref2 = run(kw)
                close(ref, ref2)
                actual = run(kw, green=True)
                again = run(kw, green=True)
                close(actual, again)
                close(actual, ref)
                evidence.append(
                    dict(
                        kind=kind,
                        native_repeat_close=True,
                        green_repeat_close=True,
                        cross_resource_close=True,
                        maxabs=delta(actual, ref),
                        input="same real token1 embedding restored before EACH call",
                        shapes=[list(t.shape) for t in ref],
                    )
                )
                emit("glm_numeric_fixed_input_passed", **evidence[-1])
        return dict(
            passed=True,
            D_sms=int(os.environ["U_PARALLEL_D_SMS"]),
            request_free=True,
            real_attention=True,
            slot_mapping_minus1=True,
            first_KV_block_saved_restored=True,
            input_buffer_saved_restored=True,
            diagnostic=diag,
            comparisons=evidence,
        )
    finally:
        torch.cuda.synchronize()
        r.inputs_embeds.gpu[:8].copy_(input_backup)
        for v, b in backups:
            v.copy_(b)
        for t, c, g in tables:
            t.block_table.cpu.copy_(c)
            t.block_table.gpu.copy_(g)
        torch.cuda.synchronize()
        a._u_numerical = False
