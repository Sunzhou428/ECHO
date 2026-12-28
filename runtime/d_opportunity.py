import math
from protocol import verify_protocol


def executable_D(de):
    def fail(reason, **kw):
        return dict(supported=False, reason=reason, D={}, **kw)

    try:
        if not verify_protocol(de)["verified"]:
            return fail("UNKNOWN_PROTOCOL")
        s = de.s
        if getattr(s._pause_state, "name", None) != "UNPAUSED":
            return fail("SCHEDULER_PAUSED")
        if (
            s.num_lookahead_tokens
            or s.lora_config is not None
            or s.ec_connector is not None
            or s.is_encoder_decoder
        ):
            return fail("UNSUPPORTED_NATIVE_BRANCH")
        if any(de.is_output_recompute(r) for r in s.running):
            return fail("OUTPUT_RECOMPUTE_NATIVE_FALLBACK")
        z = de.z
        if z and (
            s.requests.get(z["req"].request_id) is not z["req"]
            or z["req"].is_finished()
            or getattr(z["req"].status, "name", None) not in ("WAITING", "RUNNING")
            or z.get("cancel_requested")
            or z.get("cancelled")
        ):
            return fail("OWNER_CANCELLED_TERMINAL_OR_PREEMPTED")
        manager = s.kv_cache_manager.coordinator.single_type_managers[0]
        if manager.kv_cache_spec.block_size != 16:
            return fail("UNKNOWN_BLOCK_SIZE")
        ids = {}
        increment = 0
        for r in s.running:
            if not de.is_d(r):
                continue
            pending = r.num_tokens_with_spec - r.num_computed_tokens
            if pending == 0:
                continue
            if (
                pending != 1
                or r.num_output_placeholders
                or r.num_tokens_with_spec != r.num_tokens
            ):
                return fail("NOT_SYNC_ONE_TOKEN_D")
            if (
                s.requests.get(r.request_id) is not r
                or getattr(r.status, "name", None) != "RUNNING"
                or r.is_finished()
            ):
                return fail("D_NOT_LIVE")
            if (
                r.num_computed_tokens >= s.max_model_len - 1
                or r.num_tokens - r.num_prompt_tokens >= r.max_tokens
            ):
                return fail("D_TERMINAL_BUDGET")
            if r.lora_request is not None or r.structured_output_request is not None:
                return fail("D_OTHER_GUARD")
            blocks = manager.req_to_blocks.get(r.request_id, ())
            if len(blocks) < math.ceil(r.num_computed_tokens / 16):
                return fail("D_KV_PREFIX_INCONSISTENT")
            if any(
                f.mm_position.offset + f.mm_position.length > r.num_computed_tokens
                for f in r.mm_features
            ):
                return fail("D_UNRESOLVED_ENCODER_RANGE")
            need = max(0, math.ceil((r.num_computed_tokens + 1) / 16) - len(blocks))
            increment += need
            ids[r.request_id] = 1
        if len(ids) > s.max_num_scheduled_tokens:
            return fail("D_TOKEN_BUDGET")
        free = s.kv_cache_manager.block_pool.get_num_free_blocks()
        if free < increment:
            return fail("D_INCREMENT_KV_INSUFFICIENT", free=free, need=increment)
        return dict(
            supported=True,
            reason="SOURCE_ONE_TOKEN_D_KV_SUPPORTED" if ids else "NO_EXECUTABLE_D",
            D=ids,
            free=free,
            need=increment,
        )
    except (AttributeError, KeyError, TypeError, ValueError) as e:
        return fail("UNKNOWN_REQUIRED_FIELD", detail=str(e))
