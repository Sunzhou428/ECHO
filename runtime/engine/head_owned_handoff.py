"""Read-only safety facts for a deliberate same-head encoder-cache policy loan.

This is not a native pure-D prediction: native full-P admission may fit. The
controller deliberately defers that WAITING head while producing the exact
image any first native P packet needs, retaining normal finish/pin/KV semantics.
"""


def head_owned_loan(de, target, items, freeable):
    s = de.s
    model_config = de.core.vllm_config.model_config
    if (
        model_config.hf_config.model_type != "glm_ocr"
        or not model_config.enforce_eager
        or de.all_encoder_graph.enabled
        or de.core.vllm_config.speculative_config is not None
        or de.z is not None
        or getattr(s.policy, "value", s.policy) != "fcfs"
        or s.scheduler_config.async_scheduling
        or not s.scheduler_reserve_full_isl
        or s.connector is not None
        or s.ec_connector is not None
        or s.num_lookahead_tokens
        or s.need_mamba_block_aligned_split
        or getattr(s, "use_pp", False)
        or getattr(s, "use_v2_model_runner", False)
        or getattr(s, "lora_config", None)
        or getattr(getattr(s, "_pause_state", None), "name", "UNPAUSED") != "UNPAUSED"
        or s.skipped_waiting
        or next(iter(s.waiting), None) is not target
        or str(target.status) != "WAITING"
        or target.num_computed_tokens != 0
        or target.num_output_tokens != 0
        or target.num_tokens != target.num_prompt_tokens
        or not s.running
    ):
        return None
    groups = s.kv_cache_config.kv_cache_groups
    if not groups or not all(
        type(group.kv_cache_spec).__name__ == "FullAttentionSpec" for group in groups
    ):
        return None
    if any(owner.request_id != target.request_id for owner, _, _ in de.pins.values()):
        return None
    if (
        len(target.mm_features) != 1
        or len(items) != 1
        or items[0][0] != 0
        or items[0][1] is not target.mm_features[0]
    ):
        return None
    feature = items[0][1]
    size = target.get_num_encoder_embeds(0)
    # Exact GLM C0 image domain, not arbitrary single-image model portability.
    if (
        feature.modality != "image"
        or size != 3072
        or size > freeable
        or size > s.max_num_encoder_input_tokens
    ):
        return None
    manager = s.kv_cache_manager
    free = manager.block_pool.get_num_free_blocks()
    empty = manager.empty_kv_cache_blocks.blocks
    D_tokens = D_next = D_growth = 0
    ids = []
    for request in s.running:
        if (
            not de.is_d(request)
            or request.num_output_placeholders
            or request.num_tokens_with_spec - request.num_computed_tokens != 1
            or request.num_computed_tokens >= s.max_model_len - 1
        ):
            return None
        current = request.num_computed_tokens
        final = min(
            request.num_prompt_tokens + request.max_tokens - 1, manager.max_model_len
        )
        if final < current + 1:
            return None
        for end, final_count in ((current + 1, False), (final, True)):
            blocks = manager.coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=end,
                new_computed_blocks=empty,
                num_encoder_tokens=0,
                total_computed_tokens=current,
                num_tokens_main_model=end,
                apply_admission_cap=False,
            )
            if final_count:
                D_growth += blocks
            else:
                D_next += blocks
        D_tokens += 1
        ids.append(request.request_id)
    budget = s.max_num_scheduled_tokens - D_tokens
    first_P_tokens = min(budget, target.num_tokens)
    threshold = s.scheduler_config.long_prefill_token_threshold
    if threshold > 0:
        first_P_tokens = min(first_P_tokens, threshold)
    if (
        D_next > D_growth
        or D_growth > free
        or budget <= 0
        or not 0 <= feature.mm_position.offset < first_P_tokens
        or feature.mm_position.length <= 0
    ):
        return None
    prefix = empty
    if manager.enable_caching and not target.skip_reading_prefix_cache:
        prefix, hits = manager.coordinator.find_longest_cache_hit(
            target.block_hashes, target.num_tokens - 1
        )
        if hits:
            return None
    end = min(target.num_tokens, manager.max_model_len)
    P_full = manager.coordinator.get_num_blocks_to_allocate(
        request_id=target.request_id,
        num_tokens=end,
        new_computed_blocks=prefix,
        num_encoder_tokens=0,
        total_computed_tokens=0,
        num_tokens_main_model=end,
        apply_admission_cap=True,
    )
    return {
        "proof_kind": "policy_loan",
        "request": target.request_id,
        "decode_requests": ids,
        "D_tokens": D_tokens,
        "native_post_D_budget": budget,
        "first_native_P_tokens": first_P_tokens,
        "image_offset": feature.mm_position.offset,
        "image_slots": size,
        "D_next_blocks": D_next,
        "resident_D_final_growth_blocks": D_growth,
        "full_P_blocks": P_full,
        "free_KV_blocks": free,
        "prefix_hits": 0,
        "native_full_P_KV_fits_now": P_full <= free,
        "native_full_P_KV_fits_after_D_estimate": P_full + D_next <= free,
        "boundary": "deliberate WAITING P deferral, not native pure-D prediction; "
        "first native P needs producer hash and must synchronize finish",
    }
