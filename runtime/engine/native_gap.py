"""Preparation only: conservative read-only native pure-D witness, not permission."""


def native_d_gap(s, target, is_decode):
    """Return a sufficient one-step full-attention/FCFS witness, else None.

    No schedule/allocate/can_allocate call; prefix lookup uses coordinator's
    read-only lookup rather than KVCacheManager.get_computed_blocks statistics.
    This does not guarantee a future sequence of pure-D batches.
    """
    if (
        getattr(s.policy, "value", s.policy) != "fcfs"
        or s.scheduler_config.async_scheduling
        or not s.scheduler_reserve_full_isl
        or s.connector is not None
        or s.ec_connector is not None
        or s.num_lookahead_tokens
        or s.need_mamba_block_aligned_split
        or getattr(s, "lora_config", None)
        or getattr(getattr(s, "_pause_state", None), "name", "UNPAUSED") != "UNPAUSED"
        or s.skipped_waiting
        or next(iter(s.waiting), None) is not target
        or str(target.status) != "WAITING"
        or target.num_computed_tokens != 0
        or not s.running
    ):
        return None
    if not all(
        type(group.kv_cache_spec).__name__ == "FullAttentionSpec"
        for group in s.kv_cache_config.kv_cache_groups
    ):
        return None
    manager = s.kv_cache_manager
    free = manager.block_pool.get_num_free_blocks()
    empty = manager.empty_kv_cache_blocks.blocks
    d_blocks = 0
    ids = []
    for request in s.running:
        if (
            not is_decode(request)
            or request.num_output_placeholders
            or request.num_tokens_with_spec - request.num_computed_tokens != 1
            or request.num_computed_tokens >= s.max_model_len - 1
        ):
            return None
        end = request.num_computed_tokens + 1
        d_blocks += manager.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=end,
            new_computed_blocks=empty,
            num_encoder_tokens=0,
            total_computed_tokens=request.num_computed_tokens,
            num_tokens_main_model=end,
            apply_admission_cap=False,
        )
        ids.append(request.request_id)
    if len(ids) >= s.max_num_scheduled_tokens or d_blocks > free:
        return None
    prefix = empty
    if manager.enable_caching and not target.skip_reading_prefix_cache:
        prefix, hits = manager.coordinator.find_longest_cache_hit(
            target.block_hashes, target.num_tokens - 1
        )
        # Do not broaden the current ordinary control's zero-prefix scope.
        if hits:
            return None
    full = min(target.num_tokens, manager.max_model_len)
    p_blocks = manager.coordinator.get_num_blocks_to_allocate(
        request_id=target.request_id,
        num_tokens=full,
        new_computed_blocks=prefix,
        num_encoder_tokens=0,
        total_computed_tokens=0,
        num_tokens_main_model=full,
        apply_admission_cap=True,
    )
    # More conservative than subtracting estimated D allocations: if full P
    # already exceeds current free slots, allocating D cannot make it fit.
    if p_blocks <= free:
        return None
    return {
        "request": target.request_id,
        "decode_requests": ids,
        "D_next_blocks": d_blocks,
        "full_P_blocks": p_blocks,
        "free_KV_blocks": free,
        "prefix_hits": 0,
        "boundary": "next native full-reservation step only; not future oracle",
    }


def can_share_single_head_group(s, target, items, is_decode, freeable):
    """Waive blanket spare-image reservation only for the exact single-image head.

    The producer owns its entire native next-consumption group. No disjoint
    resident P or bypassable WAITING head can issue another encoder concurrently
    in the witnessed next native step. Normal can_allocate remains exclusively
    in the actual reservation path, never this prediction.
    """
    if (
        len(target.mm_features) != 1
        or len(items) != 1
        or items[0][0] != 0
        or items[0][1] is not target.mm_features[0]
    ):
        return None
    size = target.get_num_encoder_embeds(0)
    if size > freeable or size > s.max_num_encoder_input_tokens:
        return None
    return native_d_gap(s, target, is_decode)
