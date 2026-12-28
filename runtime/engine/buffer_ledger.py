"""Byte-bounded native producer refs for variable-resolution images.

No allocation, scheduling, eviction or CUDA work. The caller supplies the
audited complete connector bytes/embed and native single-item headroom; neither
KV blocks, image geometry nor producer owner count is hardcoded here.
"""

from .model_binding import tensor_storage_report


class BufferLedger:
    def __init__(self, de, *, max_output_bytes, bytes_per_embed, native_spare_slots):
        for name, value in [
            ("max_output_bytes", max_output_bytes),
            ("bytes_per_embed", bytes_per_embed),
            ("native_spare_slots", native_spare_slots),
        ]:
            if type(value) is not int or value <= 0:
                raise ValueError(f"Positive integer {name} required")
        if max_output_bytes > de.s.encoder_cache_manager.cache_size * bytes_per_embed:
            raise ValueError("Helper byte budget exceeds total native encoder capacity")
        self.de = de
        self.max_output_bytes = max_output_bytes
        self.bytes_per_embed = bytes_per_embed
        self.native_spare_slots = native_spare_slots

    def snapshot(self):
        manager = self.de.s.encoder_cache_manager
        rows = {}
        materialized = []

        def add(owner, index, pin, pending):
            key = owner.mm_features[index].identifier
            embeds = owner.get_num_encoder_embeds(index)
            if (
                type(embeds) is not int
                or embeds <= 0
                or not isinstance(key, str)
                or not key
            ):
                raise ValueError(
                    "Positive native embed count and nonempty hash required"
                )
            refs = manager.cached.get(key)
            if refs is None or pin.request_id not in refs:
                raise RuntimeError("Producer pin absent from native encoder cache refs")
            identity = (owner.request_id, pin.request_id)
            if key in rows:
                if rows[key]["identity"] != identity:
                    raise RuntimeError("Multiple producers for the same native hash")
                rows[key]["pending"] |= pending
                return
            rows[key] = dict(
                hash=key,
                owner=owner.request_id,
                pin=pin.request_id,
                identity=identity,
                embeds=embeds,
                bytes=embeds * self.bytes_per_embed,
                pending=pending,
                native_owner_ref_present=owner.request_id in refs,
                other_native_refs=sorted(refs - {pin.request_id, owner.request_id}),
            )
            if not pending:
                value = self.de.r.encoder_cache[key]
                materialized.append(value)

        for key, (owner, index, pin) in self.de.pins.items():
            if owner.mm_features[index].identifier != key:
                raise RuntimeError("Producer hash/index mismatch")
            add(owner, index, pin, False)
        if self.de.z is not None:
            for row in self.de.z["image_rows"]:
                add(self.de.z["req"], row["i"], row["pin"], True)
        values = list(rows.values())
        logical = sum(r["bytes"] for r in values)
        pending = sum(r["bytes"] for r in values if r["pending"])
        storage = tensor_storage_report(materialized)
        # Pending charges are reserved before GPU output exists. Count complete
        # retained bases for finished outputs; never hide a larger split base.
        charged = max(logical, storage["retained_storage_bytes"] + pending)
        owners = sorted({r["owner"] for r in values})
        return dict(
            owners=owners,
            owner_count=len(owners),
            hashes=sorted(rows),
            producer_images=len(values),
            pending_images=sum(r["pending"] for r in values),
            embeds=sum(r["embeds"] for r in values),
            bytes=charged,
            output_bytes=charged,
            logical_output_bytes=logical,
            retained_storage_bytes=storage["retained_storage_bytes"],
            capacity_slots=manager.cache_size,
            byte_cap=manager.cache_size * self.bytes_per_embed,
            freeable_slots=manager.num_freeable_slots,
            output_byte_cap=self.max_output_bytes,
            rows=values,
        )

    def allow(self, owner, items):
        usage = self.snapshot()
        manager = self.de.s.encoder_cache_manager
        proposed = []
        seen = set()

        def result(allow, reason):
            return dict(allow=allow, reason=reason, usage=usage, proposed=proposed)

        if self.de.z is not None:
            return result(False, "single_pending_transaction")
        if not items:
            return result(False, "empty_group")
        # Current v1.3 design defaults to exactly one image per helper. This is
        # not a cap on finished owners or candidate requests.
        if len(items) != 1:
            return result(False, "helper_single_image_contract")
        for index, feature in items:
            if owner.mm_features[index].identifier != feature.identifier:
                return result(False, "candidate_hash_index_mismatch")
            n = owner.get_num_encoder_embeds(index)
            key = feature.identifier
            if type(n) is not int or n <= 0:
                return result(False, "invalid_embed_count")
            if key in seen:
                return result(False, "duplicate_group_hash")
            seen.add(key)
            proposed.append(
                dict(
                    hash=key,
                    owner=owner.request_id,
                    embeds=n,
                    bytes=n * self.bytes_per_embed,
                )
            )
            if key in usage["hashes"]:
                return result(False, "existing_producer")
            if key in manager.cached:
                return result(False, "native_cached_no_new_producer")
        group = sum(r["embeds"] for r in proposed)
        if usage["output_bytes"] + group * self.bytes_per_embed > self.max_output_bytes:
            return result(False, "helper_output_byte_cap")
        if manager.num_freeable_slots < group + self.native_spare_slots:
            return result(False, "native_single_item_headroom")
        if (
            usage["output_bytes"]
            + (group + self.native_spare_slots) * self.bytes_per_embed
            > usage["byte_cap"]
        ):
            return result(False, "full_output_byte_cap_with_spare")
        return result(True, "capacity_bounded_native_producers")


def capacity_candidates(de, ledger, emit):
    """FIFO visible prefix that fits remaining bytes, with no request-count cap."""
    from .lookahead import consumption_group

    usage = ledger.snapshot()
    left = ledger.max_output_bytes - usage["output_bytes"]
    slot_left = de.s.encoder_cache_manager.num_freeable_slots
    chosen, seen, hashes = [], set(), set()
    planned = slots = scanned = 0
    stop = "end_of_visible_requests"
    for req in list(de.s.running) + list(de.s.waiting):
        if req.request_id in seen:
            continue
        seen.add(req.request_id)
        if de.is_d(req) or not req.mm_features:
            continue
        scanned += 1
        _, _, items = consumption_group(
            req,
            de.s.encoder_cache_manager.cached,
            de.s.max_num_scheduled_tokens,
            de.request_lookahead,
        )
        items = [(i, f) for i, f in items if f.identifier not in hashes][:1]
        if not items:
            continue
        sizes = [req.get_num_encoder_embeds(i) for i, _ in items]
        need = sum(sizes) * ledger.bytes_per_embed
        if planned + need > left:
            stop = "first_nonfit_buffer_bytes"
            break
        if slots + sum(sizes) + ledger.native_spare_slots > slot_left:
            stop = "first_nonfit_native_slots_plus_spare"
            break
        planned += need
        slots += sum(sizes)
        hashes.update(f.identifier for _, f in items)
        chosen.append(req)
    emit(
        "buffer_frontier",
        scanned_requests=scanned,
        candidate_requests=[r.request_id for r in chosen],
        candidate_depth=len(chosen),
        planned_bytes=planned,
        planned_slots=slots,
        available_helper_bytes=left,
        buffer_cap=ledger.max_output_bytes,
        live=usage,
        stop_reason=stop,
    )
    return chosen
