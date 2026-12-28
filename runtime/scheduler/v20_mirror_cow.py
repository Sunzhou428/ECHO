"""Lazy isolated native metadata overlays for synchronous PREFIX-OFF scheduling.

No true allocator calls. Native BlockPool/FreeQueue/FullAttention methods run on
mirror shells; every reached block/linked-list write stays in local overlays.
Only the scheduler-owning thread may run this while true KV metadata is stable.
"""

import copy
from collections import defaultdict, deque
from vllm.v1.core.sched.request_queue import FCFSRequestQueue


class CowBlock:
    __slots__ = ("_source", "_factory", "_local")

    def __init__(self, source, factory):
        object.__setattr__(self, "_source", source)
        object.__setattr__(self, "_factory", factory)
        object.__setattr__(self, "_local", {})

    def __getattr__(self, key):
        if key in self._local:
            return self._local[key]
        if key in ("prev_free_block", "next_free_block"):
            return self._factory.wrap(getattr(self._source, key))
        if key in ("block_id", "ref_cnt", "is_null", "_block_hash"):
            return getattr(self._source, key)
        if key == "block_hash":
            return self._local.get("_block_hash", self._source.block_hash)
        raise AttributeError(key)

    def __setattr__(self, key, value):
        if key == "block_hash":
            assert self.block_hash is None
            key = "_block_hash"
        if key not in (
            "ref_cnt",
            "is_null",
            "_block_hash",
            "prev_free_block",
            "next_free_block",
        ):
            raise AttributeError(key)
        if key in ("prev_free_block", "next_free_block"):
            assert value is None or isinstance(value, CowBlock), (
                "No true block may enter mirror links"
            )
        self._local[key] = value

    def reset_hash(self):
        self._local["_block_hash"] = None

    def __repr__(self):
        return f"MirrorBlock({self.block_id})"


class OverlayList:
    """Immutable source prefix + local append tail. Native FullAttention only extends
    lists in this supported path; free reverses them. No O(context) copy per D step.
    """

    __slots__ = ("base", "tail", "wrap")

    def __init__(self, base, wrap=None):
        self.base = base
        self.tail = []
        self.wrap = wrap

    def __len__(self):
        return len(self.base) + len(self.tail)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return [self[i] for i in range(*key.indices(len(self)))]
        if key < 0:
            key += len(self)
        if key < len(self.base):
            value = self.base[key]
            return self.wrap(value) if self.wrap else value
        return self.tail[key - len(self.base)]

    def __iter__(self):
        for v in self.base:
            yield self.wrap(v) if self.wrap else v
        yield from self.tail

    def __reversed__(self):
        yield from reversed(self.tail)
        for v in reversed(self.base):
            yield self.wrap(v) if self.wrap else v

    def append(self, value):
        self.tail.append(value)

    def extend(self, values):
        self.tail.extend(values)


class BlockFactory:
    def __init__(self):
        self.nodes = {}

    def wrap(self, source):
        if source is None:
            return None
        if isinstance(source, CowBlock):
            return source
        key = id(source)
        v = self.nodes.get(key)
        if v is None:
            v = self.nodes[key] = CowBlock(source, self)
        return v

    def dispose(self):
        for node in self.nodes.values():
            node._local.clear()
        self.nodes.clear()


class RequestFactory:
    def __init__(self, memo):
        self.nodes = {}
        self.memo = memo

    def wrap(self, req):
        rid = req.request_id
        r = self.nodes.get(rid)
        if r is None:
            r = object.__new__(type(req))
            r.__dict__ = req.__dict__.copy()
            r.events = list(req.events)
            r.spec_token_ids = list(req.spec_token_ids)
            if req.prefill_stats is not None:
                stats = object.__new__(type(req.prefill_stats))
                stats.__dict__ = req.prefill_stats.__dict__.copy()
                r.prefill_stats = stats
            self.nodes[rid] = r
            if self.memo is not None:
                self.memo[id(req)] = r
                self.memo[id(r)] = r
        return r


class LazyRequestDict(dict):
    def __init__(self, source, factory):
        super().__init__(source)
        self.factory = factory

    def __getitem__(self, key):
        return self.factory.wrap(super().__getitem__(key))

    def get(self, key, default=None):
        return self[key] if key in self else default

    def pop(self, key, *default):
        r = super().pop(key, *default)
        return self.factory.wrap(r) if hasattr(r, "request_id") else r

    def values(self):
        return (self.factory.wrap(r) for r in super().values())

    def items(self):
        return ((k, self.factory.wrap(v)) for k, v in super().items())


class LazyFCFSQueue(FCFSRequestQueue):
    def __init__(self, source, factory):
        self.factory = factory
        deque.extend(self, source)

    def peek_request(self):
        return self.factory.wrap(deque.__getitem__(self, 0))

    def pop_request(self):
        return self.factory.wrap(deque.popleft(self))

    def __getitem__(self, key):
        return self.factory.wrap(deque.__getitem__(self, key))

    def __iter__(self):
        return (self.factory.wrap(x) for x in deque.__iter__(self))

    def remove_request(self, request):
        for x in deque.__iter__(self):
            if x.request_id == request.request_id:
                deque.remove(self, x)
                return
        raise ValueError("request not in isolated queue")


def lazy_queue(source, factory):
    return LazyFCFSQueue(source, factory)


def strip_methods(obj):
    for name, value in list(vars(obj).items()):
        if name.startswith("_echo") or (
            callable(value) and callable(getattr(type(obj), name, None))
        ):
            delattr(obj, name)


def clone_scheduler(s, forbidden):
    shell = copy.copy(s)
    km = copy.copy(s.kv_cache_manager)
    ec = copy.copy(s.encoder_cache_manager)
    for obj in (shell, km, ec):
        strip_methods(obj)
    shell.kv_cache_manager = km
    shell.encoder_cache_manager = ec
    memo = {}
    for name in (
        "vllm_config",
        "scheduler_config",
        "cache_config",
        "lora_config",
        "kv_cache_config",
        "kv_events_config",
        "parallel_config",
        "observability_config",
    ):
        value = getattr(s, name, None)
        if value is not None:
            memo[id(value)] = value
    for name in ("structured_output_manager", "kv_event_publisher"):
        value = getattr(s, name, None)
        if value is not None:
            memo[id(value)] = forbidden()
    # Running objects are required; untouched waiting suffix remains source-readonly
    # until native peek/pop. No proxy per-field access on actually scheduled Request.
    reqs = RequestFactory(memo)
    shell.requests = LazyRequestDict(s.requests, reqs)
    shell.running = [reqs.wrap(r) for r in s.running]
    shell.waiting = lazy_queue(s.waiting, reqs)
    shell.skipped_waiting = lazy_queue(s.skipped_waiting, reqs)
    for obj in (shell.requests, shell.running, shell.waiting, shell.skipped_waiting):
        memo[id(obj)] = obj
    # Encoder manager has only these mutable containers in the pinned implementation.
    ec.cached = {k: set(v) for k, v in s.encoder_cache_manager.cached.items()}
    ec.freeable = s.encoder_cache_manager.freeable.copy()
    ec.freed = list(s.encoder_cache_manager.freed)
    memo[id(ec)] = ec
    factory = BlockFactory()
    pool = s.kv_cache_manager.block_pool
    shadow_pool = copy.copy(pool)
    strip_methods(shadow_pool)
    assert (
        not pool.enable_caching
        and not pool.enable_kv_cache_events
        and pool.metrics_collector is None
    )
    q = copy.copy(pool.free_block_queue)
    q.fake_free_list_head = factory.wrap(pool.free_block_queue.fake_free_list_head)
    q.fake_free_list_tail = factory.wrap(pool.free_block_queue.fake_free_list_tail)
    shadow_pool.free_block_queue = q
    shadow_pool.blocks = OverlayList(pool.blocks, factory.wrap)
    shadow_pool.null_block = factory.wrap(pool.null_block)
    shadow_pool.kv_event_queue = list(pool.kv_event_queue)
    shadow_pool.cached_block_hash_to_block = copy.copy(pool.cached_block_hash_to_block)
    shadow_pool.cached_block_hash_to_block._cache = copy.copy(
        pool.cached_block_hash_to_block._cache
    )
    memo[id(pool)] = shadow_pool
    memo[id(pool.null_block)] = shadow_pool.null_block
    # Copy only mutable per-request metadata; immutable specs/configs are shared.
    coordinator = copy.copy(s.kv_cache_manager.coordinator)
    strip_methods(coordinator)
    coordinator.block_pool = shadow_pool
    managers = []
    for manager in s.kv_cache_manager.coordinator.single_type_managers:
        m = copy.copy(manager)
        strip_methods(m)
        m.block_pool = shadow_pool
        m._null_block = shadow_pool.null_block
        m.req_to_blocks = defaultdict(
            list,
            {
                rid: OverlayList(blocks, factory.wrap)
                for rid, blocks in manager.req_to_blocks.items()
            },
        )
        m.num_cached_block = dict(manager.num_cached_block)
        m.new_block_ids = OverlayList(manager.new_block_ids)
        managers.append(m)
    coordinator.single_type_managers = tuple(managers)
    km.coordinator = coordinator
    km.block_pool = shadow_pool
    if km.prefix_cache_stats is not None:
        km.prefix_cache_stats = copy.deepcopy(km.prefix_cache_stats)
    memo[id(km)] = km
    # The guarded scheduler prefix mutates the explicit queue/request/KV/encoder
    # overlays above, plus top-level Scheduler sets. All configuration is read-only.
    # Avoid a generic graph deepcopy (and its reconstruction/dispatch) per decision.
    owned = {"requests", "running", "waiting", "skipped_waiting"}
    for name, value in vars(shell).items():
        if name not in owned and isinstance(value, (dict, list, set, deque)):
            setattr(shell, name, copy.copy(value))
    shell.structured_output_manager = forbidden()
    shell.kv_event_publisher = forbidden()
    cloned = shell
    reqs.memo = None
    assert (
        cloned.requests is not s.requests
        and cloned.kv_cache_manager.block_pool is shadow_pool
    )
    cloned._v20_cow_factory = factory
    cloned._v16_request_factory = reqs
    return cloned
