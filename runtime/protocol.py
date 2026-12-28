"""Runtime type/config binding for the deliberately narrow read-only KV screen."""


def verify_protocol(de):
    from vllm.v1.core.sched.request_queue import FCFSRequestQueue
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    s = de.s
    c = de.core.vllm_config
    km = s.kv_cache_manager
    failures = []
    if getattr(s.policy, "value", s.policy) != "fcfs" or not isinstance(
        s.waiting, FCFSRequestQueue
    ):
        failures.append("FCFS")
    if km.enable_caching or c.cache_config.enable_prefix_caching:
        failures.append("PREFIX_CACHE")
    if getattr(c, "speculative_config", None) is not None:
        failures.append("SPECULATIVE")
    if (
        getattr(c, "kv_transfer_config", None) is not None
        or getattr(s, "connector", None) is not None
    ):
        failures.append("CONNECTOR")
    if getattr(c.scheduler_config, "async_scheduling", False):
        failures.append("ASYNC_SCHEDULING")
    managers = km.coordinator.single_type_managers
    if (
        len(managers) != 1
        or type(managers[0]) is not FullAttentionManager
        or type(managers[0].kv_cache_spec) is not FullAttentionSpec
    ):
        failures.append("NOT_SINGLE_FULL_ATTENTION")
    if (
        getattr(km.coordinator, "dcp_world_size", 1) != 1
        or getattr(km.coordinator, "pcp_world_size", 1) != 1
    ):
        failures.append("DISTRIBUTED_KV")
    return dict(
        verified=not failures,
        failures=failures,
        scope="runtime config and native manager binding, not generic P feasibility",
    )
