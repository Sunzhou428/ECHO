"""Set encoder cache capacity independently of per-step compute capacity."""


def install(slots):
    from vllm.config.scheduler import SchedulerConfig

    original = SchedulerConfig.__post_init__

    def post_init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.encoder_cache_size = slots

    SchedulerConfig.__post_init__ = post_init
