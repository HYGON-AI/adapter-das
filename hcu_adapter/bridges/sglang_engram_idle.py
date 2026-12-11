import logging

from hcu_adapter import registry


TARGET = "sglang.srt.layers.engram.EngramHasher.forward"


def around_forward(original_fn, self, input_ids, forward_batch):
    if not forward_batch.forward_mode.is_idle():
        return original_fn(self, input_ids, forward_batch)
    import torch

    assert self.history is not None, "EngramHasher.init_history was not called"
    return input_ids.new_zeros(
        (input_ids.shape[0], self.primes.shape[0], self.offsets.shape[1]),
        dtype=torch.int64,
    )


def install():
    import torch

    if not torch.version.hip:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if any(hook is around_forward for _, hook, _ in HookRegistry._hooks.get(TARGET, ())):
        return
    if TARGET in HookRegistry._patched:
        raise RuntimeError("Engram IDLE compatibility must register before plugin hooks apply")
    HookRegistry.register(TARGET, around_forward, HookType.AROUND)
    registry.register(
        "platform_detect", around_forward, target=TARGET,
        mechanism=registry.MECH_SEAM,
        detail="SGLang padded IDLE hashes without reading or committing request history",
    )
    # install confirmation: INFO per the startup-log policy (governance §4);
    # the hook shows up in the per-op runtime table as platform_detect
    logging.getLogger("hcu.adapter").info(
        "HCU adapter: Engram padded-IDLE compatibility hook registered"
    )
