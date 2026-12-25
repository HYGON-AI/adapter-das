# vLLM 0.33 strict preload on stock Core

The paired Plugin requests an explicit HCU provider through the existing
extension lifecycle. Adapter owns the host entry points. On OpenDAS 6d95a597,
the preload CLI imports its process target inside cmd after discovery. The
target has no provider registry. The Adapter checks its signature and owner,
registers one importable spawn target and calls general plugin discovery in
each child before creating the daemon. The CLI retains rank placement, seed
configuration, rendezvous, supervision and readiness.

Only the strict preload entry requires an explicit request. The paired
Plugin registers the public UnquantizedFusedMoEMethod OOT independently
via das_hcu_aiter_ep4, including for ordinary disk loading.
The registry key stays UnquantizedFusedMoEMethod. The custom_ops switch
and compilation statistics keep the public name unquantized_fused_moe.
It reuses the HCU raw layout provider. For admitted EP4 shapes it builds a
registered mask from Core's local placement during weight creation, including
the final zero sentinel. Existing Core masks are preserved. The expert map
and global ROCm AITER selection remain Core-owned.

Check both an unrequested process and a fresh spawned process. Exercise the
two admitted gfx938 shapes, wrong geometries, non-EP and alternate backends.
Verify real changed-input Graph replay, IPC restart and model quality before
promoting the candidate. Retire the spawn bridge if Core adds a provider
factory, and the OOT when it accepts provider-specific masks and IPC.
