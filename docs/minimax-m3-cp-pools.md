# MiniMax-M3 CP pool accessors

SGLang 1.0.0 publishes the outer MiniMaxHybridAttnBackend in ForwardContext.
Zigzag CP materialize_full_kv reads get_kv_layers(), which derives the layer
router from that backend's token_to_kv_pool. The installed class only exposes
dense/sparse/runner_ids, although its dense backend owns both pools. The first
real CP execution therefore raises AttributeError before attention runs.

prefill_cp installs a post-import repair for that exact class. Missing
token_to_kv_pool and req_to_token_pool references delegate to dense on access.
Non-data descriptors let upstream instance assignments take precedence and
follow replacement of dense pools. Existing class attributes are preserved.
Registration precedes publication, is idempotent, and uses the existing
platform_detect compatibility record. There is no new environment variable,
no cache allocation/copy, kernel replacement or SGLang source write.

The repair is installed before the legacy HCU_PREFILL_CP gate: SGLang 1.0
selects CP through public configuration and no longer accepts the old CP_V2
environment switch. Disabling CP is not evidence that this contract works.

Regression tests use the real MiniMax hybrid constructor and ForwardContext
getters with lightweight pool stand-ins. The pre-fix two-case run reproduced
the serving AttributeError twice. The complete regression also checks pool
replacement, upstream assignments, existing class attributes, repeated
installation and registration failure without publication. These tests do
not qualify model accuracy or distributed execution by themselves.

The five pool regressions, 38 CPU operator tests and L0 passed using the
checkout overlay. Generating the tier matrix without that overlay initially
read the installed adapter catalog; it was regenerated with the checkout's
catalog. On 2026-12-23 the checkout was fast-forwarded to upstream
`release/sglang_v1.0.0@b6c8735`; the local pool repair remained necessary.
The five pool regressions and L0 passed again in the SGLang 1.0.0 container.

On nmz26, gfx938, eight BW1100 96G cards, container
sglang_1.0.0_ycy_minimaxm3, the pool repair let real CP reach dense attention:
the first FA3 segment has 12/13 local rows per rank instead of the full
198-token prewarm. The next failure was the plugin's missing sparse CP hook,
which sent 32 local KV rows to 198 global slots. That is a separate plugin
entry-point repair. Restarting after that fix hit OOM during weight creation
while another container loaded an eight-card GLM task. On 2026-12-21 the
combined checkout subsequently completed seven P generation checks with CP8
active. On 2026-12-23, after the adapter was synchronized to `b6c8735`
and the plugin to `a4288e0`, the eight-card P service passed 7/7 generation
checks, including 6192 prompt tokens and concurrent requests. All eight ranks
reported active query-sharded Zigzag sparse prefill. The separate D service
also passed 7/7 checks with its target and EAGLE3 graphs captured. These are
functional checks, not throughput, TTFT or complete model accuracy results.
Raw logs remain outside this repository under
`release_1.0.0_m3/diagnostics/upstream-sync-20261223/`.

On 2026-12-25 the topic branch was rebased onto adapter upstream `00540f1`.
The five pool regressions and L0 passed in the SGLang 1.0.0 container using
the checkout overlay. All eight nmz26 cards were occupied during PR preparation,
so the rebased adapter/plugin combination has not yet received another eight-card
service run. The preceding 7/7 result belongs to the pre-rebase upstream pair.
