# Qwen3.8 Flash-Next PLE checkpoint compatibility

This candidate restores the prefill-history export missing from Core's AMD
`Qwen4ExpPLELayer`. Core's NVIDIA PLE path already supplies the equivalent
contract. Adapter owns this platform parity fix; the Plugin does not install
another scheduler, cache manager, state exporter or state-copy kernel.

The inspected runtime is vLLM
`0.33.0+dtk2610.torch2130.2611101131.g7364da`. Constructor, state shape and
convolution dispatch must match their audited AST fingerprints before publication.
The existing convolution runs unchanged, then delegates history export to Core's
`MambaPrefillCheckpointExporter`. The physical manager page and shared config are
preserved. Decode-only calls do not export a prefill checkpoint. Mixed batches
retain Core's original non-speculative row mapping.

Default selection is `stock`. To request the candidate using the existing
`HCU_CONFIG` mechanism:

```yaml
version: 1
ops:
  vllm_qwen4_ple_checkpoint: core
```

`HCU_DISABLE_OPS=vllm_qwen4_ple_checkpoint` selects stock in a fresh process.
The effective implementation and source fingerprint participate in Core's
compile factors. Changing policy or an installed binding requires restart;
health checks cannot repair a failed owner. A healthy fork activates its own
inherited binding before use. Newer Core implementations retain their ownership.

Validation is pending. CPU publication/delegation tests do not qualify real
MambaSpec negotiation, native export, changing-input Graph replay, MTP, sibling
prefix reuse, checkpoint loading or HumanEval accuracy. The final model probe
must use `--prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint` and
record every cache group's effective page, owner/junction/sibling hit deltas,
output equality and the exact runtime sources.
