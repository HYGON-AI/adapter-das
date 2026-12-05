# Qwen4 fused QK on HCU

Qwen4-Exp on SGLang v0.5.22 uses `fused_qk_rmsnorm_rope_gate`. Its PDL decision relies on the numerical CUDA capability returned by Torch. HCU devices can report a CUDA-compatible capability, but the DTK Triton backend does not support the CUDA programmatic dependent launch operation.

The SGLang vendor bridge registers a HIP-only post-import callback on the fused QK module. Before the first caller can use the module, the callback records `sglang_fused_qk_pdl` in the runtime registry and clears the PDL scheduling bit. The same QKV/RMSNorm/RoPE/gate implementation is retained, including previously loaded callable references. CUDA is unaffected; no SGLang source or model weight is changed. Import/presence failures are handled by the adapter's startup guard, not by substituting a numerical result.

The companion plugin owns checkpoint normalization, parser registration, QSA MTP windows, and optional operator routes. The maintained launch and GSM8K reproduction instructions are in the companion plugin's `examples/qwen4` directory. Adapter-only tests cover HIP/CUDA gating, ordinary import after installation, and repeated installation; the model-level evidence belongs to the tested pair of commits and configuration, not to the adapter alone.


## gfx936 verification

On eight gfx936 devices with DTK 26.10 and official SGLang v0.5.22, the
`AMDGPU_TARGETS=gfx936 MAX_JOBS=8 python3 setup_hip.py build_ext --inplace`
build loaded into all eight TP workers. The startup probe confirmed
`sglang_fused_qk_pdl` was registered and `_ENABLE_PDL` was disabled. A BF16
native dispatcher call matched its reference and the import/callable-preservation tests passed. Existing
BoltOps QSA prefill MQA was exercised with BF16 4×128 query heads and matched
the Torch reference for four ragged shapes. Nine vendor contract tests passed,
including variable-data decode graph replay and the kill switch.

The combined Qwen4 TP8 + NEXTN serving lane passed GSM8K (1,278/1,319, zero
request/scoring errors). See the Plugin's `examples/qwen4/README.md` for the
tested pair, actual operators, and architecture-specific support boundaries.
