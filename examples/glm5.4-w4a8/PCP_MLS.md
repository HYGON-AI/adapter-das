# GLM-5.4 PCP8 + EP8 with DeepGEMM W4A8 MLS

Use the [C4 launch and qualification procedure](PCP_C4.md) with the 08 static placement, matching HIPC owner and a fresh run directory. Build the additional library in the same container before starting the consumer.

The tested combination is gfx938, DTK 26.10, AICC 22, DeepGEMM 2.1.0+dtk2610.torch2130.2612231214.gecffa9 and [DeepGEMM sources at 03122cd](https://github.com/HYGON-AI/deepgemm-das/tree/03122cd883a791198e237128537fd48be4c783f3). The MLS sources match ecffa9a. Use AICC for the MLS translation unit. DCC 17 produced nonfinite results on the 6144 × 2048 specialization in the same container.

```bash
pl=vllm-plugin-das/adapter_extension/src/hcu_vllm_das
export GLM54_MLS_LIB="$PWD/$RUN/glm54_mls.so"
export GLM54_C4_EP_SCHEDULE=1
python3 "$pl/csrc/build_glm54_mls.py" repos/deepgemm-das "$GLM54_MLS_LIB"
```

All eight ranks must share the same settings. Each rank allocates about 1.78 GiB of IPC and local workspace. The 2048-row capacity handles the 6144-row suffix in three calls. Never retry a partially submitted collective on the same ring.

To enable the compact schedule on the consumer, set `GLM54_MLS_COMPACT=1` alongside `GLM54_MLS_LIB`. Leave the owner unchanged. This option requires the validated 2048-row layout, including its fixed header, local offsets and prepare kernel. The attention and restoration scratch views occupy two 576 MiB slices of the local dynamic pool, starting 64 KiB past its base. Only the caller stream can use these views or run MLS. The shared stream repacks one layer at a time into a separate 595 MiB buffer during attention. The shared expert runs on the caller stream so its input and output can be recycled in stream order. That stream waits for repacking before entering MLS. Short inputs and the prefix use paired 16-SM DeepEP configurations.

Without the compact flag, the original MLS schedule uses two separate C4 scratch buffers to repack each layer while computing the shared expert. Both operations finish before the cross-rank kernel starts. With many layers queued this schedule can retain large activation buffers on two streams. Use `GLM54_C4_TIMING=1` with the compact flag to check per-rank join and MLS intervals. MLS intervals include cross-rank waits and output allocation.

Verify the library and source hashes in human/candidate.sha256 and the worker logs for GLM54_MLS launched with both row counts on all ranks. Short inputs and prefix construction keep their previous paths. HumanEval alone cannot qualify the MLS kernels. Validate outputs against NormalEP on the actual model shapes before benchmarking.

To roll back, unset GLM54_MLS_LIB on a new consumer and keep the same 08 static HIPC preload. Keep each run's binaries in its own directory.
