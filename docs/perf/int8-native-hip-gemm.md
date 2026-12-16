# Native INT8 HIP GEMM for gfx938 decode

The vLLM bridge selects the native provider by default for supported shapes.
It checks the shape before loading the library. A miss keeps the existing
fallback and can reuse the expanded per-token and per-channel scales.
The Python module is named `int8_hip_gemm_cpp` to avoid colliding with the
compiled library. The wheel includes the HIP source for on-demand compilation.

## Stream capture and fallback

Both the bridge and direct GEMM calls use the input tensor's device. A cold
call during graph capture declines before accessing source or cache files.
Warm up outside capture to make the native provider available during capture.
A missing compiler, inaccessible cache, or missing launch symbol disables
this optional provider for the process. Errors from a device capture query
or an admitted kernel launch propagate to the caller.

Vector output stores require 16-byte pointer alignment. Unaligned rows and
tails use scalar stores. Grid arithmetic uses 64-bit intermediates. Python
and the C entry point reject tile offsets beyond the 32-bit indexing limit.
The provider resolves negative tensor views before passing physical addresses
to HIP. The separate v3.1 change owns Markov and hipBLASLt capture grouping.

## Validation on 2026-12-15

On gfx938, all nine tests in `tests/kernels/test_int8_hip_gemm.py` passed,
including cold capture and warm launch with a different current device.
The bridge, capture contract and packaging suites passed 65 CPU tests.

An additional sweep covered all 14 kernel variants, offset pointers, odd
output widths, and absent, BF16 and FP32 bias. The 255 admitted calls matched
the BF16 reference exactly and 12 unsupported cases declined as expected.
The inputs used bounded integers, power-of-two scales and exactly representable
biases. Changing inputs between two graph replays for each of 13 supported
shapes produced 26 matching outputs. The automatic selector declined
`M=48, N=K=5120`. These checks cover the GEMM and its dispatch. Full-model
accuracy and throughput require separate measurements.

The original kernel corrections were taken from the applicable portions of
`0abba81647979711ea5adabb2bb4c3f3de6402c7`.
