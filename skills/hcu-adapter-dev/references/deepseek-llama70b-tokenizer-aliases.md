# DeepSeek 70B W8A8: tokenizer mirror identity

## Repository boundaries — 2026-12-15

Keep a Hub repository ID separate from its subfolder. The bare repository
`hygon` with a child named after the checkpoint is not the audited two-part
repository ID. Only a verified local path may derive its identity from a child
directory. Use native path semantics for probing and forward slashes for
matching snapshot components, including on Windows. Never rewrite the arguments
sent to Transformers.

## Effective-directory review follow-up — 2026-12-11

For an existing local tokenizer root, derive the identity from the absolute
directory actually read, including `subfolder`, before case folding. Passing
the target directory, changing into it and passing `.`, or passing its parent
with `subfolder=<checkpoint-name>` must select the same ByteLevel backend,
token IDs and whitespace/Unicode decoding. Do not infer identity from the
parent directory or a reused config. An ordinary child of the target directory
must retain the upstream Llama backend and batch padding behavior. A nonempty
Hub subfolder must not inherit its parent repository's audited root identity.

The original loader still receives the unmodified arguments. Only alias
matching uses the effective directory; upstream patterns, trusted remote-code
precedence, version bounds and ownership checks remain unchanged. Probe local
existence before case folding and do not change the process working directory
inside the bridge. Real offline AutoTokenizer regressions cover relative and
absolute parents, `.`, explicit configs and ordinary local/Hub children.
These CPU checks do not requalify model serving or full HumanEval accuracy.

## Explicit-config identity review follow-up

The audited mirror aliases must match the actual tokenizer argument, not
`config._name_or_path`: callers may supply an empty `LlamaConfig()` or reuse a
configuration from another model. The private config-reader wrapper records
both the original tokenizer argument and its local-directory provenance in a
ContextVar after the original reader succeeds, clearing stale identity before
each read. Only the bridge's aliases use this recorded argument; original
upstream patterns keep their original semantics. Normalize alias comparison
case after probing the original case-sensitive local path. Do not mutate the
caller's config, wrap AutoTokenizer, broaden the allowlist, or change the global
fnmatch module.

Regress both directions with actual AutoTokenizer: the target tokenizer with
empty/unrelated config retains ByteLevel IDs and whitespace/Unicode decoding;
an ordinary local tokenizer or another organization's Hub/cache tokenizer with
a target config keeps its original class, IDs, decode and serialized backend.
Cover local/relative paths, exact Hygon Hub IDs, snapshots, thread-isolated
identity and trusted remote-code precedence with explicit config. These CPU
checks do not requalify historical serving or HumanEval results.

2026-12-10 CPU-only review validation on Transformers 5.20.2 / tokenizers
0.23.3: the new explicit-config cases fail 13/14 on the previous head
`89aa93e6`; after repair, the full tokenizer file passes 67 cases, including
the real Core resolver integration. The dependency-only path passes 64 cases
with the 3 Core integration cases explicitly deselected and Core imports
blocked. The tokenizer, CPU ops, INT8, bootstrap, manifest and packaging
regressions pass 312 cases in separate per-file interpreters; strict L0 is
GREEN with 0 warnings. Torch emits existing JIT deprecation warnings in the
runtime environment. No GPU, model service or HumanEval run is part of this
review repair.

## Hub-ID scope review follow-up

The suffix wildcard must not select another organization's same-named Hub
repository. Keep exact `hygon/<checkpoint>` selection and the audited local
basename, explicit local paths and exact Hygon cache identity. A two-component
relative name or bare basename can also be a Hub ID: qualify every local alias
with an existing local directory instead of accepting it by spelling alone.
Transformers lowercases its
matcher input: do not infer local ownership by searching case-folded directory
names. Its module-private config-reader wrapper delegates to the original
reader unchanged, then retains the original tokenizer argument together with
its local-directory identity in a ContextVar before matching. Check the reader's owner before publication;
retain AutoTokenizer's class/method identity and the standard fnmatch module.

Use actual offline caches for `unrelated-org/<checkpoint>` and
`hygon-fork/<checkpoint>` and compare the original tokenizer class, IDs, decode
and serialized backend before and after installation. Also retain exact Hygon
Hub-ID and snapshot checks, plus nested relative directories with mixed-case
names. Include a remote ID whose lowercased spelling names an existing local
directory: the original Hub ID must still keep upstream routing. Test
case-distinct local parents and thread-isolated provenance as separate cases.
This scoped CPU regression does not requalify the historical full model.

## Hub-cache and normalized-path review follow-up

Core resolves a Hub ID to a local snapshot before AutoTokenizer construction.
Normalize paths only when checking this bridge's three audited aliases and
recover the exact Hygon repository identity only from its standard cache
directory plus `snapshots/<40-hex-commit>`. Preserve unrelated repository and
upstream pattern matching, the standard-library matcher, loader function
identity and remote-code precedence. Refuse a foreign module-scoped matcher;
never patch the global fnmatch module or edit Core/checkpoint files.

The regression constructs a real offline Hub cache, executes Core's actual
`resolve_tokenizer_args`, then checks AutoTokenizer ByteLevel IDs and Unicode,
spaces and newlines. Also cover trailing `/`, `/.` and unrelated cache names.
These CPU regressions do not requalify historical model serving or HumanEval.
The pinned tokenizer CPU job runs `test_tokenizer_alias_bridge.py` in full.
The vLLM host lane runs `test_vllm_tokenizer_alias_bridge.py` against the real
Core registry and an offline Hub cache. Both modules exclude the SGLang host
before importing tokenizer dependencies.

## Ownership and scope

Transformers 5.20.2 already routes `deepseek-ai/deepseek-r1-distill-llama-*`
through `TokenizersBackend`. Its built-in Llama tokenizer reconstructs a
Metaspace decoder, whereas this checkpoint serializes ByteLevel. The original
allowlist misses the Hygon quantized mirror and its local directory basename.
Unadapted `hello world\n中文` roundtrips to `helloworld` on this deployment.

`bridges/vllm_tokenizer_aliases.py` adds only the exact Hygon 70B W8A8 identity
and matching local basename to the existing upstream list. It runs from the
vLLM general-plugin initialization before model/tokenizer construction.
Core, Transformers files, checkpoint metadata, loader/class identities and
original list entries remain unchanged. Transformers retains remote-code,
revision/cache, configuration and tokenizer dispatch ownership. Do not add all
Llama model types or replace the global `hf` provider to solve a mirror alias.

The bridge is limited to supported Transformers `>=5.16.1,<5.21.0`, requires the
audited upstream list contract, and rejects list drift before publication.
It does not enable later dependency versions. A fresh-process
`HCU_DISABLE_OPS=vllm_tokenizer_aliases` restores unadapted upstream routing;
this is a diagnostic rollback, not a passing model configuration. Other models
or a same-named checkpoint with different tokenizer assets need a new audit.

For parent-directory launches, also retain the exact bare-basename alias
`deepseek-r1-distill-llama-70b-quantized.w8a8`. Patterns containing `/` cannot
match the bare model directory passed from its parent. The real AutoTokenizer
regression covers absolute paths, bare relative names and `./`-relative paths
with identical whitespace/Unicode/code input IDs and ByteLevel decode results.
Do not generalize this exception to all Llama tokenizers or parent path names.
This review follow-up passes the 15-case tokenizer suite on Transformers
5.20.2 / tokenizers 0.23.3 with GPUs hidden. It does not repeat service or the
full-model historical qualification below.

## Regression and deployment gates

`tests/adapter/test_tokenizer_alias_bridge.py` uses actual AutoTokenizer and
serialized tiny tokenizers: whitespace/Unicode, exact IDs, retained callable
identity, idempotence, unrelated Llama routing, trusted custom tokenizer,
disabled operation and unknown-list rejection. Its independent CPU CI job
pins Transformers 5.20.2 and tokenizers 0.23.3 without importing HCU runtime.

For an actual deployment, keep the original TP2/BF16/FLASH_ATTN/E4M3/HND,
prefix-caching, 131072 context, 16384 batch and 64 sequence contract. Verify
HTTP tokenize/detokenize against the serialized ByteLevel backend before
running full HumanEval 164. A tokenizer unit test is not service or model
qualification. Historical 152/164 obtained with a modified Core does not
validate the clean-Core branch. Source-bound measurements are recorded below;
raw predictions and runtime receipts remain outside the repository.

## Verified clean-Core run — 2026-12-10

Core `3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d` remains clean. nmz30/BW1100
actual gfx938, TP2 on two physical GPUs only; original launch parameters remain
unchanged. Target Transformers 5.20.2 / tokenizers 0.23.3 are not upgraded.
The final branch combines the scoped mirror aliases and graph-safe dense INT8
port with the paired Plugin; acceptance belongs to this integrated combination.

Fresh HumanEval pass@1: **151/164 (92.0731707317%)**, exit 0, 164 unique
predictions and finalized reviews, matching the preserved 0.28 baseline
**151/164 (92.0731707317%)**. No aggregate decline or claimed improvement;
there are four per-task regressions and four improvements. Target has 10
max_tokens truncations versus baseline 11. Two regressions are truncations,
one is generated Python syntax and one a nonterminating generated algorithm
caught by the unchanged four-second scorer. Do not edit predictions or relax
that timeout. Generation remains seed 42, batch 8, temperature 0, top_p 1,
max_tokens 30000, request timeout 6000 seconds. Benchmark input SHA256:
`037b7319646c84bda46d7572427cb18500acd48697976951fdd044acf63a9034`.

Original service/HTTP tokenizer, prefix hit delta 1536, actual 64-way running,
finite logprobs and 131072-token boundary all pass. Native INT8: 32 passed;
E4M3 model-geometry suite: 101 passed; Plugin portable: 202 passed. No native
component result is substituted for the full 164-task evaluation. Four optional
startup environment-summary diagnostics fail identically on untouched fork base
603274d; they remain documented rather than counted as passing.

Evidence: project `run/clean-core-20261210_101600`, including raw predictions,
reviews, commands, protocol checks and source/native hashes. This is source
Python overlay plus installed native qualification, not a complete rebuilt-wheel
model qualification or a speedup claim. The payload-only Adapter wheel test
passes for both native sources. Historical modified-Core 152/164 is not this
run's score. See the external final delivery receipt for the committed heads.
