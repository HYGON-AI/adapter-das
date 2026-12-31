# SPDX-License-Identifier: Apache-2.0
"""Verify MTP server layouts independently of accuracy and KV transfers."""
import argparse
import ast
import io
import json
import math
from pathlib import Path
import re
import tokenize

# Keep single-node reference profiles separate from disaggregated KV transfer.
PROFILES = {
    "tp": ("tensor_parallel_size", None, None),
    "pcp": ("prefill_context_parallel_size", "deepep_high_throughput", "DeepEPHT"),
    "dp": ("data_parallel_size", "deepep_low_latency", "DeepEPLL"),
    "ifb": ("data_parallel_size", "allgather_reducescatter", "AgRs"),
}
# EvalScope verifies the entire TP+EP group, optionally combined with PP or DCP.
TP_EP_AXES = {
    "tp-ep": "tensor_parallel_size",
    "pp": "pipeline_parallel_size",
    "dcp": "decode_context_parallel_size",
}
_MANAGER = re.compile(r"\bUsing (\w+) all2all manager\.")
_STARTUP = r"\[(?:entrypoints/common/)?startup\.py:\d+\] non-default args:"

# Core 0.36 logs AttentionConfig as a dataclass, including Python Enum reprs.
# Only accept known Core enum reprs. Each probe constrains its own worker backend.
_MLA_ENUMS = {
    ("<AttentionBackendEnum.FLASHMLA_SPARSE: "
     "'vllm.v1.attention.backends.mla.flashmla_sparse.FlashMLASparseBackend'>"): "FLASHMLA_SPARSE",
    "<AttentionBackendEnum.FLASHMLA: 'vllm.v1.attention.backends.mla.flashmla.FlashMLABackend'>": "FLASHMLA",
    "<AttentionBackendEnum.TRITON_MLA: 'vllm.v1.attention.backends.mla.triton_mla.TritonMLABackend'>": "TRITON_MLA",
}
_DYNAMIC_SHAPES = tuple(
    f"<DynamicShapesType.{kind.upper()}: '{kind}'>"
    for kind in ("backed", "unbacked", "backed_size_oblivious")
)
_ATTENTION_FIELDS = frozenset("""
    backend minimax_m3_msa_decode_backend backend_per_kind flash_attn_version
    flash_attn_max_num_splits_for_cuda_graph tokenspeed_mla_min_split_kv
    tq_max_kv_splits_for_cuda_graph use_trtllm_attention disable_flashinfer_q_quantization
    mla_prefill_backend use_prefill_query_quantization flashinfer_paged_backend trtllm_ragged_backend
    indexer_kv_dtype indexer_decode_cp indexer_sparse_logits indexer_logits_dtype
    sparse_mla_shard_q sparse_mla_shard_q_mode sparse_mla_shard_q_min_tokens minimax_m3_indexer_cp
    hisparse_config use_non_causal sparse_mla_force_mqa sparse_mla_prefill_workspace_factor
    flex_attn_block_m flex_attn_block_n flex_attn_q_block_size flex_attn_kv_block_size
""".split())


def strip_log_colors(text):
    """Normalize Core formatter colors only after checking raw snapshot identity."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def _hisparse_config(node):
    """Decode only Core 0.36's nested HiSparseConfig repr, never invoke it."""
    if isinstance(node, ast.Constant) and node.value is None:
        return node
    fields = {"device_buffer_size", "eager_host_mirror", "auto_total_host_mem_gib"}
    if (not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name)
            or node.func.id != "HiSparseConfig" or node.args or len(node.keywords) != len(fields)
            or {kw.arg for kw in node.keywords} != fields
            or not all(isinstance(kw.value, ast.Constant) for kw in node.keywords)):
        raise ValueError("invalid HiSparseConfig")
    values = {kw.arg: kw.value.value for kw in node.keywords}
    size, budget = values["device_buffer_size"], values["auto_total_host_mem_gib"]
    if (type(values["eager_host_mirror"]) is not bool
            or (size is not None and (type(size) is not int or size <= 0))
            or (budget is not None and (type(budget) is not float or not math.isfinite(budget) or budget <= 0))):
        raise ValueError("invalid HiSparseConfig option")
    return ast.Dict(keys=[ast.Constant(kw.arg) for kw in node.keywords],
                    values=[kw.value for kw in node.keywords])


def _startup_tree(text, *, topology_only=False):
    if "AttentionConfig(" not in text and not (topology_only and "<DynamicShapesType." in text):
        return ast.parse(text, mode="eval").body
    # Enum reprs are not Python expressions. Mask only unquoted occurrences,
    # preserving source positions. An unresolved name still fails literal_eval.
    masked = list(text)
    # Rust topology checks do not consume compilation_config. Leave these
    # enums as unresolved names so they cannot masquerade as literal options.
    enums = (*_MLA_ENUMS, *_DYNAMIC_SHAPES) if topology_only else _MLA_ENUMS
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.string == "<":
            pos = token.start[1]
            for raw in enums:
                if text.startswith(raw, pos):
                    masked[pos:pos + len(raw)] = "_" * len(raw)
    node = ast.parse("".join(masked), mode="eval").body

    def backend(value):
        if isinstance(value, ast.Name):
            name = _MLA_ENUMS.get(ast.get_source_segment(text, value))
            if name:
                return ast.Constant(name)
        raise ValueError("unknown attention backend enum")

    if not isinstance(node, ast.Dict):
        return node
    for index, (key, value) in enumerate(zip(node.keys, node.values)):
        if ast.literal_eval(key) != "attention_config" or not isinstance(value, ast.Call):
            continue
        if (not isinstance(value.func, ast.Name) or value.func.id != "AttentionConfig"
                or value.args or not value.keywords):
            raise ValueError("invalid AttentionConfig")
        names = [kw.arg for kw in value.keywords]
        if len(set(names)) != len(names) or not set(names) <= _ATTENTION_FIELDS:
            raise ValueError("unknown or duplicate AttentionConfig field")
        for kw in value.keywords:
            if kw.arg == "backend":
                if not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                    kw.value = backend(kw.value)
            elif kw.arg == "backend_per_kind":
                if (not isinstance(kw.value, ast.Dict)
                        or [ast.literal_eval(k) for k in kw.value.keys] not in ([], ["mla_attention"])):
                    raise ValueError("invalid MLA attention override")
                kw.value.values = [backend(v) for v in kw.value.values]
            elif kw.arg == "hisparse_config":
                kw.value = _hisparse_config(kw.value)
            elif not isinstance(kw.value, ast.Constant) or type(kw.value.value) not in (type(None), str, bool, int):
                raise ValueError("expected a literal AttentionConfig option")
        node.values[index] = ast.Dict(keys=[ast.Constant(name) for name in names],
                                      values=[kw.value for kw in value.keywords])
    return node


def _startup(log, *, layerwise=False, fields=None):
    entries = re.findall(_STARTUP + r" (\{.*\})", strip_log_colors(log))
    if len(entries) != 1 or len(entries[0]) > 65536:
        raise ValueError("expected one vLLM 0.36 server startup")
    try:
        node = _startup_tree(entries[0], topology_only=fields is not None)
        if fields is not None and isinstance(node, ast.Dict):
            # CLI options unrelated to topology may be dataclass reprs.
            # Read only requested literal values, never evaluate constructors.
            keys = [ast.literal_eval(k) for k in node.keys]
            if not all(isinstance(k, str) for k in keys) or len(set(keys)) != len(keys):
                raise ValueError("invalid startup keys")
            return {k: ast.literal_eval(v) for k, v in zip(keys, node.values) if k in fields}
        # Core logs a dataclass repr. Accept only literal keyword values in
        # the transfer field. Never import or execute a logged constructor.
        if layerwise and isinstance(node, ast.Dict):
            for index, (key, value) in enumerate(zip(node.keys, node.values)):
                if (ast.literal_eval(key) == "kv_transfer_config" and isinstance(value, ast.Call)
                        and isinstance(value.func, ast.Name) and value.func.id == "KVTransferConfig"
                        and not value.args and all(k.arg for k in value.keywords)):
                    node.values[index] = ast.Dict(
                        keys=[ast.Constant(k.arg) for k in value.keywords],
                        values=[k.value for k in value.keywords],
                    )
        for item in ast.walk(node):
            if isinstance(item, ast.Dict) and len({ast.literal_eval(k) for k in item.keys}) != len(item.keys):
                raise ValueError("duplicate field")
        args = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, RecursionError, tokenize.TokenError) as exc:
        raise ValueError("invalid vLLM startup arguments") from exc
    if not isinstance(args, dict):
        raise ValueError("expected a vLLM startup argument map")
    return args


def check_layout(log, model, layout, size, width):
    """Reject a different run, a mixed layout or a backend that did not initialize."""
    args = _startup(log)
    if args.get("kv_transfer_config"):
        raise ValueError("expected a single-node model without KV transfer")
    return _check_axes(log, args, model, layout, size, width)


def _check_axes(log, args, model, layout, size, width, *, tp=None):
    composite = layout in TP_EP_AXES
    axis, backend, manager = (TP_EP_AXES[layout], None, None) if composite else PROFILES[layout]
    if args.get("model") != model or args.get("nnodes", 1) != 1:
        raise ValueError("unexpected model or node count")
    axes = {entry[0] for entry in PROFILES.values()} | set(TP_EP_AXES.values())
    expected = {axis: size}
    if composite and axis != "tensor_parallel_size":
        if not tp or tp < 2 or size < 2 or (layout == "dcp" and tp % size):
            raise ValueError("invalid TP or DCP group size")
        expected["tensor_parallel_size"] = tp
    if size < 2 or any(args.get(key, 1) != expected.get(key, 1) for key in axes):
        raise ValueError("parallel sizes do not match the selected profile")
    if args.get("enable_expert_parallel", False) != (composite or bool(backend)):
        raise ValueError("unexpected expert parallel setting")
    if backend:
        # Core omits default options from startup. Only the IFB reference
        # accepts auto, and it still needs the resolved communication manager.
        requested = args.get("all2all_backend", "auto")
        if requested != backend and not (layout == "ifb" and requested == "auto"):
            raise ValueError(f"unexpected all2all backend for {manager} manager")
        if set(_MANAGER.findall(log)) != {f"{manager}All2AllManager"}:
            raise ValueError(f"missing or conflicting {manager} manager")
    spec = args.get("speculative_config") or {}
    if (not isinstance(spec, dict) or width < 1 or spec.get("method") != "mtp"
            or spec.get("num_speculative_tokens") != width):
        raise ValueError("MTP configuration mismatch")
    if not args.get("cudagraph_metrics") or args.get("enforce_eager"):
        raise ValueError("graph dispatch metrics required")
    return size if axis == "data_parallel_size" else 1


def _tp_ep_request(args, model):
    """Resolve the pre-engine CLI log using Core's public serving options."""
    checkpoint = args.get("model")
    if not isinstance(checkpoint, str) or not checkpoint or args.get("model_tag") not in (None, checkpoint):
        raise ValueError("missing or conflicting model path")
    # ModelConfig and the Prometheus model_name label use only the first alias.
    alias = args.get("served_model_name")
    if isinstance(alias, list):
        if not all(isinstance(name, str) and name for name in alias):
            raise ValueError("invalid served model names")
        alias = alias[0] if alias else None
    if (alias is not None and not isinstance(alias, str)) or (alias or checkpoint) != model:
        raise ValueError("expected the first served model name or the default model path")

    # startup.py runs before EngineArgs.create_speculative_config merges CLI
    # shortcuts. Reject duplicates even if one spelling uses a hyphen.
    raw = args.get("speculative_config")
    if raw is None:
        raw = {}
    if not isinstance(raw, dict) or not all(isinstance(key, str) for key in raw):
        raise ValueError("invalid speculative configuration")
    spec = {key.replace("-", "_"): value for key, value in raw.items()}
    if len(spec) != len(raw):
        raise ValueError("duplicate speculative option")
    for flag, key in (("spec_method", "method"), ("spec_model", "model"),
                      ("spec_tokens", "num_speculative_tokens")):
        if args.get(flag) is not None:
            if key in spec:
                raise ValueError(f"conflicting speculative option {flag}")
            spec[key] = args[flag]
    return checkpoint, spec


def graph_output_rank(case):
    """Match MultiprocExecutor._get_output_rank within each DP group."""
    return (case.get("pp", 1) - 1) * case.get("pcp", 1) * case["tp"]


def worker_dispatches(before, delta):
    """Reject detached rows, restarts and non-output ranks even without metrics."""
    if not before.endswith("\n") or not delta.endswith("\n"):
        raise ValueError("incomplete graph worker log record")
    before, delta = (strip_log_colors(log) for log in (before, delta))
    worker = r"^(\((?:Worker|EngineCore)\w* pid=\d+\)) "
    record = (worker + r"INFO [\d:., -]+\[vllm_graph_worker\.py:\d+\] "
              r"HCU worker dispatch dp=(\d+) rank=(\d+) - Mode: \S+ \*\*CUDAGraph Stats:\*\* "
              r"\| \d+ \| \d+ \| \d+ \| (?:CUDAGraphMode\.)?(?:FULL|PIECEWISE|NONE) \| 1 \|\r?$")
    workers = re.findall(record, delta, re.MULTILINE)
    dispatch = {dp for _, dp, _ in workers}
    if (not workers or len(workers) != delta.count("**CUDAGraph Stats:**")
            or len(set(workers)) != len(dispatch) or len({w[0] for w in workers}) != len(dispatch)):
        raise ValueError("unknown or ambiguous graph worker")
    _check_graph_workers(before, delta, workers)
    return dispatch


def _check_graph_workers(before, delta, workers):
    """Bind each Rust dispatch to Core's last PP stage in its own DP group."""

    # Core logs these resolved dimensions once per node. PCP is absent from
    # the engine repr, so read it from the same launch's non-default arguments.
    init = "Initializing a V1 LLM engine"
    configs = re.findall(
        r"^\((EngineCore(?:_DP0)?) pid=[1-9]\d*\) INFO [\d:., -]+\[(?:v1/engine/)?core\.py:\d+\] "
        r"Initializing a V1 LLM engine .*?, tensor_parallel_size=(\d+), "
        r"pipeline_parallel_size=(\d+), data_parallel_size=(\d+), decode_context_parallel_size=(\d+),",
        before, re.MULTILINE)
    if (len(configs) != 1 or before.count(init) != 1 or init in delta
            or " is assigned as DP rank " in delta or "non-default args:" in delta):
        raise ValueError("missing or changed graph worker topology")
    engine, *sizes = configs[0]
    tp, pp, dp, dcp = map(int, sizes)
    dims = dict(tensor_parallel_size=tp, pipeline_parallel_size=pp,
                data_parallel_size=dp, decode_context_parallel_size=dcp)
    args = _startup(before, fields={*dims, "prefill_context_parallel_size", "enable_expert_parallel",
                                    "distributed_executor_backend"})
    pcp = args.get("prefill_context_parallel_size", 1)
    ep = args.get("enable_expert_parallel", False)
    if (type(pcp) is not int or type(ep) is not bool or min(tp, pp, dp, dcp, pcp) < 1
            or tp % dcp or engine != ("EngineCore_DP0" if dp > 1 else "EngineCore")
            or any(k in args and (type(args[k]) is not int or args[k] != v) for k, v in dims.items())):
        raise ValueError("conflicting graph worker dimensions")

    # ParallelConfig defaults to uni only for a single rank across DP. An
    # explicit mp still spawns a worker, with no coordinate suffix without EP.
    single = tp * pp * pcp * dp == 1
    backend = args.get("distributed_executor_backend")
    if single and backend not in (None, "uni", "mp"):
        raise ValueError("unknown single-rank graph worker executor")
    in_process = single and backend != "mp"
    rank = graph_output_rank(dict(tp=tp, pp=pp, pcp=pcp))
    # On larger topologies 'Worker' is also used before group initialization.
    worker = r"Worker(?:_\w+)?" if single and not ep else r"Worker_\w+"
    label_pattern = re.compile(rf"^\(({worker}|EngineCore(?:_DP\d+)?) pid=([1-9]\d*)\) ", re.MULTILINE)
    # A warmup receipt cannot establish its own source's identity.
    labels = {match.groups() for line in before.splitlines()
              if "HCU worker dispatch" not in line and (match := label_pattern.match(line))}
    if not set(label_pattern.findall(delta)) <= labels:
        raise ValueError("new graph worker identity after startup")
    if in_process and any(label.startswith("Worker") for label, _ in labels):
        raise ValueError("conflicting in-process graph worker identity")
    if single and not ep and backend == "mp":
        # A generic process prefix alone does not prove this worker loaded
        # the model. Require independent Core evidence after engine startup.
        owners = set(re.findall(
            r"^\(Worker pid=([1-9]\d*)\) INFO [\d:., -]+"
            r"(?:\[(?:v1/worker/gpu/)?model_runner\.py:\d+\] "
            r"(?:Loading model from scratch\.\.\.|Model loading took |Graph capturing finished in )"
            r"|\[(?:model_executor/model_loader/)?(?:default|sharded_state)_loader\.py:\d+\] Loading weights took )",
            before.partition(init)[2], re.MULTILINE))
        if len(owners) != 1 or owners != {pid for label, pid in labels if label == "Worker"}:
            raise ValueError("missing or ambiguous single-rank graph worker startup")
    for source, index, claimed in set(workers):
        group = int(index)
        if index != str(group) or group >= dp or claimed != str(rank):
            raise ValueError("unexpected graph worker output rank or decode engine")
        suffix = f"_DP{group}" if dp > 1 else ""
        name = "Worker" + suffix
        if pp > 1:
            name += f"_PP{pp - 1}"
        if pcp > 1:
            name += "_PCP0"
        if tp > 1:
            name += "_TP0"
        if dcp > 1:
            name += "_DCP0"
        if ep:
            name += f"_EP{group * pcp * tp}"
        if in_process:
            name = "EngineCore"
        pids = {pid for label, pid in labels if label == name}
        if (len(pids) != 1 or source != f"({name} pid={next(iter(pids))})"
                or any(pid in pids and label != name for label, pid in labels)):
            raise ValueError("wrong or ambiguous graph worker identity")


def check_tp_ep_layout(before, after, model, layout, size, tp, width):
    """Verify one TP+EP engine, optionally with PP or DCP subgroups."""
    if layout not in TP_EP_AXES or not after.startswith(before):
        raise ValueError("expected a TP+EP layout with an append-only server log")
    if layout == "tp-ep":
        if tp is not None:
            raise ValueError("tp-ep takes only one parallel size")
        tp = size
    args = _startup(before)
    if args.get("kv_transfer_config"):
        raise ValueError("expected a single-node model without KV transfer")
    checkpoint, spec = _tp_ep_request(args, model)
    _check_axes(before, dict(args, speculative_config=spec), checkpoint, layout, size, width, tp=tp)
    pp = size if layout == "pp" else 1
    dcp = size if layout == "dcp" else 1
    # ParallelConfig.use_all2all is false at DP=PCP=1, even with EP enabled.
    if _MANAGER.search(after):
        raise ValueError("unexpected all2all manager for TP+EP")
    config, evidence = tp_process_group(before, tp, ep=True, pp=pp, dcp=dcp, delta=after[len(before):])
    expected = (f"tensor_parallel_size={tp}, pipeline_parallel_size={pp}, data_parallel_size=1, "
                f"decode_context_parallel_size={dcp}, dcp_comm_backend=")
    backend = re.findall(re.escape(expected) + r"(ag_rs|a2a)\b", config)
    prefix = f"model={checkpoint!r}, speculative_config=SpeculativeConfig(method='mtp', model="
    if (not config.startswith(prefix)
            or ("model" in spec and not config.startswith(f"{prefix}{spec['model']!r}, "))
            or re.findall(r", enforce_eager=([^,]+)", config) != ["False"]
            or config.count(", served_model_name=") != 1
            or not re.search(rf", served_model_name={re.escape(model)}(?=, |$)", config)
            or re.findall(r"\bnum_spec_tokens=(\d+)\)", config) != [str(width)]
            or len(backend) != 1 or args.get("dcp_comm_backend", backend[0]) != backend[0]):
        raise ValueError("resolved engine configuration does not match the requested MTP layout")
    evidence.update(model_path=checkpoint, served_model_name=model)
    if layout == "dcp":
        evidence["dcp_comm_backend"] = backend[0]
    return evidence


def tp_process_group(log, tp, *, ep, pp=1, pcp=1, dcp=1, delta=""):
    """Bind the single EngineCore to its actual TP workers and optional EP suffixes."""
    world = pp * pcp * tp
    start, delta = (strip_log_colors(text) for text in (log, delta))
    init = "Initializing a V1 LLM engine"
    if init in delta or " is assigned as DP rank " in delta:
        raise ValueError("engine or process group restarted in parallel window")
    engines = re.findall(r"^\(EngineCore pid=([1-9]\d*)\) INFO [^\n]*\[(?:v1/engine/)?core\.py:\d+\] "
                         r"Initializing a V1 LLM engine \(v[^)]+\) with config: (.*)$", start, re.M)
    if len(engines) != 1 or start.count(init) != 1:
        raise ValueError("expected one EngineCore initialization")
    engine_pid, config = engines[0]

    # Core logs the group assignment only on local rank zero, before changing
    # the generic Worker name to its PP, TP, DCP and EP coordinates.
    # A MoE can create an EP group even when its experts remain TP-sharded.
    ep_rank = "0" if ep else "(?:N/A|0)"
    root = re.findall(r"^\(Worker pid=([1-9]\d*)\) INFO [^\n]*\[(?:distributed/)?parallel_state\.py:\d+\] "
                      rf"rank 0 in world size {world} is assigned as DP rank 0, PP rank 0, PCP rank 0, "
                      rf"TP rank 0, ETP rank 0, EP rank {ep_rank}, EPLB rank (?:N/A|0)\s*$", start, re.M)
    if len(root) != 1 or start.count(" is assigned as DP rank ") != 1:
        raise ValueError("missing or conflicting Core rank assignment")
    proc = re.compile(r"^\((EngineCore\w*|Worker_\w+) pid=([1-9]\d*)\)", re.M)
    observed = set(proc.findall(start))
    workers = {name: pid for name, pid in observed if name != "EngineCore"}
    if (len(observed) != world + 1 or len(workers) != world
            or len({pid for _, pid in observed}) != len(observed)
            or not set(proc.findall(delta)) <= observed):
        raise ValueError("missing, duplicate or changed TP+EP process")
    for rank in range(world):
        stage, local = divmod(rank, pcp * tp)
        context, shard = divmod(local, tp)
        # Core omits singleton axes. DCP subdivides TP, and EP is local
        # to the PP stage, spanning the PCP and TP dimensions.
        name = "Worker"
        if pp > 1:
            name += f"_PP{stage}"
        if pcp > 1:
            name += f"_PCP{context}"
        if tp > 1:
            name += f"_TP{shard}"
        if dcp > 1:
            name += f"_DCP{shard % dcp}"
        if ep:
            name += f"_EP{local}"
        if name not in workers or (rank == 0 and workers[name] != root[0]):
            raise ValueError("worker ranks do not match the Core groups")
    return config, dict(tensor_parallel_size=tp, world_size=world, engine_pid=int(engine_pid),
                        worker_pids={name: int(workers[name]) for name in sorted(workers)})


def mla_attention_requests(options, spec):
    """Resolve Core's MLA target and draft requests before checking worker rows."""
    def backend(value):
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("invalid attention backend")
        return None if value.lower() == "auto" else value.upper()

    config = options.get("attention_config", {})
    if not isinstance(config, dict) or not isinstance(config.get("backend_per_kind", {}), dict):
        raise ValueError("invalid attention configuration")
    target = backend(config.get("backend"))
    if options.get("attention_backend") is not None:
        if target is not None:
            raise ValueError("attention_backend and attention_config.backend are mutually exclusive")
        target = backend(options["attention_backend"])
    draft = backend(spec.get("attention_backend"))
    # The draft replaces only the global backend. Core's group selector runs
    # afterwards on both models and accepts concrete enum names, not 'auto'.
    kinds = config.get("backend_per_kind", {})
    if "mla_attention" in kinds:
        mla = backend(kinds["mla_attention"])
        if mla is None:
            raise ValueError("expected a concrete MLA backend override")
        return mla, mla
    return target, draft


def check_layerwise_startup(log, model, side, size, width, device, *, require_packed_mla=False):
    """Check one Mooncake endpoint. Live transport still requires the RDMA probe."""
    workers = _layerwise_workers(log, model, side, size, width, device, require_rdma=False)
    if require_packed_mla:
        _layerwise_packed_mla(log, side, workers)
    return 1 if side == "prefill" else size


def _layerwise_packed_mla(log, side, workers):
    """Match Core's once-per-engine layer table to the registered Mooncake ranks."""
    from tools.vllm_model_suite import _attention_evidence

    args = _startup(log, layerwise=True)
    spec = args["speculative_config"]
    if (args.get("kv_cache_dtype") != "fp8_ds_mla"
            or spec.get("kv_cache_dtype") not in (None, "auto", "fp8_ds_mla")):
        raise ValueError(f"{side} packed MLA requires explicit fp8_ds_mla KV")
    requested = mla_attention_requests(args, spec)
    if any(name not in (None, "FLASHMLA_SPARSE") for name in requested):
        raise ValueError(f"{side} conflicting packed MLA attention backend")
    layout = {"prefill": "PCP", "decode": "DP"}[side]
    pids = {f"Worker_{layout}{rank}_EP{rank}": pid for rank, pid in workers.items()}
    return _attention_evidence(log, "FLASHMLA_SPARSE", mtp=True, kv="fp8_ds_mla", worker_pids=pids)


def _layerwise_workers(log, model, side, size, width, device, *, require_rdma):
    """Bind Mooncake registrations and optional RDMA records to the same ranks."""
    layout, role = {"prefill": ("pcp", "kv_producer"), "decode": ("dp", "kv_consumer")}[side]
    args = _startup(log, layerwise=True)
    _check_axes(log, args, model, layout, size, width)
    transfer = args.get("kv_transfer_config")
    if (not isinstance(transfer, dict) or transfer.get("kv_connector") != "MooncakeConnector"
            or transfer.get("kv_connector_module_path") is not None or transfer.get("kv_role") != role):
        raise ValueError("unexpected Mooncake connector or role")
    extra = transfer.get("kv_connector_extra_config")
    if (not isinstance(extra, dict) or extra.get("transfer_mode") != "layerwise"
            or not device or extra.get("device_name") != device):
        raise ValueError("unexpected Mooncake transfer mode or device")
    prefix = (r"\(Worker_(PCP|DP)(\d+)_EP(\d+) pid=([1-9]\d*)\)[^\n]*"
              r"\[mooncake_connector\.py:\d+\] ")
    workers = re.findall(prefix + "Initializing Mooncake Transfer Engine worker ", log)
    expected = {(layout.upper(), str(i), str(i)) for i in range(size)}
    if (len(workers) != size or {w[:3] for w in workers} != expected
            or len({w[3] for w in workers}) != size):
        raise ValueError("missing, duplicate or mismatched Mooncake rank")
    if require_rdma:
        rdma = re.findall(prefix + r"The Mooncake Transfer Engine is using rdma as its protocol\.", log)
        if (len(rdma) != log.count("The Mooncake Transfer Engine is using ")
                or sorted(workers) != sorted(rdma)):
            raise ValueError(f"missing or conflicting {side} Mooncake RDMA workers")
        # The model and draft may log capture separately on the same rank.
        captures = re.findall(
            r"\(Worker_(PCP|DP)(\d+)_EP(\d+) pid=([1-9]\d*)\)[^\n]*"
            r"\[model_runner\.py:\d+\] Graph capturing finished in ", log)
        if set(captures) != set(workers):
            raise ValueError(f"{side} graph capture does not match Mooncake workers")
    return {int(index): pid for _, index, _, pid in workers}


def resolve_graph_mode(before, after, layout, size):
    """A PCP request alone never lowers the graph requirement."""
    from tools.vllm_model_suite import _pcp_restriction

    if not before or not after.startswith(before):
        raise ValueError("parallel window requires an append-only server log")
    delta = strip_log_colors(after[len(before):])
    if re.search(_STARTUP, delta):
        raise ValueError("unexpected server startup in parallel window")
    manager = None if layout in TP_EP_AXES else PROFILES[layout][2]
    if manager and set(_MANAGER.findall(delta)) - {f"{manager}All2AllManager"}:
        raise ValueError("conflicting all2all manager in parallel window")
    if layout == "pcp":
        if "Overriding cudagraph_mode to PIECEWISE." in delta:
            raise ValueError("late PCP graph override in parallel window")
        override = _pcp_restriction(after, ["--prefill-context-parallel-size", str(size)])
        if override is not None:
            if override["verdict"] != "PASS":
                raise ValueError("invalid Core PCP graph evidence")
            return override["resolved"], override
    return "FULL_AND_PIECEWISE", None


def main(argv=None):
    parser = argparse.ArgumentParser(description=check_layerwise_startup.__doc__)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--before-log", type=Path,
                        help="Also verify this node's isolated HumanEval request window")
    parser.add_argument("--task-count", type=int, help="Expected requests with --before-log (default 32)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--side", choices=("prefill", "decode"), required=True)
    parser.add_argument("--rdma-device", required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--require-packed-mla", action="store_true",
                        help="Verify FLASHMLA_SPARSE and fp8_ds_mla on target and MTP layers")
    cli = parser.parse_args(argv)
    if cli.task_count is not None and not cli.before_log:
        parser.error("--task-count requires --before-log")
    end = cli.server_log.read_text(encoding="utf-8", errors="replace")
    if not cli.before_log:
        count = check_layerwise_startup(
            end, cli.model, cli.side, cli.size, cli.width, cli.rdma_device,
            require_packed_mla=cli.require_packed_mla,
        )
        print(json.dumps(dict(startup="PASS", side=cli.side, engines=count, workers=cli.size)))
        return 0
    from tools.vllm_evalscope import DEFAULT_TASK_COUNT, TASK_COUNTS, inspect_layerwise_endpoint

    count = DEFAULT_TASK_COUNT if cli.task_count is None else cli.task_count
    if count not in TASK_COUNTS:
        parser.error(f"--task-count must be one of {TASK_COUNTS}")

    start = cli.before_log.read_text(encoding="utf-8", errors="replace")
    result = inspect_layerwise_endpoint(start, end, model=cli.model, side=cli.side,
                                        size=cli.size, draft_width=cli.width, device=cli.rdma_device,
                                        task_count=count, require_packed_mla=cli.require_packed_mla)
    print(json.dumps(dict(side=cli.side, **result)))
    return int(result["role_dispatch"] != "PASS" or result["graphs"]["verdict"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
