# SPDX-License-Identifier: Apache-2.0
"""Check TP4 BF16 padding or TP2/4/8 dispatch with graph replay and no model.

python -m torch.distributed.run --standalone --nproc-per-node=4 \
    -m tools.vllm_tp_reduction --hidden-size 2560 --rounds 8

To check AITER, select HCU_AITER_AR=1 before torchrun and add --backend aiter.
The probe does not override the Adapter policy or Core's platform checks.
For TP2/4/8 dispatch at the 8 MiB limit, replace --hidden-size with
--check-boundary. Compare --backend aiter against --backend default (Core
disable flag) or --backend veto (Adapter control independently disabled AR).

With --hidden-size, add --prefill-rows COLD PADDED LIVE on TP2/4/8 to
compare the end of a prefill chunk with the start of a padded prefix hit.
This diagnostic requires bitwise invariance even on the default backend.
"""

import argparse
import hashlib
import json
import os
import re
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from unittest.mock import patch


def within_roundoff(actual, reference, magnitude, world=4):
    # At most world - 1 rounded BF16 additions. gamma_n = nu/(1-nu)
    # for u=2^-8. Use the sum of magnitudes, including near cancellation.
    n = world - 1
    return abs(actual - reference) <= magnitude * (n / (256 - n))


def _layout(world, prefill):
    if prefill is None:
        if world != 4:
            raise ValueError("Padding control requires TP4")
        return 5, 8, 5, "five", "5_vs_8"
    cold, padded, live = prefill
    if world not in (2, 4, 8) or not 0 < live < padded < cold:
        raise ValueError("Require TP2/4/8 and 0 < LIVE < PADDED < COLD")
    return cold, padded, live, "cold", "cold_vs_hit"


def _backend(fixed, aiter):
    if aiter:
        if fixed:
            raise ValueError("AITER does not support VLLM_BATCH_INVARIANT")
        return "AITER_CUSTOM"
    return "all_reduce_batch_invariant" if fixed else "PYNCCL"


def _require_aiter(state, disabled):
    if not (state.installed and state.available is True and state.selected):
        raise RuntimeError("Select AITER AR with HCU_AITER_AR=1 and a compatible Adapter/provider")
    if disabled:
        raise RuntimeError("Core disabled custom all-reduce on this platform")


def _require_veto(state, disabled):
    if not state.installed or state.selected is not False or not disabled:
        raise RuntimeError("Expected an installed Adapter veto and Core custom AR disabled")


def summarize(ranks, rounds, fixed, hidden_size, *, aiter=False, world=4, prefill=None):
    cold, padded, rows, first, pair = _layout(world, prefill)
    if (any(type(r["rank"]) is not int for r in ranks)
            or sorted(r["rank"] for r in ranks) != list(range(world))):
        raise ValueError("Expected every TP rank exactly once")
    backend = _backend(fixed, aiter)
    # Three warmups and one capture per size, then three eager calls per round.
    cycles = rounds + 1  # One extra exact-sum control, after the random inputs.
    if any(r["backend"] != backend or type(r["calls"]) is not int or r["calls"] != 8 + 3 * cycles
           or (aiter and (type(r.get("pynccl_calls")) is not int or r["pynccl_calls"] != 0))
           or r["replays"] != {str(cold): cycles, str(padded): 2 * cycles} for r in ranks):
        raise ValueError("Incomplete TP capture, replay or backend evidence")

    # Eager and replay each see one cold input and two different tails.
    live = rows * hidden_size * cycles
    elements = 2 * (cold + 2 * padded) * hidden_size
    expected = dict(
        exact_sum=elements, random_sum=elements * rounds, sentinels=10 * cycles,
        eager_vs_graph_zero=padded * hidden_size * cycles,
        eager_vs_graph_changed=padded * hidden_size * cycles,
        eager_tail_change=live, graph_tail_change=live,
    )
    expected[f"eager_vs_graph_{first}"] = cold * hidden_size * cycles
    expected[f"eager_{pair}"] = expected[f"graph_{pair}"] = live
    for rank in ranks:
        digest = rank.get("output_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid TP output SHA256")
        if not isinstance(rank.get("checks"), dict):
            raise ValueError("Missing TP comparisons")
        for name, count in expected.items():
            stat = rank["checks"].get(name, {})
            if (not isinstance(stat, dict)
                    or type(stat.get("elements")) is not int or stat["elements"] != count
                    or type(stat.get("unequal")) is not int or not 0 <= stat["unequal"] <= count):
                raise ValueError(f"Invalid TP comparison counts for {name}")

    def equal(*names):
        return all(r["checks"][name]["unequal"] == 0 for r in ranks for name in names)

    result = dict(
        numerics_ok=equal("exact_sum", "random_sum", "sentinels"),
        rank_consistent=len({r["output_sha256"] for r in ranks}) == 1,
        replay_equal=equal(f"eager_vs_graph_{first}", "eager_vs_graph_zero", "eager_vs_graph_changed"),
        tail_independent=equal("eager_tail_change", "graph_tail_change"),
    )
    shape_invariant = equal(f"eager_{pair}", f"graph_{pair}")
    passed = all(result.values()) and (not (fixed or aiter or prefill) or shape_invariant)
    return dict(**result, shape_invariant=shape_invariant, passed=passed,
                backend=backend, rounds=rounds, exact_rounds=1, ranks=ranks)


@contextmanager
def _trace(tp, owner, method, *, aiter, forbid_aiter=False):
    """Observe Core's dispatch without replacing the collective or its admission test."""
    original = getattr(owner, method)
    evidence = {"calls": 0}

    def traced(*args, **kwargs):
        result = original(*args, **kwargs)
        if result is not None:
            evidence["calls"] += 1
        return result

    def reduce(x):
        before = evidence["calls"]
        out = tp.all_reduce(x)
        if evidence["calls"] != before + 1:
            raise RuntimeError(f"TP all_reduce did not dispatch once to {method}")
        return out

    def reject_fallback(*args, **kwargs):
        evidence["pynccl_calls"] += 1
        raise RuntimeError("AITER probe fell back to PyNCCL")

    def reject_aiter(*args, **kwargs):
        evidence["aiter_calls"] += 1
        raise RuntimeError("Expected PyNCCL but Core called AITER")

    with ExitStack() as stack:
        stack.enter_context(patch.object(owner, method, traced))
        if aiter:
            evidence["pynccl_calls"] = 0
            fallback = tp.device_communicator.pynccl_comm
            if fallback is not None:
                stack.enter_context(patch.object(fallback, "all_reduce", reject_fallback))
        elif forbid_aiter:
            evidence["aiter_calls"] = 0
            other = tp.device_communicator.aiter_ar_comm
            if other is not None:
                stack.enter_context(patch.object(other, "custom_all_reduce", reject_aiter))
        yield reduce, evidence


def _capture(torch, tp, x, reduce):
    from vllm.distributed.parallel_state import graph_capture

    graph = torch.cuda.CUDAGraph()
    with graph_capture(tp.device) as context:
        for _ in range(3):
            reduce(x)
        torch.cuda.synchronize(tp.device)
        with torch.cuda.graph(graph, stream=context.stream):
            y = reduce(x)
    torch.cuda.synchronize(tp.device)
    return graph, x, y


def probe_boundary(torch, tp, rounds, limit, *, aiter):
    """Observe one eager call, three warmups and one capture per byte size."""
    from vllm.distributed.device_communicators.aiter_custom_all_reduce import AiterCustomAllreduce

    comm = tp.device_communicator
    native, fallback = comm.aiter_ar_comm, comm.pynccl_comm
    if fallback is None or fallback.disabled:
        raise RuntimeError("Boundary check requires an enabled PyNCCL communicator")
    if aiter:
        if not comm.use_aiter_allreduce or not isinstance(native, AiterCustomAllreduce) or native.disabled:
            raise RuntimeError("Boundary check requires an enabled vLLM AITER communicator")
    elif comm.use_aiter_allreduce or native is not None:
        raise RuntimeError("AITER communicator present despite requested veto")

    n = tp.world_size
    rows = []
    for size in (limit - 16, limit, limit + 16):
        use_aiter = aiter and size <= limit
        owner, method = (native, "custom_all_reduce") if use_aiter else (fallback, "all_reduce")
        # Vary values across ranks, positions and replays. Every partial sum
        # remains an exactly representable small integer in BF16 up to TP8.
        base = torch.arange(size // 2, device=tp.device, dtype=torch.int32)
        base = base.remainder_(13).sub_(6).bfloat16()
        expected = base * n + n * (n - 1) // 2
        x = base + tp.rank_in_group
        row = dict(bytes=x.numel() * x.element_size(), replays=0, elements=0, unequal=0)

        def compare(result, reference):
            if (result.dtype != torch.bfloat16 or result.shape != reference.shape
                    or result.device != reference.device):
                raise RuntimeError("Invalid TP boundary output")
            row["elements"] += result.numel()
            row["unequal"] += (result != reference).sum().item()

        with _trace(tp, owner, method, aiter=use_aiter, forbid_aiter=not use_aiter) as (reduce, counts):
            compare(reduce(x), expected)
            graph, x, y = _capture(torch, tp, x, reduce)
            for step in range(rounds):
                delta = 1 + step % 7
                x.copy_(base + tp.rank_in_group + delta)
                graph.replay()
                row["replays"] += 1
                compare(y, expected + n * delta)
        counts["aiter_calls" if use_aiter else "pynccl_calls"] = counts.pop("calls")
        rows.append(dict(row, **counts))
    return dict(rank=tp.rank_in_group, rows=rows)


def summarize_boundary(ranks, world, rounds, limit, backend):
    if (type(world) is not int or world not in (2, 4, 8) or len(ranks) != world
            or any(type(r["rank"]) is not int or r["rank"] != i for i, r in enumerate(ranks))):
        raise ValueError("Expected one ordered observation per TP rank")
    if backend not in ("aiter", "default", "veto") or rounds < 2 or limit <= 16:
        raise ValueError("Invalid TP boundary policy or dimensions")
    passed = True
    for rank in ranks:
        if len(rank["rows"]) != 3:
            raise ValueError("Missing TP boundary sizes")
        for row, size in zip(rank["rows"], (limit - 16, limit, limit + 16)):
            native = backend == "aiter" and size <= limit
            counts = dict(bytes=size, aiter_calls=5 if native else 0, pynccl_calls=0 if native else 5,
                          replays=rounds, elements=(rounds + 1) * (size // 2))
            if (any(type(row.get(k)) is not int or row[k] != v for k, v in counts.items())
                    or type(row.get("unequal")) is not int or not 0 <= row["unequal"] <= row["elements"]):
                raise ValueError("Incomplete TP boundary dispatch or numerical evidence")
            passed &= row["unequal"] == 0
    return dict(passed=passed, mode="boundary", backend=backend, limit_bytes=limit, ranks=ranks)


def probe(torch, tp, width, rounds, fixed, *, aiter=False, prefill=None):
    world = tp.world_size
    cold, padded, live, first, pair = _layout(world, prefill)
    backend = _backend(fixed, aiter)
    if aiter:
        from vllm.distributed.device_communicators.aiter_custom_all_reduce import AiterCustomAllreduce

        comm = tp.device_communicator
        owner, method = comm.aiter_ar_comm, "custom_all_reduce"
        if not comm.use_aiter_allreduce or not isinstance(owner, AiterCustomAllreduce) or owner.disabled:
            raise RuntimeError("An enabled vLLM AITER communicator is required")
    elif fixed:
        from vllm.model_executor.determinism import batch_invariant

        owner, method = batch_invariant, "all_reduce_batch_invariant"
    else:
        owner, method = tp.device_communicator.pynccl_comm, "all_reduce"
        if owner is None or owner.disabled:
            raise RuntimeError("An enabled PyNCCL communicator is required")

    checks = {}

    def compare(name, a, b, magnitude=None):
        # Bit comparisons include signed zero. Only random non-fixed sums have
        # an error budget; it never applies to rank, replay or padding checks.
        if magnitude is None:
            mismatch = a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)
        else:
            mismatch = ~within_roundoff(a.double(), b, magnitude, world)
        stat = checks.setdefault(name, dict(elements=0, unequal=0, max_abs=0.0))
        stat["elements"] += a.numel()
        stat["unequal"] += mismatch.sum().item()
        stat["max_abs"] = max(stat["max_abs"], (a.double() - b.double()).abs().max().item())

    digest = hashlib.sha256()
    replays = {str(cold): 0, str(padded): 0}
    generator = torch.Generator(device="cpu").manual_seed(2530)
    with _trace(tp, owner, method, aiter=aiter) as (reduce, evidence):
        graphs = {
            n: _capture(torch, tp, torch.zeros((n, width), dtype=torch.bfloat16, device=tp.device), reduce)
            for n in (cold, padded)
        }
        for step in range(rounds + 1):
            exact = step == rounds
            shape = (world, max(cold, padded), width)
            if exact:
                # Every partial sum of these dyadic inputs is exact in BF16.
                src = torch.randint(-32, 33, shape, generator=generator).bfloat16() / 32
            else:
                src = torch.randn(shape, generator=generator).bfloat16()
            chunk = src[:, :cold]
            hit = src[:, :padded].clone()
            hit[:, :live] = chunk[:, -live:]
            marker = torch.arange(1, world + 1)
            chunk[:, -live, 0] = hit[:, 0, 0] = marker + step % 16
            hit[:, live, 0] = marker
            reduced = {}
            for label, inputs in ((first, chunk), ("zero", hit), ("changed", hit)):
                n = inputs.shape[1]
                if label == "zero":
                    inputs = inputs.clone()
                    inputs[:, live:].zero_()
                # Match Core's fixed-order kernel: rank order in FP32, round once.
                ordered = torch.zeros_like(inputs[0], dtype=torch.float32)
                for part in inputs:
                    ordered.add_(part)
                expected = ordered.bfloat16()
                graph, x, y = graphs[n]
                x.copy_(inputs[tp.rank_in_group])
                eager = reduce(x).cpu()
                graph.replay()
                replays[str(n)] += 1
                replay = y.cpu()  # Snapshot before changing the captured buffers.
                for mode, result in (("eager", eager), ("graph", replay)):
                    if (result.shape != expected.shape or result.dtype != torch.bfloat16
                            or not torch.isfinite(result).all()):
                        raise RuntimeError("Invalid TP reduction output")
                    # All ranks traverse the same (step, label, mode) order.
                    digest.update(result.contiguous().view(torch.uint8).numpy().tobytes())
                    sentinels = [-live] if label == first else [0, live]
                    compare("sentinels", result[sentinels, 0], expected[sentinels, 0])
                    if exact or fixed:
                        compare("exact_sum" if exact else "random_sum", result, expected)
                    else:
                        compare("random_sum", result, inputs.double().sum(0),
                                inputs.double().abs().sum(0))
                    reduced[mode, label] = result[-live:] if label == first else result[:live]
                compare(f"eager_vs_graph_{label}", eager, replay)
            for mode in ("eager", "graph"):
                compare(f"{mode}_{pair}", reduced[mode, first], reduced[mode, "zero"])
                compare(f"{mode}_tail_change", reduced[mode, "zero"], reduced[mode, "changed"])

    return dict(rank=tp.rank_in_group, checks=checks, output_sha256=digest.hexdigest(),
                backend=backend, replays=replays, **evidence)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--hidden-size", type=int)
    mode.add_argument("--check-boundary", type=int, nargs="?", const=8, metavar="MIB",
                      help="Expect this dispatch limit in MiB (default 8), without changing it")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--prefill-rows", type=int, nargs=3, metavar=("COLD", "PADDED", "LIVE"),
                        help="Require bitwise agreement of the cold suffix and prefix-hit outputs")
    parser.add_argument("--backend", choices=("default", "aiter", "veto"), default="default",
                        help="default disables custom AR in Core, veto requires an Adapter veto")
    args = parser.parse_args(argv)
    boundary = args.check_boundary is not None
    if (args.check_boundary if boundary else args.hidden_size) <= 0 or args.rounds < 2:
        parser.error("Require a positive size and at least two rounds")
    if args.backend == "veto" and not boundary:
        parser.error("--backend veto requires --check-boundary")
    size = os.getenv("WORLD_SIZE")
    if size not in ("2", "4", "8") or os.getenv("LOCAL_WORLD_SIZE") != size:
        parser.error("Launch on one node with TP2/4/8")
    world = int(size)
    if boundary and args.prefill_rows:
        parser.error("--prefill-rows requires --hidden-size")
    if not boundary:
        try:
            _layout(world, args.prefill_rows)
        except ValueError as exc:
            parser.error(str(exc))

    import torch
    import torch.distributed as dist

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    import vllm
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    from vllm import envs
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state as ps

    fixed = envs.VLLM_BATCH_INVARIANT
    aiter = args.backend == "aiter"
    if (aiter or boundary) and fixed:
        parser.error("AITER and boundary probes cannot be combined with VLLM_BATCH_INVARIANT")
    parallel = ParallelConfig(tensor_parallel_size=world, distributed_executor_backend="mp",
                              enable_expert_parallel=not boundary,
                              disable_custom_all_reduce=args.backend == "default")
    config = VllmConfig(parallel_config=parallel)
    if boundary:
        limit = args.check_boundary * 1024**2
    if aiter or args.backend == "veto":
        from hcu_adapter.bridges import vllm_allreduce

        state = vllm_allreduce.state()
        if aiter:
            _require_aiter(state, parallel.disable_custom_all_reduce)
            if boundary and vllm_allreduce.requested_policy().dispatch_bytes != limit:
                parser.error("Expected boundary differs from the active Adapter dispatch limit")
        else:
            _require_veto(state, parallel.disable_custom_all_reduce)
    with set_current_vllm_config(config):
        try:
            ps.set_custom_all_reduce(not parallel.disable_custom_all_reduce)
            ps.init_distributed_environment(
                world_size=world, rank=int(os.environ["RANK"]), local_rank=local_rank,
                distributed_init_method="env://", backend="nccl", timeout=timedelta(minutes=5),
            )
            ps.initialize_model_parallel(tensor_model_parallel_size=world)
            tp = ps.get_tp_group()
            if boundary:
                if tp.world_size != world or tp.unique_name.split(":")[0] != "tp":
                    raise RuntimeError("Expected one local TP group spanning every rank")
                local = probe_boundary(torch, tp, args.rounds, limit, aiter=aiter)
            else:
                local = probe(torch, tp, args.hidden_size, args.rounds, fixed, aiter=aiter,
                              prefill=args.prefill_rows)
            ranks = [None] * world
            dist.all_gather_object(ranks, local, group=tp.cpu_group)
            if boundary:
                summary = summarize_boundary(ranks, world, args.rounds, limit, args.backend)
                summary.update(tp=world, rounds=args.rounds,
                               disable_custom_all_reduce=parallel.disable_custom_all_reduce)
            else:
                summary = summarize(ranks, args.rounds, fixed, args.hidden_size, aiter=aiter,
                                    world=world, prefill=args.prefill_rows)
                summary.update(hidden_size=args.hidden_size, seed=2530, tp=world,
                               prefill_rows=args.prefill_rows)
            if tp.rank_in_group == 0:
                summary.update(vllm=vllm.__version__, torch=torch.__version__, hip=torch.version.hip,
                               dtype="bf16")
                print("TP_REDUCTION " + json.dumps(summary, allow_nan=False), flush=True)
            return 0 if summary["passed"] else 1
        finally:
            ps.destroy_model_parallel()
            ps.destroy_distributed_environment()


if __name__ == "__main__":
    raise SystemExit(main())
