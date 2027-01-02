# SPDX-License-Identifier: Apache-2.0
"""Measure automatic prefix caching on one isolated local vLLM engine."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import secrets
import time
import urllib.request

from tools import vllm_mooncake_probe as metrics
from tools.vllm_mooncake_probe import _labels, request


def counters(text, model, rank):
    values = {}
    for line in text.splitlines():
        key, sep, rest = line.partition("{")
        if not sep or key not in ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"):
            continue
        raw, sep, number = rest.rpartition("}")
        if not sep:
            raise ValueError("malformed prefix metric")
        labels = _labels(raw)
        if labels.get("model_name") != model or labels.get("engine") != str(rank):
            continue
        value = float(number)
        if key in values or not math.isfinite(value) or value < 0 or not value.is_integer():
            raise ValueError("duplicate or invalid prefix metric")
        values[key] = int(value)
    if len(values) != 2:
        raise ValueError("missing per-engine prefix metrics")
    return values["vllm:prefix_cache_hits_total"], values["vllm:prefix_cache_queries_total"]


def _token_ids(tokens):
    return isinstance(tokens, list) and bool(tokens) and all(type(i) is int and i >= 0 for i in tokens)


def _reference(prompt, output):
    """Bind the synthetic cold input and its completion without retaining either."""
    encoded = json.dumps([prompt, output], separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def measure(fetch, generate, *, extend=None):
    """Compare identical requests, optionally after priming a shorter prompt."""
    report, _ = _measure(fetch, generate, extend)
    return report


def _collect(fetch, requests, expected_prompts):
    hits, outputs, prompts = [], [], []
    for index, (send, salt) in enumerate(requests):
        h0, q0 = fetch()
        reply = send(salt)
        choices = reply.get("choices") if isinstance(reply, dict) else None
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError("expected one completion")
        choice = choices[0]
        ids = choice.get("token_ids")
        usage = reply.get("usage")
        size = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        if (choice.get("finish_reason") != "length" or not _token_ids(ids) or len(ids) != 8
                or type(size) is not int or size <= 0):
            raise ValueError("incomplete prefix probe or missing token IDs")
        echoed = choice.get("prompt_token_ids")
        if (not _token_ids(echoed) or size != len(echoed)
                or (expected_prompts is not None and echoed != expected_prompts[index])):
            raise ValueError("server did not confirm the exact prefix probe input")
        prompts.append(echoed)
        deadline = time.monotonic() + 15
        while True:
            h1, q1 = fetch()
            if h1 < h0 or q1 < q0:
                raise ValueError("prefix counters reset")
            if q1 > q0:
                break
            if time.monotonic() >= deadline:
                raise ValueError("no prefix query observed on requested engine")
            time.sleep(0.2)
        if q1 - q0 != size or h1 - h0 > size:
            raise ValueError("prefix counters do not match this request")
        hits.append(h1 - h0)
        outputs.append(ids)
    return hits, outputs, prompts


def _measure(fetch, generate, extend, *, expected_prompts=None):
    """Keep the independent cold reference in memory, outside the CI report."""
    first, fresh = secrets.token_hex(16), secrets.token_hex(16)
    requests = [(generate, first), (generate, first), (generate, fresh)]
    if extend is not None:
        requests = [(generate, first), (extend, first), (extend, fresh), (extend, first)]
    hits, outputs, prompts = _collect(fetch, requests, expected_prompts)
    lengths = list(map(len, prompts))
    reference = _reference(prompts[2], outputs[2])
    if extend is not None:
        if not (lengths[0] < lengths[1] and prompts[1] == prompts[2] == prompts[3]):
            raise ValueError("expected a longer, stable continuation prompt")
        cold, warm, isolated, replay = hits
        # Cached generation can also overlap the next input. Never credit
        # tokens beyond the primer and its actual generated continuation.
        if (prompts[0] + outputs[0])[:warm] != prompts[1][:warm]:
            raise ValueError("reported prefix hit extends beyond common input tokens")
        stable = outputs[1] == outputs[2] == outputs[3]
        # Report the observed count rather than assuming a physical block size.
        ok = cold == isolated == 0 and warm > 0 and replay > 0 and stable
        result = dict(prompt_tokens=lengths[0], extended_tokens=lengths[1],
                      cold_reference_sha256=reference,
                      hits=hits, identical_token_ids=stable, verdict="PASS" if ok else "FAIL")
        if not stable:
            # Compare the same longer prompt only. Keep generated content out of CI reports.
            result["first_mismatch_1based"] = {
                name: _first_difference(outputs[left], outputs[right])
                for name, left, right in (("warm_isolated", 1, 2), ("warm_replay", 1, 3),
                                          ("isolated_replay", 2, 3))
            }
        return result, outputs[2]
    if not prompts[0] == prompts[1] == prompts[2]:
        raise ValueError("prefix prompt changed between runs")
    cold, warm, isolated = hits
    stable = outputs[0] == outputs[1] == outputs[2]
    result = dict(prompt_tokens=lengths[0], hits=hits, identical_token_ids=stable,
                  cold_reference_sha256=reference,
                  verdict="PASS" if cold == isolated == 0 and warm > 0 and stable else "FAIL")
    return result, outputs[2]


def shared_prefix(fetch, generate, tokens, size, *, hash_lookahead_tokens=0):
    """Change the suffix, the first token, then only the cache salt."""
    if type(hash_lookahead_tokens) is not int or hash_lookahead_tokens < 0:
        raise ValueError("invalid hash lookahead")
    if (type(size) is not int or size < 1 or not _token_ids(tokens)
            or len(tokens) <= size + hash_lookahead_tokens):
        raise ValueError("need a positive shared prefix and at least one suffix token")
    # Use the server's own vocabulary, keeping the input lengths identical.
    def different(token):
        return next(t for t in tokens if t != token)

    if len(set(tokens)) < 2:
        raise ValueError("need distinct probe tokens")
    # Core includes the drafter's lookahead in the final block key. Change
    # the first token outside that key, keeping the required hits unchanged.
    target = tokens[:size + hash_lookahead_tokens + 1]
    primer = target[:-1] + [different(target[-1])]
    control = [different(target[0])] + target[1:]
    common, fresh = secrets.token_hex(16), secrets.token_hex(16)
    prompts = (primer, target, control, target, target)
    salts = (common, common, common, fresh, common)
    requests = [(lambda salt, ids=ids: generate(salt, ids), key)
                for ids, key in zip(prompts, salts)]
    hits, out, _ = _collect(fetch, requests, prompts)
    cold, warm, changed, isolated, replay = hits
    stable = out[1] == out[3] == out[4]
    ok = cold == changed == isolated == 0 and warm == replay == size and stable
    return dict(shared_tokens=len(target) - 1, prompt_tokens=len(target), hits=hits,
                expected_hits=size, hash_lookahead_tokens=hash_lookahead_tokens,
                identical_token_ids=stable, cold_reference_sha256=_reference(target, out[3]),
                verdict="PASS" if ok else "FAIL")


def _first_difference(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right), 1) if a != b), None)


def _check_sweep(tokens, unit):
    if not _token_ids(tokens) or type(unit) is not int or unit < 10 or len(tokens) < 6 * unit:
        raise ValueError("need six match units with space for a partial unit and eight generated tokens")


def boundary_layout(size, unit):
    """Return each adjacent warm boundary and the primer size that produces it."""
    # Leave a partial unit after the boundary. Even the eight generated tokens
    # of the primer cannot fill this unit and leak into the expected hit count.
    midpoint = size // (2 * unit) * unit
    return [(boundary, boundary + min(unit // 2, unit - 9))
            for boundary in (midpoint, midpoint + unit)]


def sweep(fetch, generate, tokens, unit):
    """Hold the continuation fixed while moving the cache boundary by one unit."""
    _check_sweep(tokens, unit)
    rows, cold = [], []
    for boundary, primer_size in boundary_layout(len(tokens), unit):
        primer = tokens[:primer_size]
        row, reference = _measure(fetch, lambda salt: generate(salt, primer),
                                  lambda salt: generate(salt, tokens),
                                  expected_prompts=(primer, tokens, tokens, tokens))
        row["expected_warm_hits"] = boundary
        _, warm, _, replay = row["hits"]
        if warm != boundary or replay < boundary or replay % unit:
            row["verdict"] = "FAIL"
        cold.append(reference)
        rows.append(row)
    stable = cold[0] == cold[1]
    passed = stable and all(row["verdict"] == "PASS" for row in rows)
    return dict(match_unit=unit, boundaries=rows, identical_cold_outputs=stable,
                cold_reference_sha256=rows[0]["cold_reference_sha256"] if stable else None,
                verdict="PASS" if passed else "FAIL")


def suffix_layout(size, unit):
    """Return the primer length, warm hit count and replay hit count."""
    # A replay must compute at least the last token. Even an aligned prompt
    # therefore has a non-empty suffix.
    replay = (size - 1) // unit * unit
    warm = replay // (2 * unit) * unit
    return warm + min(unit // 2, unit - 9), warm, replay


def _suffix_inputs(tokens, tail, unit):
    _check_sweep(tokens, unit)
    primer_size, warm, replay = suffix_layout(len(tokens), unit)
    if not _token_ids(tail) or len(tokens) + len(tail) < replay + unit:
        raise ValueError("insufficient tokenized input for the complete suffix sweep")
    return tokens[:primer_size], warm, replay, tokens + tail


def sweep_origins(fetch, generate, tokens, tail, unit):
    """Compare equal-hit replays after building the cache all at once or in two stages."""
    primer, warm, replay, source = _suffix_inputs(tokens, tail, unit)
    rows = []
    names = ("primer", "warm", "cold", "replay_warm", "replay_cold")
    for n in range(1, unit + 1):
        full = source[:replay + n]
        paths, hits, comparisons = [], [], []

        def send(salt, prompt=full):
            return generate(salt, prompt)

        for _ in range(2):
            a, b = secrets.token_hex(16), secrets.token_hex(16)
            requests = [(lambda salt: generate(salt, primer), a),
                        (send, a), (send, b), (send, a), (send, b)]
            counts, out, _prompts = _collect(fetch, requests, (primer, full, full, full, full))
            hits.append(counts)
            paths.append(out)
            comparisons.append({
                "warm_vs_cold": _first_difference(out[1], out[2]),
                "replay_vs_warm": _first_difference(out[3], out[1]),
                "replay_vs_cold": _first_difference(out[4], out[2]),
                "replay_origins": _first_difference(out[3], out[4]),
            })
        repeat = {name: _first_difference(x, y) for name, x, y in zip(names, *paths)}
        ok = (hits == [[0, warm, 0, replay, replay]] * 2 and not any(repeat.values())
              and not any(any(c.values()) for c in comparisons))
        rows.append(dict(suffix_tokens=n, extended_tokens=len(full), hits=hits,
                         first_mismatch_1based=comparisons, repeat_mismatch_1based=repeat,
                         cold_reference_sha256=_reference(full, paths[0][2]),
                         verdict="PASS" if ok else "FAIL"))
    return dict(match_unit=unit, reference_tokens=len(tokens), origins=rows,
                verdict="PASS" if all(r["verdict"] == "PASS" for r in rows) else "FAIL")


def sweep_suffixes(fetch, generate, tokens, tail, unit):
    """Hold both cache boundaries fixed and vary the uncached part of the replay."""
    primer, warm, replay, source = _suffix_inputs(tokens, tail, unit)
    rows = []
    for n in range(1, unit + 1):
        full = source[:replay + n]
        row, _ = _measure(fetch, lambda salt: generate(salt, primer),
                          lambda salt: generate(salt, full),
                          expected_prompts=(primer, full, full, full))
        row["suffix_tokens"] = n
        if row["hits"] != [0, warm, 0, replay]:
            row["verdict"] = "FAIL"
        rows.append(row)
    anchor = rows[len(tokens) - replay - 1]
    return dict(match_unit=unit, reference_tokens=len(tokens), suffixes=rows,
                cold_reference_sha256=anchor["cold_reference_sha256"],
                verdict="PASS" if all(r["verdict"] == "PASS" for r in rows) else "FAIL")


def _dcp_launch(log, model, port, tp, backend):
    """Require a single homogeneous dense MLA engine before sending any requests."""
    from tools import vllm_model_suite as suite, vllm_parallel_profile as profile
    from tools.vllm_runtime_versions import check_versions

    text = re.sub(r"\x1b\[[0-9;]*m", "", log)
    groups = profile.check_tp_ep_layout(text, text, model, "dcp", 2, tp, 3)
    options = profile._startup(text)
    _, spec = profile._tp_ep_request(options, model)
    config = next(line for line in text.splitlines() if "Initializing a V1 LLM engine" in line)
    version = re.search(r"Initializing a V1 LLM engine \(v([^)]+)\)", config)[1]
    check_versions({"vllm": version}, require_plugin=False)
    limit = re.search(r"\bmax_seq_len=(\d+),", config)
    if (options.get("port", 8000) != port or not limit
            or ", enable_prefix_caching=True, enable_chunked_prefill=True," not in config):
        raise ValueError("expected prefix caching and chunked prefill on the probed port")
    requested = options.get("moe_backend", "auto")
    resolved = re.findall(r"\bmoe_backend='(\w+)'", config.partition(", kernel_config=")[2])
    if backend is not None and (requested != backend or resolved != [backend]):
        raise ValueError("MoE backend mismatch in CLI or engine configuration")
    # PP=1. Core 0.36 defaults to two in-flight batches with async scheduling.
    depth = options.get("async_scheduling_depth", 2)
    if type(depth) is not int or depth < 2:
        raise ValueError("invalid async scheduling depth")
    suite.runtime_evidence(dict(expected_dtype="bfloat16", rust=False), text, {})
    kv = re.findall(r"\bkv_cache_dtype=([^,\s)]+)", config)
    if (kv not in (["auto"], ["bfloat16"])
            or options.get("kv_cache_dtype", "auto") not in ("auto", "bfloat16")
            or spec.get("kv_cache_dtype") not in (None, "auto", "bfloat16")):
        raise ValueError("DCP dense MLA probe requires auto or BF16 KV")
    requested_attention, requested_draft = profile.mla_attention_requests(options, spec)
    attention = suite._attention_evidence(
        text, requested_attention, mtp=True, dense_mla=True,
        worker_pids=groups["worker_pids"],
    )
    if requested_draft is not None and requested_draft != attention["draft"]:
        raise ValueError("MTP attention override does not match the draft worker layer")
    return dict(vllm=version, tp=tp, ep=tp, dcp=2, workers=len(groups["worker_pids"]),
                dcp_comm_backend=groups["dcp_comm_backend"], max_seq_len=int(limit[1]),
                max_in_flight=1 if options.get("async_scheduling") is False else depth,
                frontend="python", dtype="bfloat16", attention=attention["target"],
                requested_moe_backend=requested, configured_moe_backend=resolved[0] if len(resolved) == 1 else None,
                prefill_sizes=suite._engine_prefill_sizes([config]))


def _dcp_log(start, end, model, tp, count, window=None):
    from tools import vllm_evalscope as access, vllm_parallel_profile as profile

    if not end.startswith(start):
        raise ValueError("prefix probe log was replaced")
    before, delta = (re.sub(r"\x1b\[[0-9;]*m", "", b.decode(errors="replace"))
                     for b in (start, end[len(start):]))
    profile.check_tp_ep_layout(before, before + delta, model, "dcp", 2, tp, 3)
    profile.resolve_graph_mode(before, before + delta, "dcp", 2)
    posts = [access._UVICORN_ACCESS.fullmatch(line.strip()) for line in delta.splitlines()
             if "POST" in line and re.search(access._GENERATION, line)]
    if (len(posts) != count or any(not m or m.groups()[1:] != ("/v1/completions", "200") for m in posts)
            or len({m[1] for m in posts}) != 1):
        raise ValueError("expected an isolated window of successful completions")
    receipt = dict(access_source="uvicorn", access_pid=posts[0][1])
    if window is None:
        access._check_access("python", before, delta, receipt)
    else:
        access._check_frontend("python", before, delta, receipt, window)


def _dcp_snapshot(text, model):
    hits, queries = counters(text, model, 0)
    stats = metrics.metrics(text, request_window=True, position_width=3)
    metrics.check_engines(stats, stats, expected_engines=1, expected_model=model, require_idle=True)
    expected = {"vllm:request_prefill_kv_computed_tokens_count": "completed",
                "vllm:request_prefill_kv_computed_tokens_sum": "computed",
                "vllm:prompt_tokens_cached_by_source_total": "device",
                "vllm:external_prefix_cache_hits_total": "external", "vllm:num_preemptions_total": "preemptions"}
    numbers = dict(hits=hits, queries=queries)
    block = None
    for line in text.splitlines():
        key, _, rest = line.partition("{")
        if key not in expected and key != "vllm:cache_config_info":
            continue
        raw, _, number = rest.rpartition("}")
        tags, value = _labels(raw), float(number)
        if tags.get("engine") != "0":
            raise ValueError("unexpected metric engine")
        if key == "vllm:cache_config_info":
            if block is not None or value != 1 or tags.get("enable_prefix_caching") != "True":
                raise ValueError("missing or ambiguous active cache")
            block = int(tags.get("block_size", "0"))
            for field in ("effective_attention_block_size", "cache_hit_alignment_tokens"):
                if tags.get(field) not in (None, "None", str(2 * block)):
                    raise ValueError("unexpected DCP cache alignment")
            continue
        name = expected[key]
        if name == "device" and tags.get("source") != "device":
            continue
        if tags.get("model_name") != model or name in numbers or not value.is_integer() or value < 0:
            raise ValueError("wrong model or invalid metric " + name)
        numbers[name] = int(value)
    if not block or block < 5 or not set(expected.values()) <= numbers.keys():
        raise ValueError("missing block size or per-engine prefill metrics")
    return block, numbers, stats


def _dcp_long_suffix(base, model, port, log, tp, backend, generate):
    """Test two different long appends. Core infers the MLA path from a cached context and a prefill."""
    from tools import vllm_model_suite as suite

    baseline = previous = log.read_bytes()
    startup = baseline.decode(errors="replace")
    launch = _dcp_launch(startup, model, port, tp, backend)
    initial = request(base + "/metrics")
    first = suite._mtp_snapshot(initial, model, 3)
    block, last, start = _dcp_snapshot(initial, model)
    stats = start
    unit = 2 * block  # DCP2 shards each full-attention block across two ranks.
    warm = 4 * unit
    size = warm + min(unit // 2, unit - 9)
    if size + 2 * unit + 23 + 8 + 3 > launch["max_seq_len"]:
        raise ValueError("insufficient model length for both suffixes and MTP3")

    def encode(text, count, special=False):
        data = dict(model=model, prompt=text, add_special_tokens=special)
        tokens = json.loads(request(base + "/tokenize", data)).get("tokens")
        if not _token_ids(tokens) or len(tokens) < count:
            raise ValueError("short or invalid tokenizer reply")
        return tokens[:count]

    primer = encode("".join(f"Entry {i} has been checked.\n" for i in range(size)), size, True)
    tails = [encode("".join(f"{tag} {i} checked.\n" for i in range(n)), n)
             for tag, n in (("Alpha", unit + 17), ("Beta", 2 * unit + 23))]
    if tails[0][0] == tails[1][0]:
        raise ValueError("suffixes must differ at the first appended token")

    def send(salt, tokens):
        nonlocal last, stats, previous
        index = len(row["requests"])
        if index == 1:
            before = suite._probe_snapshot(log, worker_dispatch=False)
            if not before.startswith(previous):
                raise ValueError("prefix probe log changed between requests")
        reply = generate(salt, tokens)
        if index == 1:
            previous = suite._probe_snapshot(log, worker_dispatch=False)
        deadline = time.monotonic() + 15
        while True:
            try:
                new_block, now, current = _dcp_snapshot(request(base + "/metrics"), model)
                if now["completed"] > last["completed"] and now["queries"] > last["queries"]:
                    break
            except metrics.EngineBusyError:
                pass
            if time.monotonic() >= deadline:
                raise ValueError("missing completion or idle metrics")
            time.sleep(0.2)
        metrics.check_engines(stats, current, expected_engines=1, expected_model=model, require_idle=True)
        traffic = metrics.request_window(stats, current, side="decode", requests=1, output_lengths=[8])
        hit = expected[index]
        delta = {key: now[key] - last[key] for key in last}
        ok = block == new_block and delta == dict(completed=1, queries=len(tokens), hits=hit, device=hit,
                                                 computed=len(tokens) - hit, external=0, preemptions=0)
        item = dict(delta=delta, expected_hits=hit)
        drafts = int(metrics.speculative_deltas(stats, current, 3)[metrics.DRAFTS])
        item["mtp"] = dict(drafts=drafts, **metrics.draft_position_deltas(
            stats, current, 3, require_all_accepted=False))
        # Each request samples its first token during prefill. Core counts
        # accepts before trimming the final step, so only its accepted prefix
        # can exceed the remaining output budget.
        budget = traffic["output_tokens"] - 1
        accepted = item["mtp"]["accepted_by_position"]
        ok &= budget <= drafts + sum(accepted) <= budget + sum(n > 0 for n in accepted)
        if index == 1:
            window = item["graph_window"] = suite.probe_graph_window(before, previous)
            _dcp_log(before, previous, model, tp, 1, window)
            # Async can dispatch ahead of the last settled draft. Core reserves
            # at least one output token per outstanding step, even on rejection.
            max_full = min(budget, drafts + launch["max_in_flight"] - 1)
            # probe_graph_window verifies the nearest prefill bucket in the
            # required engine grid. Neither a short prefill nor NONE can count.
            rows = window["batches"]
            ok &= (window["verdict"] == "PASS" and len(rows) == 2
                   and any(b["mode"] == "PIECEWISE" and b["tokens"] == len(tokens) - hit and b["count"] == 1
                           for b in rows)
                   and any(b["mode"] == "FULL" and b["tokens"] == b["padded"] == 4
                           and 0 < drafts <= b["count"] <= max_full for b in rows))
        item["verdict"] = "PASS" if ok else "FAIL"
        row["requests"].append(item)
        last, stats = now, current
        return reply

    rounds = []
    for tail in tails:
        full = primer + tail
        expected = [0, warm, 0, (len(full) - 1) // unit * unit]
        row = dict(suffix_tokens=len(tail), requests=[])
        result, _ = _measure(lambda: (last["hits"], last["queries"]), lambda salt: send(salt, primer),
                             lambda salt: send(salt, full), expected_prompts=(primer, full, full, full))
        ok = result["verdict"] == "PASS" and all(r["verdict"] == "PASS" for r in row["requests"])
        rounds.append(dict(row, prefix=result, verdict="PASS" if ok else "FAIL"))

    final = request(base + "/metrics")
    end = log.read_bytes()
    final_block, final_numbers, final_stats = _dcp_snapshot(final, model)
    metrics.check_engines(stats, final_stats, expected_engines=1, expected_model=model, require_idle=True)
    if (not end.startswith(previous) or final_block != block or final_numbers != last
            or stats.engines != final_stats.engines):
        raise ValueError("prefix probe changed after the last completion")
    _dcp_log(baseline, end, model, tp, 8)
    traffic = metrics.request_window(start, stats, side="decode", requests=8, output_lengths=[8] * 8)
    mtp = suite.mtp_evidence({"mtp": 3}, startup, first, suite._mtp_snapshot(final, model, 3))
    return dict(launch=launch, block_size=block, match_unit=unit, rounds=rounds, traffic=traffic, mtp=mtp,
                verdict="PASS" if all(row["verdict"] == "PASS" for row in rounds) else "FAIL")


def _shared_input(encoded, size):
    """Keep the original tokenization and extend short archives for large cache blocks."""
    tokens = encoded.get("tokens") if isinstance(encoded, dict) else None
    if type(size) is not int or size < 1 or not _token_ids(tokens) or len(tokens) < 2:
        raise ValueError("invalid shared prefix or tokenizer reply")
    needed = size + 1  # Include the changed suffix.
    limit = encoded.get("max_model_len")
    if (limit is not None or needed > len(tokens)) and (type(limit) is not int or needed + 8 > limit):
        raise ValueError("need max_model_len covering prefix, suffix and eight outputs")
    if needed <= len(tokens):
        return tokens
    # The initial token may be BOS. Do not repeat it when filling the archive.
    tail = itertools.islice(itertools.cycle(tokens[1:]), needed - len(tokens))
    return [*tokens, *tail]


def run(model, port, rank=0, *, extend_prompt=False, shared_prefix_tokens=None, hash_lookahead_tokens=0,
        sweep_match_unit=None, sweep_suffix_unit=None,
        sweep_origins_unit=None, dcp_long_suffix=None, tp=None, expected_moe_backend=None):
    if not 0 < port < 65536 or rank < 0:
        raise ValueError("invalid port or DP rank")
    if (type(hash_lookahead_tokens) is not int or hash_lookahead_tokens < 0
            or (hash_lookahead_tokens and shared_prefix_tokens is None)):
        raise ValueError("hash lookahead requires a shared prefix and a nonnegative token count")
    if shared_prefix_tokens is not None and (type(shared_prefix_tokens) is not int or shared_prefix_tokens < 1):
        raise ValueError("invalid shared prefix")
    if sum((extend_prompt, shared_prefix_tokens is not None, sweep_match_unit is not None,
            sweep_suffix_unit is not None, sweep_origins_unit is not None, dcp_long_suffix is not None)) > 1:
        raise ValueError("use separate runs for extension, boundary and suffix checks")
    if dcp_long_suffix is None and (tp is not None or expected_moe_backend is not None):
        raise ValueError("TP and MoE options require --dcp-long-suffix")
    base = f"http://127.0.0.1:{port}"
    prompt = ("Here is an archive of numbered entries.\n"
              + "".join(f"Entry {i} has been checked.\n" for i in range(420))
              + "Continue counting by ones: 1, 2, 3, 4, 5, 6, 7,")

    def generate(salt, text=prompt):
        data = dict(model=model, prompt=text, temperature=0, max_tokens=8,
                    ignore_eos=True, return_token_ids=True, cache_salt=salt)
        if isinstance(text, list):
            data["add_special_tokens"] = False
        req = urllib.request.Request(
            base + "/v1/completions", data=json.dumps(data).encode(),
            headers={"Content-Type": "application/json", "X-data-parallel-rank": str(rank)})
        with urllib.request.urlopen(req, timeout=180) as response:
            answer = json.load(response)
        if not isinstance(answer, dict) or answer.get("model") != model:
            raise ValueError("unexpected prefix probe model")
        return answer

    if dcp_long_suffix is not None:
        if rank != 0 or tp not in (None, 2, 4, 8):
            raise ValueError("DCP2 requires rank 0 and TP2, TP4 or TP8")
        return _dcp_long_suffix(base, model, port, dcp_long_suffix, 8 if tp is None else tp,
                                expected_moe_backend, generate)

    extended = prompt + " 8, 9, 10, 11, 12, 13, 14, 15,"

    def fetch():
        return counters(request(base + "/metrics"), model, rank)

    unit = sweep_origins_unit if sweep_origins_unit is not None else sweep_suffix_unit
    if shared_prefix_tokens is not None or sweep_match_unit is not None or unit is not None:
        encoded = json.loads(request(base + "/tokenize", dict(model=model, prompt=extended)))
        if shared_prefix_tokens is not None:
            tokens = _shared_input(encoded, shared_prefix_tokens + hash_lookahead_tokens)
            return shared_prefix(fetch, generate, tokens, shared_prefix_tokens,
                                 hash_lookahead_tokens=hash_lookahead_tokens)
        tokens = encoded.get("tokens") if isinstance(encoded, dict) else None
        if unit is not None:
            # Tokenize a separate tail without BOS. Never retokenize or modify
            # the input shared with the text and adjacent-boundary controls.
            _check_sweep(tokens, unit)
            tail_text = "".join(f" {i}," for i in range(16, 16 + unit))
            extra = json.loads(request(base + "/tokenize", dict(
                model=model, prompt=tail_text, add_special_tokens=False)))
            tail = extra.get("tokens") if isinstance(extra, dict) else None
            check = sweep_origins if sweep_origins_unit is not None else sweep_suffixes
            return check(fetch, generate, tokens, tail, unit)
        return sweep(fetch, generate, tokens, sweep_match_unit)

    return measure(fetch, generate, extend=(lambda salt: generate(salt, extended)) if extend_prompt else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--rank", type=int, default=0)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--extend-prompt", action="store_true",
                       help="prime a shorter prompt before testing a continuation")
    modes.add_argument("--shared-prefix-tokens", type=int,
                       help="expect this many hits on suffix change and replay (use a match-unit multiple)")
    parser.add_argument("--hash-lookahead-tokens", type=int, default=0,
                        help="Core num_hash_lookahead_tokens to preserve after the shared cache boundary")
    modes.add_argument("--sweep-match-unit", type=int,
                       help="verify two adjacent cache boundaries with the same tokenized continuation")
    modes.add_argument("--sweep-suffix-unit", type=int,
                       help="check all replay suffix lengths from one token to the server match unit")
    modes.add_argument("--sweep-origins-unit", type=int,
                       help="compare replays built from cold and partial prefills twice per suffix length")
    modes.add_argument("--dcp-long-suffix", type=Path, metavar="SERVER_LOG",
                       help="check two long warm prefills on an isolated Python TP+EP+DCP2+MTP3 server")
    parser.add_argument("--tp", type=int, choices=(2, 4, 8), help="expected DCP test TP and EP size (default 8)")
    parser.add_argument("--expected-moe-backend", help="check DCP test CLI and engine MoE backend configuration")
    args = parser.parse_args()
    report = run(args.model, args.port, args.rank, extend_prompt=args.extend_prompt,
                 shared_prefix_tokens=args.shared_prefix_tokens,
                 hash_lookahead_tokens=args.hash_lookahead_tokens,
                 sweep_match_unit=args.sweep_match_unit, sweep_suffix_unit=args.sweep_suffix_unit,
                 sweep_origins_unit=args.sweep_origins_unit,
                 dcp_long_suffix=args.dcp_long_suffix, tp=args.tp, expected_moe_backend=args.expected_moe_backend)
    print(json.dumps(report))
    raise SystemExit(0 if report["verdict"] == "PASS" else 1)
