# SPDX-License-Identifier: Apache-2.0
"""Check one isolated vLLM Mooncake P/D pair against a standalone server."""

import argparse
import ipaddress
import json
import math
from pathlib import Path
import re
import secrets
import time
import urllib.request

BYTES = "mooncake_bytes_transferred_sum"
TRANSFERS = "mooncake_bytes_transferred_count"
EXTERNAL = "prompt_tokens_by_source_total"
ERRORS = ("mooncake_num_failed_recvs_total", "mooncake_num_failed_transfers_total",
          "mooncake_num_kv_expired_reqs_total")


DRAFTS = "spec_decode_num_drafts_total"
DRAFT_TOKENS = "spec_decode_num_draft_tokens_total"
ACCEPTED = "spec_decode_num_accepted_tokens_total"
VERIFIED = "spec_decode_num_verified_tokens_total"
ACCEPTED_POS = "spec_decode_num_accepted_tokens_per_pos_total"
VERIFIED_POS = "spec_decode_num_verified_tokens_per_pos_total"
SPEC_COUNTERS = (DRAFTS, DRAFT_TOKENS, ACCEPTED)
TRANSFER_COUNTERS = (BYTES, TRANSFERS, EXTERNAL, *ERRORS)
_GAUGES = ("num_requests_running", "num_requests_waiting")
_REQUESTS = ("request_generation_tokens_count", "request_generation_tokens_sum")
_BUCKET = "request_generation_tokens_bucket"
_LABEL = re.compile(r'\s*([A-Za-z_]\w*)\s*=\s*("(?:[^"\\]|\\.)*")\s*(?:,|$)')


class EngineBusyError(ValueError):
    """All required scheduler gauges exist, but the service has not drained."""


_DSPARK_WORKER = (
    r"\(Worker_DP(?P<dp>0|[1-9][0-9]*)_EP(?P=dp) pid=(?P<pid>[1-9][0-9]*)\) "
    r"INFO [0-9:., -]+\[mooncake_layer_split\.py:[0-9]+\] DSpark Mooncake "
)
_GROUP_IDS = r"(?:0|[1-9]\d*)(?:, *(?:0|[1-9]\d*))*,?"
_CACHE_GROUPS = rf"draft=\((?P<draft>{_GROUP_IDS})\) main=\((?P<main>{_GROUP_IDS})\)"
_DSPARK_LAYOUT = re.compile(_DSPARK_WORKER + r"groups producer=False rank=0 " + _CACHE_GROUPS)
_TRANSFER_KEY = r"(?P<key>[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})"
_DSPARK_RECEIPT = re.compile(
    _DSPARK_WORKER + r"received req=chatcmpl-" + _TRANSFER_KEY +
    r"-[0-9a-f]{8} transfer=xfer-(?P=key) draft_pages=\{(?P<pages>[0-9:, ]+)\} bytes=(?P<size>[1-9][0-9]*)"
)
_SCHEDULER = r"\(EngineCore(?:_DP(?P<dp>0|[1-9]\d*))? pid=(?P<pid>[1-9]\d*)\) INFO [0-9:., -]+"
_CACHE_READY = re.compile(_SCHEDULER + r"\[kv_cache_utils\.py:\d+\] GPU KV cache size: ")
_DRAFT_WINDOW = re.compile(
    _SCHEDULER + r"\[mooncake_layer_split\.py:\d+\] DSpark Mooncake window "
    r"producer=(?P<producer>True|False) transfer=xfer-" + _TRANSFER_KEY +
    r" group=(?P<group>0|[1-9]\d*) context_tokens=(?P<context>[1-9]\d*) "
    r"logical_pages=\[(?P<start>0|[1-9]\d*),(?P<end>[1-9]\d*)\) block_size=(?P<block>[1-9]\d*)"
)
_PREFILL_LAYOUT = re.compile(
    r"\((?:Worker(?:_PCP\d+)?(?:_TP\d+)?(?:_EP\d+)?|EngineCore) pid=[1-9]\d*\) "
    r"INFO [0-9:., -]+\[mooncake_layer_split\.py:\d+\] DSpark Mooncake groups producer=True "
    r"rank=\d+ " + _CACHE_GROUPS
)


def _cache_layout(match):
    draft, main = (tuple(map(int, s.rstrip(",").split(","))) for s in match.group("draft", "main"))
    if sorted(draft + main) != list(range(len(draft) + len(main))):
        raise ValueError("inconsistent DSpark cache group layout")
    return draft, main


def _snapshot_parts(before, after):
    if not before.endswith("\n") or not after.startswith(before) or not after.endswith("\n"):
        raise ValueError("expected complete, append-only DSpark log snapshots")
    return tuple(re.sub(r"\x1b\[[0-9;]*m", "", part) for part in (before, after[len(before):]))


def _dspark_windows(baseline, delta, *, producer, engines):
    """Index the scheduler's logical windows within a single endpoint capture."""
    owners, layouts, windows = {}, set(), {}
    for line in baseline.splitlines():
        owner = _CACHE_READY.match(line.strip())
        if owner:
            dp = owner["dp"] or "0"
            if owners.setdefault(dp, owner["pid"]) != owner["pid"]:
                raise ValueError("ambiguous DSpark scheduler identity")
        if producer and "DSpark Mooncake groups" in line:
            match = _PREFILL_LAYOUT.fullmatch(line.strip())
            if not match:
                raise ValueError("invalid DSpark producer layout")
            layouts.add(_cache_layout(match))
    if set(owners) != engines or len(set(owners.values())) != len(engines):
        raise ValueError("missing or inconsistent DSpark scheduler set")
    if producer:
        if len(layouts) != 1:
            raise ValueError("missing or inconsistent DSpark producer layout")
        draft_groups = set(map(str, layouts.pop()[0]))
    previous = set(re.findall(r"DSpark Mooncake window .*?transfer=xfer-(\S+)", baseline))
    for line in delta.splitlines():
        if "DSpark Mooncake groups" in line or _CACHE_READY.match(line.strip()):
            raise ValueError("DSpark endpoint restarted during scoring")
        if "DSpark Mooncake window" not in line:
            continue
        row = _DRAFT_WINDOW.fullmatch(line.strip())
        if not row or row["producer"] != str(producer):
            raise ValueError("invalid DSpark window or endpoint role")
        dp, key = row["dp"] or "0", row["key"]
        if owners.get(dp) != row["pid"] or key in previous:
            raise ValueError("foreign scheduler or reused DSpark transfer")
        length, start, end, block = map(int, row.group("context", "start", "end", "block"))
        if start >= end or end != (length + block - 1) // block:
            raise ValueError("invalid DSpark logical page range")
        engine, context, groups = windows.setdefault(key, (dp, length, {}))
        if dp != engine or length != context or row["group"] in groups:
            raise ValueError("conflicting or duplicate DSpark group window")
        groups[row["group"]] = (block, end - start)
    if producer and any(groups.keys() != draft_groups for _, _, groups in windows.values()):
        raise ValueError("incomplete DSpark producer groups")
    return windows


def dspark_receipt_window(before: str, after: str, *, expected_requests: int, expected_decode_engines: int,
                          prefill_logs: tuple[str, str] | None = None):
    """With both endpoints, require an unbroken P scheduler → D scheduler → D worker chain."""
    if (type(expected_requests) is not int or type(expected_decode_engines) is not int
            or not 0 < expected_decode_engines <= expected_requests):
        raise ValueError("expected positive request and active decode engine counts")
    baseline, delta = _snapshot_parts(before, after)
    workers, layout = {}, None
    for line in baseline.splitlines():
        if "DSpark Mooncake groups" not in line:
            continue
        match = _DSPARK_LAYOUT.fullmatch(line.strip())
        if not match or match["dp"] in workers or match["pid"] in workers.values():
            raise ValueError("missing or ambiguous DSpark decode worker")
        workers[match["dp"]] = match["pid"]
        groups = _cache_layout(match)
        if layout is not None and layout != groups:
            raise ValueError("inconsistent DSpark cache group layout")
        layout = groups
    if set(workers) != set(map(str, range(expected_decode_engines))):
        raise ValueError("incomplete DSpark decode engine set")

    # The proxy's transfer UUID is the external chat request ID. Core adds
    # an eight-hex suffix to its internal request ID. Never publish either.
    previous = set(re.findall(r"DSpark Mooncake received req=\S+ transfer=xfer-(\S+)", baseline))
    seen = {}
    pages = dict.fromkeys(map(str, layout[0]), 0)
    counts, sizes = dict.fromkeys(workers, 0), dict.fromkeys(workers, 0)
    for line in delta.splitlines():
        if "DSpark Mooncake groups" in line:
            raise ValueError("DSpark worker re-registered in the scoring window")
        if "DSpark Mooncake received" not in line:
            continue
        match = _DSPARK_RECEIPT.fullmatch(line.strip())
        if not match or workers.get(match["dp"]) != match["pid"]:
            raise ValueError("invalid DSpark receipt or worker identity")
        if match["key"] in previous or match["key"] in seen:
            raise ValueError("duplicate DSpark request or transfer")
        groups = {}
        page_count = 0
        for pair in match["pages"].split(","):
            item = re.fullmatch(r"\s*([0-9]+):\s*([1-9][0-9]*)", pair)
            if not item or item[1] not in pages or item[1] in groups:
                raise ValueError("invalid DSpark draft group or page count")
            count = int(item[2])
            groups[item[1]] = count
            pages[item[1]] += count
            page_count += count
        if groups.keys() != pages.keys():
            raise ValueError("missing DSpark draft groups")
        seen[match["key"]] = (match["dp"], groups)
        # Each registered draft page carries a nonempty block. Its actual
        # byte size depends on the checkpoint and may differ between groups.
        size = int(match["size"])
        if size < page_count:
            raise ValueError("DSpark draft bytes smaller than page count")
        counts[match["dp"]] += 1
        sizes[match["dp"]] += size
    if len(seen) != expected_requests or not all(counts.values()):
        raise ValueError("unexpected DSpark request count or inactive decode engine")
    paired = {}
    if prefill_logs is not None:
        sends = _dspark_windows(*_snapshot_parts(*prefill_logs), producer=True, engines={"0"})
        pulls = _dspark_windows(baseline, delta, producer=False, engines=set(workers))
        if sends.keys() != seen.keys() or pulls.keys() != seen.keys():
            raise ValueError("DSpark producer, consumer and receipt transfer IDs differ")
        for key, receipt in seen.items():
            dp, context, groups = pulls[key]
            # PCP and DP group numbers can differ. Cached prefixes shorten the
            # consumer tail. Compare the common boundary and D's actual pages.
            _, boundary, available = sends[key]
            received = {group: count for group, (_, count) in groups.items()}
            if context != boundary or (dp, received) != receipt:
                raise ValueError("DSpark context, decode engine or received pages disagree")
            # A single P group may feed several D groups. Each D tail must
            # fit in a published window of the same block size.
            if any(not any(b == block and n >= count for b, n in available.values())
                   for block, count in groups.values()):
                raise ValueError("DSpark decode tail exceeds producer window")
        paired["paired_transfers"] = len(seen)
    return dict(**paired, verdict="PASS", requests=sum(counts.values()), unique_transfers=len(seen),
                decode_engines=len(workers), draft_groups=list(layout[0]), draft_pages=pages,
                draft_bytes=sum(sizes.values()), requests_per_engine=counts, draft_bytes_per_engine=sizes)


class _Snapshot(dict):
    """Keep the existing totals API and the series behind each scrape."""

    def __init__(self):
        super().__init__()
        self.engines = {}
        # Optional in Rust and multiprocess exporters.
        self.origins = {}


def _labels(raw):
    labels = {}
    pos = 0
    while pos < len(raw):
        match = _LABEL.match(raw, pos)
        if not match or match[1] in labels:
            raise ValueError("invalid Prometheus labels")
        labels[match[1]] = json.loads(match[2])
        pos = match.end()
    return labels


def metrics(text, *, position_width=None, request_window=False):
    values = _Snapshot()
    aggregate = False
    counters = (*TRANSFER_COUNTERS, *SPEC_COUNTERS, *_GAUGES)
    if request_window:
        counters += (*_REQUESTS, _BUCKET)
    if position_width is not None:
        counters += (VERIFIED, ACCEPTED_POS, VERIFIED_POS)
    for line in text.splitlines():
        if line.startswith("process_start_time_seconds "):
            stamp = float(line.partition(" ")[2])
            if not math.isfinite(stamp) or stamp <= 0 or "process" in values.origins:
                raise ValueError("invalid metric process start time")
            values.origins["process"] = stamp
            continue
        if not line.startswith("vllm:"):
            continue
        key, raw = line.rsplit(None, 1)
        name, sep, tags = key[5:].partition("{")
        created = name == "request_generation_tokens_created"
        if name not in counters and not created:
            continue
        if sep and not tags.endswith("}"):
            raise ValueError(f"invalid metric labels {name}")
        labels = _labels(tags[:-1])
        if name == EXTERNAL and labels.get("source") != "external_kv_transfer":
            continue
        engine = labels.get("engine")
        if engine is not None:
            if not engine:
                raise ValueError("empty engine label")
            series = values.engines.setdefault((labels.get("model_name"), engine), {})
        value = float(raw)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid counter {name}")
        if created:
            identity = (labels.get("model_name"), engine)
            if not value or identity in values.origins:
                raise ValueError("invalid request histogram origin")
            values.origins[identity] = value
            continue
        if name in (*TRANSFER_COUNTERS, *_REQUESTS, _BUCKET) and not value.is_integer():
            raise ValueError(f"non-integral counter {name}")
        if name == _BUCKET:
            bound = float(labels.get("le", "nan"))
            if not bound >= 0:
                raise ValueError("invalid request bucket")
            name = f"{_BUCKET}:{bound}"
        if position_width is not None and name in (*SPEC_COUNTERS, VERIFIED, ACCEPTED_POS, VERIFIED_POS):
            if not value.is_integer():
                raise ValueError(f"non-integral token counter {name}")
            if name in (ACCEPTED_POS, VERIFIED_POS):
                pos = labels.get("position", "")
                if not re.fullmatch(r"0|[1-9][0-9]*", pos) or int(pos) >= position_width:
                    raise ValueError(f"invalid draft position {pos!r}")
                name = f"{name}:{pos}"
            elif "position" in labels:
                raise ValueError(f"unexpected position on total {name}")
        if engine is None:
            aggregate = True
        else:
            if name in series:
                raise ValueError(f"duplicate metric {name} for engine {engine}")
            series[name] = value
        # Scheduler gauges identify even idle engines. Never sum them into
        # the counter totals or take differences between two gauge readings.
        if name not in _GAUGES:
            values[name] = values.get(name, 0) + value
    if aggregate and values.engines:
        raise ValueError("mixed aggregate and per-engine metrics")
    return values


def check_engines(before, after, *, side="decode", expected_engines=None,
                  require_idle=False, expected_model=None):
    """Check the managed engines, not the number of physical worker ranks."""
    start = getattr(before, "engines", {})
    end = getattr(after, "engines", {})
    if getattr(before, "origins", {}) != getattr(after, "origins", {}):
        raise ValueError(f"{side} metric origin changed during the request window")
    if start.keys() != end.keys():
        raise ValueError(f"{side} metric engine set changed")
    strict = require_idle or expected_engines is not None or expected_model is not None
    if not start:
        if strict:
            raise ValueError(f"Expected per-engine {side} metrics with engine labels")
        return None  # Historical aggregate-only reports.
    if expected_engines is not None:
        if type(expected_engines) is not int or expected_engines < 1:
            raise ValueError("expected_engines must be a positive integer")
        if len(start) != expected_engines:
            raise ValueError(f"Expected {expected_engines} {side} engines, observed {len(start)}")
    models = {model for model, _ in start}
    if len(models) != 1 or (strict and not all(models)):
        raise ValueError(f"{side} model_name missing or ambiguous")
    model = models.pop()
    if expected_model is not None and model != expected_model:
        raise ValueError(f"{side} model_name {model!r} differs from {expected_model!r}")
    if side == "decode" and {idx for _, idx in start} != set(map(str, range(len(start)))):
        raise ValueError(f"{side} engine IDs must be 0..{len(start) - 1}")
    if require_idle:
        busy = None
        for name, scrape in (("before", start), ("after", end)):
            for identity, series in scrape.items():
                for gauge in _GAUGES:
                    if gauge not in series:
                        raise ValueError(f"missing metric {side} {identity} {gauge} {name}")
                    if series[gauge] and busy is None:
                        busy = f"no idle {side} {name}: {identity} {gauge}={series[gauge]}"
        if busy:
            raise EngineBusyError(busy)
    return model


def _engine_deltas(before, after, counters, side):
    # Historical snapshots have only totals. Never mix them with engine data.
    start = getattr(before, "engines", None) or {None: before}
    end = getattr(after, "engines", None) or {None: after}
    if start.keys() != end.keys():
        raise ValueError(f"{side} metric engine set changed")
    for identity, previous in start.items():
        current = end[identity]
        delta = {}
        for name in counters:
            if name not in previous or name not in current:
                raise ValueError(f"missing metric {side} {identity} {name}")
            change = current[name] - previous[name]
            if change < 0 or (name in ERRORS and change):
                raise ValueError(f"counter reset or error {side} {identity} {name} {change}")
            delta[name] = change
        yield delta


def request_window(before, after, *, side, requests, output_lengths=None, require_active=False):
    """Match completed requests and token usage, independent of draft or RDMA counters."""
    # Respect the service's actual bucket boundaries (Python and Rust differ).
    bounds = {k: float(k.partition(":")[2]) for k in before if k.startswith(_BUCKET + ":")}
    if bounds.keys() != {k for k in after if k.startswith(_BUCKET + ":")}:
        raise ValueError(f"{side} request histogram buckets changed")
    buckets = sorted(bounds, key=bounds.get)
    if buckets and bounds[buckets[-1]] != math.inf:
        raise ValueError(f"{side} request histogram missing +Inf bucket")
    total = tokens = 0
    counts = {}
    deltas = _engine_deltas(before, after, (*_REQUESTS, *buckets), side)
    for identity, delta in zip(before.engines, deltas, strict=True):
        _, engine = identity
        # Opposing errors can cancel across engines, or across the two scrapes.
        for phase, values in (("before", before.engines[identity]), ("after", after.engines[identity]),
                              ("delta", delta)):
            cumulative = [values[key] for key in buckets]
            if cumulative and (cumulative != sorted(cumulative) or cumulative[-1] != values[_REQUESTS[0]]):
                raise ValueError(f"invalid {side} engine {engine} request buckets at {phase}")
        count, generated = (int(delta[name]) for name in _REQUESTS)
        if ((require_active and not count) or (not count and generated)
                or (output_lengths is not None and generated < count)):
            raise ValueError(f"invalid {side} per-engine request activity")
        total += count
        tokens += generated
        counts[engine] = count
    if total != requests:
        raise ValueError(f"{side} request count mismatch: observed {total}, expected {requests}")
    if output_lengths is not None:
        if len(output_lengths) != requests or tokens != sum(output_lengths):
            raise ValueError(f"{side} output tokens differ from scored responses")
        for key, bound in bounds.items():
            if after[key] - before[key] != sum(length <= bound for length in output_lengths):
                raise ValueError(f"{side} request bucket {bound} differs from scored responses")
    return dict(requests=total, output_tokens=tokens, requests_per_engine=counts)


def speculative_deltas(before, after, width):
    """Only attribute decode work observed between the two snapshots."""
    if width < 1:
        raise ValueError("invalid draft width")
    change = dict.fromkeys(SPEC_COUNTERS, 0)
    for delta in _engine_deltas(before, after, SPEC_COUNTERS, "decode"):
        if delta[DRAFT_TOKENS] != width * delta[DRAFTS]:
            raise ValueError("unexpected draft width")
        if delta[ACCEPTED] > delta[DRAFT_TOKENS]:
            raise ValueError("invalid acceptance counters")
        for key in SPEC_COUNTERS:
            change[key] += delta[key]
    if not change[DRAFTS] or not change[DRAFT_TOKENS]:
        raise ValueError("no speculative decoding observed")
    return change


def _draft_counters(width):
    return (*SPEC_COUNTERS, VERIFIED,
            *(f"{key}:{i}" for key in (ACCEPTED_POS, VERIFIED_POS) for i in range(width)))


def check_draft_baseline(text, *, model, draft_width, expected_decode_engines=1):
    """Require all position series before spending a full evaluation window.

    A fresh Rust frontend exposes totals before the first draft has created
    the position series. A missing series cannot serve as a zero baseline.
    Historical counts do not establish acceptance during the upcoming run.
    """
    if not model or type(draft_width) is not int or draft_width < 1:
        raise ValueError("expected a model and a positive draft width")
    if type(expected_decode_engines) is not int or expected_decode_engines < 1:
        raise ValueError("expected_decode_engines must be a positive integer")
    snapshot = metrics(text, position_width=draft_width)
    check_engines(snapshot, snapshot, expected_model=model,
                  expected_engines=expected_decode_engines, require_idle=True)
    for identity, series in snapshot.engines.items():
        for key in _draft_counters(draft_width):
            if key not in series:
                raise ValueError(f"missing metric {identity} {key}, warm up each engine "
                                 "and take a new idle snapshot before evaluation")


def check_mtp_receipt(stats, width):
    """Recheck a fixed-width MTP activity receipt, including rarely accepted tails."""
    drafts = stats["drafts"]
    accepted = stats["accepted_by_position"]
    verified = stats["verified_by_position"]
    if (type(width) is not int or width < 1 or not isinstance(accepted, list)
            or not isinstance(verified, list) or len(accepted) != width or len(verified) != width
            or any(type(n) is not int for n in (
                drafts, stats["draft_tokens"], stats["accepted_tokens"], *accepted, *verified))
            or drafts < 1 or stats["draft_tokens"] != width * drafts
            or not 0 < sum(accepted) == stats["accepted_tokens"]
            or verified != [drafts] * width
            or any(not 0 <= n <= prev for n, prev in zip(accepted, [drafts] + accepted))):
        raise ValueError("invalid MTP position evidence")


def draft_position_deltas(before, after, width, *, require_all_accepted=True):
    """Check a fixed-width draft window per engine before merging position totals."""
    positions = range(width)
    accepted = [0] * width
    verified = [0] * width
    for delta in _engine_deltas(before, after, _draft_counters(width), "decode"):
        a = [int(delta[f"{ACCEPTED_POS}:{i}"]) for i in positions]
        v = [int(delta[f"{VERIFIED_POS}:{i}"]) for i in positions]
        if sum(a) != delta[ACCEPTED] or sum(v) != delta[VERIFIED] or sum(v) != delta[DRAFT_TOKENS]:
            raise ValueError("draft position sums differ from token totals")
        for i in positions:
            if v[i] != delta[DRAFTS] or a[i] > v[i] or (i and a[i] > a[i - 1]):
                raise ValueError(f"inconsistent draft counters at position {i}")
            accepted[i] += a[i]
            verified[i] += v[i]
    if require_all_accepted and not all(accepted):
        raise ValueError("not all draft positions were accepted in the window")
    return {"accepted_by_position": accepted, "verified_by_position": verified}


def validate(before, after, reference, answer, expected, *, require_idle=False, expected_model=None,
             expected_decode_engines=None):
    if reference != expected or answer != reference:
        raise ValueError(f"unexpected answer {reference=!r}, {answer=!r}")
    return transfer_deltas(before, after, require_idle=require_idle, expected_model=expected_model,
                           expected_decode_engines=expected_decode_engines)


def transfer_deltas(before, after, *, expected_decode_engines=None, require_idle=False,
                    expected_model=None):
    """Validate both ends of a transfer window with no other traffic."""
    receipt = {}
    counts = {side: len(getattr(before[side], "engines", {}))
              for side in ("prefill", "decode")}
    if bool(counts["prefill"]) != bool(counts["decode"]):
        raise ValueError("mixed aggregate and per-engine snapshots")
    model = check_engines(before["decode"], after["decode"],
                          expected_engines=expected_decode_engines,
                          require_idle=require_idle, expected_model=expected_model)
    check_engines(before["prefill"], after["prefill"], side="prefill",
                  require_idle=require_idle, expected_model=model)
    for side in ("prefill", "decode"):
        totals = dict.fromkeys(TRANSFER_COUNTERS, 0)
        for delta in _engine_deltas(before[side], after[side], TRANSFER_COUNTERS, side):
            if bool(delta[BYTES]) != bool(delta[TRANSFERS]):
                raise ValueError(f"no matching Mooncake transfer count and bytes on {side}")
            for key in TRANSFER_COUNTERS:
                totals[key] += delta[key]
        receipt[side] = totals
    if not any(side[BYTES] > 0 and side[TRANSFERS] > 0 for side in receipt.values()):
        raise ValueError("no completed Mooncake transfer")
    if receipt["decode"][EXTERNAL] <= 0:
        raise ValueError("no external KV consumed on decode")
    if counts["prefill"]:
        receipt["engines_checked"] = counts
        if model:
            receipt["model_name"] = model
    return receipt


def request(url, data=None):
    headers = {"Content-Type": "application/json"}
    payload = json.dumps(data).encode() if data else None
    with urllib.request.urlopen(urllib.request.Request(url, payload, headers),
                                timeout=180) as response:
        return response.read().decode()


def endpoints(args):
    urls = {}
    for name in ("prefill", "decode", "proxy", "reference"):
        if name == "reference" and getattr(args, "direct_decode_reference", False):
            continue
        host = ipaddress.ip_address(getattr(args, name + "_host"))
        port = getattr(args, name)
        if not 1 <= port <= 65535:
            raise ValueError("invalid service port")
        address = f"[{host}]" if host.version == 6 else str(host)
        urls[name] = f"http://{address}:{port}"
    if len(set(urls.values())) != len(urls):
        raise ValueError("use distinct service endpoints")
    if getattr(args, "direct_decode_reference", False):
        urls["reference"] = urls["decode"]
    return urls


def parse_rdma_counter(raw):
    """Parse the unsigned 64-bit port counter before converting to bytes."""
    if not re.fullmatch(r"[0-9]{1,20}", raw) or int(raw) >= 1 << 64:
        raise ValueError("expected one unsigned 64-bit integer RDMA counter")
    return int(raw)


def read_rdma_bytes(path):
    """Read one sysfs port counter, live or saved. Each unit is four octets."""
    return 4 * parse_rdma_counter(path.read_text().strip())


def rdma_delta_bytes(start, end, deltas):
    """Port-wide traffic must cover the transfer. It may include unrelated traffic."""
    if end < start:
        raise ValueError("RDMA counter reset")
    if end - start < max(deltas[side][BYTES] for side in ("prefill", "decode")):
        raise ValueError("no matching local RDMA traffic")
    return end - start


def rdma_bytes(device, side, port):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", device) or port < 1:
        raise ValueError("invalid local RDMA device or port")
    counter = "port_rcv_data" if side == "decode" else "port_xmit_data"
    path = Path("/sys/class/infiniband", device, "ports", str(port), "counters", counter)
    return read_rdma_bytes(path)


def receipt_prompt(expected, repeats=150):
    """Keep the random key in the first line and require an exact plain-text reply."""
    return (f"The receipt number is {expected}.\n" + "This line contains no numbers. " * repeats
            + "\nCopy the receipt number from the first line. Reply with exactly five ASCII digits. "
            "No Markdown, bold, punctuation, spaces or explanation.")


def _receipt_window(before, after, usage, minimum):
    """Only count transferred tokens on the D engine that served the proxy request."""
    for name in ("prompt_tokens", "completion_tokens"):
        value = usage.get(name) if isinstance(usage, dict) else None
        if type(value) is not int or value < 1:
            raise ValueError(f"missing or invalid proxy usage.{name}")
    request_window(before["prefill"], after["prefill"], side="prefill", requests=1)
    start, end = before["decode"], after["decode"]
    window = request_window(start, end, side="decode", requests=1,
                            output_lengths=[usage["completion_tokens"]])
    active = next(rank for rank, count in window["requests_per_engine"].items() if count)
    external = 0
    changes = _engine_deltas(start, end, (EXTERNAL,), "decode")
    for (_, rank), delta in zip(start.engines, changes, strict=True):
        if rank == active:
            external = delta[EXTERNAL]
        elif delta[EXTERNAL]:
            raise ValueError("external KV consumed on a different decode engine")
    if int(external) != external or not minimum <= external <= usage["prompt_tokens"]:
        raise ValueError(f"expected {minimum}..{usage['prompt_tokens']} external tokens, got {external}")
    return dict(decode_engine=active, prompt_tokens=usage["prompt_tokens"], external_tokens=int(external))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    reference = parser.add_mutually_exclusive_group(required=True)
    reference.add_argument("--reference", type=int)
    reference.add_argument("--direct-decode-reference", action="store_true",
                           help="compare against D without KV transfer and with a fresh cache salt")
    parser.add_argument("--chat-template-kwargs", type=json.loads,
                        default={"enable_thinking": False},
                        help="JSON object accepted by the checkpoint chat template")
    parser.add_argument("--max-tokens", type=int, default=32,
                        help="generation limit for both reference and proxy (default: 32)")
    parser.add_argument("--receipt-repeats", type=int, default=150,
                        help="copies of the filler sentence in both prompts (default: 150)")
    parser.add_argument("--min-external-tokens", type=int,
                        help="require a single proxy request and at least this many external KV tokens on its D rank")
    parser.add_argument("--draft-width", type=int, help="require this many proposed tokens per draft")
    parser.add_argument("--expected-decode-engines", type=int,
                        help="require exactly this many managed D engines in both snapshots")
    for name in ("prefill", "decode", "proxy", "reference"):
        if name != "reference":
            parser.add_argument("--" + name, type=int, required=True)
        parser.add_argument("--" + name + "-host", default="127.0.0.1")
    parser.add_argument("--rdma-device", help="local HCA, e.g. mlx5_1")
    parser.add_argument("--rdma-port", type=int, default=1)
    parser.add_argument("--rdma-side", choices=["prefill", "decode"], default="decode")
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens must be a positive integer")
    if args.receipt_repeats < 1:
        parser.error("--receipt-repeats must be a positive integer")
    if args.min_external_tokens is not None and args.min_external_tokens < 1:
        parser.error("--min-external-tokens must be a positive integer")
    if args.expected_decode_engines is not None and args.expected_decode_engines < 1:
        parser.error("--expected-decode-engines must be a positive integer")
    if not isinstance(args.chat_template_kwargs, dict):
        parser.error("--chat-template-kwargs must be a JSON object")
    try:
        urls = endpoints(args)
    except ValueError as exc:
        parser.error(str(exc))
    expected = str(10000 + secrets.randbelow(90000))
    prompt = receipt_prompt(expected, args.receipt_repeats)

    def snapshot():
        return {side: metrics(request(urls[side] + "/metrics"),
                              request_window=args.min_external_tokens is not None)
                for side in ("prefill", "decode")}

    def chat(side):
        data = {"model": args.model, "temperature": 0, "max_tokens": args.max_tokens,
                "chat_template_kwargs": args.chat_template_kwargs,
                "messages": [{"role": "user", "content": prompt}]}
        if side == "reference" and args.direct_decode_reference:
            data["cache_salt"] = secrets.token_hex(16)
        result = json.loads(request(urls[side] + "/v1/chat/completions", data))
        choice = result["choices"][0]
        reason = choice.get("finish_reason")
        if reason != "stop":
            raise ValueError(f"incomplete generation on {side} (finish_reason={reason!r}, "
                             f"--max-tokens={args.max_tokens})")
        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            content = "".join(part["text"] for part in content
                              if isinstance(part, dict) and part.get("type") == "text"
                              and isinstance(part.get("text"), str))
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{side} returned no final text in message.content "
                             f"(--max-tokens={args.max_tokens})")
        return content.strip(), result.get("usage")

    # A direct request also increments the consumer's draft counters.
    # Take both transfer snapshots first in this mode.
    reference = expected if args.direct_decode_reference else chat("reference")[0]
    before = snapshot()
    for side, values in before.items():
        check_engines(values, values, side=side, require_idle=True, expected_model=args.model,
                      expected_engines=args.expected_decode_engines if side == "decode" else None)
    if args.rdma_device:
        start = rdma_bytes(args.rdma_device, args.rdma_side, args.rdma_port)
    answer, usage = chat("proxy")
    # Worker statistics can lag the HTTP response by a logging interval.
    for attempt in range(31):
        try:
            after = snapshot()
            deltas = validate(before, after, reference, answer, expected,
                              require_idle=True, expected_model=args.model,
                              expected_decode_engines=args.expected_decode_engines)
            if args.min_external_tokens is not None:
                deltas["receipt"] = _receipt_window(before, after, usage, args.min_external_tokens)
            if args.draft_width is not None:
                deltas["speculative"] = speculative_deltas(
                    before["decode"], after["decode"], args.draft_width)
            if args.rdma_device:
                end = rdma_bytes(args.rdma_device, args.rdma_side, args.rdma_port)
                deltas["rdma"] = dict(device=args.rdma_device, port=args.rdma_port,
                                      side=args.rdma_side,
                                      counter_bytes=rdma_delta_bytes(start, end, deltas))
        except ValueError as error:
            if attempt == 30 or not str(error).startswith("no "):
                raise
            time.sleep(1)
        else:
            if args.direct_decode_reference:
                reference, _ = chat("reference")
                if reference != answer:
                    raise ValueError(f"direct decode answer differs: {reference!r} vs {answer!r}")
            print(json.dumps(dict(model=args.model, reference=reference, answer=answer,
                                  direct_decode_reference=args.direct_decode_reference,
                                  deltas=deltas), sort_keys=True))
            return


if __name__ == "__main__":
    main()
