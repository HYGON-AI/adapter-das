# SPDX-License-Identifier: Apache-2.0
"""Check structured tool use via a vLLM service without logging reasoning."""
import argparse
from copy import deepcopy
from http.client import IncompleteRead
import ipaddress
import json
import re
import urllib.request


def _host(value):
    if re.fullmatch(r"[\w-]+(?:\.[\w-]+)*\.?", value, re.ASCII):
        return value
    # Use brackets only for an IPv6 literal in the HTTP authority.
    literal = value[1:-1] if value.startswith("[") and value.endswith("]") else value
    if "%" not in literal:
        try:
            return f"[{ipaddress.IPv6Address(literal)}]"
        except ValueError:
            pass
    raise argparse.ArgumentTypeError("expected a hostname or IP address without a URL or port")


class _ToolMarkers:
    """Count generated marker tokens without retaining or exporting token IDs."""

    def __init__(self, marker):
        self.marker = marker
        self.total = self.starts = 0
        self.valid = True

    def observe(self, choice):
        ids = choice.get("token_ids")
        if ids is None:  # Role and finish chunks may have no generated tokens.
            return
        if not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids):
            self.valid = False
            return
        self.total += len(ids)
        self.starts += ids.count(self.marker)

    def count(self, usage):
        expected = usage.get("completion_tokens") if isinstance(usage, dict) else None
        if self.valid and type(expected) is int and expected == self.total > 0:
            return self.starts
        return None


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def stream_reply(response, *, markers=None, prompt_ids=None):
    """Reassemble one OpenAI chat stream without exporting assistant text."""
    reasoning, fragments = [], []
    finish = usage = None
    done = False
    for raw in response:
        line = raw.decode("utf-8").strip()
        if not line or line.startswith(":"):
            continue
        if done or not line.startswith("data:"):
            raise ValueError("unexpected stream event")
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            continue
        chunk = json.loads(data, object_pairs_hook=_unique_object)
        if not isinstance(chunk, dict) or "error" in chunk:
            raise ValueError("invalid stream chunk")
        if prompt_ids is not None and chunk.get("prompt_token_ids") is not None:
            prompt_ids.append(chunk["prompt_token_ids"])
        choices = chunk.get("choices")
        if choices == []:
            # include_usage emits a chunk with no choices after the finish.
            if finish is None or usage is not None or not isinstance(chunk.get("usage"), dict):
                raise ValueError("unexpected usage chunk")
            usage = chunk["usage"]
            continue
        if finish is not None or not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("expected one active stream choice")
        choice = choices[0]
        if not isinstance(choice, dict) or type(choice.get("index")) is not int or choice["index"] != 0:
            raise ValueError("unexpected choice index")
        if markers is not None:
            markers.observe(choice)
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            raise ValueError("invalid stream delta")
        finish = choice.get("finish_reason")
        reasoning.append(delta.get("reasoning") or delta.get("reasoning_content") or "")
        calls = delta.get("tool_calls") or []
        if not calls:
            continue
        if not isinstance(calls, list):
            raise ValueError("expected tool call deltas")
        for call in calls:
            index = call.get("index") if isinstance(call, dict) else None
            if (type(index) is not int or not 0 <= index <= len(fragments)
                    or call.get("type") not in (None, "function")):
                raise ValueError("unexpected tool call")
            if index == len(fragments):
                fragments.append(dict(id=None, type=None, name=[], arguments=[]))
            part = fragments[index]
            if call.get("id") is not None:
                if not isinstance(call["id"], str) or part["id"] not in (None, call["id"]):
                    raise ValueError("mixed call IDs")
                part["id"] = call["id"]
            part["type"] = call.get("type") or part["type"]
            function = call.get("function") or {}
            if not isinstance(function, dict):
                raise ValueError("invalid function delta")
            part["name"].append(function.get("name") or "")
            part["arguments"].append(function.get("arguments") or "")
    if not done or finish is None:
        raise ValueError("incomplete stream")
    complete = [dict(type=p["type"], function=dict(
        name="".join(p["name"]), arguments="".join(p["arguments"]))) for p in fragments]
    message = dict(tool_calls=complete, reasoning="".join(reasoning))
    return dict(choices=[dict(message=message, finish_reason=finish)], usage=usage)


def _usage_counts(usage):
    """Keep token accounting, never free text or error messages from a peer."""
    if not isinstance(usage, dict):
        return None
    counts = {}
    for key, value in usage.items():
        if key.endswith("_tokens") and (type(value) is int or value is None):
            counts[key] = value
        elif key in ("completion_tokens_details", "prompt_tokens_details"):
            counts[key] = _usage_counts(value)
    return counts


def _call_error(call):
    """Return a fixed category only. Never copy peer-provided names or arguments."""
    if not isinstance(call, dict) or call.get("type") != "function":
        return "call_type"
    function = call.get("function")
    if not isinstance(function, dict) or function.get("name") != "lookup_order":
        return "function_name"
    try:
        arguments = json.loads(function.get("arguments"), object_pairs_hook=_unique_object)
    except (TypeError, ValueError):
        return "argument_json"
    if not isinstance(arguments, dict) or arguments.keys() != {"order_id"}:
        return "argument_keys"
    if type(arguments["order_id"]) is not int:
        return "argument_type"
    return None if arguments["order_id"] == 4731 else "argument_value"


def check_call(reply, *, require_thinking=True, tool_choice="auto", require_reasoning_usage=False):
    """Require one structured call. Do not execute it or print model text."""
    if not isinstance(reply, dict):
        reply = {}
    choices = reply.get("choices") or []
    choice = choices[0] if isinstance(choices, list) and len(choices) == 1 else {}
    if not isinstance(choice, dict):
        choice = {}
    message = choice.get("message") or {}
    if not isinstance(message, dict):
        message = {}
    calls = message.get("tool_calls") or []
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    calls = calls if isinstance(calls, list) else []
    errors = [_call_error(call) for call in calls]
    matching = errors.count(None)
    # Mirror vLLM's resolve_finish_reason for a forced single function.
    expected_finish = "stop" if tool_choice == "named" else "tool_calls"
    finish = choice.get("finish_reason")
    structured = len(calls) == matching == 1 and finish == expected_finish
    if not isinstance(reasoning, str):
        reasoning = ""
    has_reasoning = bool(reasoning.strip())
    result = dict(reasoning_chars=len(reasoning), structured_ok=structured,
                  tool_call_count=len(calls), matching_call_count=matching,
                  has_reasoning=has_reasoning,
                  tool_ok=structured and (not require_thinking or has_reasoning),
                  finish_reason=finish if finish in ("stop", "tool_calls", "length", "content_filter") else None,
                  tokens=_usage_counts(reply.get("usage")))
    if len(calls) != 1:
        result["call_error"] = "call_count"
    elif errors[0]:
        result["call_error"] = errors[0]
    elif finish != expected_finish:
        result["call_error"] = "finish_reason"
    if require_reasoning_usage:
        usage = reply.get("usage")
        details = usage.get("completion_tokens_details") if isinstance(usage, dict) else None
        count = details.get("reasoning_tokens") if isinstance(details, dict) else None
        total = usage.get("completion_tokens") if isinstance(usage, dict) else None
        result["reasoning_usage_ok"] = (
            type(count) is int and type(total) is int and 0 < count <= total
        )
        result["tool_ok"] &= result["reasoning_usage_ok"]
    return result


def _render_check(base_url, payload, prompts, usage):
    """Bind the tokenizer controls to the prompt used for generation."""
    def valid(ids, count):
        return (isinstance(ids, list) and type(count) is int and len(ids) == count > 0
                and all(type(i) is int and i >= 0 for i in ids))

    if (len(prompts) != 1 or not isinstance(usage, dict)
            or not valid(prompts[0], usage.get("prompt_tokens"))):
        return "unavailable"

    def render(body):
        request = urllib.request.Request(
            base_url + "/tokenize", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            rendered = json.load(response, object_pairs_hook=_unique_object)
        if not isinstance(rendered, dict) or not valid(rendered.get("tokens"), rendered.get("count")):
            raise ValueError("invalid render response")
        return rendered["tokens"]

    payload = {k: payload[k] for k in ("model", "messages", "tools", "chat_template_kwargs")
               if k in payload}
    renamed = deepcopy(payload)
    renamed["tools"][0]["function"]["name"] = "lookup_invoice"
    changed = deepcopy(payload)
    params = changed["tools"][0]["function"]["parameters"]
    params["properties"]["invoice_id"] = params["properties"].pop("order_id")
    params["required"] = ["invoice_id"]
    try:
        original = render(payload)
        if original != prompts[0]:
            return "prompt_mismatch"
        name_ids = render(renamed)
        if name_ids == original:
            return "name_unchanged"
        parameter_ids = render(changed)
        if parameter_ids == original:
            return "parameter_unchanged"
        if parameter_ids == name_ids:
            return "indistinguishable"
        # A changing template (e.g. current time) can mimic a schema change.
        if render(payload) != original:
            return "unstable"
        return "changed"
    except (OSError, ValueError, IncompleteRead):
        return "unavailable"


def run_probe(argv=None):
    """Run one CLI or model-suite request and return only the safe receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("model")
    parser.add_argument("--host", type=_host, default="127.0.0.1",
                        help="vLLM hostname or IP address (default: 127.0.0.1)")
    parser.add_argument("--cache-salt", help="optional unique prefix cache salt for this request")
    parser.add_argument("--tool-choice", choices=("auto", "required", "named"), default="auto")
    parser.add_argument("--check-tool-render", action="store_true",
                        help="Also verify auto tool name and parameter affect rendered tokens")
    parser.add_argument("--no-parallel-tool-calls", action="store_true",
                        help="request at most one call without changing tool choice")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--presence-penalty", type=float,
                        help="Use the model card's presence penalty for this request")
    parser.add_argument("--tool-start-token-id", type=int,
                        help="Require one generated tool start for single-token delimiters")
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--effort", choices=("high", "xhigh", "low"))
    parser.add_argument("--without-thinking", action="store_true",
                        help="Do not require reasoning from a non-reasoning checkpoint")
    parser.add_argument("--stream", action="store_true",
                        help="Validate a streamed tool call and request the final usage chunk")
    parser.add_argument("--require-reasoning-usage", action="store_true",
                        help="Require a positive reasoning token count within the completion length")
    parser.add_argument("--compute-order", action="store_true",
                        help="Derive the ID before making the same structured call")
    args = parser.parse_args(argv)
    if args.check_tool_render and args.tool_choice != "auto":
        parser.error("--check-tool-render requires automatic tool choice")
    if args.cache_salt == "":
        parser.error("--cache-salt must be a non-empty string")
    if args.presence_penalty is not None and not -2 <= args.presence_penalty <= 2:
        parser.error("--presence-penalty must be in [-2, 2]")
    if args.tool_start_token_id is not None and args.tool_start_token_id < 0:
        parser.error("--tool-start-token-id must be nonnegative")

    payload = {
        "model": args.model,
        "messages": [{
            "role": "user",
            "content": (
                "Determine the integer order ID by computing 67 times 71 minus 26. "
                "Then call lookup_order with the result. Do not answer in words."
                if args.compute_order else
                "Call lookup_order now for order id 4731. Do not answer in words."
            ),
        }],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup_order",
                "description": "Look up order details",
                "parameters": {
                    "type": "object",
                    "properties": {"order_id": {"type": "integer"}},
                    "required": ["order_id"],
                },
            },
        }],
        "tool_choice": (
            {"type": "function", "function": {"name": "lookup_order"}}
            if args.tool_choice == "named" else args.tool_choice
        ),
    }
    if args.cache_salt is not None:
        payload["cache_salt"] = args.cache_salt
    if args.no_parallel_tool_calls:
        payload["parallel_tool_calls"] = False
    if args.seed is not None:
        payload.update(seed=args.seed, top_p=1.0)
    if args.top_p is not None:
        payload["top_p"] = args.top_p
    if args.top_k is not None:
        payload["top_k"] = args.top_k
    if args.presence_penalty is not None:
        payload["presence_penalty"] = args.presence_penalty
    markers = None
    if args.tool_start_token_id is not None or args.check_tool_render:
        payload["return_token_ids"] = True
    if args.tool_start_token_id is not None:
        markers = _ToolMarkers(args.tool_start_token_id)
    if args.effort:
        payload["chat_template_kwargs"] = {"reasoning_effort": args.effort}
    if args.stream:
        payload.update(stream=True, stream_options=dict(include_usage=True))
    prompts = [] if args.check_tool_render else None
    base_url = f"http://{args.host}:{args.port}"
    request = urllib.request.Request(
        base_url + "/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=420) as response:
        try:
            reply = (stream_reply(response, markers=markers, prompt_ids=prompts) if args.stream else
                     json.load(response, object_pairs_hook=_unique_object))
        except (ValueError, TypeError, IncompleteRead):
            raise ValueError("invalid or incomplete SSE response" if args.stream
                             else "empty or invalid JSON response") from None
    result = check_call(reply, require_thinking=not args.without_thinking,
                        tool_choice=args.tool_choice, require_reasoning_usage=args.require_reasoning_usage)
    result["tool_choice"] = args.tool_choice
    if args.check_tool_render:
        if not args.stream and isinstance(reply, dict):
            prompts.append(reply.get("prompt_token_ids"))
        result["tool_render"] = _render_check(base_url, payload, prompts, result["tokens"])
        result["tool_ok"] &= result["tool_render"] == "changed"
    if args.presence_penalty is not None:
        result["presence_penalty"] = args.presence_penalty
    if markers is not None:
        if not args.stream and isinstance(reply, dict):
            choices = reply.get("choices")
            if isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict):
                markers.observe(choices[0])
        count = markers.count(result["tokens"])
        result["generated_tool_starts"] = count
        result["tool_ok"] = result["tool_ok"] and count == 1
    if args.stream:
        result["stream"] = True
    if args.no_parallel_tool_calls:
        result["parallel_tool_calls"] = False
    return result


def main():
    try:
        result = run_probe()
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    print(json.dumps(result))
    if not result["tool_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
