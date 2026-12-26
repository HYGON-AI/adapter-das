# SPDX-License-Identifier: Apache-2.0
"""Check structured tool use via a vLLM service without logging reasoning."""
import argparse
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


def check_call(reply, *, require_thinking=True, tool_choice="auto"):
    """Require one structured call. Do not execute it or print model text."""
    if not isinstance(reply, dict):
        reply = {}
    choices = reply.get("choices") or []
    choice = choices[0] if len(choices) == 1 else {}
    message = choice.get("message") or {}
    calls = message.get("tool_calls") or []
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    function = calls[0].get("function", {}) if len(calls) == 1 else {}
    try:
        arguments = json.loads(function.get("arguments", "{}"))
    except (TypeError, ValueError):
        arguments = {}
    # Mirror vLLM's resolve_finish_reason for a forced single function.
    expected_finish = "stop" if tool_choice == "named" else "tool_calls"
    structured = (
        len(calls) == 1 and calls[0].get("type") == "function"
        and function.get("name") == "lookup_order"
        and arguments == {"order_id": 4731}
        and type(arguments["order_id"]) is int
        and choice.get("finish_reason") == expected_finish
    )
    has_reasoning = bool(reasoning.strip())
    return dict(reasoning_chars=len(reasoning), structured_ok=structured,
                has_reasoning=has_reasoning,
                tool_ok=structured and (not require_thinking or has_reasoning),
                finish_reason=choice.get("finish_reason"), tokens=reply.get("usage"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("model")
    parser.add_argument("--host", type=_host, default="127.0.0.1",
                        help="vLLM hostname or IP address (default: 127.0.0.1)")
    parser.add_argument("--cache-salt", help="optional unique prefix cache salt for this request")
    parser.add_argument("--tool-choice", choices=("auto", "required", "named"), default="auto")
    parser.add_argument("--no-parallel-tool-calls", action="store_true",
                        help="request at most one call without changing tool choice")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--effort", choices=("high", "xhigh", "low"))
    parser.add_argument("--without-thinking", action="store_true",
                        help="Do not require reasoning from a non-reasoning checkpoint")
    parser.add_argument("--compute-order", action="store_true",
                        help="Derive the ID before making the same structured call")
    args = parser.parse_args()
    if args.cache_salt == "":
        parser.error("--cache-salt must be a non-empty string")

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
    if args.effort:
        payload["chat_template_kwargs"] = {"reasoning_effort": args.effort}
    request = urllib.request.Request(
        f"http://{args.host}:{args.port}/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=420) as response:
        try:
            reply = json.load(response)
        except json.JSONDecodeError:
            raise SystemExit("empty or invalid JSON response") from None
    result = check_call(reply, require_thinking=not args.without_thinking,
                        tool_choice=args.tool_choice)
    result["tool_choice"] = args.tool_choice
    if args.no_parallel_tool_calls:
        result["parallel_tool_calls"] = False
    print(json.dumps(result))
    if not result["tool_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
