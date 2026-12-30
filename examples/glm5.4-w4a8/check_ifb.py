# SPDX-License-Identifier: Apache-2.0
"""Run against a quiet GLM54 IFB endpoint with MTP3 and the glm47 parsers."""
import argparse
import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import requests


def mtp_counts(base):
    response = requests.get(base + "/metrics", timeout=30)
    response.raise_for_status()
    return tuple(sum(int(float(line.split()[1])) for line in response.text.splitlines()
                     if line.startswith("vllm:spec_decode_num_" + name + "_total{"))
                 for name in ("drafts", "draft_tokens", "accepted_tokens"))


def check_rank_consistency(base):
    """Exercise the same greedy prompt on each DP owner, including hidden tokens."""
    reference = None
    for rank in range(8):
        payload = dict(model="glm54", prompt="The capital of France is", temperature=0,
                       max_tokens=16, return_token_ids=True, skip_special_tokens=False,
                       cache_salt=uuid.uuid4().hex)
        response = requests.post(base + "/v1/completions", json=payload, timeout=600,
                                 headers={"X-Data-Parallel-Rank": str(rank)})
        response.raise_for_status()
        choice = response.json()["choices"][0]
        tokens = choice.get("token_ids") or []
        if len(tokens) != 16 or "[gMASK]" in choice["text"] or choice["finish_reason"] != "length":
            raise AssertionError(f"Invalid completion on rank {rank}: {choice}")
        if reference is None:
            reference = tokens
        elif tokens != reference:
            raise AssertionError(f"Greedy IDs differ on rank {rank}: {tokens} vs rank 0: {reference}")
    print("Greedy token IDs match across all eight DP ranks")


def check_inflight(base):
    started = Event()
    done = Event()

    def complete(prompt, key, live=False):
        payload = dict(model="glm54", messages=[dict(role="user", content=prompt)],
                       temperature=0, stream=True, max_tokens=160, cache_salt=key,
                       chat_template_kwargs={"enable_thinking": False})
        answer = ""
        finish = None
        complete_stream = False
        with requests.post(base + "/v1/chat/completions", json=payload, stream=True, timeout=600,
                           headers={"X-Data-Parallel-Rank": "2"}) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1):
                if line == b"data: [DONE]":
                    complete_stream = True
                    break
                if not line.startswith(b"data: "):
                    continue
                for choice in json.loads(line[6:])["choices"]:
                    answer += choice["delta"].get("content") or ""
                    finish = choice.get("finish_reason") or finish
                    if live and answer:
                        started.set()
        if live:
            done.set()
        if not complete_stream or not answer.strip() or finish != "stop":
            raise AssertionError(f"Incomplete answer: {answer}")
        return answer.strip()

    salt = uuid.uuid4().hex
    marker = "az-7394"
    rows = [f"档案{i}号：今日检查已结束，设备状态正常。" for i in range(65)]
    rows.insert(21, f"唯一的入库验证码为 {marker}。")
    lookup = "\n".join(rows) + "\n请只输出这份档案里的入库验证码，不要添加其他文字。"
    intro = "请用三句话介绍中国的三个城市，依次为北京、上海、杭州。每个城市介绍一个地标。"
    with ThreadPoolExecutor(1) as pool:
        active = pool.submit(complete, intro, uuid.uuid4().hex, True)
        while not started.wait(1):
            if active.done():
                active.result()
                raise AssertionError("Stream closed without generated tokens")
        if done.is_set():
            raise AssertionError("Decode finished before the second prompt arrived")
        mixed = complete(lookup, salt)
        cities = active.result()
    repeated = complete(lookup, salt)
    if any(city not in cities for city in ("北京", "上海", "杭州")) or marker in cities:
        raise AssertionError(f"Unexpected city answer: {cities}")
    if any(answer.lower() != marker for answer in (mixed, repeated)):
        raise AssertionError(f"Incorrect retrieval: {mixed}, {repeated}")
    print("Same-rank insertion and repeated lookup passed", mixed)


def check_chat(base, stream, tool):
    payload = dict(model="glm54", stream=stream, temperature=0, max_tokens=384,
                   chat_template_kwargs={"enable_thinking": not tool})
    prompt = "只回答一个数字。17加28等于多少？"
    if tool:
        prompt = "请调用 lookup_weather 查询北京的天气，city 参数只填写北京。"
        schema = dict(type="object", properties={"city": {"type": "string"}}, required=["city"])
        payload.update(tool_choice="auto", tools=[dict(type="function", function=dict(
            name="lookup_weather", description="查询指定城市天气", parameters=schema))])
    payload["messages"] = [dict(role="user", content=prompt)]
    response = requests.post(base + "/v1/chat/completions", json=payload, timeout=600)
    response.raise_for_status()
    if stream:
        lines = response.text.splitlines()
        if "data: [DONE]" not in lines:
            raise AssertionError("Incomplete event stream")
        chunks = (json.loads(s[6:]) for s in lines if s.startswith("data: ") and s[6:] != "[DONE]")
        choices = [choice for chunk in chunks for choice in chunk["choices"]]
        parts = [choice["delta"] for choice in choices]
    else:
        choices = response.json()["choices"]
        parts = [choice["message"] for choice in choices]
    expected = "tool_calls" if tool else "stop"
    finishes = [c["finish_reason"] for c in choices if c.get("finish_reason") is not None]
    if finishes != [expected] or choices[-1].get("finish_reason") != expected:
        raise AssertionError(f"Expected {expected}, got {finishes}")
    if tool:
        calls = [c["function"] for p in parts for c in p.get("tool_calls") or [] if c.get("function")]
        name = "".join(c.get("name") or "" for c in calls)
        args = "".join(c.get("arguments") or "" for c in calls)
        if name != "lookup_weather" or json.loads(args) != {"city": "北京"}:
            raise AssertionError(f"Bad tool call {name} {args}")
    else:
        answer = "".join(p.get("content") or "" for p in parts)
        reasoning = "".join(p.get("reasoning") or p.get("reasoning_content") or "" for p in parts)
        if not reasoning.strip() or answer.strip() != "45":
            raise AssertionError("Expected separate reasoning and answer fields")
    print("OpenAI fields passed", "tool" if tool else "reasoning", "stream", stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    url = parser.parse_args().base.rstrip("/")
    check_rank_consistency(url)
    initial = mtp_counts(url)
    check_inflight(url)
    for use_tool in (False, True):
        for streaming in (False, True):
            check_chat(url, streaming, use_tool)
    rounds, proposed, accepted = (b - a for a, b in zip(initial, mtp_counts(url)))
    print("MTP rounds, proposed and accepted", rounds, proposed, accepted)
    if not 0 < accepted <= proposed <= 3 * rounds or proposed <= 2 * rounds:
        raise AssertionError("Expected three-token drafting and nonzero acceptance")
