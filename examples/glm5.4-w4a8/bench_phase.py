# SPDX-License-Identifier: Apache-2.0
"""Streaming comparison against the same local vLLM endpoint for both modes."""
import json
import sys
import time
import urllib.request


def prompt(question):
    return "[gMASK]<sop><|user|>" + question + "<|assistant|><think>\n</think>\n"


def run(name, prompts, tokens):
    payload = dict(model="glm54", temperature=0, prompt=prompts, max_tokens=tokens,
                   ignore_eos=True, stream=True, return_token_ids=True,
                   stream_options={"include_usage": True})
    req = urllib.request.Request("http://127.0.0.1:8054/v1/completions",
                                 json.dumps(payload).encode(), {"Content-Type": "application/json"})
    times = [[] for _ in prompts]
    ids = [[] for _ in prompts]
    answers = [""] * len(prompts)
    start = time.perf_counter()
    usage = None
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=900) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
            for choice in chunk["choices"]:
                i = choice["index"]
                answers[i] += choice["text"]
                for token in choice.get("token_ids") or []:
                    ids[i].append(token)
                    times[i].append(time.perf_counter() - start)
    assert usage and all(len(row) == tokens for row in times), (usage, ids)
    print(json.dumps(dict(case=name, usage=usage, answers=answers, ids=ids,
                          ttft=[round(t[0], 4) for t in times],
                          tpot=[round((t[-1]-t[0])/(tokens-1), 4) for t in times],
                          wall_s=round(time.perf_counter()-start, 4)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    cities = [prompt(c + "的首都是哪里？只回答城市名。") for c in
              ("中国", "法国", "日本", "英国", "德国", "意大利", "俄罗斯", "韩国")]
    filler = "这是无关的背景信息。"
    cases = {"warm": (cities[:1], 2), "single": (cities[:1], 6),
             "chunk": ([prompt(filler * 38 + "请只回答数字，三加四等于多少？")], 4),
             "batch8": (cities, 6),
             "long": ([prompt(filler * 155 + "请只回答数字，三加四等于多少？")], 4),
             "sparse": ([prompt("请记住编号 7359。" + filler * 355 +
                                "开头的编号是什么？只输出四位数字。")], 6)}
    for case in sys.argv[1:] or ("warm", "single", "chunk", "batch8", "long"):
        run(case, *cases[case])
