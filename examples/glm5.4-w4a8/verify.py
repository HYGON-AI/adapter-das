# SPDX-License-Identifier: Apache-2.0
"""Protocol and deterministic smoke checks, not an accuracy benchmark."""
import json
from threading import Lock
import urllib.request
from concurrent.futures import ThreadPoolExecutor

OUTPUT_LOCK = Lock()
ROOT = "http://127.0.0.1:8054"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(payload, chat=False):
    route = "/v1/chat/completions" if chat else "/v1/completions"
    data = {"model": "glm54", "temperature": 0, "max_tokens": 8, **payload}
    req = urllib.request.Request(ROOT + route, json.dumps(data).encode(),
                                 {"Content-Type": "application/json"})
    with opener.open(req, timeout=500) as r:
        if data.get("stream"):
            chunks = [line[6:].strip() for line in r if line.startswith(b"data: ")]
            assert chunks[-1] == b"[DONE]"
            resp = [json.loads(c) for c in chunks[:-1]]
            text = "".join(c["choices"][0]["text"] for c in resp)
            assert resp[-1]["choices"][0]["finish_reason"] in ("stop", "length")
        else:
            resp = json.load(r)
            choice = resp["choices"][0]
            assert choice["finish_reason"] in ("stop", "length")
            text = choice["message"]["content"] if chat else choice["text"]
            assert resp["usage"]["completion_tokens"] > 0
        assert text and text.strip()
        with OUTPUT_LOCK:
            print(json.dumps({"input": data, "response": resp}, ensure_ascii=False), flush=True)
        return text


if __name__ == "__main__":
    with opener.open(ROOT + "/health", timeout=10) as r:
        assert r.status == 200
    with opener.open(ROOT + "/v1/models", timeout=10) as r:
        assert "glm54" in [item["id"] for item in json.load(r)["data"]]
    simple = {"prompt": "1+1="}
    result = request(simple)
    assert result.lstrip().startswith("2"), result
    other = request({"prompt": "[gMASK]<sop><|user|>中国的首都是哪里？只回答城市名。<|assistant|><think>\n</think>\n"})
    assert "北京" in other, other
    assert request(dict(simple, stream=True)) == result
    # Cross a chunk and a 128-token second-cycle cache window.
    long_prompt = "这是无关的背景信息。" * 38
    long_text = request({"prompt": "[gMASK]<sop><|user|>" + long_prompt +
                         "请只回答数字，三加四等于多少？<|assistant|><think>\n</think>\n"})
    assert "7" in long_text, long_text
    assert request(simple) == result
    request({"messages": [{"role": "user", "content": "计算1加1。"}]}, chat=True)
    print("PASS: text completion, streaming, chunked prefill, cache isolation, chat transport")
    questions = [("中国的首都是哪里？", "北京"), ("法国的首都是哪里？", "巴黎"),
                 ("日本的首都是哪里？", "东京"), ("英国的首都是哪里？", "伦敦")]
    def city(pair):
        prompt = "[gMASK]<sop><|user|>" + pair[0] + "只回答城市名。<|assistant|><think>\n</think>\n"
        return request({"prompt": prompt})
    with ThreadPoolExecutor(4) as pool:
        answers = list(pool.map(city, questions))
    for answer, (_, expected) in zip(answers, questions):
        assert expected in answer, (expected, answer)
    print("PASS: concurrent city prompts", answers, flush=True)
    context = "这是无关的背景信息。" * 355
    out = request({"prompt": "[gMASK]<sop><|user|>请记住编号 7359。"+context+
                    "开头的编号是什么？只输出四位数字。<|assistant|><think>\n</think>\n"})
    assert "7359" in out, out
    assert request(simple) == result
    print("PASS: retrieval and subsequent short completion")
