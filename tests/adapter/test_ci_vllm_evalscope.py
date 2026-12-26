# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from tools.vllm_evalscope import inspect_run


def make_run(root, fault=None):
    for name in ("reports", "predictions", "reviews"):
        (root / name / "model").mkdir(parents=True)
    metric = dict(identity=dict(name="accuracy", aggregation="pass_at_k", dimensions={"k": 1}),
                  num=32, score=1.0 if fault == "metric" else 0.9688)
    (root / "reports/model/humaneval.json").write_text(json.dumps(dict(
        dataset_name="humaneval", num=32, model_name="model", metrics=[metric])))
    preds, reviews = [], []
    for i in range(32):
        meta = {"task_id": f"HumanEval/{i}"}
        usage = dict(reasoning_tokens=0 if fault == "thinking" else 2, output_tokens=3)
        output = dict(usage=usage, choices=[dict(stop_reason="stop" if i else "max_tokens")])
        preds.append(dict(index=i, model="/models/model", metadata=meta, model_output=output))
        score = dict(status="success", metadata=meta, value=dict(acc=i > 0))
        reviews.append(dict(index=i, sample_score=dict(score=score)))
    if fault == "duplicate":
        reviews[3] = reviews[2]
    if fault == "missing":
        preds.pop()
    if fault == "mismatch":
        preds[1]["index"] = 3
    if fault == "scorer":
        reviews[0]["sample_score"]["score"]["status"] = "error"
    if fault == "model":
        preds[1]["model"] = "other"
    if fault == "transport":
        preds[3]["model_output"]["error"] = "timeout"
    for name, rows in (("predictions", preds), ("reviews", reviews[::-1])):
        (root / name / "model/humaneval_openai_humaneval.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows))


def test_unordered_reviews_and_truncation(tmp_path):
    make_run(tmp_path)
    report = inspect_run(tmp_path, "/models/model", require_thinking=True)
    assert report["truncated"] == ["HumanEval/0"]
    assert report["passed"] == 31
    assert "messages" not in report["results"][0]


@pytest.mark.parametrize("fault", [
    "duplicate", "missing", "mismatch", "transport", "metric", "model", "scorer", "thinking",
])
def test_invalid_evidence(tmp_path, fault):
    make_run(tmp_path, fault)
    with pytest.raises(ValueError):
        inspect_run(tmp_path, "/models/model", require_thinking=True)
