# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from hcu_adapter.bridges import sglang_qwen4_parsers as bridge


@pytest.mark.parametrize(
    "model_type", ["qwen4", "qwen4_moe", "qwen4_text", "qwen4_moe_text"]
)
def test_checkpoint_identity(model_type):
    for config in (
        NS(model_type=model_type),
        NS(model_type="wrapper", text_config=NS(model_type=model_type)),
        {"text_config": {"source_model_type": model_type}},
        NS(source_model_type=model_type),
    ):
        assert bridge._is_qwen4_checkpoint(config)


@pytest.mark.parametrize("model_type", ["qwen3", "qwen3_moe", "qwen40", None])
def test_no_path_or_prefix_matching(model_type):
    config = NS(model_type=model_type, name_or_path="/models/Qwen4-35B-A3B")
    assert not bridge._is_qwen4_checkpoint(config)


def test_template_specificity_and_order():
    generic = NS(value="deepseek-r1")
    rules = NS(
        DetectionRule=lambda name, value, predicate: NS(
            value=value, predicate=predicate
        ),
        REASONING_PARSER_RULES=(generic,),
        TOOL_CALL_PARSER_RULES=(),
    )
    bridge._add_rules(rules, rules)
    bridge._add_rules(rules, rules)
    assert [r.value for r in rules.REASONING_PARSER_RULES] == ["qwen4", "deepseek-r1"]
    assert [r.value for r in rules.TOOL_CALL_PARSER_RULES] == ["qwen4"]
    match = rules.REASONING_PARSER_RULES[0].predicate
    signature = (
        "Reasoning effort is set to high. preserve_thinking <function= <parameter="
    )
    assert match(NS(has_text=signature.__contains__))
    for fragment in ("<think></think>", "preserve_thinking <function= <parameter="):
        assert not match(NS(has_text=fragment.__contains__))


def test_preserve_native_registration():
    native = object()
    reason = NS(DetectorMap={"qwen4": native})
    tools = NS(ToolCallParserEnum={"qwen4": native})
    bridge._reasoning(NS(ReasoningParser=reason))
    bridge._tools(NS(FunctionCallParser=tools))
    assert reason.DetectorMap["qwen4"] is native
    assert tools.ToolCallParserEnum["qwen4"] is native
    detection = NS(is_qwen4_checkpoint=native, _architecture_auto_parsers=native)
    bridge._detection(detection)
    assert detection._architecture_auto_parsers is native
    chat = NS(_patch_reasoning_skip_special_tokens=native)
    bridge._chat(NS(OpenAIServingChat=chat, is_qwen4_checkpoint=native))
    assert chat._patch_reasoning_skip_special_tokens is native


def test_config_lookup_only_resolves_auto_fields(monkeypatch):
    hf = NS(get_config=lambda *a, **kw: NS(model_type="qwen4_moe"))
    monkeypatch.setitem(sys.modules, "sglang.srt.utils.hf_transformers_utils", hf)
    host = NS(
        DetectionRule=object,
        resolving_view=lambda args: args,
        _architecture_auto_parsers=lambda args, needs: {"tool_call_parser": "stock"},
    )
    bridge._detection(host)
    args = NS(model_path="local", trust_remote_code=False)
    resolve = host._architecture_auto_parsers
    assert resolve(args, ("tool_call_parser",)) == {"tool_call_parser": "qwen4"}
    hf.get_config = lambda *a, **kw: NS(model_type="other")
    assert resolve(args, ("tool_call_parser",)) == {"tool_call_parser": "stock"}

    # Unknown AutoConfig on an older Transformers version.
    def unknown(*args, **kwargs):
        raise ValueError("unknown model type")

    hf.get_config = unknown
    config = {"model_type": "qwen4"}
    raw = NS(get_config_dict=lambda *a, **kw: (config, {}))
    monkeypatch.setitem(sys.modules, "transformers", NS(PretrainedConfig=raw))
    assert resolve(args, ("reasoning_parser",)) == {"reasoning_parser": "qwen4"}
    config["model_type"] = "other"
    with pytest.raises(ValueError, match="unknown model type"):
        resolve(args, ("reasoning_parser",))


@pytest.mark.parametrize(
    "reason,tools,skip",
    [
        ("qwen4", None, False),
        (None, "qwen4", False),
        ("qwen3", "qwen3_coder", True),
        (None, None, True),
    ],
)
def test_only_keep_qwen4_delimiters(reason, tools, skip):
    class Chat:
        def _patch_reasoning_skip_special_tokens(self, request):
            request.visits += 1

    module = NS(OpenAIServingChat=Chat)
    bridge._chat(module)
    bridge._chat(module)
    chat = Chat()
    chat.reasoning_parser, chat.tool_call_parser = reason, tools
    request = NS(
        visits=0,
        skip_special_tokens=True,
        reasoning_effort="off",
        chat_template_kwargs={"preserve_thinking": False},
    )
    chat._patch_reasoning_skip_special_tokens(request)
    assert request.visits == 1
    assert request.skip_special_tokens is skip
    assert request.chat_template_kwargs["preserve_thinking"] is False
    assert ("enable_thinking" in request.chat_template_kwargs) == (reason == "qwen4")
    if reason == "qwen4":
        request.chat_template_kwargs = {"enable_thinking": True}
        with pytest.raises(ValueError, match="conflicts"):
            chat._patch_reasoning_skip_special_tokens(request)


@pytest.fixture(scope="module")
def detector_cls():
    if importlib.util.find_spec("sglang") is not None:
        from hcu_adapter.bridges._sglang.qwen4_tools import Qwen4Detector

        return Qwen4Detector

    # Run the detector itself in CPU CI, which has no SGLang installation.
    class Base:
        def __init__(self):
            self._buffer = ""
            self.current_tool_id = -1
            self.prev_tool_call_arr = []
            self.streamed_args_for_tool = []

    def result(normal_text="", calls=None):
        return NS(normal_text=normal_text, calls=calls or [])

    modules = {
        "sglang.srt.function_call.base_format_detector": NS(BaseFormatDetector=Base),
        "sglang.srt.function_call.core_types": NS(
            StreamingParseResult=result, ToolCallItem=NS
        ),
    }
    with patch.dict(sys.modules, modules):
        path = Path(bridge.__file__).parent / "_sglang" / "qwen4_tools.py"
        return runpy.run_path(str(path))["Qwen4Detector"]


def _lookup(count):
    return (
        "<tool_call>\n<function=lookup>\n"
        f"<parameter=count>\n{count}\n</parameter>\n"
        "</function>\n</tool_call>"
    )


_MIXED = [
    ("A" + _lookup(1) + "C", "AC", [1]),
    ("A" + _lookup(1) + "B" + _lookup(2) + "C", "ABC", [1, 2]),
    ("前 " + _lookup(1) + " 中 " + _lookup(2) + " 后", "前  中  后", [1, 2]),
    (_lookup(1) + "\n" + _lookup(2) + "\n", "", [1, 2]),
    (
        _lookup(1).replace("\n", "\r\n") + _lookup(2) + "Done<tool_",
        "Done<tool_",
        [1, 2],
    ),
    ("literal <tool_call> tag " + _lookup(1) + "!", "literal <tool_call> tag !", [1]),
    (_lookup(1) + "ok<tool_call>\n<function=lookup>\n", "ok", [1]),
]


def _check_mixed(results, content, counts):
    assert "".join(r.normal_text for r in results) == content
    calls = [c for r in results for c in r.calls]
    assert [(c.tool_index, c.name, json.loads(c.parameters)) for c in calls] == [
        (i, "lookup", {"count": count}) for i, count in enumerate(counts)
    ]


@pytest.mark.parametrize("text,content,counts", _MIXED)
def test_mixed_non_stream(detector_cls, text, content, counts):
    _check_mixed([detector_cls().detect_and_parse(text, [])], content, counts)


@pytest.mark.parametrize("text,content,counts", _MIXED)
def test_mixed_stream(detector_cls, text, content, counts):
    # Match upstream's whole, character-wise, fixed-size and every single cut.
    chunks = [
        [text[i : i + n] for i in range(0, len(text), n)]
        for n in (len(text), 1, 2, 3, 7)
    ]
    chunks.extend([text[:i], text[i:]] for i in range(1, len(text)))
    for pieces in chunks:
        detector = detector_cls()
        events = [detector.parse_streaming_increment(part, []) for part in pieces]
        events.append(detector.finish([]))
        _check_mixed(events, content, counts)
        assert detector.streamed_args_for_tool == [
            json.dumps({"count": n}) for n in counts
        ]
        assert [c["arguments"]["count"] for c in detector.prev_tool_call_arr] == counts


def _exercise_host(import_first):
    if not import_first:
        bridge.install()
    from sglang.srt.function_call.function_call_parser import FunctionCallParser
    from sglang.srt.parser import template_detection as detection
    from sglang.srt.parser.reasoning_parser import ReasoningParser

    before = (
        detection._architecture_auto_parsers,
        ReasoningParser.DetectorMap.get("qwen4"),
        FunctionCallParser.ToolCallParserEnum.get("qwen4"),
    )
    if import_first:
        bridge.install()
    bridge.install()
    if hasattr(detection, "is_qwen4_checkpoint"):
        # Newer hosts own these entries and have moved the HF utilities.
        assert detection._architecture_auto_parsers is before[0]
        assert ReasoningParser.DetectorMap["qwen4"] is before[1]
        assert FunctionCallParser.ToolCallParserEnum["qwen4"] is before[2]
        return
    template = "Reasoning effort is set to high. preserve_thinking <function= <parameter= <think></think>"
    assert detection.detect_reasoning_parser(template, None) == "qwen4"
    assert detection.detect_tool_call_parser(template, None) == "qwen4"
    assert detection.detect_reasoning_parser("<think></think>", None) == "deepseek-r1"

    import sglang.srt.utils.hf_transformers_utils as hf

    with patch.object(hf, "get_tokenizer", return_value=NS(chat_template=None)):
        for family in ("qwen4", "qwen4_moe"):
            for reason, tools in (
                ("auto", "auto"),
                ("auto", "qwen3_coder"),
                ("qwen3", "auto"),
            ):
                args = NS(
                    model_path="local",
                    chat_template=None,
                    tokenizer_path="local",
                    tokenizer_mode="auto",
                    tokenizer_backend="huggingface",
                    revision=None,
                    trust_remote_code=False,
                    reasoning_parser=reason,
                    tool_call_parser=tools,
                )
                with patch.object(hf, "get_config", return_value=NS(model_type=family)):
                    detection.resolve_auto_parsers(args)
                cfg = detection.resolving_view(args)
                assert cfg.reasoning_parser == ("qwen4" if reason == "auto" else reason)
                assert cfg.tool_call_parser == ("qwen4" if tools == "auto" else tools)

    def parser():
        return ReasoningParser("qwen4", force_reasoning=True)

    for text, expected in (
        ("analysis</think>4", ("analysis", "4")),
        ("</think>4", ("", "4")),
        (
            "<think>literal <tool_call> text</think>ok",
            ("literal <tool_call> text", "ok"),
        ),
    ):
        assert parser().parse_non_stream(text) == expected
        for i in range(1, len(text)):
            p = parser()
            parts = [
                p.parse_stream_chunk(text[:i]),
                p.parse_stream_chunk(text[i:]),
                p.parse_stream_end(),
            ]
            assert (
                tuple("".join(s or "" for s in field) for field in zip(*parts))
                == expected
            )
    assert (
        ReasoningParser("qwen4", force_reasoning=False).parse_non_stream("4")[1] == "4"
    )

    from sglang.srt.entrypoints.openai.protocol import Tool

    tools = [
        Tool.model_validate(
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "code": {"type": "string"},
                            "count": {"type": "integer"},
                        },
                    },
                },
            }
        )
    ]
    xml = (
        "<tool_call>\n<function=lookup>\n<parameter=code>\n123\n</parameter>\n"
        "<parameter=count>\n2\n</parameter>\n</function>\n</tool_call>"
    )
    content, calls = FunctionCallParser(tools, "qwen4").parse_non_stream(xml)
    assert not content and len(calls) == 1
    assert calls[0].name == "lookup"
    assert json.loads(calls[0].parameters) == {"code": "123", "count": 2}
    stream = FunctionCallParser(tools, "qwen4")
    events = [stream.parse_stream_chunk(c) for c in xml] + [stream.parse_stream_end()]
    assert not any(text for text, _ in events)
    assert [item for _, chunk in events for item in chunk] == calls

    mixed = "A" + _lookup(1) + "B" + _lookup(2) + "C"
    content, calls = FunctionCallParser(tools, "qwen4").parse_non_stream(mixed)
    assert content == "ABC"
    assert [json.loads(c.parameters)["count"] for c in calls] == [1, 2]
    for chunks in ([mixed], list(mixed), ["A" + _lookup(1), "B" + _lookup(2), "C"]):
        stream = FunctionCallParser(tools, "qwen4")
        events = [stream.parse_stream_chunk(c) for c in chunks] + [
            stream.parse_stream_end()
        ]
        assert "".join(text for text, _ in events) == content
        assert [c for _, batch in events for c in batch] == calls
    stream = FunctionCallParser(tools, "qwen4")
    if hasattr(stream, "parse_stream_segments"):
        assert stream.parse_stream_segments(mixed) == [
            ("A", [calls[0]]),
            ("B", [calls[1]]),
            ("C", []),
        ]


@pytest.mark.skipif(importlib.util.find_spec("sglang") is None, reason="needs SGLang")
@pytest.mark.parametrize("import_first", [False, True])
def test_sglang_process(import_first):
    subprocess.run(
        [sys.executable, __file__, str(int(import_first))], check=True, timeout=120
    )


if __name__ == "__main__":
    _exercise_host(bool(int(sys.argv[1])))
