# SPDX-License-Identifier: Apache-2.0
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import vllm_long_context as lc


class LongContextTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.args = SimpleNamespace(model="demo", input_tokens=4, max_tokens=8, out=Path(folder.name),
                                    thinking=True)

    def reply(self, code="123456", last=2):
        return dict(model="demo", prompt_token_ids=[1, 1, 1, last],
                    choices=[dict(finish_reason="stop", message=dict(content=code, reasoning="private"))],
                    usage=dict(prompt_tokens=4, completion_tokens=2, total_tokens=6))

    def test_ledger(self):
        questions = lc.ledger(len, 4096)
        for question, answer in questions:
            self.assertTrue(4096 <= len(question) <= 4224)
            self.assertEqual(question.count(answer), 1)
        first, second, third = questions
        self.assertNotIn(third[1], (first[1], second[1]))
        self.assertNotEqual(first[1], second[1])
        self.assertEqual(first[0].splitlines()[:-1], second[0].splitlines()[:-1])
        with self.assertRaises(ValueError):
            lc.ledger(lambda _: 1, 4096)

    def test_calibration_uses_served_tokenizer_without_a_model_directory(self):
        with patch.object(lc, "local_request", return_value='{"count":2,"tokens":[0,5]}') as post:
            self.assertEqual(lc.prompt_size(8000, "alias", "abc"), 2)
            post.assert_called_once_with(8000, "/tokenize",
                                         dict(model="alias", prompt="abc", add_special_tokens=False))
            for count, ids in ((1, [1, 2]), (True, [1]), (0, []), (1, [False]), (1, [-1])):
                post.return_value = json.dumps(dict(count=count, tokens=ids))
                with self.subTest(count=count, ids=ids), self.assertRaises(ValueError):
                    lc.prompt_size(8000, "alias", "abc")

    def test_thinking_options_do_not_relax_other_checks(self):
        prompts = [[1, 2], [1, 3], [1, 4], [1, 4], [1, 4]]
        budget = ["--thinking-token-budget", "2"]
        for index, (options, exact, accepted, last_count, passed) in enumerate((
            ([], True, [4, 3, 1], None, False),
            (["--no-thinking"], True, [4, 3, 1], None, True),
            (["--no-thinking"], False, [4, 3, 1], None, False),
            (["--no-thinking"], True, [5, 3, 0], None, False),
            (budget, True, [4, 3, 1], 2, True),
            (budget, True, [4, 3, 1], 3, False),
            (budget, True, [4, 3, 1], None, False),
            (budget, True, [4, 3, 1], 0, False),
            (budget, False, [4, 3, 1], 2, False),
        )):
            rows = [dict(case=name, hits=h, prompt=2, generated=3, correct=exact,
                         finish="stop", reasoning=options == budget,
                         reasoning_tokens=2 if options == budget else None)
                    for name, h in zip(lc.CASES, (0, 1, 1, 1, 0), strict=True)]
            rows[-1]["reasoning_tokens"] = last_count
            out = self.args.out / str(index)
            argv = ["probe", "--model", "demo", "--server-log", "server.log",
                    "--out", str(out), "--draft-width", "3", *options]
            metrics = Mock(ACCEPTED="accepted")
            metrics.request_window.return_value = {"output_tokens": 15}
            metrics.speculative_deltas.return_value = {"accepted": sum(accepted)}
            metrics.draft_position_deltas.return_value = {"accepted_by_position": accepted}

            def replay(args):
                result = {"requests": rows}
                lc.finish(args, result, prompts, (b"", ""), lambda _: (b"", ""))
                return result

            with (self.subTest(options=options, exact=exact, accepted=accepted),
                  patch("sys.argv", argv),
                  patch.multiple(lc, run=replay, verify_pair=Mock(return_value="run"), probe=metrics,
                                 counters=Mock(side_effect=[(0, 0), (3, 10)]), _check_frontend=Mock(),
                                 _chat_window=Mock(return_value={"verdict": "PASS"}),
                                 graph_evidence=Mock(return_value={"verdict": "PASS"}))):
                with self.assertRaises(SystemExit) as exit_code:
                    lc.main()
                self.assertEqual(exit_code.exception.code, int(not passed))
                report = json.loads((out / "result.json").read_text())
                self.assertEqual(report["retrieval"], exact)
                self.assertEqual(report["reasoning"], options == budget)
                self.assertEqual(report["require_thinking"], "--no-thinking" not in options)
                self.assertEqual(report["graphs"]["verdict"], "PASS")
                self.assertEqual(report["speculative"]["accepted_by_position"], accepted)
                if not all(accepted):
                    self.assertIn("draft positions", report["error"])

    def test_thinking_budget_is_opt_in_and_applies_to_every_request(self):
        for budget in (None, 4):
            self.args.thinking_token_budget = budget
            send = Mock(side_effect=TimeoutError())
            with redirect_stdout(io.StringIO()):
                lc.collect(self.args, 12, (("prompt", "123456"),) * 3, send, lambda: (0, 0))
            self.assertEqual(send.call_count, 5)
            for call in send.call_args_list:
                payload = call.args[0]
                self.assertIs(payload["chat_template_kwargs"]["enable_thinking"], True)
                self.assertEqual("thinking_token_budget" in payload, budget is not None)
                self.assertEqual(payload.get("thinking_token_budget"), budget)
                self.assertEqual(payload["max_tokens"], self.args.max_tokens)

    def test_invalid_thinking_budget_never_submits_requests(self):
        for options in (["0"], ["-1"], ["8"], ["9"], ["4", "--no-thinking"]):
            argv = ["probe", "--model", "demo", "--server-log", "serve.log",
                    "--out", str(self.args.out / "invalid"), "--max-tokens", "8",
                    "--thinking-token-budget", *options]
            with (patch("sys.argv", argv), patch("sys.stderr", io.StringIO()),
                  patch.object(lc, "run") as run, self.assertRaises(SystemExit) as fail):
                lc.main()
            self.assertEqual(fail.exception.code, 2)
            run.assert_not_called()
            self.assertFalse((self.args.out / "invalid").exists())

    def test_non_thinking_request_does_not_enable_thinking(self):
        self.args.thinking = False
        send = Mock(side_effect=TimeoutError())
        with redirect_stdout(io.StringIO()):
            lc.collect(self.args, 12, (("prompt", "123456"),) * 3, send, lambda: (0, 0))
        self.assertEqual(send.call_count, 5)
        for call in send.call_args_list:
            self.assertIs(call.args[0]["chat_template_kwargs"]["enable_thinking"], False)

    def test_expected_graph_mode_requires_current_window_dispatch(self):
        prompts = [[1, 2], [1, 3], [1, 4], [1, 4], [1, 4]]
        rows = [dict(case=case, hits=hits, prompt=2, generated=2, correct=True,
                     finish="stop", reasoning=True)
                for case, hits in zip(lc.CASES, (0, 0, 1, 1, 0), strict=True)]
        full = "| 1 | 1 | 0 | FULL | 2 |\n"
        mixed = full + "| 5 | 8 | 3 | PIECEWISE | 1 |\n"
        decode = "FULL_DECODE_ONLY"
        default = "FULL_AND_PIECEWISE"
        for index, (expected, logged, current, passed) in enumerate((
            (None, default, mixed, True),
            (None, default, full, False),
            (None, decode, full, False),
            (decode, decode, full, True),
            (decode, decode, "| 1 | 1 | 0 | NONE | 1 |\n", False),
            (decode, decode, "", False),
            (decode, default, full, False),
        )):
            header = f"- Mode: {logged}\n**CUDAGraph Stats:**\n"
            before = "Graph capturing finished in 4 secs\n" + header + full
            after = before + header + full + (header + current if current else "")
            out = self.args.out / str(index)
            argv = ["probe", "--model", "demo", "--server-log", "server.log", "--out", str(out)]
            if expected:
                argv += ["--expected-graph-mode", expected]

            def replay(args, start=before, end=after):
                result = {"requests": rows}
                lc.finish(args, result, prompts, (b"", start), lambda _: (b"", end))
                return result

            with (self.subTest(expected=expected, logged=logged, current=current), patch("sys.argv", argv),
                  patch.multiple(lc, run=replay, verify_pair=Mock(return_value="run"),
                                 probe=Mock(request_window=Mock(return_value={})),
                                 counters=Mock(side_effect=[(0, 0), (2, 10)]), _check_frontend=Mock(),
                                 _chat_window=Mock(return_value={"verdict": "PASS"}))):
                with self.assertRaises(SystemExit) as exit_code:
                    lc.main()
                self.assertEqual(exit_code.exception.code, int(not passed))
                report = json.loads((out / "result.json").read_text())["graphs"]
                self.assertEqual(report["verdict"], "PASS" if passed else "FAIL")
                self.assertEqual(report["excluded_boundary_dispatches"], {"FULL": 2})

    def test_device_fault_keeps_failed_request_records(self):
        def offline(phase):
            raise ConnectionRefusedError("private endpoint detail")

        self.args.server_log = self.args.out / "server.log"
        for message in ("", ">>>>>>>> KERNEL VMFault !!!! <<<<<<"):
            self.args.server_log.write_text(message)
            result = dict(requests=[dict(case="cold", error="TimeoutError")])
            lc.finish(self.args, result, [], None, offline)
            self.assertEqual(result["verdict"], "FAIL")
            self.assertEqual(result["requests"][0]["error"], "TimeoutError")
            self.assertIn("device memory fault" if message else "final snapshot", result["error"])
            self.assertNotIn("private", result["error"])
        lc.finish(self.args, result, [], None, lambda _: (b"", message))
        self.assertEqual(result["verdict"], "FAIL")
        self.assertIn("device memory fault", result["error"])

    def test_invalid_usage(self):
        for key, value in (("prompt_tokens", 3), ("completion_tokens", True), ("total_tokens", 7)):
            reply = self.reply()
            reply["usage"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                lc.inspect_reply(reply, "123456", self.args, 12)
        with self.assertRaises(ValueError):
            lc.inspect_reply(self.reply(), "123456", self.args, 11)
        for change in (dict(model="other"), dict(prompt_token_ids=None), dict(prompt_token_ids=[1, 2]),
                       dict(choices=[])):
            with self.assertRaises(ValueError):
                lc.inspect_reply({**self.reply(), **change}, "123456", self.args, 12)

    def test_answer_diagnostics_never_relax_exact_match_or_log_content(self):
        for code, status in (
            (" 123456\n", "exact"), ("987654", "wrong_code"),
            ("code: 123456.", "expected_with_text"), ("1123456", "other"),
            ("123456 or 987654", "other"), ("１２３４５６", "other"),
            ("  ", "empty"), (None, "empty"), (["123456"], "other"),
        ):
            with self.subTest(status=status, code=code):
                _, row = lc.inspect_reply(self.reply(code), "123456", self.args, 12)
                self.assertEqual(row["answer_status"], status)
                self.assertIs(row["correct"], status == "exact")
                for secret in ("123456", "987654", "private"):
                    self.assertNotIn(secret, json.dumps(row))

    def test_optional_reasoning_usage_is_bounded_and_never_replaces_the_answer(self):
        reply = self.reply(None)
        for count in (None, 0, 1, 2, True, -1, 3, 1.5):
            reply["usage"]["completion_tokens_details"] = {"reasoning_tokens": count}
            if count is not None and (type(count) is not int or not 0 <= count <= 2):
                with self.assertRaises(ValueError):
                    lc.inspect_reply(reply, "123456", self.args, 12)
                continue
            _, row = lc.inspect_reply(reply, "123456", self.args, 12)
            self.assertEqual(row["reasoning_tokens"], count)
            self.assertFalse(row["correct"])

    def test_changed_suffix(self):
        prompts = [[1, 2], [1, 3], [1, 4], [1, 4], [1, 4]]
        for changed in (0, 1):
            lc.verify_prefix(prompts, [0, changed, 1, 1, 0])
        for hits in ([0, 0, 0, 1, 0], [0, 2, 1, 1, 0], [1, 0, 1, 1, 0], [0, 1, 1, 0, 0],
                     [0, 1, 1, 1, 1], [0, 1, 5, 1, 0], [0, 1, 1, 2, 0]):
            with self.subTest(hits=hits), self.assertRaises(ValueError):
                lc.verify_prefix(prompts, hits)
        for inputs in (prompts[::-1], prompts[:-1] + [[1, 3]]):
            with self.assertRaises(ValueError):
                lc.verify_prefix(inputs, [0, 1, 1, 1, 0])


    def test_bound_prefix_totals(self):
        rows = [dict(hits=0, prompt=10), dict(hits=8, prompt=10)]
        lc.check_totals(rows, (8, 30), (16, 50))
        for after in ((16, 51), (17, 50), (16, 20)):
            with self.subTest(after=after), self.assertRaises(ValueError):
                lc.check_totals(rows, (8, 30), after)

    def test_counter_integrity(self):
        for after in ((0, 14), (2, 9), (2, 15), (6, 14)):
            with self.subTest(after=after), self.assertRaises(ValueError):
                lc.prefix_delta(lambda: after, (1, 10), 4)

    def test_distinguishes_request_failure_from_metric_timeouts(self):
        questions = (("first", "123456"), ("second", "123456"), ("third", "123456"))
        # A failure before sending, one while waiting for the reply, a bad reply,
        # then a metrics failure after a valid answer. The final request still runs.
        fetch = Mock(side_effect=[TimeoutError(), (0, 0), (0, 0), (0, 0),
                                  TimeoutError(), (0, 4), (0, 8)])
        send = Mock(side_effect=[TimeoutError(), 503, self.reply(), self.reply()])
        with redirect_stdout(io.StringIO()):
            rows, _ = lc.collect(self.args, 12, questions, send, fetch)
        self.assertEqual([row.get("error_stage") for row in rows],
                         ["metrics_before", "chat", "reply", "metrics_after", None])
        self.assertEqual(send.call_count, 4)
        self.assertNotIn("generated", rows[1])
        self.assertEqual(rows[3]["generated"], 2)
        self.assertNotIn("hits", rows[3])
        self.assertEqual(rows[4]["hits"], 0)
        with patch.object(lc, "verify_pair", return_value="run"):
            with self.assertRaisesRegex(ValueError, "incomplete request evidence"):
                lc.audit(self.args, dict(requests=rows), [], (b"", ""), (b"", ""))

    def test_timeout_preserves_other_requests_and_hides_content(self):
        calls = []
        counters = iter([(0, 0), (0, 4), (0, 4), (0, 4), (1, 8), (1, 8), (2, 12), (2, 12), (2, 16)])

        def send(body):
            calls.append(body)
            if len(calls) == 2:
                raise TimeoutError()
            return self.reply() if len(calls) == 1 else self.reply("234567", 3)

        questions = (("first", "123456"), ("second", "345678"), ("third", "234567"))
        with redirect_stdout(io.StringIO()):
            rows, _ = lc.collect(self.args, 12, questions, send, lambda: next(counters))
        self.assertEqual(calls[0]["cache_salt"], calls[1]["cache_salt"])
        self.assertNotEqual(calls[3]["cache_salt"], calls[4]["cache_salt"])
        self.assertEqual(calls[3]["messages"], calls[4]["messages"])
        self.assertTrue(calls[0]["chat_template_kwargs"]["enable_thinking"])
        self.assertTrue(rows[0]["correct"] and rows[2]["correct"])
        self.assertEqual(rows[1]["error"], "TimeoutError")
        raw = (self.args.out / "requests.jsonl").read_text(encoding="utf-8")
        self.assertEqual([json.loads(line) for line in raw.splitlines()], rows)
        for secret in ("private", "123456", "234567", calls[0]["cache_salt"]):
            self.assertNotIn(secret, raw)
