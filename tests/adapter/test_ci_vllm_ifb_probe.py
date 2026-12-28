# SPDX-License-Identifier: Apache-2.0
import json
import threading
import unittest

from tools.vllm_ifb_probe import check_rank, read_stream, summarize


def snapshot(stop=1, length=0, other=0, busy=0):
    lines = []
    for engine in (0, 1):
        labels = f'engine="{engine}",model_name="m"'
        lines.append(f'vllm:num_requests_running{{{labels}}} {busy}')
        lines.append(f'vllm:num_requests_waiting{{{labels}}} 0')
        for reason, value in [("stop", other if engine else stop), ("length", length if not engine else 0)]:
            if value:
                lines.append(f'vllm:request_success_total{{{labels},finished_reason="{reason}"}} {value}')
    return "\n".join(lines)


def event(delta, finish=None):
    return b"data: " + json.dumps({"choices": [dict(delta=delta, finish_reason=finish)]}).encode()


class IFBTests(unittest.TestCase):
    def test_new_length_series_is_allowed(self):
        check_rank(snapshot(), snapshot(2, 1), "m", 2, 0)

    def test_require_idle_and_same_rank(self):
        good = snapshot(2, 1)
        for bad in (snapshot(1, 1, 1), snapshot(3, 1), snapshot(2, 1, busy=1),
                    snapshot(0, 1), good.replace('engine="1"', 'engine="2"'),
                    good.replace('model_name="m"', 'model_name="n"'),
                    good + "\n" + good.splitlines()[2]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_rank(snapshot(), bad, "m", 2, 0)

    def test_active_stream_requires_finish_and_done(self):
        ready = threading.Event()
        events = [event({"role": "assistant"}), event({"reasoning": "x"}),
                  event({"reasoning_content": "y"}), event({"content": "3"}),
                  event({}, "length"), b"data: [DONE]"]
        self.assertEqual(len(read_stream(events, ready)), 3)
        self.assertTrue(ready.is_set())
        for bad in (events[:-1], events[:-2] + [event({}, "stop"), events[-1]]):
            with self.assertRaises(ValueError):
                read_stream(bad, threading.Event())

    def test_short_answer_inside_stream(self):
        answer = dict(message=dict(content="51"), finish_reason="stop")
        ticks = [1, 2, 3, 6, 7]
        self.assertEqual(summarize(ticks, 3.2, 5, answer)["continued"], 2)
        for sent, received in [(0, 1), (1, 3.5), (4, 4), (4, 7), (8, 9)]:
            with self.assertRaises(ValueError):
                summarize(ticks, sent, received, answer)
        answer["message"]["content"] = "151"
        with self.assertRaises(ValueError):
            summarize(ticks, 3.2, 5, answer)
