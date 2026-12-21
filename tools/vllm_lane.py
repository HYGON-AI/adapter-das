# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Select vLLM device contracts and report actual pytest executions to L1."""

from pathlib import PurePosixPath


def device_files(document):
    return sorted(path for path in document["gpu"]
                  if PurePosixPath(path).match("tests/kernels/test_vllm_*.py"))


# Loaded with -p by the lane only. Each file gets a fresh interpreter.
_passed = set()
_collected = set()
_incomplete = set()


def pytest_collection_finish(session):
    _collected.update(item.nodeid for item in session.items)


def pytest_runtest_logreport(report):
    if not report.passed or hasattr(report, "wasxfail"):
        _incomplete.add(report.nodeid)
    elif report.when == "call":
        _passed.add(report.nodeid)


def pytest_deselected(items):
    _incomplete.update(item.nodeid for item in items)


def pytest_collectreport(report):
    if report.skipped:
        _incomplete.add(report.nodeid)


def pytest_terminal_summary(terminalreporter):
    _incomplete.update(_collected - _passed)

    terminalreporter.write_line(
        f"VLLM-RESULT passed={len(_passed - _incomplete)} incomplete={len(_incomplete)}"
    )


if __name__ == "__main__":
    from tools.cpu_contracts import load

    files = device_files(load())
    if not files:
        raise SystemExit("no vLLM GPU kernel files classified")
    print(*files, sep="\n")
