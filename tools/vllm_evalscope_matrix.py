# SPDX-License-Identifier: Apache-2.0
"""Check independent Python and Rust HumanEval windows for every draft model."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from tools import vllm_evalscope as single


def _cases(profile):
    if (not isinstance(profile, dict)
            or set(profile) != {"schema_version", "served_model_names", "draft_width", "generation"}
            or type(profile["schema_version"]) is not int or profile["schema_version"] != 1):
        raise ValueError("Unknown EvalScope matrix schema")
    models = profile["served_model_names"]
    if (not isinstance(models, dict) or not models
            or not all(re.fullmatch(r"[a-z0-9_-]+", name) and isinstance(alias, str) and alias
                       for name, alias in models.items())
            or len(set(models.values())) != len(models)):
        raise ValueError("Expected distinct served-model names")
    if (type(profile["draft_width"]) is not int or profile["draft_width"] <= 0
            or not isinstance(profile["generation"], dict) or not profile["generation"]):
        raise ValueError("Expected a fixed draft width and generation settings")
    return {f"{name}-{frontend}": (alias, frontend)
            for name, alias in models.items() for frontend in ("python", "rust")}


def check_matrix(manifest_path, eval_root, log_root, runs):
    """Recheck raw windows, never a caller-supplied PASS or precomputed score."""
    profile = json.loads(manifest_path.read_bytes())
    cases = _cases(profile)
    if runs.keys() != cases.keys():
        raise ValueError(f"Expected exactly these windows: {sorted(cases)}")
    if not all(isinstance(run, str) and re.fullmatch(r"[\w-][\w.-]*", run)
               for run in runs.values()):
        raise ValueError("Expected run directory names")
    for root in (eval_root, log_root):
        if len({(root / name).resolve() for name in runs.values()}) != len(cases):
            raise ValueError("Every window needs an independent run directory")

    windows, hashes = {}, {}
    for slot, (model, frontend) in cases.items():
        name = runs[slot]
        logs = log_root / name
        before, after = logs / "evalgraph.before", logs / "evalgraph.after"
        digest = hashlib.sha256(after.read_bytes()).hexdigest()
        if digest in hashes.values():
            raise ValueError(f"{slot}: reused graph window")
        hashes[slot] = digest
        args = single.parse_args([
            str(eval_root / name), "--model", model, "--require-thinking",
            "--require-reasoning-content", "--minimum-passed", str(len(single.TASKS)),
            "--expected-generation", json.dumps(profile["generation"]),
            "--graph-logs", str(before), str(after),
            "--expected-graph-mode", "FULL_AND_PIECEWISE",
            "--verify-chat-window", "--expected-frontend", frontend,
            "--speculative-metrics", str(logs / "eval.before"), str(logs / "eval.after"),
            "--draft-width", str(profile["draft_width"]), "--expected-decode-engines", "1",
            "--require-active-decode-engines", "--require-all-draft-positions",
        ])
        try:
            result = single.validate(args)
            if not single.passed(args, result):
                raise ValueError(f"HumanEval {result['passed']}/{result['total']} or incomplete answer")
        except ValueError as exc:
            raise ValueError(f"{slot} ({name}): {exc}") from exc
        windows[slot] = result
    return {"runs": runs, "graph_after_sha256": hashes, "windows": windows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--eval-root", required=True, type=Path)
    parser.add_argument("--log-root", required=True, type=Path)
    parser.add_argument("--run", action="append", required=True, metavar="CASE=DIRECTORY")
    args = parser.parse_args()
    runs = {}
    for item in args.run:
        case, _, name = item.partition("=")
        if not name or case in runs:
            parser.error(f"Invalid or repeated run: {item}")
        runs[case] = name
    try:
        result = check_matrix(args.manifest, args.eval_root, args.log_root, runs)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
