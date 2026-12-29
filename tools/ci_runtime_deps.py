# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Install the sglang-runtime packages the test image does not carry yet.

The image owns the environment and the ``sglang-runtime`` extra of the root
pyproject.toml is the reviewed list of upstream sglang's platform-neutral
runtime dependencies (docker/Dockerfile.sglang installs that extra). A new
upstream tag can add a dependency the baseline image was built without
(v1.0.1: ``meteorjson``); until the image is rebuilt, every lane that puts
the upstream tree on PYTHONPATH fails on ``ModuleNotFoundError`` before
anything under test runs. This step installs the packages of that list which
are absent, and nothing else: the installed distributions are handed to pip
as constraints, so a package the image provides never changes version.
"""

from __future__ import annotations

import argparse
from importlib import metadata
from pathlib import Path
import subprocess
import sys
import tempfile

try:
    import tomllib
except ModuleNotFoundError:  # py3.9/3.10: the PR CPU job imports this tool there
    import tomli as tomllib

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
EXTRA = "sglang-runtime"


def runtime_requirements(text):
    """Requirement strings of the sglang-runtime extra, as the pyproject spells them."""
    return list(tomllib.loads(text)["project"]["optional-dependencies"][EXTRA])


def absent_requirements(requirements, installed):
    """Split requirement strings into (absent, present).

    ``installed`` answers whether a distribution of the canonical name is
    installed. A requirement whose environment marker is false here is in
    neither list.
    """
    absent, present = [], []
    for text in requirements:
        requirement = Requirement(text)
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        name = canonicalize_name(requirement.name)
        (present if installed(name) else absent).append(text)
    return absent, present


def installed_distribution(name):
    try:
        metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return False
    return True


def constraint_lines(freeze):
    """``name==version`` lines of a ``pip freeze`` output.

    Editable installs and direct URLs are not valid constraints; they are left
    out, and pip is then free to ignore them.
    """
    lines = []
    for line in freeze.splitlines():
        line = line.strip()
        if "==" in line and "@" not in line and not line.startswith(("#", "-e ")):
            lines.append(line)
    return lines


def install(absent):
    """pip-install the absent requirements under the installed versions as constraints."""
    with tempfile.TemporaryDirectory() as work:
        constraints = Path(work) / "constraints.txt"
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"],
                                check=True, capture_output=True, text=True).stdout
        constraints.write_text("\n".join(constraint_lines(freeze)) + "\n", encoding="utf-8")
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-input",
                        "-c", str(constraints), *absent], check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pyproject", type=Path, default=ROOT / "pyproject.toml")
    parser.add_argument("--dry-run", action="store_true",
                        help="only report what is absent")
    args = parser.parse_args(argv)
    requirements = runtime_requirements(args.pyproject.read_text(encoding="utf-8"))
    absent, present = absent_requirements(requirements, installed_distribution)
    print(f"{EXTRA}: {len(present)} present, {len(absent)} absent"
          + (f": {', '.join(absent)}" if absent else ""))
    if not absent or args.dry_run:
        return 0
    install(absent)
    still, _ = absent_requirements(absent, installed_distribution)
    for text in still:
        print(f"still absent after install: {text}", file=sys.stderr)
    return 1 if still else 0


if __name__ == "__main__":
    raise SystemExit(main())
