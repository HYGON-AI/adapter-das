# SPDX-License-Identifier: Apache-2.0
"""Check an idle /metrics snapshot before fixed-width speculative evaluation."""

import argparse
from pathlib import Path

from tools.vllm_mooncake_probe import check_draft_baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft-width", type=int, required=True)
    parser.add_argument("--expected-decode-engines", type=int, default=1)
    args = parser.parse_args()
    try:
        check_draft_baseline(
            args.snapshot.read_text(encoding="utf-8"), model=args.model,
            draft_width=args.draft_width, expected_decode_engines=args.expected_decode_engines,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Draft baseline ready: {args.model}, width={args.draft_width}, "
          f"engines={args.expected_decode_engines}")


if __name__ == "__main__":
    main()
