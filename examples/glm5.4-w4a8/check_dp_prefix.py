# SPDX-License-Identifier: Apache-2.0
"""Check a quiet DP8EP8 server with 512 scheduled tokens and APC enabled."""
import argparse
import uuid

import requests


def check(url, n):
    # A full first step leaves the competing request in Decode. The target
    # prompt can then use only 511 rows on the same scheduler.
    competing = [24000 + j * 13 % 4096 for j in range(512)]
    target = [1000 + j * 67 % 24000 for j in range(n)]
    salt = uuid.uuid4().hex
    results = []
    for prompt, key in ((target, salt), ([competing, target], uuid.uuid4().hex), (target, salt)):
        response = requests.post(
            url, headers={"X-Data-Parallel-Rank": "2"}, timeout=600,
            json=dict(model="glm54", prompt=prompt, cache_salt=key, temperature=0,
                      max_tokens=8, ignore_eos=True, return_token_ids=True))
        response.raise_for_status()
        data = response.json()
        item = max(data["choices"], key=lambda c: c["index"])
        assert item["prompt_token_ids"] == target
        results.append((data["usage"]["prompt_tokens_details"]["cached_tokens"], item["token_ids"]))
    cold, mixed, warm = results
    if ([r[0] for r in results] != [0, 0, (n - 1) // 16 * 16]
            or len(cold[1]) != 8 or not cold[1] == mixed[1] == warm[1]):
        raise AssertionError(f"{n} cold/mixed/warm results differ: {results}")
    print(f"{n} matched 8 generated tokens, cached={warm[0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/completions")
    args = parser.parse_args()
    for length in (513, 514, 2049, 2065, 4101):
        check(args.url, length)
