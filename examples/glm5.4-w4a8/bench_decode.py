# SPDX-License-Identifier: Apache-2.0
"""HTTP C16 replay, 1024 prompt IDs and 128 generated tokens per request."""

import argparse
import asyncio
import random
import time

import aiohttp


async def run(count, length):
    rng = random.Random(54)
    url = "http://127.0.0.1:8054/v1/completions"
    inputs = [rng.choices(range(1000, 100000), k=1024) for _ in range(count)]
    slots = asyncio.Semaphore(16)
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=1800)
    ) as client:

        async def request(prompt):
            async with slots:
                async with client.post(
                    url,
                    json=dict(
                        model="glm54",
                        prompt=prompt,
                        temperature=0,
                        max_tokens=length,
                        ignore_eos=True,
                    ),
                ) as response:
                    response.raise_for_status()
                    usage = (await response.json())["usage"]
                    if (
                        usage["prompt_tokens"] != 1024
                        or usage["completion_tokens"] != length
                    ):
                        raise ValueError(usage)

        start = time.perf_counter()
        await asyncio.gather(*(request(p) for p in inputs))
        seconds = time.perf_counter() - start
        print(
            f"completed={count} output_tokens={count * length} seconds={seconds:.3f} output_tps={count * length / seconds:.2f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true", help="16 requests of 8 output tokens"
    )
    args = parser.parse_args()
    asyncio.run(run(16, 8) if args.smoke else run(32, 128))
