# SPDX-License-Identifier: Apache-2.0
"""Replay all 53 cases or the comma-separated GLM54_CASE subset. Run inside the candidate container from the workspace."""
import asyncio
import fcntl
import json
import os
from statistics import median
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid
import aiohttp
import numpy as np
from fixed_inputs import inputs, sha, PREFIX, SUFFIX

URL = "http://127.0.0.1:8054"
MATRIX = Path(__file__).with_name("prefill_53.json")


def select_cases(matrix, selection):
    if not selection:
        return matrix
    names = selection.split(",")
    by_id = {case["id"]: case for case in matrix}
    if len(set(names)) != len(names) or any(name not in by_id for name in names):
        raise ValueError(f"invalid or duplicate case IDs: {selection}")
    return [by_id[name] for name in names]


def check_dispatch(steps, hits, batch):
    sizes = [int(n) for _, n in steps]
    if (any(int(b) != 49152 for b, _ in steps) or sum(sizes) != batch*SUFFIX
            or any(n not in (SUFFIX,2*SUFFIX,3*SUFFIX) for n in sizes)):
        raise ValueError(f"partial or missing suffix steps: {steps}")
    expected = [n//8 for n in sizes]
    for rank in range(8):
        seen = [int(m) for r,m in hits if int(r) == rank]
        if seen != expected:
            raise ValueError(f"rank {rank}: expected {expected}, got {seen}")
    if len(hits) != 8*len(steps):
        raise ValueError("unexpected extra rank receipts")


def save(path,obj):
    t = path.with_suffix(".tmp")
    t.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    t.replace(path)


def record_prewarm(run, case_id, salt, elapsed):
    """Compare only validated two-step cold prefixes on the same gated server."""
    path = run / "prewarm_history.json"
    candidate = sha(run / "human" / "candidate.sha256")
    history = json.loads(path.read_text()) if path.exists() else {}
    if history.get("candidate") != candidate:
        history = dict(candidate=candidate, samples=[])
    samples = history["samples"]
    reference = median(x["elapsed_s"] for x in samples[:3]) if len(samples) >= 3 else None
    ratio = elapsed / reference if reference else None
    slow = ratio is not None and ratio >= 1.30
    sample = dict(case=case_id, cache_salt=salt, elapsed_s=elapsed,
                  reference_s=reference, ratio=ratio, slow=slow)
    samples.append(sample)
    save(path, history)
    if slow:
        print(f"WARNING {case_id} prefix prewarm took {elapsed:.2f}s "
              f"({ratio:.2f}x the initial median). Check device activity before "
              "comparing throughput. Keeping this result.", file=sys.stderr, flush=True)
    return sample


def gate(run):
    path = run/"human"
    report = json.loads((path/"passed.json").read_text())
    if not (report["high_template"] and report["passed"] == report["scored"] ==
            report["think_closed"] == 8 and not report["failed_ids"]):
        raise ValueError("HumanEval 8/8 with thinking required")
    scores = json.loads((path/"results.json").read_text())
    if len(scores) != 8 or (path/"generate.exit").read_text().strip() != "0":
        raise RuntimeError("generation or scoring incomplete")
    for i,row in enumerate(scores):
        request = json.loads((path/f"{i:03}.request.json").read_text())
        if not (row["task_id"] == f"HumanEval/{i}" and row["status"] == "passed"
                and row["finish"] == "stop" and row["think_closed"]
                and request["chat_template_kwargs"]["reasoning_effort"] == "high"):
            raise RuntimeError("incomplete high-thinking HumanEval result")
    subprocess.run(["sha256sum","--status","-c",str(path/"candidate.sha256")],check=True)
    pid = int((run/"pid").read_text())
    if (run/"exit").exists():
        raise RuntimeError("gated PCP server has exited")
    argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    args = set(zip(argv, argv[1:]))
    if ((b"--load-format", b"glm54_ipc") not in args
            or (b"--prefill-context-parallel-size", b"8") not in args):
        raise RuntimeError("expected the GLM54 CP8 IPC server")


async def case(session,run,folder,case,prefix,suffix):
    gate(run)
    folder.mkdir(exist_ok=True)
    if (folder/"validation.json").exists():
        return json.loads((folder/"validation.json").read_text())
    salt = "glm54."+uuid.uuid4().hex
    async with session.post(URL+"/reset_prefix_cache",json={}) as r:
        r.raise_for_status()
        await r.read()
    request = dict(model="glm54",seed=42,max_tokens=1,top_k=1,temperature=0,top_p=1,
                   ignore_eos=True,cache_salt=salt)
    log = run/"serve.log"
    start = log.stat().st_size
    prewarm_start = time.perf_counter()
    async with session.post(URL+"/v1/completions",json=dict(request,prompt=prefix,stream=False)) as r:
        r.raise_for_status()
        usage = (await r.json())["usage"]
    prewarm_s = time.perf_counter() - prewarm_start
    assert usage["prompt_tokens"]==PREFIX and usage["completion_tokens"]==1
    assert usage["prompt_tokens_details"]["cached_tokens"]==0
    with log.open("rb") as f:
        f.seek(start)
        lines=f.read().decode(errors="replace")
    receipts=re.findall(r"GLM54_PCP_BUDGET (\d+) scheduled=(\d+)",lines)
    if receipts!=[("65536","65536")]*2:
        raise ValueError(f"unexpected prefix schedule {receipts}")
    sample = record_prewarm(run, case["id"], salt, prewarm_s)
    save(folder/"prewarm.json", dict(usage=usage, timed=False, **sample))
    start=log.stat().st_size
    batch=case["bs"]
    payloads = [json.dumps(dict(request,prompt=prefix+suffix[i],stream=True,
                         return_token_ids=True,stream_options={"include_usage":True}),
                         separators=(",",":")).encode() for i in range(batch)]
    epoch=time.perf_counter()

    async def send(i,offset):
        await asyncio.sleep(max(0,epoch+offset-time.perf_counter()))
        t0=time.perf_counter()
        first=usage=None
        tokens=[]
        done=False
        async with session.post(URL+"/v1/completions",data=payloads[i],
                                headers={"Content-Type":"application/json"}) as r:
            r.raise_for_status()
            # The first return_token_ids event may include the entire prompt.
            # aiohttp's default line cap is smaller than a 144K token ID list.
            while True:
                line = await r.content.readuntil(max_size=10*1024**2)
                if not line:
                    break
                if not line.startswith(b"data: "):
                    continue
                if line.strip()==b"data: [DONE]":
                    done=True
                    break
                obj=json.loads(line[6:])
                usage=obj.get("usage") or usage
                for item in obj.get("choices",[]):
                    ids=item.get("token_ids") or []
                    if first is None and (ids or item.get("text")):
                        first=time.perf_counter()
                    tokens.extend(ids)
        end=time.perf_counter()
        if (not done or first is None or not usage or usage["prompt_tokens"]!=PREFIX+SUFFIX
                or usage["completion_tokens"]!=1 or usage["prompt_tokens_details"]["cached_tokens"]!=PREFIX):
            raise ValueError(f"invalid result row {i} usage={usage} done={done}")
        return dict(id=i,arrival_s=offset,start_s=t0-epoch,end_s=end-epoch,
                    ttft_ms=(first-t0)*1000,output_ids=tokens,usage=usage)

    requests=await asyncio.gather(*(send(i,t) for i,t in enumerate(case["arrival_s"])))
    save(folder/"requests.json",requests)
    with log.open("rb") as f:
        f.seek(start)
        lines=f.read().decode(errors="replace")
    steps=re.findall(r"GLM54_PCP_BUDGET (\d+) scheduled=(\d+)",lines)
    save(folder/"scheduler_budget.json",dict(prefix=receipts,suffix=steps))
    if os.environ.get("GLM54_PREFILL_53") == "1" or os.environ.get("GLM54_CASE") == "c4_rr4.000_s42":
        hits = re.findall(r"GLM54_C4 DONE rank=(\d+) rows=(\d+)",lines)
        save(folder/"dispatch.json",hits)
        check_dispatch(steps,hits,batch)
        if os.environ.get("GLM54_PREFILL_53") == "1":
            # Environment records can show intent. Worker receipts prove the
            # optimized DeepEP path was selected and reached for these sizes.
            full_log = log.read_text(errors="replace")
            selected = set(re.findall(r"GLM54_C4 EP policy rank=(\d+) active=1", full_log))
            if selected != set(map(str, range(8))):
                raise ValueError("not all workers selected the 08 EP schedule")
            # EP receipts are emitted once per rank and size per worker.
            routed = set(re.findall(r"GLM54_C4 EP rank=(\d+) rows=(\d+) tile=", full_log))
            if not set(hits) <= routed:
                raise ValueError("missing optimized EP receipts for completed suffixes")
        if case["id"] == "c4_rr4.000_s42" and [int(n) for _,n in steps] != [16384,49152]:
            raise ValueError(f"unexpected C4R4 schedule {steps}")
        if any(len(row["output_ids"]) != 1 for row in requests):
            raise ValueError("missing first token")
        if "GLM54_MLS" in lines and os.environ.get("GLM54_PREFILL_53") == "1":
            raise ValueError("unexpected MLS path")
    assert all(int(b)==49152 and 0<int(n)<=49152 for b,n in steps)
    assert sum(int(n) for _,n in steps)==batch*SUFFIX
    assert len(requests)==batch
    span=max(r["end_s"] for r in requests)-min(r["start_s"] for r in requests)
    ttft=[r["ttft_ms"] for r in requests]
    summary=dict(id=case["id"],bs=batch,rate=case["rate"],completed=batch,
                 mean_ttft_ms=float(np.mean(ttft)),p95_ttft_ms=float(np.percentile(ttft,95)),
                 requests_ttft_lt_2s=sum(0<t<2000 for t in ttft),cache_min=PREFIX,
                 uncached_input_tps=batch*SUFFIX/span,input_throughput=batch*(PREFIX+SUFFIX)/span,
                 request_window_s=span)
    save(folder/"validation.json",summary)
    print("validated",summary,flush=True)
    return summary


async def main(run,fixture):
    gate(run)
    root=run/"measurement"
    root.mkdir(exist_ok=True)
    lock=(root/"client.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    matrix=json.loads(MATRIX.read_text())
    assert len(matrix)==53 and sum(c["bs"] for c in matrix)==1347
    assert all(c["bs"]==len(c["arrival_s"]) for c in matrix)
    only = os.environ.get("GLM54_CASE")
    matrix = select_cases(matrix,only)
    if os.environ.get("GLM54_PREFILL_53") == "1":
        env = dict(line.split("=",1) for line in (run/"human"/"server_env.txt").read_text().splitlines())
        from hcu_vllm_das.parallel.glm54_c4_lib import library_path
        library = library_path()
        loaded = {Path(name) for name in re.findall(
            r"GLM54_C4 LIB source=package path=(.+)", (run/"serve.log").read_text())}
        if env.get("GLM54_STATIC_MAP"):
            placement = Path(env["GLM54_STATIC_MAP"])
        else:
            from hcu_adapter.features.glm54 import preload
            placement = Path(preload.__file__).with_name("pcp_c4_08.json")
        if (env.get("GLM54_PREFILL_53") != "1"
                or any(env.get("GLM54_"+k, "1") != "1" for k in ("C4", "HOST_KV", "FP8_WIRE"))
                or env.get("GLM54_C4_EP_SCHEDULE", "auto") not in ("auto", "1")
                or any(env.get("GLM54_C4_"+k, "1") != "1" for k in ("EARLY_AG", "RADIX"))
                or env.get("GLM54_MLS_LIB") or env.get("GLM54_MLS_COMPACT")
                or loaded != {library} or library != Path((run/"human/c4.path").read_text().strip())
                or sha(library) != (run/"human/c4.sha256").read_text().strip()
                or sha(placement) != sha(Path(__file__).with_name("pcp_c4_08.json"))):
            raise ValueError("matrix requires the optimized 08 DeepEP consumer")
    prefix,suffix,meta=inputs(fixture)
    provenance=dict(fixture=meta,client=sha(Path(__file__)),matrix=sha(MATRIX),
                    gate=sha(run/"human"/"candidate.sha256"),arrival="MiniMax official_53 observed offsets")
    if only:
        provenance["case"] = only
    file=root/"client.json"
    if file.exists() and json.loads(file.read_text())!=provenance:
        raise ValueError("client or fixture changed during resume")
    save(file,provenance)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=86400),read_bufsize=10*1024**2,trust_env=False) as session:
        for b in (() if only else (1,2,3,4)):
            ident=f"warmup_bs{b}"
            await case(session,run,root/ident,dict(bs=b,id=ident,rate="inf",arrival_s=[0.]*b),prefix,suffix)
        results=[]
        for c in matrix:
            results.append(await case(session,run,root/c["id"],c,prefix,suffix))
            save(root/"summary.json",results)
        save(root/"complete.json",dict(completed_cases=len(results),
                                       requests=sum(c["completed"] for c in results)))


if __name__=="__main__":
    asyncio.run(main(Path(sys.argv[1]),Path(sys.argv[2])))
