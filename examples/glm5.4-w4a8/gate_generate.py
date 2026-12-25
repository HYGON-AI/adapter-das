# SPDX-License-Identifier: Apache-2.0
"""Single deterministic high-reasoning pass. Only public problem statements go to vLLM."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

import pyarrow.parquet as pq
from tokenizers import Tokenizer

DATA = Path('/public/opendas/DL_DATA/ci_datasets/humaneval/openai_humaneval/test-00000-of-00001.parquet')
SHA = '2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6'
BASE = 'http://127.0.0.1:8054'
RUN = Path(os.environ['GLM54_GATE'])
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(path, payload):
    req = urllib.request.Request(BASE + path, json.dumps(payload).encode(),
                                 {'Content-Type': 'application/json'})
    return opener.open(req, timeout=14400)


def save(path, obj):
    part = path.with_suffix('.part')
    part.write_text(json.dumps(obj, ensure_ascii=False))
    part.replace(path)


def generate(i, row, tokenizer):
    request = dict(model='glm54', messages=[dict(role='user', content=(
        "Complete the Python function below according to its specification. "
        "Return only a single Python code block containing the complete implementation "
        "with the original function signature and any necessary imports. Do not include tests.\n\n"
        + row['prompt']))], chat_template_kwargs={'reasoning_effort': 'high'})
    with post('/tokenize', dict(request, add_generation_prompt=True)) as r:
        tokens = json.load(r)['tokens']
    rendered = tokenizer.decode(tokens, skip_special_tokens=False)
    assert 'Reasoning Effort: High<|user|>' in rendered and rendered.rstrip().endswith('<think>')
    request.update(temperature=0, n=1, seed=54, stream=True, stream_options={'include_usage': True},
                   max_tokens=8192-len(tokens))
    save(RUN/f'{i:03}.request.json', request)
    start = time.time()
    content = ''
    reason_chars = chunks = 0
    usage = finish = None
    done = False
    print(time.strftime('%F %T'), 'start', i, 'input',len(tokens),flush=True)
    with post('/v1/chat/completions', request) as stream:
        for raw in stream:
            if not raw.startswith(b'data: '):
                continue
            if raw.strip() == b'data: [DONE]':
                done = True
                break
            item = json.loads(raw[6:])
            if 'error' in item:
                raise RuntimeError('engine stream error')
            usage = item.get('usage') or usage
            if not item.get('choices'):
                continue
            choice = item['choices'][0]
            delta = choice['delta']
            content += delta.get('content') or ''
            reason_chars += len(delta.get('reasoning') or delta.get('reasoning_content') or '')
            finish = choice.get('finish_reason') or finish
            chunks += 1
            if chunks % 32 == 0:
                save(RUN/f'{i:03}.progress.json',dict(task=i,chunks=chunks,seconds=round(time.time()-start),
                                              think_closed='</think>' in content))
    if not (done and usage and finish in ('length','stop') and usage['prompt_tokens']==len(tokens)):
        raise RuntimeError(f'incomplete stream on {i}: {finish} {usage}')
    if '</think>' in content:
        thinking, answer = content.rsplit('</think>', 1)
        reason_chars += len(thinking.strip())
    elif reason_chars:
        answer = content
    else:
        answer = '' if finish=='length' else content
    save(RUN/f'{i:03}.answer.json',dict(task_id=row['task_id'], answer=answer.strip(),
         thinking_chars=reason_chars,closed='</think>' in content, usage=usage, finish=finish,
         seconds=round(time.time()-start,2)))
    print(time.strftime('%F %T'), 'finished', i, finish, usage['completion_tokens'],
          'reason chars', reason_chars, 'answer chars',len(answer),flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    RUN.mkdir(parents=True, exist_ok=True)
    lock=(RUN/'generator.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert hashlib.sha256(DATA.read_bytes()).hexdigest()==SHA
    rows = pq.read_table(DATA,columns=['task_id','prompt']).to_pylist()
    assert [row['task_id'] for row in rows]==[f'HumanEval/{i}' for i in range(164)]
    tok=Tokenizer.from_file(os.environ['MODEL']+'/tokenizer.json')
    from concurrent.futures import ThreadPoolExecutor
    if any(RUN.glob('*.answer.json')):
        raise RuntimeError("use an empty candidate-specific evaluation directory")
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(generate,i,row,tok) for i,row in enumerate(rows[:8])]
        for job in jobs:
            job.result()
    print('GENERATED',8)
