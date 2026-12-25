# SPDX-License-Identifier: Apache-2.0
"""Host-side HumanEval judge. Runs each candidate only inside a fresh CPU sandbox."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

D = Path(os.environ['GLM54_GATE'])
IMAGE = 'sha256:0a4d23875dca8b802aabbedbf6132036f24bc5a84787b8e4a58149f7b31dc29d'
CONTAINER = 'xiesl_glm54_vllm033_w4a8'
# Tests are not available to the generator. Only the test runner loads this file's test column.
READ_TESTS = """
from pathlib import Path
import hashlib, json, pyarrow.parquet as pq
p=Path('/public/opendas/DL_DATA/ci_datasets/humaneval/openai_humaneval/test-00000-of-00001.parquet')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6'
print(json.dumps(pq.read_table(p, columns=['task_id','entry_point','test','prompt']).to_pylist()))
"""
RUNNER = """
import sys, os, json, signal, resource
sys.path.append('/usr/local/lib/python3.12/site-packages')
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_CPU,(5,6))
signal.alarm(8)
program=json.load(sys.stdin)
def finish(code, _exit=os._exit):
    _exit(code)
env={'__name__':'__candidate__'}
try:
    exec(compile(program, '<humaneval>', 'exec'),env)
except AssertionError:
    finish(11)
except SyntaxError:
    finish(12)
except BaseException:
    finish(13)
finish(42)
"""


def sandbox(program):
    cmd = ['docker','run','--rm','-i','--network','none','--read-only','--cap-drop','ALL',
           '--security-opt','no-new-privileges','--user','65534:65534','--pids-limit','32',
           '--memory','512m','--memory-swap','512m','--cpus','1','--tmpfs',
           '/tmp:rw,noexec,nosuid,nodev,size=32m','-w','/tmp','--log-driver','none',
           '-e','OPENBLAS_NUM_THREADS=1','--entrypoint','/usr/local/bin/python3',IMAGE,
           '-I','-S','-B','-c',RUNNER]
    r=subprocess.run(cmd,input=json.dumps(program).encode(),timeout=40,
                     stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    if r.returncode in (125,126,127) or r.returncode==1:
        raise RuntimeError('judge failed to launch: '+r.stderr[:180].decode(errors='replace'))
    return {42:'passed',11:'assertion',12:'syntax',13:'exception',
            152:'timeout',142:'timeout',137:'resource_limit'}.get(r.returncode,'abnormal_exit')


def extract(answer, task):
    # Fixed rule, no test-guided selection, no repairs or retries.
    blocks=re.findall(r'^```(?:python(?:3)?|py)?[ \t]*\r?\n(.*?)^\s*```',answer,re.M|re.S|re.I)
    code=blocks[0] if blocks else answer
    target='def '+task['entry_point']+'('
    prefix=task['prompt'].split(target)[0]
    if re.search(r'^def\s+'+re.escape(task['entry_point'])+r'\s*\(',code,re.M):
        if re.match(r'^from __future__ import',code):
            return code
        return prefix+'\n'+code
    return task['prompt']+'\n'+code


def save(path,data):
    t=path.with_suffix('.tmp')
    t.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    t.replace(path)


def main():
    os.umask(0o077)
    lock=(D/'judge.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=json.loads(subprocess.check_output(['docker','exec',CONTAINER,'python3','-c',READ_TESTS]))
    assert [r['task_id'] for r in rows]==['HumanEval/'+str(i) for i in range(164)]
    assert sandbox('assert sum([1,2])==3')=='passed'
    assert sandbox('assert False')=='assertion'
    print('sandbox and 164 tests ready',flush=True)
    scores=[]
    for i,row in enumerate(rows[:8]):
        file=D/('%03d.answer.json'%i)
        result=D/('%03d.score.json'%i)
        while not file.exists():
            if (D/'generate.exit').exists():
                raise RuntimeError('stopped before task %d'%i)
            time.sleep(5)
        response=json.loads(file.read_text())
        assert response['task_id']==row['task_id']
        if not result.exists():
            code=extract(response['answer'],row)
            program=code+'\n\n'+row['test']+'\ncheck('+row['entry_point']+')\n'
            if response['finish']=='length':
                status='truncated'
            elif not response['answer']:
                status='empty'
            else:
                status=sandbox(program)
            save(result,dict(task_id=row['task_id'],status=status,finish=response['finish'],
                 tokens=response['usage']['completion_tokens'],thinking_chars=response['thinking_chars'],
                 think_closed=response['closed'],seconds=response['seconds'],
                 program_sha256=hashlib.sha256(program.encode()).hexdigest()))
        scores.append(json.loads(result.read_text()))
        passed=sum(x['status']=='passed' for x in scores)
        failed=[x['task_id'] for x in scores if x['status']!='passed']
        report=dict(total=8,scored=len(scores),passed=passed,failed_ids=failed,
                    high_template=True,think_closed=sum(x['think_closed'] for x in scores),
                    nonempty_reasoning=sum(x['thinking_chars']>0 for x in scores),
                    generation_seconds=sum(x['seconds'] for x in scores),
                    first_eight=passed/8 if len(scores)==8 else None)
        save(D/'summary.json',report)
        print(time.strftime('%F %T'),row['task_id'],scores[-1]['status'],passed,len(scores),flush=True)
    save(D/'results.json',scores)
    # High mode is verified on rendered tokens. The model may close its
    # thinking span immediately. Record that count separately from pass@1.
    if passed != 8 or report["think_closed"] != 8:
        raise SystemExit("HumanEval gate failed, benchmark disabled")
    save(D/'passed.json', report)


if __name__=='__main__':
    main()
