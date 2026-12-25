# SPDX-License-Identifier: Apache-2.0
"""Create the shared GLM token fixture, CPU only, without querying the model."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import numpy as np
from tokenizers import Tokenizer

SOURCE = Path("/public/opendas/DL_DATA/llm-models/vllm-datasets/ShareGPT_V3_unfiltered_cleaned_split.json")
SOURCE_SHA = "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"
PREFIX, SUFFIX, COUNT = 131072, 16384, 144


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def prepare(folder):
    os.umask(0o077)
    folder.mkdir()
    assert sha(SOURCE) == SOURCE_SHA
    model = Path(os.environ["MODEL"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(model))
    raw = json.loads(SOURCE.read_bytes())
    random.Random(42).shuffle(raw)
    ids = []
    for i,row in enumerate(raw):
        turns = [t["value"].strip() for t in row.get("conversations",[])
                 if isinstance(t.get("value"),str) and t["value"].strip()]
        if turns:
            ids.extend(tokenizer.encode("\n".join(turns)+"\n\n",add_special_tokens=False).ids)
        if len(ids) >= PREFIX + SUFFIX*COUNT:
            break
    x = np.asarray(ids[:PREFIX+SUFFIX*COUNT],dtype="<i4")
    assert len(x) == PREFIX+SUFFIX*COUNT and x.max() < 154880 and x.min()>=0
    assert len({r[:16].tobytes() for r in x[PREFIX:].reshape(COUNT,SUFFIX)}) == COUNT
    f = folder/"ids.bin"
    x.tofile(f)
    info = dict(source=SOURCE.name,source_sha256=SOURCE_SHA,tokenizer_sha256=sha(model),
                tokens_sha256=sha(f),prefix=PREFIX,suffix=SUFFIX,count=COUNT,seed=42,
                sessions_examined=i+1,format="shared prefix then independent suffixes, <i4")
    (folder/"manifest.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info)


def inputs(folder):
    meta = json.loads((folder/"manifest.json").read_text())
    f = folder/"ids.bin"
    assert sha(f) == meta["tokens_sha256"] and meta["source_sha256"] == SOURCE_SHA
    assert sha(Path(os.environ["MODEL"])/"tokenizer.json") == meta["tokenizer_sha256"]
    x = np.fromfile(f,dtype="<i4")
    return x[:PREFIX].tolist(),x[PREFIX:].reshape(COUNT,SUFFIX).tolist(),meta


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
