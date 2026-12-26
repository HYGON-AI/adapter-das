# SPDX-License-Identifier: Apache-2.0
"""Expose GLM Loop's tensor dictionaries to vLLM's rank-local IPC cache."""
import hashlib
import json
import os
from pathlib import Path
from functools import lru_cache


_use_08 = False


def use_default_08():
    global _use_08
    if static_layout.cache_info().currsize and not _use_08:
        raise RuntimeError("GLM54 placement was resolved before selecting the FP8 profile")
    _use_08 = True


@lru_cache(maxsize=1)
def static_layout():
    path = os.environ.get("GLM54_STATIC_MAP")
    if not path and (os.environ.get("GLM54_C4") == "1" or _use_08):
        path = Path(__file__).with_name("pcp_c4_08.json")
    if not path:
        return None
    from hcu_vllm_das.parallel.glm54_placement import load
    return load(path)


def checkpoint_id(root, rank):
    # Cache identity, not a replacement for offline checksum verification.
    h = hashlib.sha256(f"glm54-w4a8-v1:tp8:ep8:{rank}".encode())
    layout = static_layout()
    if layout is not None:
        from hcu_vllm_das.parallel.glm54_placement import digest
        h.update(b":signed-hipc-v1:"+digest(layout).encode())
    h.update((root / "config.json").read_bytes())
    index = (root / "model.safetensors.index.json").read_bytes()
    h.update(index)
    for filename in sorted(set(json.loads(index)["weight_map"].values())):
        if "/" in filename or not filename.endswith(".safetensors"):
            raise ValueError(filename)
        st = (root / filename).stat()
        h.update(f"{filename}:{st.st_size}:{st.st_mtime_ns}:{st.st_ino}".encode())
    return h.hexdigest()


def layer_view(i, full, tensor):
    """Same schema for publishing and restoring. Only Python containers are new."""
    prefix = f"layer{i}_"

    def item(name, count=1):
        if count == 1:
            return tensor(prefix + name, name, None)
        return tuple(tensor(prefix + name + str(j), name, j) for j in range(count))

    result = {k: item(k) for k in ("pre", "post", "qnorm", "knorm")}
    for name in ("qa", "qb", "ka", "kb", "out", "gate", "up", "down"):
        result[name] = item(name, 2)
    if full:
        result["index"] = {k: item(k, 2 if k in ("wq", "wk") else 1)
                           for k in ("wq", "wk", "ln_w", "ln_b", "weights")}
    if i >= 3:
        result.update(router=item("router"), bias=item("bias"), packed=item("packed", 4))
    return result


def publish_layer(module, i, layer):
    def publish(name, key, index):
        value = layer[key] if key in layer else layer["index"][key]
        if index is not None:
            value = value[index]
        module.register_buffer(name, value)
        return value
    return layer_view(i, "index" in layer, publish)


def bind_weights(module):
    if module.layers:
        return
    stamp = "cache_" + checkpoint_id(module.path, module.rank)
    if stamp not in module._buffers:
        raise RuntimeError("Preload rank, layout or checkpoint changed. Restart preload.")
    buffers = module._buffers
    module.gates = [(buffers[f"gate_w{i}"], buffers[f"gate_b{i}"]) for i in range(2)]
    module.layers = [layer_view(i, kind == "full", lambda name, *_: buffers[name])
                     for i, kind in enumerate(module.indexers)]
    # checkpoint_id already authenticated this exact layout against the owner.
    layout = static_layout()
    if layout is not None:
        from hcu_vllm_das.parallel.glm54_placement import digest
        print(f"rank={module.rank} GLM54 IPC map_hash={digest(layout)}", flush=True)
    print(f"rank={module.rank} GLM54 IPC bound={len(buffers)} "
          f"bytes={sum(t.nbytes for t in buffers.values())} id={stamp[6:18]}", flush=True)
