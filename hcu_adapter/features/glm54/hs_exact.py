# SPDX-License-Identifier: Apache-2.0
"""gfx938 RMSNorm for the BF16 GLM Decode layers, matching DTK's 4x64 reduction."""
import ctypes as ct
from hcu_vllm_das.parallel.glm54_decode import load_kernel
import torch
from torch.nn import functional as F
_lib=None

def graph_norm(x,weight,delta=None):
    global _lib
    d=x.shape[-1]
    if (not x.is_cuda or x.ndim!=2 or not len(x) or x.dtype!=torch.bfloat16 or
        x.stride(1)!=1 or x.stride(0)<d or x.stride(0)%4 or x.storage_offset()%4 or
        d not in (512,2048,6144) or weight.shape!=(d,) or weight.device!=x.device or
        weight.dtype!=x.dtype or not weight.is_contiguous() or weight.storage_offset()%4 or
        (delta is not None and (d!=6144 or delta.shape!=x.shape or not delta.is_contiguous() or
         delta.device!=x.device or delta.dtype!=x.dtype or delta.storage_offset()%4))):
        z=x if delta is None else x+delta
        return z,F.rms_norm(z,(d,),weight,1.e-5)
    if _lib is None:
        lib=load_kernel("hs_exact")
        lib.rms81.argtypes=[ct.c_int]*4+[ct.c_void_p]*6
        _lib=lib
    y=torch.empty_like(x,memory_format=torch.contiguous_format)
    residual=torch.empty_like(y) if delta is not None else None
    rc=_lib.rms81(len(x),d,x.stride(0),256,
                  *(v.data_ptr() if v is not None else None for v in (x,weight,delta,residual,y)),
                  torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(f"GLM54 RMSNorm launch failed {rc}")
    return residual,y
