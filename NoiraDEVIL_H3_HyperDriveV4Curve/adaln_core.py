"""Packed exact AdaLN modulation cache; no model parameters replaced."""
import torch
from torch.nn import functional as F
from contextlib import contextmanager

def embedding_key(t):
    x=t.detach().contiguous().cpu()
    return (str(x.dtype),tuple(x.shape),x.view(torch.uint8).numpy().tobytes())

def packed_projection(x,weight,bias,apply_silu,modalities,expand,hidden):
    y=F.linear(F.silu(x) if apply_silu else x,weight,bias)
    return y.view(x.shape[0]*modalities,expand*hidden)

def filtered_prefetch(blocks):
    return [tuple(child for child in block.children() if child is not block.adaln_proj) for block in blocks]

@contextmanager
def cached_forward(projection,packed):
    # A per-call forward override preserves native module identity and parameter registry.
    had="forward" in projection.__dict__
    previous=projection.__dict__.get("forward")
    def forward(t_emb):
        return packed.chunk(projection.expand,dim=-1)
    projection.forward=forward
    try:
        yield
    finally:
        if had:
            projection.forward=previous
        else:
            del projection.forward
