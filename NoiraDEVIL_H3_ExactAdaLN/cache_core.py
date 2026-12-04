import torch
from torch.nn import functional as F

def embedding_key(t):
    x=t.detach().contiguous().cpu()
    return (str(x.dtype), tuple(x.shape), x.view(torch.uint8).numpy().tobytes())

def modulation_rows(x, weight, bias, apply_silu, modalities, expand, hidden):
    x=F.linear(F.silu(x) if apply_silu else x, weight, bias)
    return x.view(x.shape[0]*modalities, expand*hidden).chunk(expand, dim=-1)

class CachedProjection(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value=tuple(value)
    def forward(self, t_emb):
        return tuple(v.to(device=t_emb.device, non_blocking=False) for v in self.value)

def swap_projections(blocks, rows, run):
    originals=[]
    try:
        for block, value in zip(blocks, rows, strict=True):
            original=block.adaln_proj
            originals.append((block,original))
            block.adaln_proj=CachedProjection(value)
        return run()
    finally:
        for block, original in reversed(originals):
            block.adaln_proj=original
