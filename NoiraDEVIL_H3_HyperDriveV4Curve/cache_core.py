"""Schedule-local first-block residual cache with explicit tail dispatch."""
import math
import torch

class ResidualState:
    def __init__(self, threshold, max_hits, temporal_guard):
        self.threshold=threshold
        self.max_hits=max_hits
        self.temporal_guard=temporal_guard
        self.reset()

    def reset(self):
        self.previous=None
        self.tail=None
        self.consecutive=0

    def decide(self, residual, eligible, segments, frames):
        previous=self.previous
        if not eligible or previous is None or self.tail is None or self.consecutive>=self.max_hits:
            return False,None
        if previous.shape!=residual.shape or previous.dtype!=residual.dtype or previous.device!=residual.device:
            return False,None
        # Preserve FBC's BF16 metric; explicit audio and per-frame guards additionally
        # prevent a global average from masking local changes.
        def relative(a,b,dim=None):
            return (a-b).abs().mean(dim=dim)/b.abs().mean(dim=dim).clamp(min=1e-8)
        score=float(relative(residual,previous).item())
        for start,end,kind in segments:
            if kind=="audio" and end>start:
                local=float(relative(residual[start:end],previous[start:end]).item())
                if not math.isfinite(local): return False,local
                score=max(score,local)
            if kind=="video" and self.temporal_guard and frames and (end-start)%frames==0:
                a=residual[start:end].reshape(frames,-1,residual.shape[-1])
                b=previous[start:end].reshape_as(a)
                local=float(relative(a,b,dim=(1,2)).max().item())
                if not math.isfinite(local): return False,local
                score=max(score,local)
        return math.isfinite(score) and score<=self.threshold,score

    def refresh(self,residual,first,output):
        self.previous=residual.detach()
        self.tail=(output-first).detach()
        self.consecutive=0

    def reuse(self,first):
        self.consecutive+=1
        return first+self.tail

def dispatch(blocks,h,run_group,state,eligible,segments,frames):
    # The first block has its own queue. On a hit, the tail group is never
    # enqueued, pinned, transferred or evaluated by this dispatcher.
    initial=h.detach().clone()
    first=run_group(blocks[:1],h,0)
    residual=first-initial
    del initial
    hit,score=state.decide(residual,eligible,segments,frames)
    if hit:
        return state.reuse(first),True,score
    baseline=first.detach().clone()
    output=run_group(blocks[1:],first,1)
    state.refresh(residual,baseline,output)
    return output,False,score
