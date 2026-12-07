"""Experimental exact timestep cache for the locally inspected MiniMax H3 implementation."""
import hashlib
import logging
import threading
import time
from pathlib import Path
import torch
import comfy.ops
import comfy.model_prefetch
import comfy.patcher_extension
import comfy.ldm.minimax.model as h3
from .cache_core import embedding_key, modulation_rows, swap_projections
from .. import NoiraDEVIL_banner as _banner

LOG=logging.getLogger("NoiraDEVIL.H3.ExactAdaLN")
EXPECTED="16a9e6ed7a55e03492cdaef7c83eec395ac02b3fb9a64182565e0d036e570c1e"
KEY="noiradevil_h3_exact_adaln_v0_1"

class SampleState:
    def __init__(self, max_cache_mib, verify):
        self.max_bytes=max_cache_mib*1024**2
        self.verify=verify
        self.active=False
        self.owner=None
        self.cache=None
        self.disabled=False
        self.hits=0
        self.misses=0

    def outer(self, executor, *args, **kwargs):
        if self.active:
            raise RuntimeError("NoiraDEVIL AdaLN: concurrent sampling not supported")
        self.active=True
        self.owner=threading.get_ident()
        self.cache=None
        self.disabled=False
        self.hits=self.misses=0
        try:
            return executor(*args, **kwargs)
        finally:
            LOG.info("NoiraDEVIL AdaLN completed: cache hits=%d, misses=%d",self.hits,self.misses)
            self.cache=None
            self.owner=None
            self.active=False

    def build(self, model, t_emb, layout, opts):
        if type(model) is not h3.MiniMaxH3Model or len(model.blocks)!=50:
            raise ValueError("only the inspected 50-block H3 AV base is supported")
        if getattr(model,"use_adaln_curves",False):
            raise ValueError("pruned/curve checkpoints are unsupported")
        if any(k not in {"text","video","audio"} for _,_,k in layout.segments):
            raise ValueError("reference latent/masked layouts unsupported in v0.1")
        sigmas=opts.get("sample_sigmas")
        if not isinstance(sigmas,torch.Tensor) or sigmas.ndim!=1 or not 2<=len(sigmas)<=65:
            raise ValueError("missing or unsupported schedule")
        if t_emb.device.type!="cuda" or t_emb.dtype!=torch.bfloat16:
            raise ValueError("requires native CUDA BF16 timestep embeddings")
        shift_v=float(opts.get("minimax_h3_sigma_shift_video",model.sigma_shift_video))
        shift_a=float(opts.get("minimax_h3_sigma_shift_audio",model.sigma_shift_audio))
        # Reproduce the inspected source's scalar arithmetic and per-step batch shape.
        embeddings={}
        with torch.no_grad(), comfy.model_prefetch.pause_malloc_graph(sync=True):
            for sigma in sigmas[:-1]:
                v=((sigma.to(device=t_emb.device,dtype=torch.float32)*1000.0)/1000.0).float().clamp(min=1e-6)
                tv=float(1.0-v)
                ta=float(1.0-h3.time_shift_sigma(v,shift_v,shift_a))
                e=model._time_embedding(sorted({tv,ta}),t_emb.device,t_emb.dtype)
                embeddings[embedding_key(e)]=e
            current=embedding_key(t_emb)
            if current not in embeddings:
                raise ValueError("actual timestep embedding does not match reconstructed schedule")
            total=sum(e.shape[0]*96768*2*len(model.blocks) for e in embeddings.values())
            if total>self.max_bytes:
                raise ValueError(f"cache estimate {total/1024**2:.1f} MiB exceeds budget")
            cache={key:[] for key in embeddings}
            started=time.perf_counter()
            for index,block in enumerate(model.blocks):
                proj=block.adaln_proj
                lin=proj.linear
                if type(proj) is not h3.AdalnProj or not isinstance(lin,torch.nn.Linear):
                    raise ValueError(f"non-native projection in block {index}")
                if tuple(lin.weight.shape)!=(96768,2688) or lin.weight.dtype!=torch.bfloat16:
                    raise ValueError(f"non-full-BF16 AdaLN in block {index}")
                if getattr(lin,"weight_function",[]) or getattr(lin,"bias_function",[]) or getattr(lin,"weight_lowvram_function",None) or getattr(lin,"bias_lowvram_function",None):
                    raise ValueError(f"runtime AdaLN patch in block {index}; cannot certify cache")
                # Use the same native cast and F.linear as Comfy's dense Linear.
                with comfy.ops.CastBiasWeightContext(lin,t_emb,offloadable=True) as (weight,bias):
                    for key,e in embeddings.items():
                        rows=modulation_rows(e,weight,bias,proj.apply_silu,proj.modalities,proj.expand,proj.hidden)
                        cache[key].append(tuple(v.detach().to("cpu").contiguous() for v in rows))
                    del rows
                del weight,bias
                if self.verify:
                    original=proj(t_emb)
                    expected=cache[current][-1]
                    if any(not torch.equal(a.detach().cpu(),b) for a,b in zip(original,expected,strict=True)):
                        raise ValueError(f"bitwise parity failure in block {index}")
                    del original
                if (index+1)%10==0:
                    LOG.info("NoiraDEVIL AdaLN precompute %d/50 blocks",index+1)
            LOG.info("NoiraDEVIL AdaLN prepared %d schedule keys, %.1f MiB, %.2fs; native weights untouched",len(cache),total/1024**2,time.perf_counter()-started)
            return cache

    def diffusion(self, executor, *args, **kwargs):
        if not self.active or self.disabled or self.owner!=threading.get_ident():
            return executor(*args,**kwargs)
        if kwargs.get("denoise_mask") is not None or kwargs.get("audio_denoise_mask") is not None:
            self.disabled=True
            LOG.warning("NoiraDEVIL AdaLN bypass: masked denoise")
            return executor(*args,**kwargs)
        model=executor.class_obj
        if not isinstance(model,h3.MiniMaxH3Model):
            return executor(*args,**kwargs)
        original=model._run_blocks
        had_instance="_run_blocks" in model.__dict__
        old_instance=model.__dict__.get("_run_blocks")
        def scoped(h,t_emb,mod_segments,layout,transformer_options):
            if self.disabled:
                return original(h,t_emb,mod_segments,layout,transformer_options)
            if self.cache is None:
                try:
                    self.cache=self.build(model,t_emb,layout,transformer_options)
                except (ValueError,TypeError) as exc:
                    self.disabled=True
                    LOG.warning("NoiraDEVIL AdaLN safe bypass: %s",exc)
                    return original(h,t_emb,mod_segments,layout,transformer_options)
            key=embedding_key(t_emb)
            rows=self.cache.get(key)
            if rows is None:
                self.misses+=1
                return original(h,t_emb,mod_segments,layout,transformer_options)
            self.hits+=1
            # The stock block prefetch traverses registered child modules.
            # Temporarily replacing the projection removes its weight from that traversal.
            # No checkpoint or original weight is edited; restoration is unconditional.
            return swap_projections(model.blocks,rows,lambda:original(h,t_emb,mod_segments,layout,transformer_options))
        model._run_blocks=scoped
        try:
            return executor(*args,**kwargs)
        finally:
            if had_instance:
                model._run_blocks=old_instance
            else:
                del model._run_blocks

class NoiraDEVILExactAdaLN:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"model":("MODEL",),"enabled":("BOOLEAN",{"default":True}),"cache_mib":("INT",{"default":1200,"min":256,"max":2048,"step":64}),"verify_each_block":("BOOLEAN",{"default":True})}}
    RETURN_TYPES=("MODEL",)
    FUNCTION="apply"
    CATEGORY="NoiraDEVIL/H3/Experimental"
    def apply(self,model,enabled,cache_mib,verify_each_block):
        if not enabled:
            return (model,)
        actual=hashlib.sha256(Path(h3.__file__).read_bytes()).hexdigest()
        from .. import NoiraDEVIL_reviewed as reviewed  # only the reviewed H3 functions must match
        if actual!=EXPECTED and not reviewed.module_ok(h3):
            LOG.warning("NoiraDEVIL AdaLN bypass: H3 source hash changed: %s",actual)
            return (model,)
        result=model.clone()
        state=SampleState(cache_mib,verify_each_block)
        result.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,KEY,state.outer)
        result.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,KEY,state.diffusion)
        _banner.attach(result)
        return (result,)

NODE_CLASS_MAPPINGS={"NoiraDEVILH3ExactAdaLN":NoiraDEVILExactAdaLN}
NODE_DISPLAY_NAME_MAPPINGS={"NoiraDEVILH3ExactAdaLN":"NoiraDEVIL H3 Exact AdaLN Cache (EXPERIMENTAL)"}
