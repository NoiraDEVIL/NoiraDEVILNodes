"""NoiraDEVIL H3 residual cache V4 Curve: V4 plus mixed BF16/INT8 and pruned (curve AdaLN) checkpoints, with an on-disk AdaLN schedule table."""
import hashlib
import logging
import threading
import time
from pathlib import Path
import torch
import comfy.model_prefetch as pf
import comfy.patcher_extension as pe
import comfy.ldm.minimax.model as h3
from .cache_core import ResidualState,dispatch
from .adaln_cache import AdaLNCache
from .adaln_core import filtered_prefetch,cached_forward
from .. import NoiraDEVIL_banner as _banner

LOG=logging.getLogger("NoiraDEVIL.H3.HyperDriveV4Curve")
KEY="noiradevil_h3_hd4_curve"
EXPECTED={
    h3:"16a9e6ed7a55e03492cdaef7c83eec395ac02b3fb9a64182565e0d036e570c1e",
    pf:"9926ed6bb5af187ddefa7cc5532305571425d1e347949fa878c6b99fe9cad825",
}

class Session:
    def __init__(self,threshold,start,end,max_hits,guard,verbose,model_sampling):
        self.state=ResidualState(threshold,max_hits,guard)
        self.adaln=AdaLNCache(1200)
        self.start=float(model_sampling.percent_to_sigma(start))
        self.end=float(model_sampling.percent_to_sigma(end))
        self.verbose=verbose
        self.owner=None
        self.signature=None
        self.previous_sigma=None
        self.calls=self.hits=0
        self.hit_seconds=self.full_seconds=0.0
        self.warned=False
        self.warned_masked=False

    def outer(self,executor,*args,**kwargs):
        if self.owner is not None:
            raise RuntimeError("NoiraDEVIL V4 concurrent sampling unsupported")
        self.owner=threading.get_ident()
        self.state.reset()
        self.adaln.reset()
        self.signature=self.previous_sigma=None
        self.calls=self.hits=0
        self.hit_seconds=self.full_seconds=0.0
        self.warned=False
        self.warned_masked=False
        try:
            with CompilerOff():return executor(*args,**kwargs)
        finally:
            LOG.info("NoiraDEVIL V4: hits=%d/%d; full=%d; skipped tail groups=%d; full block time=%.2fs, hit block time=%.2fs",
                     self.hits,self.calls,self.calls-self.hits,self.hits,self.full_seconds,self.hit_seconds)
            LOG.info("NoiraDEVIL V4 AdaLN: schedule hits=%d, misses=%d, disabled=%s",self.adaln.hits,self.adaln.misses,self.adaln.disabled)
            self.state.reset()
            self.adaln.reset()
            self.owner=None

    def bypass(self,reason):
        self.state.reset()
        self.adaln.reset()
        self.signature=self.previous_sigma=None
        if not self.warned:
            LOG.warning("NoiraDEVIL V4 native bypass: %s",reason)
            self.warned=True

    def diffusion(self,executor,*args,**kwargs):
        if self.owner!=threading.get_ident():
            return executor(*args,**kwargs)
        model=executor.class_obj
        if type(model) is not h3.MiniMaxH3Model or len(model.blocks)!=50:
            self.bypass("only native 50-block H3 AV")
            return executor(*args,**kwargs)
        if (kwargs.get("denoise_mask") is not None or kwargs.get("audio_denoise_mask") is not None) and not self.warned_masked:
            # Continuation pins: the cache only touches the block loop; pinned rows are
            # replaced by their source latent after every step and the per-frame
            # temporal guard scores each frame on its own, so the cache stays on.
            LOG.info("NoiraDEVIL V4 masked continuation: cache active")
            self.warned_masked=True
        if model.final_layer.pdd_steps!=1:  # curve-form (pruned) AdaLN allowed; its AdaLN precompute falls back to native
            self.bypass("pruned or PDD model")
            return executor(*args,**kwargs)
        original=model._run_blocks
        if getattr(original,"__func__",None) is not h3.MiniMaxH3Model._run_blocks:
            self.bypass("another block-loop patch")
            return executor(*args,**kwargs)
        sigma=float(args[1].flatten()[0].item())/1000.0
        masks=(kwargs.get("denoise_mask"),kwargs.get("audio_denoise_mask"))
        masks=None if all(x is None for x in masks) else masks
        def scoped(h,t_emb,mod_segments,layout,opts):
            if pf.malloc_graph_enabled(h.device) or pf.malloc_graph_recording():
                self.bypass("use NoiraDEVIL CACHE SAFE TEST launcher (compiler disabled)")
                return original(h,t_emb,mod_segments,layout,opts)
            if opts.get("patches_replace",{}).get("dit",{}):
                self.bypass("another DiT replacement")
                return original(h,t_emb,mod_segments,layout,opts)
            if any(k not in {"text","audio","video","cond","ref_img","cond_audio","ref_audio"} for _,_,k in layout.segments):
                self.bypass("reference latent layout")
                return original(h,t_emb,mod_segments,layout,opts)
            if h.device.type!="cuda" or h.dtype!=torch.bfloat16:
                self.bypass("CUDA BF16 required")
                return original(h,t_emb,mod_segments,layout,opts)
            sigmas=opts.get("sample_sigmas")
            if not isinstance(sigmas,torch.Tensor) or sigmas.ndim!=1 or len(sigmas)<3:
                self.bypass("missing sampler schedule")
                return original(h,t_emb,mod_segments,layout,opts)
            # One CFG stream only; UUIDs distinguish conditioning when supplied.
            cond=tuple(opts.get("cond_or_uncond") or ())
            uuids=tuple(str(u) for u in (opts.get("uuids") or ()))
            if len(cond)>1:
                self.bypass("multiple CFG streams")
                return original(h,t_emb,mod_segments,layout,opts)
            sig=(tuple(layout.signature),tuple(layout.segments),tuple(h.shape),h.dtype,h.device,cond,uuids)
            if self.signature!=sig or (self.previous_sigma is not None and sigma>=self.previous_sigma-1e-7):
                self.state.reset()
            self.signature=sig
            self.previous_sigma=sigma
            # Force first/last schedule positions to be full, independent of the window.
            last=float(sigmas[-2].item())
            eligible=self.end<=sigma<=self.start and sigma>last+1e-6
            self.adaln.masks=masks
            packed=self.adaln.get(model,t_emb,layout,opts)
            started=time.perf_counter()
            rope=h3.rope_rotation_table(model.rope_freqs(layout.position_ids,h.device),h.dtype)
            def run_group(blocks,x,offset):
                # Supply native prefetch a list of the original non-AdaLN children.
                # No mutation of model registration, _v_block, weights, or allocator internals.
                cached=None if packed is None else packed[offset:offset+len(blocks)].to(x.device)
                roots=list(blocks) if cached is None else filtered_prefetch(blocks)
                queue=pf.make_prefetch_queue(roots,x.device,opts)
                for i,block in enumerate(blocks,offset):
                    pf.prefetch_queue_pop(queue,x.device,block,malloc_scope="block")
                    opts["block_index"]=i
                    if cached is None:
                        x=block(x,t_emb,mod_segments,rope,transformer_options=opts)
                    else:
                        with cached_forward(block.adaln_proj,cached[i-offset]):
                            x=block(x,t_emb,mod_segments,rope,transformer_options=opts)
                pf.prefetch_queue_pop(queue,x.device,None,malloc_scope="block")
                # Native pop drains the pinned head. Remove only a successfully
                # drained queue by identity. On failure native cleanup owns it.
                if queue is not None:
                    for idx,q in enumerate(pf.PREFETCH_QUEUES):
                        if q is queue:
                            del pf.PREFETCH_QUEUES[idx]
                            break
                return x
            output,hit,score=dispatch(list(model.blocks),h,run_group,self.state,eligible,layout.segments,layout.signature[1])
            opts["block_index"]=len(model.blocks)-1
            self.calls+=1
            self.hits+=int(hit)
            elapsed=time.perf_counter()-started
            if hit:self.hit_seconds+=elapsed
            else:self.full_seconds+=elapsed
            if self.verbose:
                LOG.info("NoiraDEVIL V4 %d: %s score=%s block_loop=%.2fs; tail_enqueued=%s",
                         self.calls,"HIT" if hit else "FULL","n/a" if score is None else f"{score:.5f}",elapsed,not hit)
            return output
        # Retain native _forward, audio scaling, final layer and output conversion.
        model._run_blocks=scoped
        try:
            return executor(*args,**kwargs)
        finally:
            del model._run_blocks

class CompilerOff:
    """Switch the Comfy compiler off for one sampling run. The cache cannot run under it,
    and ComfyUI reads these launch flags on every model call, so no launch flag is needed."""
    def __enter__(self):
        self.saved=(pf.args.disable_comfy_compiler,pf.args.disable_cuda_graphs)
        pf.args.disable_comfy_compiler=pf.args.disable_cuda_graphs=True
    def __exit__(self,*exc):
        pf.args.disable_comfy_compiler,pf.args.disable_cuda_graphs=self.saved

class NoiraDEVILH3HyperDriveV4Curve:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "model":("MODEL",),
            "threshold":("FLOAT",{"default":0.15,"min":0.0,"max":0.5,"step":0.01}),
            "start_percent":("FLOAT",{"default":0.08,"min":0.0,"max":1.0,"step":0.01}),
            "end_percent":("FLOAT",{"default":0.92,"min":0.0,"max":1.0,"step":0.01}),
            "max_consecutive_hits":("INT",{"default":4,"min":1,"max":12}),
            "temporal_guard":("BOOLEAN",{"default":True}),
            "verbose":("BOOLEAN",{"default":True}),
        }}
    RETURN_TYPES=("MODEL",)
    FUNCTION="apply"
    CATEGORY="NoiraDEVIL/H3/Experimental"
    def apply(self,model,threshold,start_percent,end_percent,max_consecutive_hits,temporal_guard,verbose):
        if start_percent>=end_percent:
            raise ValueError("Cache start must precede end")
        from .. import NoiraDEVIL_reviewed as reviewed  # only the H3 and prefetch functions V4 hooks must match
        for module,expected in EXPECTED.items():
            if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()!=expected and not reviewed.module_ok(module):
                raise RuntimeError("NoiraDEVIL V4 source changed; revalidation required")
        opts=model.model_options.get("transformer_options",{})
        if opts.get("patches_replace",{}).get("dit",{}):
            raise ValueError("Do not combine NoiraDEVIL V4 with other block caches")
        if opts.get("easycache") or opts.get("cache_dit_turbo"):
            raise ValueError("Conflicting residual cache")
        wrappers=model.wrappers if hasattr(model,"wrappers") else {}
        for container in (wrappers,opts.get("wrappers",{})):
            for keyed in container.values():
                if any(any(s in str(k).lower() for s in ("exact_adaln","first_block_cache","block_cache_t8","tea_cache","spectrum","prefetch_aware_cache","hyperdrive_v4")) for k in keyed):
                    raise ValueError("Disable other experimental cache wrappers")
        result=model.clone()
        state=Session(threshold,start_percent,end_percent,max_consecutive_hits,temporal_guard,verbose,model.get_model_object("model_sampling"))
        result.add_wrapper_with_key(pe.WrappersMP.OUTER_SAMPLE,KEY,state.outer)
        result.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL,KEY,state.diffusion)
        _banner.attach(result)
        return (result,)

NODE_CLASS_MAPPINGS={"NoiraDEVILH3HyperDriveV4Curve":NoiraDEVILH3HyperDriveV4Curve}
NODE_DISPLAY_NAME_MAPPINGS={"NoiraDEVILH3HyperDriveV4Curve":"NoiraDEVILNodes | Cache V4 Curve (mixed, INT8, pruned)"}
