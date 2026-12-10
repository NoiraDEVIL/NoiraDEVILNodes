"""Native-shape, schedule-keyed, CPU-resident exact modulation rows.

The rows of a schedule are saved to adaln_store/ after the first build and loaded on later runs
(same weights, sigmas, shifts, Torch, CUDA and GPU). A loaded table is used only if its rows are
bit-identical to the native projection on three blocks; otherwise it is rebuilt.
"""
import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
import torch
import comfy.ops
import comfy.model_prefetch as pf
import comfy.ldm.minimax.model as h3
from .adaln_core import embedding_key,packed_projection

LOG=logging.getLogger("NoiraDEVIL.H3.HyperDriveV4")
STORE=Path(__file__).resolve().parent/"adaln_store"
FINGERPRINT_BLOCKS=(0,25,49)

def step_timesteps(v,tv,ta,layout,masks):
    """The exact sorted timestep set MiniMaxH3Model._forward embeds for one step.
    Without masks it is {tv,ta}; continuation pins add their own rows (same formulas)."""
    # Reference rows (cond/ref_img, cond_audio/ref_audio) pin at the default cond timesteps, as in _forward;
    # another noise_aug is caught by the actual-key and native parity checks and falls back.
    vis=max(tv,h3.VISUAL_COND_TIMESTEP)
    aud=max(ta,h3.AUDIO_COND_TIMESTEP)
    seg={"text":tv,"video":tv,"audio":ta,"cond":vis,"ref_img":vis,"cond_audio":aud,"ref_audio":aud}
    extra=set()
    dm,am=masks if masks is not None else (None,None)
    if dm is not None:
        _,lt,lh,lw,_=layout.signature
        m=h3.mask_row_values(dm[0,0].to(torch.float32),lt,lh,lw)
        if m is not None:
            rows=(1.0-m*v.to(m.device)).clamp(max=max(tv,h3.VISUAL_COND_TIMESTEP))
            if rows.unique().numel()==1:
                seg["video"]=float(rows[0])
            else:
                extra|=set(rows.unique().tolist())
    if am is not None:
        m=am[0,0].to(torch.float32).reshape(-1)
        if not bool((m>=1.0-1e-3).all()):
            rows=(1.0-m*(1.0-ta)).clamp(max=max(ta,h3.AUDIO_COND_TIMESTEP))
            if rows.unique().numel()==1:
                seg["audio"]=float(rows[0])
            else:
                extra|=set(rows.unique().tolist())
    return sorted({tv,ta}|{seg[k] for _,_,k in layout.segments}|extra)


def disk_table(embeddings):
    """Continuation (masked) schedules embed more timestep rows than fit in RAM.
    Same exact rows, held in a file-backed table; each step reads only its own key."""
    import uuid
    import numpy as np
    from pathlib import Path
    folder=Path(__file__).resolve().parent/"adaln_store"/"masked"
    folder.mkdir(parents=True,exist_ok=True)
    for old in folder.glob("*.bin"):
        try:
            old.unlink()
        except OSError:
            pass
    sizes={key:50*e.shape[0]*3*32256 for key,e in embeddings.items()}
    mm=np.memmap(folder/(uuid.uuid4().hex+".bin"),dtype=np.uint16,mode="w+",shape=(sum(sizes.values()),))
    flat=torch.from_numpy(mm).view(torch.bfloat16)
    cache={}
    offset=0
    for key,e in embeddings.items():
        cache[key]=flat[offset:offset+sizes[key]].view(50,e.shape[0]*3,32256)
        offset+=sizes[key]
    return cache


class AdaLNCache:
    def __init__(self,max_mib=1200):
        self.max_bytes=max_mib*1024**2
        self.reset()

    def reset(self):
        self.cache=None
        self.masks=None
        self.disabled=False
        self.hits=self.misses=0

    def build(self,model,t_emb,layout,opts):
        if pf.malloc_graph_enabled(t_emb.device) or pf.malloc_graph_recording():
            raise ValueError("allocator compiler must be disabled")
        if type(model) is not h3.MiniMaxH3Model or len(model.blocks)!=50:
            raise ValueError("requires native 50-block H3")
        if getattr(model,"use_adaln_curves",False):
            raise ValueError("pruned modulation unsupported")
        if any(k not in {"text","video","audio","cond","ref_img","cond_audio","ref_audio"} for _,_,k in layout.segments):
            raise ValueError("unsupported latent-reference layout")
        sigmas=opts.get("sample_sigmas")
        if not isinstance(sigmas,torch.Tensor) or sigmas.ndim!=1 or not 2<=len(sigmas)<=65:
            raise ValueError("unsupported schedule")
        if t_emb.device.type!="cuda" or t_emb.dtype!=torch.bfloat16:
            raise ValueError("requires CUDA BF16")
        shift_v=float(opts.get("minimax_h3_sigma_shift_video",model.sigma_shift_video))
        shift_a=float(opts.get("minimax_h3_sigma_shift_audio",model.sigma_shift_audio))
        # Validate every projection before allocating or touching runtime weights.
        for i,block in enumerate(model.blocks):
            proj=block.adaln_proj
            if type(proj) is not h3.AdalnProj or getattr(proj.forward,"__func__",None) is not h3.AdalnProj.forward:
                raise ValueError(f"non-native AdaLN {i}")
            lin=proj.linear
            if not isinstance(lin,torch.nn.Linear) or lin.weight is None or tuple(lin.weight.shape)!=(96768,2688) or lin.weight.dtype!=torch.bfloat16:
                raise ValueError(f"unsupported projection weight {i}")
            if (proj.modalities,proj.expand,proj.hidden)!=(3,6,5376):
                raise ValueError(f"unsupported projection shape {i}")
            if any(getattr(lin,k,None) for k in ("weight_function","bias_function","weight_lowvram_function","bias_lowvram_function","_combined_linear")):
                raise ValueError(f"patched or combined projection {i}")
            if hasattr(block,"_v"):
                raise ValueError(f"block {i} has direct VBAR slot")
        started=time.perf_counter()
        fingerprint,native=_fingerprint(model,t_emb)
        path=STORE/(_store_key(model,t_emb,opts,fingerprint,self.masks,layout)+".pt")
        stored=_load_checked(path,t_emb,native)
        if stored is not None:
            LOG.info("NoiraDEVIL V4 AdaLN loaded %d schedule keys from disk in %.2fs; bitwise parity on blocks %s",
                     len(stored),time.perf_counter()-started,list(FINGERPRINT_BLOCKS))
            return stored
        embeddings={}
        with torch.no_grad():
            for sigma in sigmas[:-1]:
                v=((sigma.to(device=t_emb.device,dtype=torch.float32)*1000.0)/1000.0).float().clamp(min=1e-6)
                tv=float(1.0-v)
                ta=float(1.0-h3.time_shift_sigma(v,shift_v,shift_a))
                e=model._time_embedding(step_timesteps(v,tv,ta,layout,self.masks),t_emb.device,t_emb.dtype)
                embeddings[embedding_key(e)]=e
            current=embedding_key(t_emb)
            if current not in embeddings:
                raise ValueError("actual timestep key absent")
            total=sum(e.shape[0]*96768*2*len(model.blocks) for e in embeddings.values())
            # Over the RAM budget (reference layouts embed extra rows): same exact rows in a file-backed table.
            if self.masks is not None or total>self.max_bytes:
                cache=disk_table(embeddings)
            else:
                cache={key:torch.empty((50,e.shape[0]*3,32256),dtype=torch.bfloat16,device="cpu") for key,e in embeddings.items()}
            started=time.perf_counter()
            for index,block in enumerate(model.blocks):
                proj=block.adaln_proj
                lin=proj.linear
                with comfy.ops.CastBiasWeightContext(lin,t_emb,offloadable=True) as (weight,bias):
                    for key,e in embeddings.items():
                        packed=packed_projection(e,weight,bias,proj.apply_silu,proj.modalities,proj.expand,proj.hidden)
                        cache[key][index].copy_(packed)
                    del packed
                del weight,bias
                # Check the real native GPU result on all 50 blocks before using cache.
                expected=cache[current][index].chunk(6,dim=-1)
                original=proj(t_emb)
                if any(not torch.equal(a.detach().cpu(),b) for a,b in zip(original,expected,strict=True)):
                    raise ValueError(f"bitwise parity failure in block {index}")
                del original
                if (index+1)%10==0:
                    LOG.info("NoiraDEVIL V4 AdaLN precompute %d/50",index+1)
            torch.cuda.synchronize(t_emb.device)
            LOG.info("NoiraDEVIL V4 AdaLN prepared %d schedule keys, %.1f MiB, %.2fs; native parity 50/50",
                     len(cache),total/1024**2,time.perf_counter()-started)
            if self.masks is None and total<=self.max_bytes:
                threading.Thread(target=_save,args=(path,dict(cache)),name="NoiraDEVIL-adaln-store",daemon=False).start()
            return cache

    def get(self,model,t_emb,layout,opts):
        if self.disabled:
            return None
        if self.cache is None:
            try:
                self.cache=self.build(model,t_emb,layout,opts)
            except (ValueError,TypeError) as exc:
                self.disabled=True
                LOG.warning("NoiraDEVIL V4 AdaLN native fallback: %s",exc)
                return None
        packed=self.cache.get(embedding_key(t_emb))
        if packed is None:
            self.misses+=1
        else:
            self.hits+=1
        return packed


def _store_key(model,t_emb,opts,fingerprint,masks=None,layout=None):
    sigmas=opts["sample_sigmas"].detach().to("cpu",torch.float32).contiguous()
    parts=dict(fmt=1,sigmas=sigmas.numpy().tobytes().hex(),
               shift_v=float(opts.get("minimax_h3_sigma_shift_video",model.sigma_shift_video)),
               shift_a=float(opts.get("minimax_h3_sigma_shift_audio",model.sigma_shift_audio)),
               t_emb=[str(t_emb.dtype),list(t_emb.shape)],weights=fingerprint,
               time_embedding=h3.MiniMaxH3Model._time_embedding.__code__.co_code.hex(),
               torch=str(torch.__version__),cuda=str(torch.version.cuda),gpu=torch.cuda.get_device_name(t_emb.device))
    kinds=sorted({k for _,_,k in layout.segments}) if layout is not None else []
    if any(k not in {"text","video","audio"} for k in kinds):
        parts["kinds"]=kinds  # reference layouts embed extra timestep rows
    if masks is not None and any(x is not None for x in masks):
        parts["masks"]=[None if x is None else hashlib.sha256(x.detach().to("cpu",torch.float32).contiguous().numpy().tobytes()).hexdigest() for x in masks]
    return hashlib.sha256(json.dumps(parts,sort_keys=True).encode()).hexdigest()


def _fingerprint(model,t_emb):
    """sha256 of the AdaLN weight and bias of three blocks, and their native rows for the parity check."""
    h=hashlib.sha256()
    native={}
    with torch.no_grad():
        for i in FINGERPRINT_BLOCKS:
            proj=model.blocks[i].adaln_proj
            with comfy.ops.CastBiasWeightContext(proj.linear,t_emb,offloadable=True) as (weight,bias):
                h.update(weight.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
                if bias is not None:
                    h.update(bias.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
            del weight,bias
            native[i]=[x.detach().cpu() for x in proj(t_emb)]
    return h.hexdigest(),native


def _save(path,cache):
    try:
        STORE.mkdir(exist_ok=True)
        tmp=path.with_suffix(".tmp")
        torch.save(dict(keys=[[k[0],list(k[1]),k[2].hex()] for k in cache],tensors=[cache[k] for k in cache]),tmp)
        os.replace(tmp,path)
    except Exception as exc:
        LOG.warning("NoiraDEVIL V4 AdaLN table not saved: %s",exc)


def _load_checked(path,t_emb,native):
    if not path.is_file():
        return None
    try:
        d=torch.load(path,map_location="cpu",weights_only=True)
        cache={(dt,tuple(sh),bytes.fromhex(hx)):t for (dt,sh,hx),t in zip(d["keys"],d["tensors"],strict=True)}
        rows=cache.get(embedding_key(t_emb))
        if rows is None or any(t.dtype!=torch.bfloat16 or t.shape[0]!=50 for t in cache.values()):
            raise ValueError("stored table does not match this schedule")
        for i,orig in native.items():
            if any(not torch.equal(a,b) for a,b in zip(orig,rows[i].chunk(6,dim=-1),strict=True)):
                raise ValueError(f"stored table differs from the native projection in block {i}")
        return cache
    except Exception as exc:
        LOG.warning("NoiraDEVIL V4 AdaLN stored table ignored (%s); rebuilding",exc)
        return None
