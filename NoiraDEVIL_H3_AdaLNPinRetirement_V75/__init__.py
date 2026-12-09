"""Opt-in retirement of completed V4 AdaLN precompute's native pin-stack suffix.

No changes to V4, AIMDO policy, checkpoint, GEMM, prefetch streams or weights.
Only the existing ModelPatcherDynamic.partially_unload_ram API is used after
successful exact cache construction and explicit completion of GPU work.
Never free mixed/non-suffix allocations or silently continue after release error.
"""
import hashlib
import json
import logging
from pathlib import Path
import re
import sys
import threading
import time
import types

import torch
import comfy.ldm.minimax.model as h3
import comfy.model_management as mm
import comfy.model_patcher as mp
import comfy.model_prefetch as pf
import comfy.patcher_extension as pe
import comfy.pinned_memory as pm
import comfy.ops as ops
import comfy.memory_management as mem
import folder_paths
from .. import NoiraDEVIL_reviewed as function_review

KEY = 'noiradevil_h3_adaln_pin_retirement_v75'
V4_KEY = 'noiradevil_h3_hyperdrive_v4'
LOCK = threading.Lock()
LOG = logging.getLogger('NoiraDEVIL.H3.AdaLNPinRetirement.V75')
ROOT = Path(h3.__file__).resolve().parents[3]
EXPECTED = {
    'comfy/ldm/minimax/model.py': '16a9e6ed7a55e03492cdaef7c83eec395ac02b3fb9a64182565e0d036e570c1e',
    'comfy/model_prefetch.py': '9926ed6bb5af187ddefa7cc5532305571425d1e347949fa878c6b99fe9cad825',
    'comfy/ops.py': '88a815fbacb03adff5cafeeb8b6c92d68a81b1b281e0c7dd1764d9b0751be3a2',
    'comfy/model_management.py': '3ba44ecd998b2aff06b45acd9591b29c9f15f12d8f1dbed55ffba423578b5ba6',
    'comfy/memory_management.py': '7849836992b1bb77e127567a2577bdfd9321e83ead14b53c8db0bf42323ee406',
    'comfy/pinned_memory.py': '9a8059fb1f1ecdcb2e2a457875179da6e8c11a346dde092215c520b99c0c8277',
    'comfy/model_patcher.py': '4e8a7261150aef9d4a091bd5bedfd3cae55e4e6087c23b7803f79283462f3b5d',
    'comfy/model_base.py': 'cf1fdb9e7daca838bcb807e0e3b00915cb98fc6503e9a12643677c596cf6bee5',
    'comfy/patcher_extension.py': '382cbc42957b8523bea1196be04b1d97491c3b5a8da60b3e8fa894c2222f5de6',
    'custom_nodes/NoiraDEVILNodes/NoiraDEVIL_H3_HyperDriveV4/__init__.py': '3d34d2f283770327c588bc2799fcffa2865b56628270b366a95710581f51086f',
    'custom_nodes/NoiraDEVILNodes/NoiraDEVIL_H3_HyperDriveV4/cache_core.py': '0f438117ff8e19ea599bd1da11d25ba725b6c17fb55701d776e5cee953f7255b',
    'custom_nodes/NoiraDEVILNodes/NoiraDEVIL_H3_HyperDriveV4/adaln_cache.py': '7512f3136648fdcdefc926addf3e279c368e5c0455f64f8a4ea86213f2067323',
    'custom_nodes/NoiraDEVILNodes/NoiraDEVIL_H3_HyperDriveV4/adaln_core.py': 'bdb49816478dd036aaa1d754ca4db9f3a65549f3fb78d64676148562811a625c',
}
V4 = 'custom_nodes/NoiraDEVILNodes/NoiraDEVIL_H3_HyperDriveV4/'
SUBSETS = ('weights-fast', 'weights-loaded', 'weights')
# AdaLNCache.get calls build on the 5th line after its def line (V4 adaln_cache.py).
GET_BUILD_LINE = 5


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def codes(code):
    yield code
    for value in code.co_consts:
        if isinstance(value, types.CodeType):
            yield from codes(value)


# Also reviewed: ComfyUI 891844365 (Preserve active dynamic models during nested loads).
# It moves the end-of-prompt reset of dynamic_pins['active'] from reset_cast_buffers
# to execution.py and keeps active models loaded during nested loads; the pin state
# seen while sampling is unchanged.
ALSO_REVIEWED = {'comfy/model_management.py': frozenset({'83fb6d0ffc9ba82e2b7a7b362913e4a4b33ca6cd64885172270b25d739e905dc'})}


def ok_source(path, digest):
    # ComfyUI files: only the reviewed functions must match; our own V4 files: byte for byte.
    if not path.startswith('custom_nodes/'):
        return function_review.ok(path, ROOT)
    return digest == EXPECTED[path] or digest in ALSO_REVIEWED.get(path, ())


def reviewed(fn, path, qualname):
    fn = getattr(fn, '__func__', fn)
    need(isinstance(fn, types.FunctionType) and fn.__qualname__ == qualname,
         'Unexpected callable: '+qualname)
    src = ROOT/path
    need(Path(fn.__code__.co_filename).resolve() == src.resolve(), 'Foreign code path: '+qualname)
    raw = src.read_bytes()
    need(ok_source(path, hashlib.sha256(raw).hexdigest()), 'Source changed: '+path)
    code = compile(raw, fn.__code__.co_filename, 'exec', dont_inherit=True, optimize=sys.flags.optimize)
    need(any(c == fn.__code__ for c in codes(code)), 'Live code differs: '+qualname)
    return fn.__code__


def suffix_plan(rows, host_size):
    """Pure metadata-only planning. Never retain a tensor or host pointer."""
    if not rows:
        return []
    need(len({r['module_id'] for r in rows}) == len(rows), 'Duplicate stack owners')
    end = int(host_size)
    selected = []
    for r in reversed(rows):
        if r['kind'] != 'adaln':
            break
        need(r['valid'] and r['offset'] >= 0 and r['size'] > 0 and r['offset']+r['size'] == end,
             'Unsafe AdaLN suffix ownership or geometry')
        selected.append(r)
        end = r['offset']
    return selected


class Session:
    def __init__(self, base, diffusion, v4_session, mode, directory):
        self.base = base
        self.diffusion = diffusion
        self.cache = v4_session.adaln
        self.v4 = v4_session
        self.mode = mode
        self.directory = directory
        self.owner = None
        self.builds = []
        self.names = {}
        for i,b in enumerate(diffusion.blocks):
            for name,m in b.named_modules():
                self.names[id(m)] = (i,name)
        self.adaln_ids = {id(b.adaln_proj.linear) for b in diffusion.blocks}
        need(len(self.adaln_ids)==50, 'Unique AdaLN owners required')

    def guard(self):
        for path,digest in EXPECTED.items():
            need(ok_source(path, hashlib.sha256((ROOT/path).read_bytes()).hexdigest()),'Source changed: '+path)
        reviewed(self.v4.outer,V4+'__init__.py','Session.outer')
        reviewed(self.v4.diffusion,V4+'__init__.py','Session.diffusion')
        self.get_code = reviewed(self.cache.get,V4+'adaln_cache.py','AdaLNCache.get')
        reviewed(self.cache.build,V4+'adaln_cache.py','AdaLNCache.build')
        reviewed(mp.ModelPatcherDynamic.partially_unload_ram,'comfy/model_patcher.py','ModelPatcherDynamic.partially_unload_ram')
        reviewed(mp.ModelPatcher.get_all_callbacks,'comfy/model_patcher.py','ModelPatcher.get_all_callbacks')
        reviewed(pm.flush_pin,'comfy/pinned_memory.py','flush_pin')
        reviewed(mm.sync_all_offload_streams,'comfy/model_management.py','sync_all_offload_streams')
        reviewed(mem.vram_aligned_size,'comfy/memory_management.py','vram_aligned_size')

    def state(self):
        patcher = self.base.current_patcher
        need(type(patcher) is mp.ModelPatcherDynamic and patcher.model is self.base,
             'Actual dynamic patcher required')
        need(getattr(patcher.partially_unload_ram,'__func__',None) is mp.ModelPatcherDynamic.partially_unload_ram and getattr(patcher.get_all_callbacks,'__func__',None) is mp.ModelPatcher.get_all_callbacks,'Foreign patcher instance binding')
        need(not self.base.comfy_writable and not patcher.weight_wrapper_patches,
             'Immutable model without wrapper patches required')
        # Normal LoRA patches are allowed (applied on the GPU after transfer); the
        # retired AdaLN pins must stay unpatched.
        need(not any('.adaln_proj.' in str(k) for k in patcher.patches),
             'LoRA patches on adaln_proj are not supported with V105')
        state = self.base.dynamic_pins[patcher.load_device]
        need(state['active'] and state['fast_disk'] and not state['writable'] and not state['failed'],
             'Stock active read-only fast-disk pin state required')
        need(not patcher.get_all_callbacks(pe.CallbacksMP.ON_UNLOAD_RAM),'Foreign RAM-unload callbacks')
        return patcher,state

    def inventory(self,state):
        output = {}
        need(len({id(state[s][0]) for s in SUBSETS})==len(SUBSETS),'Aliased native host buffers')
        for subset in SUBSETS:
            hostbuf,stack,split,pinned_size,counter,buckets = state[subset]
            rows = []
            need(len(stack)<=4096,'Pin stack exceeds reviewed bound')
            for i,(module,offset) in enumerate(stack):
                module_pin = module._pins[subset]
                pin = module_pin['pin']
                name = self.names.get(id(module),(-1,'other'))
                kind = 'adaln' if id(module) in self.adaln_ids else ('dit' if name[0]>=0 else 'other')
                registered = module_pin.get('registered')
                entry = module_pin.get('balancer_entry')
                size = int(pin.nbytes)
                valid = (module._pin_state is state and module_pin.get('stack_index')==i
                         and type(registered) is bool and not module_pin.get('dirty',False)
                         and entry is not None and entry[-1] is module
                         and any(v is entry for v in buckets.get(size,()))
                         and pin.device.type=='cpu' and pin.is_contiguous()
                         and size==mem.vram_aligned_size([module.weight,module.bias])
                         and getattr(pin.untyped_storage(),'_comfy_hostbuf',None) is hostbuf
                         and pin.data_ptr()-hostbuf.get_raw_address()==offset)
                if kind=='adaln':
                    valid = valid and tuple(module.weight.shape)==(96768,2688) and module.weight.dtype==torch.bfloat16 and module.bias is not None and tuple(module.bias.shape)==(96768,) and module.bias.dtype==torch.bfloat16 and not any(getattr(module,k,None) for k in ('weight_function','bias_function','weight_lowvram_function','bias_lowvram_function','_combined_linear'))
                rows.append(dict(module_id=id(module),block=name[0],name=name[1],kind=kind,offset=int(offset),size=size,registered=registered,valid=bool(valid)))
            output[subset]=dict(host_size=int(hostbuf.size),registered_bytes=int(pinned_size[0]),rows=rows)
        return output

    def build(self, original, model,t_emb,layout,opts):
        caller=sys._getframe(2)
        need(threading.get_ident()==self.owner and caller.f_code==self.get_code and caller.f_lineno-caller.f_code.co_firstlineno==GET_BUILD_LINE,'Foreign AdaLN build caller')
        need(model is self.diffusion and self.v4.owner==self.owner and len(self.builds)<2,'Unexpected cache build scope')
        need(t_emb.device.type=='cuda' and t_emb.dtype==torch.bfloat16 and not pf.malloc_graph_recording(),'Native CUDA BF16 non-graph path required')
        patcher,state=self.state()
        record=dict(before=self.inventory(state),released_bytes=0,mode=self.mode,success=False)
        self.builds.append(record)
        t=time.perf_counter()
        try:
            result=original(model,t_emb,layout,opts)
            record['native_build_s']=time.perf_counter()-t
            need(isinstance(result,dict) and len(result)>0,'Native exact AdaLN cache did not build')
            need(self.state()[0] is patcher and self.state()[1] is state,'Pin state changed during build')
            record['after_build']=self.inventory(state)
            plans={s:suffix_plan(record['after_build'][s]['rows'],record['after_build'][s]['host_size']) for s in SUBSETS}
            record['eligible_bytes']={s:sum(r['size'] for r in rows) for s,rows in plans.items()}
            if self.mode=='release' and sum(record['eligible_bytes'].values()):
                # V4 build already synchronizes before returning. Explicitly
                # drain the actual native streams again before native truncation.
                start=time.perf_counter()
                torch.cuda.synchronize(t_emb.device)
                mm.sync_all_offload_streams()
                need(not mm.PENDING_VBAR_CASTS and not any(hasattr(b.adaln_proj.linear,'_prefetch') for b in self.diffusion.blocks),'Outstanding native cast leases; no retirement')
                need(self.inventory(state)==record['after_build'],'Pin inventory changed before retirement')
                for subset,rows in plans.items():
                    size=record['eligible_bytes'][subset]
                    if not size:
                        continue
                    registered=sum(r['size'] for r in rows if r['registered'])
                    need(record['after_build'][subset]['registered_bytes']==sum(r['size'] for r in record['after_build'][subset]['rows'] if r['registered']),'Native subset pin accounting inconsistent')
                    before_total=int(mm.TOTAL_PINNED_MEMORY)
                    need(before_total>=registered,'Global pin accounting inconsistent')
                    try:
                        released=patcher.partially_unload_ram(size,subsets=[subset])
                    except BaseException as e:
                        # V4.get handles ValueError/TypeError as a cache miss.
                        # Never permit that fallback after partial native retirement.
                        raise RuntimeError('Native pin retirement failed; no retry or fallback') from e
                    need(released==size,'Native retirement byte count mismatch')
                    record['released_bytes']+=released
                    need(int(mm.TOTAL_PINNED_MEMORY)==before_total-registered,'Native global pin accounting mismatch')
                    after=self.inventory(state)[subset]
                    before=record['after_build'][subset]
                    need(after['rows']==before['rows'][:-len(rows)] and after['host_size']==rows[-1]['offset'] and after['registered_bytes']==before['registered_bytes']-registered,'Native retirement changed foreign allocations or accounting')
                record['retire_s']=time.perf_counter()-start
            record['after_retire']=self.inventory(state)
            record['cache_keys']=len(result)
            record['success']=True
            LOG.info('NoiraDEVIL V75 %s: eligible=%s; retired=%d bytes',self.mode,record['eligible_bytes'],record['released_bytes'])
            return result
        except BaseException as e:
            record['error']=type(e).__name__+': '+str(e)
            raise

    def outer(self,executor,*args,**kwargs):
        need(self.owner is None and LOCK.acquire(blocking=False),'Concurrent V75 scope refused')
        self.owner=threading.get_ident()
        self.builds=[]
        original=None
        wrapper=None
        created=False
        success=False
        try:
            self.guard()
            need(self.v4.owner==self.owner and self.v4.adaln is self.cache and 'build' not in self.cache.__dict__,'V4 scope/binding mismatch')
            self.directory.mkdir(exist_ok=False)
            created=True
            original=self.cache.build
            def scoped(model,t_emb,layout,opts):
                caller=sys._getframe(1)
                need(caller.f_code==self.get_code and caller.f_lineno-caller.f_code.co_firstlineno==GET_BUILD_LINE,'Unreviewed AdaLN get caller')
                return self.build(original,model,t_emb,layout,opts)
            wrapper=scoped
            self.cache.build=wrapper
            result=executor(*args,**kwargs)
            need(len(self.builds)==1 and self.builds[0]['success'],'No single completed native cache build witnessed')
            success=True
            return result
        finally:
            primary=sys.exc_info()[1]
            errors=[]
            if wrapper is not None:
                if self.cache.__dict__.get('build') is wrapper:
                    del self.cache.build
                else:
                    errors.append(RuntimeError('Foreign cache binding mutation'))
            try:
                if created:
                    report=dict(mode=self.mode,success=success and not errors,builds=self.builds,source_sha256=EXPECTED,note='Native suffix-only retirement; no arithmetic or allocator policy change. A successful diagnostic is not production video.')
                    with (self.directory/'pin_retirement.json').open('x',encoding='utf-8') as f:
                        json.dump(report,f,indent=2)
            except BaseException as e:
                errors.append(e)
            self.owner=None
            LOCK.release()
            if errors:
                LOG.error('V75 restoration/report errors: %s',errors)
                if primary is None:
                    raise errors[0]


class NoiraDEVILH3AdaLNPinRetirementV75:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'model':('MODEL',),'mode':(['observe','release'],{'default':'observe'}),'run_id':('STRING',{'default':'unique_run_001'})}}
    RETURN_TYPES=('MODEL',)
    FUNCTION='patch'
    CATEGORY='NoiraDEVIL/H3/Experimental'

    def patch(self,model,mode,run_id):
        need(mode in ('observe','release') and re.fullmatch(r'[A-Za-z0-9_-]{1,80}',run_id),'Unique reviewed mode/run ID required')
        diffusion=model.model.diffusion_model
        need(type(diffusion) is h3.MiniMaxH3Model and len(diffusion.blocks)==50,'Full 50-block H3 required')
        outer=model.get_wrappers(pe.WrappersMP.OUTER_SAMPLE,V4_KEY)
        inner=model.get_wrappers(pe.WrappersMP.DIFFUSION_MODEL,V4_KEY)
        need(len(outer)==len(inner)==1 and outer[0].__self__ is inner[0].__self__,'One protected V4 session required')
        directory=Path(folder_paths.get_output_directory())/('NoiraDEVIL_H3_V75_PIN_'+run_id)
        need(not directory.exists(),'Preserve previous output')
        session=Session(model.model,diffusion,outer[0].__self__,mode,directory)
        clone=model.clone()
        clone.add_wrapper_with_key(pe.WrappersMP.OUTER_SAMPLE,KEY,session.outer)
        return (clone,)


NODE_CLASS_MAPPINGS={'NoiraDEVILH3AdaLNPinRetirementV75':NoiraDEVILH3AdaLNPinRetirementV75}
NODE_DISPLAY_NAME_MAPPINGS={'NoiraDEVILH3AdaLNPinRetirementV75':'NoiraDEVIL H3 V75 | Retire Exact AdaLN Pin Suffix'}
