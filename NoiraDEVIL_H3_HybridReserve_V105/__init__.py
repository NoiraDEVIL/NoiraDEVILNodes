"""V105 opt-in learned direct-only full-group read-ahead.

Stock UNETLoader, AIMDO allocation, native transfer stream, native waits,
native V4 FULL/HIT dispatch, original BF16 operands and all kernels retained.
Only the reviewed native immutable-pin admission callsite is changed.
"""
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sys
import threading
import time
import weakref

import psutil
import torch
import nodes
import folder_paths
import comfy.utils as utils
import comfy.storage as storage
import comfy.sd as sd
import comfy.memory_management as mem
import comfy.model_prefetch as pf
import comfy.patcher_extension as pe
import comfy.ldm.minimax.model as h3
from .. import NoiraDEVIL_banner as _banner
from .. import NoiraDEVIL_reviewed as reviewed

from .ring import (Ring, LockedFile, identity, plan, staging_groups, need, ALIGN, HOST_LIMIT, QUARANTINE)

from .owned import OwnedHost, OWNED_QUARANTINE, release as release_staging
from .evict import retire as retire_native
import comfy.model_management as mm
import comfy.pinned_memory as pm
import comfy.ops as ops
import comfy.model_patcher as mp
from .admission import Admission

def lora_patch_ok(fn):
    # A normal runtime LoRA arrives as ComfyUI's own LowVramPatch: the raw BF16
    # bytes still come from the original file and the patch is applied on the GPU
    # after the transfer (comfy/ops.py post_cast), so file provenance is unchanged.
    return fn is None or type(fn) is mp.LowVramPatch

LOG = logging.getLogger('NoiraDEVIL.H3.GroupReadAhead.V105')
KEY = 'noiradevil_h3_group_read_ahead_v105'
NAME = 'minimax_h3_fl2va_bf16.safetensors'
ROOT = Path(h3.__file__).resolve().parents[3]
CKPT = ROOT/'models'/'diffusion_models'/NAME
LOCK = threading.Lock()


def foreground_scheduling(enable):
    """Keep this process at foreground speed while a render runs (Windows only).

    Windows 11 slows processes whose windows are hidden or whose user is away:
    efficiency scheduling and coarse timer resolution. Both are per-process
    switches; nothing is changed system-wide and the timer request is undone
    when the render ends. Arithmetic is not affected.
    """
    if os.name!='nt':
        return None
    import ctypes
    from ctypes import wintypes
    class Throttling(ctypes.Structure):
        _fields_=[('Version',wintypes.ULONG),('ControlMask',wintypes.ULONG),('StateMask',wintypes.ULONG)]
    try:
        winmm=ctypes.WinDLL('winmm')
        if not enable:
            return dict(timer_released=winmm.timeEndPeriod(1)==0)
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        kernel.SetProcessInformation.argtypes=(wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD)
        kernel.SetProcessInformation.restype=wintypes.BOOL
        # EXECUTION_SPEED | IGNORE_TIMER_RESOLUTION controlled and switched off.
        state=Throttling(1,0x1|0x4,0)
        qos=bool(kernel.SetProcessInformation(kernel.GetCurrentProcess(),4,ctypes.byref(state),ctypes.sizeof(state)))
        return dict(high_qos=qos,timer_1ms=winmm.timeBeginPeriod(1)==0)
    except (OSError,AttributeError,ctypes.ArgumentError) as e:
        LOG.warning('V105 foreground scheduling unavailable: %s',e)
        return dict(error=str(e))
PROVENANCE = weakref.WeakKeyDictionary()
V74_SHA = 'e604a398ffd10a33555ff90654424dc8107488e863df2d8fc509e5e0f362b586'
# The loader files are checked function by function (NoiraDEVIL_reviewed.py): only the
# functions the load path reaches must match the reviewed sources.
LOADER_MODULES = (nodes, utils, storage, sd)
RAM_RESERVE = 1536 * 1024**2
STAGE_FREE = 4 * 1024**3
PAIR_LIMIT = 512 * 1024**2
ADMISSION_MARGIN = 768 * 1024**2
INITIAL_MIN = STAGE_FREE + HOST_LIMIT + ADMISSION_MARGIN
IDLE_PIN_TARGET = INITIAL_MIN + STAGE_FREE


def v74_module():
    p = Path(__file__).parent.parent/'NoiraDEVIL_H3_NativeCriticalPath_V74'/'__init__.py'
    need(hashlib.sha256(p.read_bytes()).hexdigest()==V74_SHA,'V74 witness source changed')
    matches = {id(m):m for m in tuple(sys.modules.values()) if m is not None
               and isinstance(getattr(m,'__file__',None),str)
               and Path(m.__file__).parent.name==p.parent.name
               and Path(m.__file__).resolve()==p.resolve()}
    need(len(matches)==1,'unique loaded V74 witness required')
    m = next(iter(matches.values()))
    for fn in (m.Audit.preflight,m.Audit.replace,m.Audit.restore):
        m.checked_code(fn,m)
    return m


def check_loader():
    v74 = v74_module()
    for mod in LOADER_MODULES:
        need(reviewed.module_ok(mod),'reviewed loader functions changed: '+mod.__name__+' '+
             ', '.join(reviewed.changed(reviewed.module_rel(mod))[:4]))
    for fn,mod,sig in (
        (nodes.UNETLoader.load_unet,nodes,('self','unet_name','weight_dtype')),
        (utils.load_torch_file,utils,('ckpt','safe_load','device','return_metadata')),
        (utils.load_safetensors,utils,('ckpt',)),
        (storage.annotate_state_dict,storage,('state_dict','path')),
        (sd.load_diffusion_model,sd,('unet_path','model_options','disable_dynamic')),
    ):
        v74.checked_code(fn,mod,sig)
    return v74


def source_inventory(diffusion, groups, path, prior=None):
    need(type(diffusion) is h3.MiniMaxH3Model and len(diffusion.blocks)==50,'native H3 architecture')
    file_ref = None
    table = {}
    for group in groups:
        block = diffusion.blocks[group.block]
        for spec in group.specs:
            module = block.get_submodule(spec.name)
            w = module.weight
            need(type(w) in (torch.Tensor,torch.nn.Parameter) and w.dtype==torch.bfloat16 and
                 tuple(w.shape)==spec.shape and w.is_contiguous() and w.storage_offset()==0 and
                 w.device.type=='cpu' and module.bias is None,'unmodified BF16 source geometry')
            st = w.untyped_storage()
            info = getattr(st,'_comfy_tensor_file_slice',None)
            annotated = getattr(st,'_comfy_source_path',None)
            need(type(info) is mem.TensorFileSlice and info.offset==spec.offset and info.size==spec.size
                 and isinstance(annotated,str) and Path(annotated).resolve()==path,
                 'native file descriptor/path provenance changed')
            need(info.file_ref is not None and not getattr(module,'weight_function',[])
                 and not getattr(module,'bias_function',[])
                 and lora_patch_ok(getattr(module,'weight_lowvram_function',None))
                 and getattr(module,'bias_lowvram_function',None) is None,
                 'native source patch or missing file handle')
            if file_ref is None:
                file_ref = info.file_ref
            need(info.file_ref is file_ref,'multiple file handles in projection inventory')
            key = (group.block,spec.name)
            # Retain exact descriptor object and source storage wrapper, not
            # a tensor/parameter or diffusion object. This is the loaded file generation.
            if prior is not None:
                old_info,old_storage = prior[key]
                need(info is old_info and st is old_storage,'checkpoint storage generation changed')
            table[key] = (info,st)
    need(len(table)==200,'complete source inventory')
    return table,file_ref


class NoiraDEVILH3GroupReadAheadLoaderV105:
    """Same native loader operation, adds immutable loaded-file provenance."""
    @classmethod
    def INPUT_TYPES(cls):
        return nodes.UNETLoader.INPUT_TYPES()

    RETURN_TYPES = ('MODEL',)
    FUNCTION = 'load_unet'
    CATEGORY = 'NoiraDEVILNodes/H3'

    def load_unet(self, unet_name, weight_dtype):
        need(unet_name==NAME and weight_dtype=='default','only original full BF16 checkpoint')
        need(LOCK.acquire(blocking=False),'concurrent group loader/sample')
        guard = None
        try:
            check_loader()
            path = Path(folder_paths.get_full_path_or_raise('diffusion_models',unet_name)).resolve()
            need(path==CKPT.resolve(),'unexpected source path')
            ident = identity(path)
            # Deny writes/deletes while stock loader opens and maps this exact
            # path. Capture source generation without inspecting AIMDO internals.
            guard = LockedFile(path,ident)
            groups = plan(path)
            model, = nodes.UNETLoader().load_unet(unet_name,weight_dtype)
            guard.check()
            need(model.cached_patcher_init[0] is sd.load_diffusion_model and
                 Path(model.cached_patcher_init[1][0]).resolve()==path,'stock loader provenance')
            diffusion = model.model.diffusion_model
            table,file_ref = source_inventory(diffusion,groups,path)
            PROVENANCE[diffusion] = dict(path=path,identity=ident,groups=groups,
                                         table=table,file_ref=file_ref)
            LOG.info('V105 stock loader provenance: 200 BF16 slices, %s',path.name)
            return (model,)
        finally:
            try:
                if guard is not None:
                    guard.close()
            finally:
                LOCK.release()


class Session:
    def __init__(self, diffusion, directory, v75):
        self.diffusion = diffusion
        self.directory = directory
        self.v75 = v75
        self.native_retirements = []
        self.native_counts = None
        self.admission = None
        self.denied = set()
        self.denied_reads = set()
        self.max_native_host_size = 0
        self.learned = set()
        self.owner = None
        self.ring = None
        self.base = None
        self.v74 = None
        self.calls = 0
        self.active_group = None
        self.next_expected = None
        self.seen = set()
        self.intervals = []
        self.current = None
        self.success = False
        self.prov = None
        self.min_ram = None
        self.stage_disabled = False
        self.initial_deferrals = dict(count=0,first=None,last=None)
        self.pin_release = None
        self.stage_choice = None
        self.retirements = []
        self.allocation = None

    def owner_check(self):
        need(self.owner==threading.get_ident(),'foreign native sample thread')

    def defer_initial(self,index,available,phase):
        need(self.ring is None and self.allocation is None and not self.stage_disabled,'deferral requires no owned generation')
        need(available<INITIAL_MIN,'deferral requires insufficient initial headroom')
        record=dict(apply=self.calls,group=index,available=available,required=INITIAL_MIN,phase=phase)
        d=self.initial_deferrals
        if d['count']==0:
            d['first']=record
            LOG.info('V105 deferring initial ring admission: %d available, %d required',available,INITIAL_MIN)
        d['count']+=1
        d['last']=record

    def release_idle_pins(self,available):
        # Same native API ComfyUI's own pin pressure uses, limited to models that are
        # idle in this sample (the text encoder). A native AdaLN build pushes these
        # out; an AdaLN table loaded from disk does not, so restore the same headroom:
        # ring admission plus the soft staging floor.
        need(self.pin_release is None,'single idle pin release per run')
        for rel,names in (('comfy/model_management.py',('models_for_pin_eviction','current_loaded_models')),
                          ('comfy/model_patcher.py',('ModelPatcherDynamic.partially_unload_ram',))):
            need(not set(names)&set(reviewed.changed(rel)),'reviewed pin eviction changed: '+rel)
        target=IDLE_PIN_TARGET-available
        freed=0
        for model in list(mm.models_for_pin_eviction(False)):
            if freed>=target:
                break
            if getattr(model.model,'diffusion_model',None) is self.diffusion:
                continue
            freed+=int(model.partially_unload_ram(target-freed))
        after=psutil.virtual_memory().available
        self.pin_release=dict(apply=self.calls,available=available,target=target,freed=freed,available_after=after)
        LOG.info('V105 idle-model pin release: freed %d bytes; available RAM %d -> %d',freed,available,after)
        return after

    def ensure_ring(self,index):
        if self.ring is not None:
            return True
        p = self.prov
        need(self.allocation is None and self.stage_choice is None,'single owned allocation generation')
        available = psutil.virtual_memory().available
        if available<IDLE_PIN_TARGET and self.pin_release is None:
            available=self.release_idle_pins(available)
        if available<INITIAL_MIN:
            self.defer_initial(index,available,'allocation_recheck')
            return False
        reader = None
        try:
            need(plan(p['path'])==p['groups'],'checkpoint geometry changed')
            available=psutil.virtual_memory().available
            if available<INITIAL_MIN:
                self.defer_initial(index,available,'allocation_recheck')
                return False
            # Public raw-only path: no machine-bound compressed cache is shipped.
            # Defer rather than lowering the original raw_full admission budget.
            reader=LockedFile(p['path'],p['identity'])
            available=psutil.virtual_memory().available
            if available<INITIAL_MIN:
                reader.close()
                reader=None
                self.defer_initial(index,available,'allocation_recheck')
                return False
            mode='raw_full'
            limit=HOST_LIMIT
            staged=p['groups']
            ring_type=Ring
            capacity=max(g.size for g in staged)
            need(capacity+ALIGN<=limit and available>=STAGE_FREE+limit+ADMISSION_MARGIN,'hybrid adaptive budget exceeded')
            self.allocation=OwnedHost(capacity)
            self.ring=ring_type(reader,staged[1:],capacity,allocator=lambda n:self.allocation.tensor)
            self.stage_choice=dict(mode=mode,apply=self.calls,group=index,capacity=capacity,limit=limit,available_before=available,required=STAGE_FREE+limit+ADMISSION_MARGIN,margin=ADMISSION_MARGIN)
        except BaseException:
            if reader is not None:
                reader.close()
            if self.allocation is not None and self.ring is None:
                self.allocation.release()
            raise
        available=psutil.virtual_memory().available
        self.min_ram=available if self.min_ram is None else min(self.min_ram,available)
        LOG.info('V105 owned adaptive %s pinned ring: %d bytes; available RAM %d',self.stage_choice['mode'],capacity,available)
        return True

    def predicted(self,index):
        # A previous FULL interval witnessed all four exact denied reads.
        # In the first FULL interval the frozen admission denies every request,
        # so a group without any native pin takes the same direct reads.
        # Check current storage/pin ownership again; never assume residency.
        if self.stage_disabled or not self.admission.frozen or (self.calls>1 and index not in self.learned):
            return False
        _,state=self.v75.state()
        for spec in self.prov['groups'][index].specs:
            m=self.diffusion.blocks[index].get_submodule(spec.name)
            info,st=self.prov['table'][(index,spec.name)]
            need(m.weight.untyped_storage() is st and getattr(st,'_comfy_tensor_file_slice',None) is info and m._pin_state is state,'prediction provenance changed')
            # get_pin may register an existing unregistered pin; inspect only.
            if m.__dict__.get('_pins',{}).get('weights-fast',{}).get('pin') is not None:
                return False
        return True

    def pending(self,index):
        return self.ring is not None and not self.ring.closed and any(s.group is not None and s.group.block==index and s.state=='pending' for s in self.ring.slots)

    def maybe_submit(self,index):
        if not self.predicted(index):return
        available=psutil.virtual_memory().available
        if self.ring is None:
            if available<IDLE_PIN_TARGET and self.pin_release is None:
                available=self.release_idle_pins(available)
            if available<INITIAL_MIN:
                self.defer_initial(index,available,'initial_precheck')
                return
            if not self.ensure_ring(index):return
            available=psutil.virtual_memory().available
        if available<STAGE_FREE:
            self.release_staging('soft_pressure_before_submit')
            return
        self.ring.reader.check()
        self.ring.submit(index)

    def reclaim_native(self, device, reason):
        self.owner_check()
        need(self.active_group is None and (self.ring is None or self.ring.active is None),'active owned generation at native trim')
        need(not pf.malloc_graph_recording() and not torch.cuda.is_current_stream_capturing(),'native trim during graph')
        # Native V75 guard ran in the outer wrapper; verify its actual binding
        # remains the reviewed immutable class before any stock eviction.
        cls=type(self.v75)
        need(all(getattr(getattr(self.v75,k),'__func__',None) is getattr(cls,k) for k in ('state','inventory')),'foreign V75 state/inventory binding')
        need(len(self.native_retirements)<50*49,'bounded native retirement ledger')
        allowed=set()
        for i,b in enumerate(self.diffusion.blocks):
            for name in ('attn.qkv_proj','attn.out_proj','mlp.fc1','mlp.fc2'):
                m=b.get_submodule(name);info,st=self.prov['table'][(i,name)]
                need(m.weight.untyped_storage() is st and getattr(st,'_comfy_tensor_file_slice',None) is info and m.bias is None and not getattr(m,'weight_function',[]) and not getattr(m,'bias_function',[]) and lora_patch_ok(getattr(m,'weight_lowvram_function',None)) and getattr(m,'bias_lowvram_function',None) is None and getattr(m,'_combined_linear',None) is None,'native reclaim source changed')
                # The exact native ops contract stores only device transfer
                # destinations in _prefetch. No host pin is retained there.
                p=getattr(m,'_prefetch',None)
                if p is not None:
                    need(set(p)<= {'signature','resident','xfer_dest','cast_dest','cast_geometry','needs_cast'} and all(p.get(k) is None or (type(p[k]) is torch.Tensor and p[k].is_cuda) for k in ('xfer_dest','cast_dest')),'unreviewed live prefetch state')
                need(all(getattr(m,k,None) is None or (type(getattr(m,k)) is torch.Tensor and getattr(m,k).is_cuda) for k in ('_v_weight','_v_bias')),'foreign native weight view')
                allowed.add(id(m))
        def drain():
            torch.cuda.synchronize(device)
            mm.sync_all_offload_streams()
        # Aim for 4 GiB physical availability, not a lower safety threshold.
        # Stock allocator may repopulate cache; reclaim only on pressure.
        available=lambda:psutil.virtual_memory().available
        minimum=max(1024**3,4*1024**3-available())
        r=retire_native(self.v75,allowed,available,drain,lambda:int(mm.TOTAL_PINNED_MEMORY),lambda:bool(mm.PENDING_VBAR_CASTS),minimum)
        r.update(reason_requested=reason,apply=self.calls,next_group=self.next_expected)
        self.native_retirements.append(r)
        LOG.info('V105 native suffix retirement: %d bytes; RAM %d -> %d',r['released_bytes'],r['ram_before'],r['ram_after'])
        return r

    def release_staging(self, reason):
        need(self.ring is not None and not self.ring.closed and self.active_group is None,
             'live staging scope at retirement')
        report=release_staging(self.ring,self.allocation,lambda:psutil.virtual_memory().available)
        report.update(reason=reason,apply=self.calls,next_group=self.next_expected)
        self.retirements.append(report)
        self.stage_disabled=True
        LOG.info('V105 staging retirement %s: registered bytes freed %d; RAM %d -> %d',
                 reason,report['released_registered_bytes'],report['ram_before'],report['ram_after'])

    def outer(self, executor, *args, **kwargs):
        need(not QUARANTINE and not OWNED_QUARANTINE,'quarantined staging buffers: restart required')
        need(self.owner is None and LOCK.acquire(blocking=False),'concurrent V105 sampling')
        self.owner = threading.get_ident()
        primary = None
        created = False
        self.success = False
        self.ring = self.base = self.v74 = None
        self.calls = 0
        self.intervals = []
        self.prov = None
        self.min_ram = None
        self.stage_disabled = False
        self.initial_deferrals = dict(count=0,first=None,last=None)
        self.pin_release = None
        self.scheduling = None
        self.stage_choice = None
        self.retirements = []
        self.native_retirements = []
        self.admission = Admission()
        self.learned = set()
        self.max_native_host_size = 0
        self.native_counts = dict(groups=0,file_calls=0,file_bytes=0,direct_calls=0,dual_calls=0,host_calls=0,fallback_calls=0,denied_direct_calls=0,denied_direct_bytes=0,staged_direct_calls=0,staged_direct_bytes=0)
        self.allocation = None
        try:
            self.directory.mkdir(exist_ok=False)
            created = True
            self.prov = PROVENANCE.get(self.diffusion)
            need(self.prov is not None,'use V105 stock-provenance loader for this model')
            need(identity(self.prov['path'])==self.prov['identity'],'loaded checkpoint generation changed')
            self.v74 = check_loader()
            _banner.show()
            self.scheduling = foreground_scheduling(True)
            result = executor(*args,**kwargs)
            if self.ring is None or (self.ring.counts['copies']==0 and self.native_counts['staged_direct_calls']==0):
                # Staging never ran (e.g. V4 bypassed for this layout): the native result is complete; keep it.
                LOG.warning('V105 staging was not used in this run; the clip is kept at stock speed')
                return result
            need(self.calls>=2 and self.ring is not None and self.ring.counts['copies']>0 and self.native_counts['staged_direct_calls']==self.ring.counts['copies'] and self.native_counts['staged_direct_bytes']==self.ring.counts['copied_bytes'] and self.native_counts['file_calls']>0 and self.admission.denied>0 and self.native_counts['denied_direct_calls']==self.admission.denied and self.native_counts['denied_direct_bytes']==self.admission.denied_bytes,
                 'native admission/direct-file activation not witnessed')
            self.success = True
            return result
        except BaseException as e:
            primary = e
            raise
        finally:
            errors = []
            if self.ring is not None:
                try:
                    if not self.ring.closed:
                        if primary is None:
                            self.release_staging('outer_complete')
                        else:
                            # Failure cleanup must drain every possibly queued copy.
                            self.ring.close()
                            need(self.ring.closed and not self.ring.slots,'failure drain incomplete')
                            if self.allocation is not None and not self.allocation.closed:
                                self.allocation.release()
                except BaseException as e:
                    errors.append(e)
            if self.allocation is not None and not self.allocation.closed:
                if not any(x is self.allocation for x in OWNED_QUARANTINE):OWNED_QUARANTINE.append(self.allocation)
                errors.append(RuntimeError('unreleased registered allocation quarantined'))
            try:
                if created:
                    report = dict(success=self.success and not errors,calls=self.calls,
                                  intervals=self.intervals,min_available_ram=self.min_ram,
                                  source_verified=None if self.base is None else self.base.verified,
                                  retirements=self.retirements,stage_disabled=self.stage_disabled,initial_deferrals=self.initial_deferrals,pin_release=self.pin_release,scheduling=self.scheduling,stage_choice=self.stage_choice,native_retirements=self.native_retirements,
                                  counters=self.native_counts,staging=None if self.ring is None else self.ring.counts,admission=self.admission.report(),max_native_host_size=self.max_native_host_size,
                                  generations=[] if self.ring is None else self.ring.records,
                                  error=None if primary is None else str(primary),
                                  cleanup_errors=[str(e) for e in errors],
                                  note='Adaptive raw-only learned read-ahead with unchanged RAM floors and extra initial headroom. After real retirement no restart of staging. Exact stock fallback, owned events, pressure retirement and native admission retained.')
                    with (self.directory/'group_read_ahead.json').open('x',encoding='utf-8') as f:
                        json.dump(report,f,indent=2)
            except BaseException as e:
                errors.append(e)
            finally:
                if self.scheduling and self.scheduling.get('timer_1ms'):
                    foreground_scheduling(False)
                self.ring = self.base = self.v74 = self.prov = None
                self.allocation = None
                self.owner = None
                LOCK.release()
            if errors:
                LOG.error('V105 cleanup failures: %s',errors)
                if primary is None:
                    raise errors[0]

    def apply(self, executor, *args, **kwargs):
        self.owner_check()
        need(executor.class_obj.diffusion_model is self.diffusion,'foreign model')
        need(self.v74.LOCK.acquire(blocking=False),'concurrent native audit')
        self.calls += 1
        self.active_group = None
        self.next_expected = 1
        self.current = dict(apply=self.calls,groups=[],staged_groups=[],fallback_groups=[],direct_reads=0,native_reads=0,native_attention_direct_reads=0,copied_bytes=0,pin_denials=0,denied_direct_calls=0,learned_direct_groups=[])
        self.intervals.append(self.current)
        bindings = []
        primary = None
        begin = time.perf_counter()
        try:
            need(not pf.malloc_graph_recording(),'allocator graph recording unsupported')
            if self.base is None:
                self.base = self.v74.Audit(self.diffusion.blocks,self.directory,False)
                self.base.preflight()
                table,file_ref = source_inventory(self.diffusion,self.prov['groups'],
                                                  self.prov['path'],self.prov['table'])
                need(file_ref is self.prov['file_ref'],'live file handle changed')
                self.original_pin = pf.pin_modules
                self.original_read = mem.read_tensor_file_slice_into
                self.original_allocate_pin = pm.pin_memory
                self.original_get_pin = pm.get_pin
                self.v74.checked_code(self.original_allocate_pin,pm,('module','subset','size'))
                self.v74.checked_code(self.original_get_pin,pm,('module','subset'))
                cast_code = self.v74.checked_code(ops.cast_modules_with_vbar,ops,('comfy_modules','dtype','device','bias_dtype','non_blocking','return_faulted'))
                handle_codes = [c for c in self.v74.codes(cast_code) if c.co_qualname=='cast_modules_with_vbar.<locals>.handle_pin']
                need(len(handle_codes)==1,'reviewed native pin admission caller missing')
                self.handle_code = handle_codes[0]
                self.cast_code = cast_code
                self.block_codes = tuple(b.forward.__code__ for b in self.diffusion.blocks)
            need(pf.pin_modules is self.original_pin and mem.read_tensor_file_slice_into is self.original_read,
                 'foreign native hook binding')
            need(pm.pin_memory is self.original_allocate_pin and pm.get_pin is self.original_get_pin and ops.cast_modules_with_vbar.__code__ is self.cast_code,'foreign native admission binding')
            need(all(b.forward.__code__ is c for b,c in zip(self.diffusion.blocks,self.block_codes)),
                 'native block forward changed')
            self.install(bindings)
            out = executor(*args,**kwargs)
            need(self.active_group is None and self.next_expected in (1,50),'incomplete tail dispatch')
            if self.next_expected==50:
                need(self.current['groups']==list(range(1,50)),'native FULL tail coverage')
                if self.ring is not None and not self.ring.closed:
                    self.ring.drain()
                self.learned=set(self.current['learned_direct_groups'])
            else:
                need(not self.current['groups'],'unexpected V4 HIT tail transfer')
            self.current['success']=True
            return out
        except BaseException as e:
            primary = e
            self.current['error']=str(e)
            raise
        finally:
            self.current['apply_host_s']=time.perf_counter()-begin
            conflicts=[]
            for mod,name,old,new in reversed(bindings):
                if getattr(mod,name) is new:
                    setattr(mod,name,old)
                else:
                    conflicts.append(name)
            self.v74.LOCK.release()
            if conflicts:
                LOG.error('V105 foreign hook mutation: %s',conflicts)
                if primary is None:
                    raise RuntimeError('V105 hook restoration conflict')

    def install(self, bindings):
        base = self.base
        modules = base.modules
        old_pin = self.original_pin
        old_read = self.original_read
        old_allocate = self.original_allocate_pin

        def pin(comfy_modules, device, dtype=None):
            caller = sys._getframe(1)
            if caller.f_code!=base.pop_code or not reviewed.line('pf.prefetch_queue_pop->pin_modules',caller):
                return old_pin(comfy_modules,device,dtype)
            group_caller = caller.f_back
            if group_caller is None or group_caller.f_code!=base.v4_group_code or group_caller.f_lineno!=123:
                return old_pin(comfy_modules,device,dtype)
            self.owner_check()
            ids = [modules.get(id(m)) for m in comfy_modules]
            need(ids and all(i is not None for i in ids) and len({i[0] for i in ids})==1,
                 'unexpected native prefetch group')
            index = ids[0][0]
            if index==0:
                # First block must finish before the V4 guard chooses FULL.
                # Do not speculate tail reads on a HIT.
                return old_pin(comfy_modules,device,dtype)
            need(index==self.next_expected and self.active_group is None and dtype is None,
                 'native tail order or nested group changed')
            group = self.prov['groups'][index]
            names = {s.name for s in group.specs}
            need(len(ids)==4 and {i[1] for i in ids}==names,'native filtered group changed')
            for m,(_,name) in zip(comfy_modules,ids):
                w=m.weight
                info,st=self.prov['table'][(index,name)]
                need(w.untyped_storage() is st and getattr(st,'_comfy_tensor_file_slice',None) is info
                     and m.bias is None and m._pin_state['fast_disk'] and not m._pin_state['writable']
                     and getattr(m,'_combined_linear',None) is None
                     and not getattr(m,'weight_function',[]) and not getattr(m,'bias_function',[])
                     and lora_patch_ok(getattr(m,'weight_lowvram_function',None))
                     and getattr(m,'bias_lowvram_function',None) is None,'native source/pin contract')
            available=psutil.virtual_memory().available
            if self.ring is not None and not self.ring.closed and available<STAGE_FREE and self.pin_release is None:
                available=self.release_idle_pins(available)
            if self.ring is not None and not self.ring.closed and available<STAGE_FREE:
                self.release_staging('soft_pressure_before_group')
                available=psutil.virtual_memory().available
            # Reclaim a verified immutable native pin suffix before surrendering
            # staging, and before the original 1536 MiB hard floor is crossed.
            if available<3*1024**3:
                self.reclaim_native(device,'tail_pressure')
                available=psutil.virtual_memory().available
            need(available>=RAM_RESERVE,'native path RAM reserve exhausted after native suffix reclaim')
            self.min_ram=available if self.min_ram is None else min(self.min_ram,available)
            # Start only an already scheduled or revalidated prediction.
            staged=False
            if self.pending(index):
                need(self.predicted(index),'pending learned prediction changed before use')
                self.ring.reader.check()
                self.ring.begin(index,None)
                staged=True
            elif self.predicted(index):
                self.maybe_submit(index)
                if self.pending(index):
                    self.ring.begin(index,None)
                    staged=True
            self.active_group=index
            self.seen=set()
            self.denied=set()
            self.denied_reads=set()
            try:
                result=old_pin(comfy_modules,device,dtype)
                need(self.denied==self.denied_reads,'denied native pin did not use exact direct-file transfer')
                self.current['groups'].append(index)
                if self.denied==names:
                    self.current['learned_direct_groups'].append(index)
                if staged:
                    selected={s.name for s in self.ring.groups[index].specs}
                    need(selected and selected<=self.denied_reads and self.ring.active is not None and self.ring.active[0].copied==selected,'selected immutable staged copy coverage')
                    self.ring.retire()
                    self.current['staged_groups'].append(index)
                else:
                    self.current['fallback_groups'].append(index)
                self.native_counts['groups']+=1
                self.next_expected+=1
            finally:
                self.active_group=None
            if index<49:
                self.maybe_submit(index+1)
            return result

        def allocate_pin(module,subset='weights',size=None):
            caller = sys._getframe(1)
            if self.active_group is None or caller.f_code is not self.handle_code or not reviewed.line('ops.handle_pin->pin_memory',caller):
                return old_allocate(module,subset=subset,size=size)
            if type(module) is mp.LowVramPatch and subset in ('patches-fast','patches','patches-loaded'):
                # LoRA patch pins stay fully native; only raw projection pins are admitted here.
                return old_allocate(module,subset=subset,size=size)
            self.owner_check()
            caller_parent = caller.f_back
            need(caller_parent is not None and caller_parent.f_code is self.cast_code and reviewed.line('ops.cast_modules_with_vbar->handle_pin',caller_parent),'unreviewed native admission parent')
            where = modules.get(id(module))
            need(where is not None and where[0]==self.active_group and subset=='weights-fast','foreign native admission owner/subset')
            group = self.prov['groups'][self.active_group]
            specs = [s for s in group.specs if s.name==where[1]]
            need(len(specs)==1,'native admission source unknown')
            spec = specs[0]
            info,st = self.prov['table'][where]
            w = module.weight
            p = module._prefetch
            source = caller.f_locals.get('source')
            dest = caller.f_locals.get('dest')
            need(caller.f_locals.get('m') is module and caller.f_locals.get('pin') is None and caller.f_locals.get('subset')==subset and caller.f_locals.get('size')==size and type(source) is list and len(source)==2 and source[0] is w and source[1] is None,'unreviewed native missing-pin call')
            need(type(dest) is torch.Tensor and dest.is_cuda and dest.ndim==1 and dest.element_size()==1 and dest.is_contiguous() and dest.nbytes==size,'native admission destination changed')
            need(w.untyped_storage() is st and getattr(st,'_comfy_tensor_file_slice',None) is info and info.file_ref is self.prov['file_ref'] and w.dtype==torch.bfloat16 and tuple(w.shape)==spec.shape and size==spec.size and size==mem.vram_aligned_size([w,None]) and not p['resident'],'native admission source geometry changed')
            _,state = self.v75.state()
            need(module._pin_state is state and state['fast_disk'] and not state['writable'] and module.__dict__.get('_pins',{}).get(subset,{}).get('pin') is None,'only absent immutable native pins may be denied')
            need(not pf.malloc_graph_recording() and not torch.cuda.is_current_stream_capturing(),'native admission during graph capture')
            hostbuf = state[subset][0]
            before = int(hostbuf.size)
            self.max_native_host_size = max(self.max_native_host_size,before)
            if self.admission.allow(int(psutil.virtual_memory().available),before,size):
                result = old_allocate(module,subset=subset,size=size)
                self.max_native_host_size = max(self.max_native_host_size,int(hostbuf.size))
                return result
            need(spec.name not in self.denied,'duplicate native admission denial')
            self.denied.add(spec.name)
            self.current['pin_denials']+=1
            # Native handle_pin ignores the return, obtains get_pin again, and
            # uses its existing direct-file path if still absent. No pointer,
            # host registration, stack, bucket or stream is mutated here.
            return None

        def read(tensor,destination,stream=None,destination2=None):
            caller=sys._getframe(1)
            if self.active_group is None or caller.f_code!=base.gather_code or not reviewed.line('mm.cast_to_gathered->read_tensor_file_slice_into',caller):
                return old_read(tensor,destination,stream=stream,destination2=destination2)
            self.owner_check()
            group=self.prov['groups'][self.active_group]
            matches=[s for s in group.specs
                     if self.diffusion.blocks[group.block].get_submodule(s.name).weight is tensor]
            if not matches:
                return old_read(tensor,destination,stream=stream,destination2=destination2)
            need(len(matches)==1,'ambiguous source identity')
            spec=matches[0]
            module=self.diffusion.blocks[group.block].get_submodule(spec.name)
            info,st=self.prov['table'][(group.block,spec.name)]
            need(tensor.untyped_storage() is st and getattr(st,'_comfy_tensor_file_slice',None) is info
                 and info.file_ref is self.prov['file_ref'] and spec.name not in self.seen
                 and getattr(module,'_prefetch',None) is not None
                 and not module._prefetch['resident'],'foreign or duplicate file source generation')
            self.seen.add(spec.name)
            denied = spec.name in self.denied
            if denied:
                need(destination is None and type(destination2) is torch.Tensor and destination2.is_cuda and destination2.dtype==torch.bfloat16 and destination2.is_contiguous() and tuple(destination2.shape)==spec.shape and destination2.nbytes==spec.size and module.__dict__.get('_pins',{}).get('weights-fast',{}).get('pin') is None,'denied pin changed native direct-file branch')
                need(stream is None or torch.cuda.current_stream(destination2.device)==stream,'native direct transfer stream changed')
            # Observe the stock operation; do not modify CPU pins, device
            # destinations, file handles, streams or native return semantics.
            staged=denied and self.ring is not None and self.ring.active is not None and spec in self.ring.groups[group.block].specs
            if staged:
                need(stream is not None and stream.device==destination2.device and torch.cuda.current_stream(destination2.device)==stream and not torch.cuda.is_current_stream_capturing(),'owned native stream contract')
                self.ring.transfer(spec,destination2,stream)
                self.native_counts['staged_direct_calls']+=1
                self.native_counts['staged_direct_bytes']+=spec.size
                self.current['direct_reads']+=1
                self.current['copied_bytes']+=spec.size
                result=True
            else:
                result=old_read(tensor,destination,stream=stream,destination2=destination2)
            if denied:
                need(result is True,'denied pin failed exact native file transfer')
                self.denied_reads.add(spec.name)
                self.native_counts['denied_direct_calls']+=1
                self.native_counts['denied_direct_bytes']+=spec.size
                self.current['denied_direct_calls']+=1
            if staged:
                return result
            if result is True:
                key='dual_calls' if destination is not None and destination2 is not None else ('host_calls' if destination is not None and destination.device.type=='cpu' else 'direct_calls')
                self.native_counts[key]+=1
                self.native_counts['file_calls']+=1
                self.native_counts['file_bytes']+=spec.size
                self.current['native_reads']+=1
            else:
                self.native_counts['fallback_calls']+=1
            return result

        for mod,name,old,new in ((pf,'pin_modules',old_pin,pin),
                                  (mem,'read_tensor_file_slice_into',old_read,read),
                                  (pm,'pin_memory',old_allocate,allocate_pin)):
            need(getattr(mod,name) is old,'native binding changed before installation')
            bindings.append((mod,name,old,new))
            setattr(mod,name,new)


class NoiraDEVILH3GroupReadAheadV105:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'model':('MODEL',),'enabled':('BOOLEAN',{'default':False}),
                            'run_id':('STRING',{'default':'native_001'})}}

    RETURN_TYPES = ('MODEL',)
    FUNCTION = 'patch'
    CATEGORY = 'NoiraDEVILNodes/H3'

    def patch(self,model,enabled,run_id):
        if not enabled:
            return (model,)
        need(re.fullmatch(r'[A-Za-z0-9_-]{1,80}',run_id) is not None,'unique simple run ID')
        diffusion=model.model.diffusion_model
        need(diffusion in PROVENANCE,'V105 stock-provenance loader required')
        directory=Path(folder_paths.get_output_directory())/('NoiraDEVIL_H3_GROUP_V105_'+run_id)
        need(not directory.exists(),'preserve previous native output')
        v75=model.get_wrappers(pe.WrappersMP.OUTER_SAMPLE,'noiradevil_h3_adaln_pin_retirement_v75')
        need(len(v75)==1 and hasattr(v75[0],'__self__'),'one V75 retirement wrapper required')
        owner=v75[0].__self__
        source=Path(v75[0].__func__.__code__.co_filename).resolve()
        need(source==Path(__file__).parent.parent.joinpath('NoiraDEVIL_H3_AdaLNPinRetirement_V75','__init__.py').resolve() and hashlib.sha256(source.read_bytes()).hexdigest()=='d5797165c4bb53d5bdbb3ff7eb9e24d3a82e06250b61e0f2f7136367a65d6311' and owner.base is model.model and owner.diffusion is diffusion and owner.mode=='release','protected V75 source and owner required')
        session=Session(diffusion,directory,owner)
        result=model.clone()
        result.add_wrapper_with_key(pe.WrappersMP.OUTER_SAMPLE,KEY,session.outer)
        result.add_wrapper_with_key(pe.WrappersMP.APPLY_MODEL,KEY,session.apply)
        _banner.attach(result)
        return (result,)


NODE_CLASS_MAPPINGS = {'NoiraDEVILH3GroupReadAheadLoaderV105':NoiraDEVILH3GroupReadAheadLoaderV105,
                       'NoiraDEVILH3GroupReadAheadV105':NoiraDEVILH3GroupReadAheadV105}
NODE_DISPLAY_NAME_MAPPINGS = {'NoiraDEVILH3GroupReadAheadLoaderV105':'NoiraDEVIL H3 V105 | Stock BF16 Loader + Provenance',
                              'NoiraDEVILH3GroupReadAheadV105':'NoiraDEVIL H3 V105 | Adaptive Raw Direct-Only Read Ahead (experimental)'}
