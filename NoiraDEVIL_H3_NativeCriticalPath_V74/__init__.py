"""Opt-in native H3 critical-path witness. Does not replace arithmetic or leases.

One selected APPLY_MODEL call only. Existing V4/H3-Optimizations source is
unchanged. All wrapped calls execute the original exactly once. Native
transfer completion is not inferred from Python return timestamps.
"""
import functools
import hashlib
import inspect
import json
import logging
from pathlib import Path
import re
import sys
import threading
import time
import types

import torch
import torch.nn.functional as F
import comfy.model_prefetch as pf
import comfy.model_management as mm
import comfy.memory_management as mem
import comfy.pinned_memory as pm
import comfy.ops as ops
import comfy.ldm.minimax.model as h3
import comfy.model_patcher as mp
import comfy.model_base as mb
import comfy.patcher_extension as pe
import folder_paths
from .. import NoiraDEVIL_reviewed as reviewed

LOG = logging.getLogger('NoiraDEVIL.H3.NativeCriticalPath.V74')
LOCK = threading.Lock()
KEY = 'noiradevil_h3_native_critical_path_v74'
EXPECTED = {
    h3: '16a9e6ed7a55e03492cdaef7c83eec395ac02b3fb9a64182565e0d036e570c1e',
    pf: '9926ed6bb5af187ddefa7cc5532305571425d1e347949fa878c6b99fe9cad825',
    ops: '88a815fbacb03adff5cafeeb8b6c92d68a81b1b281e0c7dd1764d9b0751be3a2',
    mm: '3ba44ecd998b2aff06b45acd9591b29c9f15f12d8f1dbed55ffba423578b5ba6',
    mem: '7849836992b1bb77e127567a2577bdfd9321e83ead14b53c8db0bf42323ee406',
    pm: '9a8059fb1f1ecdcb2e2a457875179da6e8c11a346dde092215c520b99c0c8277',
    mp: '4e8a7261150aef9d4a091bd5bedfd3cae55e4e6087c23b7803f79283462f3b5d',
    mb: 'cf1fdb9e7daca838bcb807e0e3b00915cb98fc6503e9a12643677c596cf6bee5',
    pe: '382cbc42957b8523bea1196be04b1d97491c3b5a8da60b3e8fa894c2222f5de6',
}
# Also reviewed: ComfyUI 891844365 (Preserve active dynamic models during nested loads).
# It moves the end-of-prompt reset of dynamic_pins['active'] from reset_cast_buffers
# to execution.py and keeps active models loaded during nested loads; the pin state
# seen while sampling is unchanged.
ALSO_REVIEWED = {mm: frozenset({'83fb6d0ffc9ba82e2b7a7b362913e4a4b33ca6cd64885172270b25d739e905dc'})}
H3_MEMORY = {
    'h3_optimizations.memory.forward': '74e4766d1694d0e5d41e3e1002d032921abcdbe8397dc972dd82b6ae820974b2',
    'h3_optimizations.memory.linear': '6467163a5ea7ce269f152a7fdeaa26f7711be80b1cb4feed7727dfdc0ff4a4ba',
    'h3_optimizations.memory.chunks': 'ace55d248ffaff180b0063322e1290001b35da148084c637496d340232447009',
}
V4_FILES = {
    '__init__.py': '5c69541d7fc2ba3924c165ba938f4e220762995913dcd73191b25abbba31249a',
    'cache_core.py': '0f438117ff8e19ea599bd1da11d25ba725b6c17fb55701d776e5cee953f7255b',
    'adaln_cache.py': 'ebc619eb113feb1634f838e0cf5d9ccf0e92356548e466a8839200b7e845731b',
    'adaln_core.py': 'bdb49816478dd036aaa1d754ca4db9f3a65549f3fb78d64676148562811a625c',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def codes(code):
    yield code
    for item in code.co_consts:
        if isinstance(item, types.CodeType):
            yield from codes(item)


def checked_code(fn, module, signature=None):
    if not isinstance(fn, types.FunctionType) or fn.__globals__ is not vars(module):
        raise RuntimeError('unexpected callable owner')
    if signature is not None and tuple(inspect.signature(fn, follow_wrapped=False).parameters) != signature:
        raise RuntimeError('signature mismatch: ' + fn.__qualname__)
    compiled = compile(Path(module.__file__).read_bytes(), fn.__code__.co_filename, 'exec', dont_inherit=True, optimize=sys.flags.optimize)
    if not any(fn.__code__ == c for c in codes(compiled)):
        raise RuntimeError('live code differs from reviewed source: ' + fn.__qualname__)
    return fn.__code__


def metadata(t):
    if t is None:
        return None
    if not isinstance(t, torch.Tensor):
        raise RuntimeError('unexpected operand')
    return dict(shape=list(t.shape), stride=list(t.stride()), dtype=str(t.dtype), device=str(t.device), offset=t.storage_offset())


class Audit:
    def __init__(self, blocks, directory, trace):
        self.blocks = tuple(blocks)
        self.directory = directory
        self.trace = trace
        self.owner = threading.get_ident()
        self.tid = threading.get_native_id()
        self.active_block = None
        self.group = None
        self.block_order = []
        self.rows = []
        self.bindings = []
        self.handles = []
        self.modules = {id(m): (i, n) for i, block in enumerate(blocks) for n, m in block.named_modules()}
        self.verified = {}
        self.failed = False

    def preflight(self):
        expected = dict(EXPECTED)
        for name, digest in H3_MEMORY.items():
            module = sys.modules.get(name)
            if module is None:
                raise RuntimeError('H3 memory module not loaded: ' + name)
            expected[module] = digest
        for module, digest in expected.items():
            live = sha(module.__file__)
            # ComfyUI files: the reviewed functions must match (an update elsewhere in the file is fine)
            if module in EXPECTED and not reviewed.module_ok(module):
                raise RuntimeError('reviewed functions changed: ' + module.__name__ + ' ' + ', '.join(reviewed.changed(reviewed.module_rel(module))[:4]))
            if module not in EXPECTED and live != digest:
                raise RuntimeError('source changed: ' + module.__name__)
            self.verified[module.__name__] = live
        v4_dir = Path(__file__).resolve().parent.parent/'NoiraDEVIL_H3_HyperDriveV4'
        for name, digest in V4_FILES.items():
            if sha(v4_dir/name) != digest:
                raise RuntimeError('protected V4 source changed: ' + name)
            self.verified['V4/'+name] = digest
        compiled_v4 = compile((v4_dir/'__init__.py').read_bytes(), str(v4_dir/'__init__.py'), 'exec', dont_inherit=True, optimize=sys.flags.optimize)
        groups = [c for c in codes(compiled_v4) if c.co_qualname == 'Session.diffusion.<locals>.scoped.<locals>.run_group']
        if len(groups) != 1:
            raise RuntimeError('reviewed V4 group not found')
        self.v4_group_code = groups[0]
        forward = sys.modules['h3_optimizations.memory.forward']
        linear = sys.modules['h3_optimizations.memory.linear']
        self.linear_callers = {
            checked_code(linear.AcquiredLinear.linear, linear, ('self', 'x')): (43, 'held_fc1'),
            checked_code(linear.HeldMLP.fc2_swiglu, linear, ('self', 'expanded', 'native')): (153, 'held_fc2'),
        }
        self.gather_code = checked_code(mm.cast_to_gathered, mm, ('tensors', 'r', 'non_blocking', 'stream', 'r2'))
        self.pin_code = checked_code(pf.pin_modules, pf, ('comfy_modules', 'device', 'dtype'))
        self.pop_code = checked_code(pf.prefetch_queue_pop, pf, ('queue', 'device', 'module', 'dtype', 'core', 'enable_graph', 'generator', 'malloc_scope'))
        checked_code(ops.cast_modules_with_vbar, ops, ('comfy_modules', 'dtype', 'device', 'bias_dtype', 'non_blocking', 'return_faulted'))
        checked_code(mem.read_tensor_file_slice_into, mem, ('tensor', 'destination', 'stream', 'destination2'))
        checked_code(pm._steal_pin, pm, ('module', 'stack', 'buckets', 'size', 'priority', 'subset'))
        if F.linear is not torch._C._nn.linear:
            raise RuntimeError('foreign functional linear binding')
        for i, block in enumerate(self.blocks):
            if type(block) is not h3.DiTBlock:
                raise RuntimeError('foreign block type')
            fn = block.forward
            if not getattr(fn, '_h3_optimizations_memory', False) or getattr(fn, '_h3_optimizations_memory_layer', None) != i:
                raise RuntimeError('actual held-weight block forward not installed')
            sig = getattr(fn, '_h3_optimizations_memory_signature', ())
            if len(sig) != 5 or sig[0] not in ('mlp_chunked_native', 'mlp_chunked_bf16') or sig[1] != 4096 or not sig[4]:
                raise RuntimeError('production held-weight configuration required')
            checked_code(fn, forward, ('x', 't_emb', 'mod_segments', 'rope_freqs', 'transformer_options', 'attention'))

    def row(self, role, **data):
        if threading.get_ident() != self.owner or len(self.rows) >= 20000:
            self.failed = True
            raise RuntimeError('cross-thread or capacity violation')
        r = dict(seq=len(self.rows)+1, role=role, block=self.active_block, prefetch_block=self.group, native_tid=self.tid, host_ns=time.perf_counter_ns(), **data)
        r['marker'] = f"NoiraDEVIL_V74::{r['seq']}::{role}"
        self.rows.append(r)
        return r

    def invoke(self, r, fn, *args, **kwargs):
        start = time.perf_counter_ns()
        try:
            if self.trace:
                with torch.profiler.record_function(r['marker']):
                    result = fn(*args, **kwargs)
            else:
                result = fn(*args, **kwargs)
            r['returned'] = True
            return result
        except BaseException as e:
            self.failed = True
            r['error'] = type(e).__name__
            raise
        finally:
            r['cpu_ns'] = time.perf_counter_ns()-start

    def replace(self, module, name, factory):
        old = getattr(module, name)
        new = factory(old)
        self.bindings.append((module, name, old, new))
        setattr(module, name, new)

    def install(self):
        def pre(block, args):
            if self.active_block is not None or threading.get_ident() != self.owner:
                raise RuntimeError('nested or foreign block invocation')
            i = self.modules[id(block)][0]
            self.active_block = i
            self.block_order.append(i)
            self.row('block_enter', x=metadata(args[0]))

        def post(block, args, output):
            i = self.modules[id(block)][0]
            if i != self.active_block:
                raise RuntimeError('unmatched block completion')
            self.row('block_exit', output=metadata(output))
            self.active_block = None

        for block in self.blocks:
            self.handles.append(block.register_forward_pre_hook(pre))
            self.handles.append(block.register_forward_hook(post))

        def linear(old):
            @functools.wraps(old)
            def wrap(*args, **kwargs):
                caller = sys._getframe(1)
                match = self.linear_callers.get(caller.f_code)
                if self.active_block is None or match is None:
                    return old(*args, **kwargs)
                line, role = match
                if caller.f_lineno != line:
                    raise RuntimeError('unexpected held MLP caller line')
                held = caller.f_locals['self']
                block = self.blocks[self.active_block]
                if role == 'held_fc1' and held.module is not block.mlp.fc1:
                    # AcquiredLinear is also used by other projections.
                    return old(*args, **kwargs)
                if len(args) != 3 or kwargs:
                    raise RuntimeError('held GEMM argument contract changed')
                x, weight, bias = args
                if role == 'held_fc2' and (held.mlp is not block.mlp or held.fc2_weight.weight is not weight):
                    raise RuntimeError('unexpected held fc2 owner')
                if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.device.type != 'cuda' or x.device != weight.device or bias is not None:
                    raise RuntimeError('production BF16 biasless GEMM contract mismatch')
                r = self.row(role, input=metadata(x), weight=metadata(weight), stream=int(torch.cuda.current_stream(x.device).cuda_stream))
                return self.invoke(r, old, *args, **kwargs)
            return wrap

        def pin(old):
            @functools.wraps(old)
            def wrap(comfy_modules, device, dtype=None):
                ids = [self.modules.get(id(m)) for m in comfy_modules]
                if not any(x is not None for x in ids):
                    return old(comfy_modules, device, dtype)
                if any(x is None for x in ids) or len({x[0] for x in ids}) != 1 or self.group is not None or sys._getframe(1).f_code != self.pop_code or not reviewed.line('pf.prefetch_queue_pop->pin_modules', sys._getframe(1)):
                    raise RuntimeError('unexpected prefetch group/caller')
                caller = sys._getframe(2)
                if caller.f_code != self.v4_group_code or caller.f_lineno != 123:
                    raise RuntimeError('actual V4 run_group caller not reached')
                self.group = ids[0][0]
                try:
                    r = self.row('pin_group', modules=[x[1] for x in ids])
                    out = self.invoke(r, old, comfy_modules, device, dtype)
                    r['fully_faulted'] = bool(out[1])
                    r['offload_stream_ptr'] = None if out[0] is None else int(out[0].cuda_stream)
                    return out
                finally:
                    self.group = None
            return wrap

        def cast(old):
            @functools.wraps(old)
            def wrap(comfy_modules, dtype, device, bias_dtype, non_blocking, return_faulted=False):
                if self.group is None:
                    return old(comfy_modules, dtype, device, bias_dtype, non_blocking, return_faulted)
                caller = sys._getframe(1)
                if caller.f_code != self.pin_code or not reviewed.line('pf.pin_modules->cast_modules_with_vbar', caller):
                    raise RuntimeError('unexpected cast caller')
                r = self.row('cast_group', module_count=len(comfy_modules))
                out = self.invoke(r, old, comfy_modules, dtype, device, bias_dtype, non_blocking, return_faulted)
                r['states'] = [dict(module=self.modules[id(m)][1], resident=bool(m._prefetch['resident']), has_signature=m._prefetch['signature'] is not None, weight=metadata(m.weight)) for m in comfy_modules]
                return out
            return wrap

        def file_slice(old):
            @functools.wraps(old)
            def wrap(tensor, destination, stream=None, destination2=None):
                caller = sys._getframe(1)
                if self.group is None or caller.f_code != self.gather_code or not reviewed.line('mm.cast_to_gathered->read_tensor_file_slice_into', caller):
                    return old(tensor, destination, stream=stream, destination2=destination2)
                info = getattr(tensor.untyped_storage(), '_comfy_tensor_file_slice', None)
                r = self.row('file_slice', source=metadata(tensor), destination=metadata(destination), destination2=metadata(destination2), file_bytes=None if info is None else int(info.size), file_offset=None if info is None else int(info.offset), stream_ptr=None if stream is None else int(stream.cuda_stream))
                out = self.invoke(r, old, tensor, destination, stream=stream, destination2=destination2)
                r['handled'] = bool(out)
                return out
            return wrap

        def steal(old):
            @functools.wraps(old)
            def wrap(module, stack, buckets, size, priority, subset):
                if self.group is None:
                    return old(module, stack, buckets, size, priority, subset)
                r = self.row('pin_steal', bytes=int(size), subset=subset)
                out = self.invoke(r, old, module, stack, buckets, size, priority, subset)
                r['stolen'] = bool(out)
                return out
            return wrap

        self.replace(F, 'linear', linear)
        self.replace(pf, 'pin_modules', pin)
        self.replace(ops, 'cast_modules_with_vbar', cast)
        self.replace(mem, 'read_tensor_file_slice_into', file_slice)
        self.replace(pm, '_steal_pin', steal)

    def restore(self):
        conflicts = []
        for module, name, old, new in reversed(self.bindings):
            if getattr(module, name) is new:
                setattr(module, name, old)
            else:
                conflicts.append(name)
        for handle in reversed(self.handles):
            try:
                handle.remove()
            except BaseException as e:
                conflicts.append('hook removal: '+type(e).__name__)
        self.bindings.clear()
        self.handles.clear()
        if conflicts:
            raise RuntimeError('foreign binding mutation during audit: ' + str(conflicts))

    def report(self, elapsed, success):
        return dict(success=success, instrumented_wall_s=elapsed, block_order=self.block_order, verified=self.verified, rows=self.rows, note='Host call times and stream pointers are not GPU duration, CUPTI stream IDs, or proof of transfer completion.')


class Session:
    def __init__(self, diffusion, directory, selected, trace):
        self.diffusion = diffusion
        self.directory = directory
        self.selected = selected
        self.trace = trace
        self.calls = 0
        self.owner = None

    def outer(self, executor, *args, **kwargs):
        if self.owner is not None:
            raise RuntimeError('concurrent native audit unsupported')
        self.owner = threading.get_ident()
        self.calls = 0
        try:
            result = executor(*args, **kwargs)
            if self.calls < self.selected:
                raise RuntimeError('selected APPLY_MODEL not reached')
            return result
        finally:
            self.owner = None

    def apply(self, executor, *args, **kwargs):
        if self.owner != threading.get_ident():
            raise RuntimeError('audit outside owning sampler')
        self.calls += 1
        if self.calls != self.selected:
            return executor(*args, **kwargs)
        if executor.class_obj.diffusion_model is not self.diffusion or not LOCK.acquire(blocking=False):
            raise RuntimeError('model identity or exclusive audit mismatch')
        audit = None
        prof = None
        prof_started = False
        created = False
        success = False
        started = time.perf_counter()
        try:
            audit = Audit(self.diffusion.blocks, self.directory, self.trace)
            self.directory.mkdir(exist_ok=False)
            created = True
            audit.preflight()
            if pf.malloc_graph_recording():
                raise RuntimeError('allocation graph capture is incompatible with scoped audit')
            torch.cuda.synchronize()
            if self.trace:
                prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=False, profile_memory=False, with_stack=False)
                prof.start()
                prof_started = True
            started = time.perf_counter()
            audit.install()
            result = executor(*args, **kwargs)
            torch.cuda.synchronize()
            if audit.failed or audit.active_block is not None or audit.group is not None or audit.block_order != list(range(50)):
                raise RuntimeError('expected complete ordered 50-block native FULL pass')
            for role in ('held_fc1', 'held_fc2'):
                if {r['block'] for r in audit.rows if r['role'] == role} != set(range(50)):
                    raise RuntimeError('missing actual held GEMM block coverage: '+role)
            success = True
            return result
        finally:
            elapsed = time.perf_counter()-started
            primary = sys.exc_info()[1]
            errors = []
            try:
                if audit is not None:
                    audit.restore()
            except BaseException as e:
                errors.append(e)
            if prof_started:
                try:
                    prof.stop()
                    if success:
                        prof.export_chrome_trace(str(self.directory/'selected_apply_trace.json'))
                except BaseException as e:
                    errors.append(e)
            try:
                if created:
                    with (self.directory/'native_calls.json').open('x', encoding='utf-8') as f:
                        json.dump(audit.report(elapsed, success and not errors), f, indent=2)
            except BaseException as e:
                errors.append(e)
            LOCK.release()
            if errors:
                LOG.error('V74 audit cleanup errors: %s', errors)
                if primary is None:
                    raise errors[0]


class NoiraDEVILH3NativeCriticalPathV74:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'model': ('MODEL',), 'enabled': ('BOOLEAN', {'default': False}), 'trace': ('BOOLEAN', {'default': False}), 'selected_apply': ('INT', {'default': 2, 'min': 1, 'max': 5}), 'run_id': ('STRING', {'default': 'native_witness_001'})}}

    RETURN_TYPES = ('MODEL',)
    FUNCTION = 'patch'
    CATEGORY = 'NoiraDEVIL/H3/Diagnostics'

    def patch(self, model, enabled, trace, selected_apply, run_id):
        if not enabled:
            return (model,)
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', run_id):
            raise ValueError('unique simple run ID required')
        diffusion = model.model.diffusion_model
        if type(diffusion) is not h3.MiniMaxH3Model or len(diffusion.blocks) != 50:
            raise RuntimeError('native 50-block H3 required')
        directory = Path(folder_paths.get_output_directory())/('NoiraDEVIL_H3_NATIVE_V74_'+run_id)
        if directory.exists():
            raise RuntimeError('preserve previous native audit output')
        session = Session(diffusion, directory, selected_apply, trace)
        clone = model.clone()
        clone.add_wrapper_with_key(pe.WrappersMP.OUTER_SAMPLE, KEY, session.outer)
        clone.add_wrapper_with_key(pe.WrappersMP.APPLY_MODEL, KEY, session.apply)
        return (clone,)


NODE_CLASS_MAPPINGS = {'NoiraDEVILH3NativeCriticalPathV74': NoiraDEVILH3NativeCriticalPathV74}
NODE_DISPLAY_NAME_MAPPINGS = {'NoiraDEVILH3NativeCriticalPathV74': 'NoiraDEVIL H3 | Native Critical Path V74 (audit only)'}
