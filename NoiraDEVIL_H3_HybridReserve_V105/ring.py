"""Owned host-only block-group read ahead. No AIMDO or model mutations.

The producer only reads a locked, immutable checkpoint into registered host
storage. The owner submits copies to caller-owned native destinations and
holds each generation until its CUDA events complete. Never use a future as
a device-completion witness.
"""
import ctypes as C
from ctypes import wintypes as W
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import threading
import time

import torch

SECTOR = 4096
ALIGN = 65536
CHUNK = 64 * 1024**2
CHECKPOINT_BYTES = 66280487368
HEADER_SHA = 'dab9c152ce00a530290a4fff74eb7272bdd88e5925a472a13b5fa8609995faa2'
SHAPES = {
    'attn.qkv_proj': (21504, 5376),
    'attn.out_proj': (5376, 7168),
    'mlp.fc1': (28672, 5376),
    'mlp.fc2': (5376, 14336),
}
HOST_LIMIT = 768 * 1024**2
QUARANTINE = []


def need(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def identity(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


@dataclass(frozen=True)
class Spec:
    block: int
    name: str
    shape: tuple
    offset: int
    size: int


@dataclass(frozen=True)
class Group:
    block: int
    specs: tuple
    start: int
    stop: int

    @property
    def size(self):
        return self.stop - self.start


def plan(path):
    path = Path(path).resolve()
    need(path.stat().st_size == CHECKPOINT_BYTES, 'original checkpoint size')
    with path.open('rb') as f:
        p = f.read(8)
        need(len(p) == 8, 'checkpoint prefix')
        n = struct.unpack('<Q', p)[0]
        need(0 < n < 1024**2, 'checkpoint header bound')
        raw = f.read(n)
    need(len(raw) == n, 'truncated checkpoint header')
    h = json.loads(raw)
    need(hashlib.sha256(json.dumps(h, sort_keys=True).encode()).hexdigest() == HEADER_SHA,
         'original checkpoint header hash')
    groups = []
    for i in range(50):
        specs = []
        for name, shape in SHAPES.items():
            e = h[f'blocks.{i}.{name}.weight']
            lo, hi = e['data_offsets']
            need(e['dtype'] == 'BF16' and tuple(e['shape']) == shape and
                 0 <= lo < hi <= CHECKPOINT_BYTES - 8 - n and
                 hi - lo == 2*math.prod(shape), 'checkpoint projection geometry')
            specs.append(Spec(i, name, shape, lo+8+n, hi-lo))
        ordered = tuple(sorted(specs, key=lambda x:x.offset))
        need(all(0 <= b.offset-a.offset-a.size <= SECTOR
                 for a,b in zip(ordered, ordered[1:])), 'group no longer nearly contiguous')
        lo = ordered[0].offset // SECTOR * SECTOR
        hi = (ordered[-1].offset + ordered[-1].size + SECTOR-1)//SECTOR*SECTOR
        need(0 <= lo < hi <= CHECKPOINT_BYTES, 'aligned read range')
        groups.append(Group(i, ordered, lo, hi))
    # Safetensors keys are lexicographically ordered (1, 10, ..., 2).
    # Native execution order need not match physical file order.
    by_offset = sorted(groups,key=lambda g:g.start)
    need(all(a.stop <= b.start for a,b in zip(by_offset,by_offset[1:])), 'overlapping groups')
    return tuple(groups)


def staging_groups(groups):
    """Only the contiguous two MLP projections; provenance still covers all 200."""
    result=[]
    for group in groups:
        specs=tuple(s for s in group.specs if s.name in ('mlp.fc1','mlp.fc2'))
        need(len(specs)==2 and {s.name for s in specs}=={'mlp.fc1','mlp.fc2'},'MLP inventory')
        need(specs[0].offset+specs[0].size==specs[1].offset,'MLP ranges not adjacent')
        lo=specs[0].offset//SECTOR*SECTOR
        hi=(specs[-1].offset+specs[-1].size+SECTOR-1)//SECTOR*SECTOR
        need(group.start<=lo<hi<=group.stop and hi-lo+ALIGN<=HOST_LIMIT,'MLP staging bounds')
        result.append(Group(group.block,specs,lo,hi))
    need(len(result)==50,'MLP staging coverage')
    return tuple(result)


class WindowsLockedFile:
    """One read-only, no-sharing-for-write-or-delete Windows file handle."""
    def __init__(self, path, expected_identity):
        need(os.name == 'nt', 'reviewed Windows reader required')
        self.path = Path(path).resolve()
        self.expected_identity = expected_identity
        need(identity(self.path) == expected_identity, 'checkpoint generation changed')
        self.k = C.WinDLL('kernel32', use_last_error=True)
        self.k.CreateFileW.argtypes = [W.LPCWSTR,W.DWORD,W.DWORD,W.LPVOID,W.DWORD,W.DWORD,W.HANDLE]
        self.k.CreateFileW.restype = W.HANDLE
        self.k.SetFilePointerEx.argtypes = [W.HANDLE,C.c_longlong,C.POINTER(C.c_longlong),W.DWORD]
        self.k.SetFilePointerEx.restype = W.BOOL
        self.k.ReadFile.argtypes = [W.HANDLE,W.LPVOID,W.DWORD,C.POINTER(W.DWORD),W.LPVOID]
        self.k.ReadFile.restype = W.BOOL
        self.k.CloseHandle.argtypes = [W.HANDLE]
        self.k.CloseHandle.restype = W.BOOL
        # GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING,
        # FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN.
        h = self.k.CreateFileW(str(self.path),0x80000000,1,None,3,0x20000000|0x08000000,None)
        if h is None or h == C.c_void_p(-1).value:
            raise C.WinError(C.get_last_error())
        self.handle = h
        try:
            self.check()
        except BaseException:
            self.close()
            raise

    def check(self):
        need(self.handle is not None and identity(self.path) == self.expected_identity,
             'checkpoint generation changed under lock')

    def read(self, group, host):
        need(self.handle is not None and group.start % SECTOR == 0 and group.size % SECTOR == 0 and
             0 <= group.start < group.stop <= self.expected_identity[2], 'invalid locked range')
        need(type(host) is torch.Tensor and host.device.type == 'cpu' and host.dtype == torch.uint8 and
             host.is_contiguous() and host.data_ptr()%ALIGN == 0 and
             host.numel() >= group.size, 'invalid owned pinned buffer')
        t = time.perf_counter()
        if not self.k.SetFilePointerEx(self.handle, group.start, None, 0):
            raise C.WinError(C.get_last_error())
        pos = 0
        while pos < group.size:
            count = min(CHUNK, group.size-pos)
            actual = W.DWORD()
            if not self.k.ReadFile(self.handle, C.c_void_p(host.data_ptr()+pos), count, C.byref(actual), None):
                raise C.WinError(C.get_last_error())
            need(actual.value == count, 'short direct checkpoint read')
            pos += count
        return time.perf_counter()-t

    def close(self):
        h = self.handle
        if h is not None:
            if not self.k.CloseHandle(h):
                raise C.WinError(C.get_last_error())
            self.handle = None


class LinuxLockedFile:
    """One read-only O_DIRECT descriptor.

    Linux cannot deny other writers or unlinks the way a Windows share mode
    does. check() compares both the open descriptor and the path against the
    loaded generation, so a modified or replaced checkpoint is refused.
    """
    def __init__(self, path, expected_identity):
        need(sys.platform == 'linux', 'reviewed Linux reader required')
        self.path = Path(path).resolve()
        self.expected_identity = expected_identity
        need(identity(self.path) == expected_identity, 'checkpoint generation changed')
        self.handle = os.open(self.path, os.O_RDONLY|os.O_DIRECT|os.O_CLOEXEC)
        try:
            self.check()
        except BaseException:
            self.close()
            raise

    def check(self):
        need(self.handle is not None, 'checkpoint generation changed under lock')
        s = os.fstat(self.handle)
        need((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns) == self.expected_identity and
             identity(self.path) == self.expected_identity, 'checkpoint generation changed under lock')

    def read(self, group, host):
        need(self.handle is not None and group.start % SECTOR == 0 and group.size % SECTOR == 0 and
             0 <= group.start < group.stop <= self.expected_identity[2], 'invalid locked range')
        need(type(host) is torch.Tensor and host.device.type == 'cpu' and host.dtype == torch.uint8 and
             host.is_contiguous() and host.data_ptr()%ALIGN == 0 and
             host.numel() >= group.size, 'invalid owned pinned buffer')
        t = time.perf_counter()
        pos = 0
        while pos < group.size:
            count = min(CHUNK, group.size-pos)
            chunk = (C.c_ubyte*count).from_address(host.data_ptr()+pos)
            actual = os.preadv(self.handle, [chunk], group.start+pos)
            need(actual == count, 'short direct checkpoint read')
            pos += count
        return time.perf_counter()-t

    def close(self):
        h = self.handle
        if h is not None:
            os.close(h)
            self.handle = None


LockedFile = WindowsLockedFile if os.name == 'nt' else LinuxLockedFile


def allocate(capacity):
    base = torch.empty(capacity+ALIGN, dtype=torch.uint8, device='cpu', pin_memory=True)
    skip = (-base.data_ptr())%ALIGN
    out = base[skip:skip+capacity]
    need(out.is_pinned() and out.data_ptr()%ALIGN==0,'owned pinned allocation')
    return out


@dataclass
class Slot:
    host: object
    generation: int = 0
    group: object = None
    future: object = None
    events: object = None
    streams: object = None
    copied: object = None
    state: str = 'free'


class Ring:
    """One group slot; worker awaits the prior H2D generation before reading."""
    def __init__(self, reader, groups, capacity, allocator=allocate, event_factory=None, copy_fn=None):
        need(len(groups) > 1 and len({g.block for g in groups}) == len(groups), 'invalid group inventory')
        need(capacity >= max(g.size for g in groups) and capacity+ALIGN <= HOST_LIMIT, 'host budget')
        self.reader = reader
        self.groups = {g.block:g for g in groups}
        self.owner = threading.get_ident()
        self.slots = [Slot(allocator(capacity))]
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='NoiraDEVIL-H3-group-reader')
        self.active = None
        self.next_block = None
        self.closed = False
        self.poisoned = False
        self.event_factory = event_factory or torch.cuda.Event
        self.copy_fn = copy_fn or self._copy
        self.counts = dict(groups_submitted=0, groups_consumed=0, read_bytes=0, copied_bytes=0,
                           copies=0, unused_groups=0, read_s=0., owner_wait_s=0., reuse_wait_s=0.)
        self.records = []

    def _owner(self, allow_poison=False):
        need(threading.get_ident() == self.owner and not self.closed and (allow_poison or not self.poisoned),
             'closed, poisoned or foreign ring')

    def _record(self, kind, slot):
        need(len(self.records) < 20000, 'bounded generation ledger')
        self.records.append(dict(kind=kind, block=slot.group.block, generation=slot.generation,
                                 slot=next(i for i,s in enumerate(self.slots) if s is slot), ns=time.perf_counter_ns()))

    def _finish_read(self, slot):
        begin = time.perf_counter()
        try:
            seconds, reuse_seconds = slot.future.result()
        except BaseException:
            self.poisoned = True
            raise
        self.counts['owner_wait_s'] += time.perf_counter()-begin
        if slot.state == 'pending':
            self.counts['read_s'] += seconds
            self.counts['reuse_wait_s'] += reuse_seconds
            self.counts['read_bytes'] += slot.group.size
            slot.state = 'ready'

    def _free(self, slot, wait):
        if slot.state != 'retired':
            return False
        begin = time.perf_counter()
        for event in slot.events:
            if wait:
                event.synchronize()
            elif not event.query():
                return False
        if wait:
            self.counts['reuse_wait_s'] += time.perf_counter()-begin
        self._record('free',slot)
        slot.group = slot.future = slot.events = slot.streams = slot.copied = None
        slot.state = 'free'
        return True

    def _read_after(self, group, host, events):
        begin = time.perf_counter()
        for event in events:
            event.synchronize()
        waited = time.perf_counter()-begin if events else 0.
        return self.reader.read(group,host),waited

    def submit(self, block):
        self._owner()
        need(block in self.groups, 'unknown group')
        match = [s for s in self.slots if s.group is not None and s.group.block == block and s.state != 'retired']
        need(len(match)<=1, 'duplicate live group')
        if match:
            return match[0]
        slot = self.slots[0]
        need(slot.state in ('free','retired'), 'ring capacity or illegal generation')
        events = tuple(slot.events or ())
        # Retain touched streams until the final drain, including on an
        # injected event failure in the worker. Never overwrite source bytes
        # before the preceding generation's device events complete.
        streams = list(slot.streams or ())
        if slot.state=='retired':
            self._record('handoff',slot)
        slot.generation += 1
        slot.group = self.groups[block]
        slot.events = []
        slot.streams = streams
        slot.copied = set()
        slot.state = 'pending'
        self._record('submit',slot)
        try:
            slot.future = self.pool.submit(self._read_after,slot.group,slot.host,events)
        except BaseException:
            self.poisoned = True
            raise
        self.counts['groups_submitted'] += 1
        return slot

    def begin(self, block, next_block):
        self._owner()
        need(self.active is None, 'nested group')
        s = self.submit(block)
        self._finish_read(s)
        need(s.state == 'ready', 'producer not ready')
        s.state = 'active'
        self.active = (s,s.generation)
        self._record('begin',s)
        if next_block is not None:
            need(next_block == block+1, 'nonsequential lookahead')
        self.next_block=next_block
        return s.group

    @staticmethod
    def _copy(dest, host, stream):
        with torch.cuda.stream(stream):
            dest.view(torch.uint8).reshape(-1).copy_(host, non_blocking=True)

    def transfer(self, spec, dest, stream):
        self._owner()
        need(self.active is not None, 'transfer outside group')
        slot, generation = self.active
        need(slot.state == 'active' and slot.generation == generation and spec in slot.group.specs
             and spec.name not in slot.copied,
             'stale or foreign group generation')
        off = spec.offset-slot.group.start
        need(0 <= off and off+spec.size <= slot.group.size, 'read slice bounds')
        if not any(s is stream for s in slot.streams):
            slot.streams.append(stream)
        try:
            self.copy_fn(dest,slot.host[off:off+spec.size],stream)
            event = self.event_factory()
            event.record(stream)
            slot.events.append(event)
            slot.copied.add(spec.name)
        except BaseException:
            # A failed copy/event can have queued device work. Preserve its
            # source slot and synchronize the actual stream during close.
            self.poisoned = True
            raise
        self.counts['copies'] += 1
        self.counts['copied_bytes'] += spec.size
        self._record('copy:'+spec.name,slot)

    def retire(self):
        self._owner()
        need(self.active is not None, 'no active group')
        slot,generation = self.active
        need(slot.state=='active' and slot.generation==generation, 'stale retire')
        if not slot.events:
            self.counts['unused_groups'] += 1
        self.counts['groups_consumed'] += 1
        self._record('retire',slot)
        slot.state='retired'
        self.active=None
        next_block=self.next_block
        self.next_block=None
        if next_block is not None:
            # Native pin_modules has enqueued all copies and recorded events.
            # The worker waits on those events, not on model compute.
            self.submit(next_block)

    def drain(self):
        self._owner()
        need(self.active is None, 'live group at drain')
        for s in self.slots:
            need(s.state in ('free','retired'), 'unconsumed speculative group')
            # Keep unfinished H2D generations owned until the next acquire
            # or outer close. Do not insert a new host synchronization here.
            self._free(s,False)

    def close(self):
        if self.closed:
            return
        self._owner(allow_poison=True)
        failures = []
        unsafe = False
        try:
            self.pool.shutdown(wait=True)
        except BaseException as e:
            failures.append(e)
            unsafe = True
        for s in self.slots:
            if s.future is not None:
                try:
                    s.future.result()
                except BaseException as e:
                    failures.append(e)
            # Synchronize every touched stream even after a failed event
            # record. No hidden native buffer is owned or released here.
            for stream in s.streams or ():
                try:
                    stream.synchronize()
                except BaseException as e:
                    failures.append(e)
                    unsafe = True
        try:
            self.reader.close()
        except BaseException as e:
            failures.append(e)
        if unsafe:
            self.poisoned = True
            QUARANTINE.append(self)
            raise RuntimeError('group reader cleanup failed; buffers quarantined') from failures[0]
        self.slots.clear()
        self.active=None
        self.closed=True
        if failures:
            raise RuntimeError('group reader cleanup reported failure; streams drained') from failures[0]
