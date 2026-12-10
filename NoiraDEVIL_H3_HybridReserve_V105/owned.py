"""Dedicated registered host storage, explicit lifetime and quarantine."""
import ctypes as C
from ctypes import wintypes as W
import mmap,sys,threading,time
import torch

OWNED_QUARANTINE=[]
def need(ok,msg):
    if not ok:raise RuntimeError(msg)

class WindowsOwnedHost:
    def __init__(self,capacity):
        need(sys.platform=='win32' and capacity>0 and capacity%4096==0 and capacity<=768*1024**2,'owned allocation geometry')
        self.owner=threading.get_ident();self.bytes=capacity;self.ptr=None;self.registered=False;self.tensor=None;self.buffer=None;self.closed=False
        self.k=C.WinDLL('kernel32',use_last_error=True)
        self.k.VirtualAlloc.argtypes=[C.c_void_p,C.c_size_t,W.DWORD,W.DWORD];self.k.VirtualAlloc.restype=C.c_void_p
        self.k.VirtualFree.argtypes=[C.c_void_p,C.c_size_t,W.DWORD];self.k.VirtualFree.restype=W.BOOL
        self.cuda=torch.cuda.cudart()
        need(not torch.cuda.is_current_stream_capturing(),'host registration during capture')
        self.ptr=self.k.VirtualAlloc(None,capacity,0x3000,0x04)
        if not self.ptr:raise C.WinError(C.get_last_error())
        try:
            need(self.ptr%65536==0,'VirtualAlloc alignment')
            try:status=self.cuda.cudaHostRegister(self.ptr,capacity,1)
            except BaseException:
                # Registration status unknown; never free possibly registered bytes.
                OWNED_QUARANTINE.append(self);raise
            need(int(status)==0,'dedicated cudaHostRegister failed: '+str(status))
            self.registered=True
            self.buffer=(C.c_ubyte*capacity).from_address(self.ptr)
            self.tensor=torch.frombuffer(self.buffer,dtype=torch.uint8,count=capacity)
            need(self.tensor.data_ptr()==self.ptr and self.tensor.numel()==capacity and self.tensor.is_pinned() and self.tensor.is_contiguous(),'registered tensor contract')
        except BaseException:
            if not any(x is self for x in OWNED_QUARANTINE):
                self.release()
            raise

    def release(self):
        need(threading.get_ident()==self.owner and not self.closed and self.ptr is not None,'foreign or closed owned allocation')
        # Ring.close has cleared all Slot objects and drained its worker and
        # touched CUDA streams. Our tensor must be the only Python owner now.
        if self.tensor is not None and sys.getrefcount(self.tensor)!=2:
            OWNED_QUARANTINE.append(self);raise RuntimeError('escaped owned tensor reference; quarantined')
        self.tensor=None;self.buffer=None
        if self.registered:
            try:
                status=self.cuda.cudaHostUnregister(self.ptr)
                need(int(status)==0,'dedicated cudaHostUnregister failed: '+str(status))
            except BaseException:
                OWNED_QUARANTINE.append(self);raise
            self.registered=False
        if not self.k.VirtualFree(self.ptr,0,0x8000):
            OWNED_QUARANTINE.append(self);raise C.WinError(C.get_last_error())
        self.ptr=None;self.closed=True
        return self.bytes

class LinuxOwnedHost:
    def __init__(self,capacity):
        need(sys.platform=='linux' and capacity>0 and capacity%4096==0 and capacity<=768*1024**2,'owned allocation geometry')
        self.owner=threading.get_ident();self.bytes=capacity;self.ptr=None;self.registered=False;self.tensor=None;self.buffer=None;self.closed=False
        self.cuda=torch.cuda.cudart()
        need(not torch.cuda.is_current_stream_capturing(),'host registration during capture')
        # mmap only guarantees page alignment; map 64 KiB extra and use the
        # first 64 KiB boundary, the alignment VirtualAlloc provides.
        self.map=mmap.mmap(-1,capacity+65536,flags=mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS,prot=mmap.PROT_READ|mmap.PROT_WRITE)
        whole=(C.c_ubyte*(capacity+65536)).from_buffer(self.map)
        skip=(-C.addressof(whole))%65536
        self.ptr=C.addressof(whole)+skip
        del whole
        try:
            self.buffer=(C.c_ubyte*capacity).from_buffer(self.map,skip)
            need(C.addressof(self.buffer)==self.ptr and self.ptr%65536==0,'mmap alignment')
            try:status=self.cuda.cudaHostRegister(self.ptr,capacity,1)
            except BaseException:
                # Registration status unknown; never free possibly registered bytes.
                OWNED_QUARANTINE.append(self);raise
            need(int(status)==0,'dedicated cudaHostRegister failed: '+str(status))
            self.registered=True
            self.tensor=torch.frombuffer(self.buffer,dtype=torch.uint8,count=capacity)
            need(self.tensor.data_ptr()==self.ptr and self.tensor.numel()==capacity and self.tensor.is_pinned() and self.tensor.is_contiguous(),'registered tensor contract')
        except BaseException:
            if not any(x is self for x in OWNED_QUARANTINE):
                self.release()
            raise

    def release(self):
        need(threading.get_ident()==self.owner and not self.closed and self.ptr is not None,'foreign or closed owned allocation')
        # Ring.close has cleared all Slot objects and drained its worker and
        # touched CUDA streams. Our tensor must be the only Python owner now.
        if self.tensor is not None and sys.getrefcount(self.tensor)!=2:
            OWNED_QUARANTINE.append(self);raise RuntimeError('escaped owned tensor reference; quarantined')
        self.tensor=None;self.buffer=None
        if self.registered:
            try:
                status=self.cuda.cudaHostUnregister(self.ptr)
                need(int(status)==0,'dedicated cudaHostUnregister failed: '+str(status))
            except BaseException:
                OWNED_QUARANTINE.append(self);raise
            self.registered=False
        # close() raises BufferError while any view of the mapping survives.
        try:self.map.close()
        except BaseException:
            OWNED_QUARANTINE.append(self);raise
        self.ptr=None;self.closed=True
        return self.bytes

OwnedHost=WindowsOwnedHost if sys.platform=='win32' else LinuxOwnedHost

def release(ring, allocation, available):
    need(not ring.closed and ring.active is None and not ring.poisoned and not allocation.closed,'unsafe pressure retirement state')
    t=time.perf_counter();ram_before=available()
    try:
        ring.close()
        need(ring.closed and not ring.slots and ring.active is None,'staging ring did not safely close')
        size=allocation.release()
        need(allocation.closed and not allocation.registered and allocation.ptr is None,'owned release incomplete')
    except BaseException:
        if not allocation.closed and not any(x is allocation for x in OWNED_QUARANTINE):OWNED_QUARANTINE.append(allocation)
        raise
    return dict(released_registered_bytes=size,ram_before=ram_before,ram_after=available(),seconds=time.perf_counter()-t,
                note='cudaHostUnregister and host free completed; physical available RAM is measured independently.')
