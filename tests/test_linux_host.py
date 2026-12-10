"""Linux reader and registered host buffer checks. Needs CUDA and an O_DIRECT filesystem.

Usage: python tests/test_linux_host.py [scratch_directory]
"""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile

import torch

V105 = Path(__file__).resolve().parent.parent/'NoiraDEVIL_H3_HybridReserve_V105'


def load(name):
    spec = importlib.util.spec_from_file_location('v105_'+name, V105/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ring = load('ring')
owned = load('owned')
MIB = 1024**2


def refused(fn):
    try:
        fn()
    except RuntimeError:
        return True
    return False


def test_owned_host():
    host = owned.OwnedHost(64*MIB)
    assert type(host) is owned.LinuxOwnedHost
    assert host.ptr % 65536 == 0 and host.tensor.is_pinned() and host.tensor.numel() == 64*MIB
    host.tensor.fill_(7)
    assert int(host.tensor.sum()) == 7*64*MIB
    escaped = host.tensor
    assert refused(host.release) and owned.OWNED_QUARANTINE == [host] and host.registered
    del escaped
    owned.OWNED_QUARANTINE.clear()
    assert host.release() == 64*MIB and host.closed and host.map.closed
    assert refused(lambda: owned.OwnedHost(4097))


def test_reader_and_ring(scratch):
    path = scratch/'checkpoint.bin'
    data = os.urandom(40*MIB+1234)
    path.write_bytes(data)
    ident = ring.identity(path)
    groups, offset = [], 3*ring.SECTOR
    for block in range(3):
        a = ring.Spec(block, 'mlp.fc1', (4, MIB), offset+17, 8*MIB)
        b = ring.Spec(block, 'mlp.fc2', (MIB, 2), a.offset+a.size, 4*MIB)
        stop = (b.offset+b.size+ring.SECTOR-1)//ring.SECTOR*ring.SECTOR
        groups.append(ring.Group(block, (a, b), offset, stop))
        offset = stop
    capacity = max(g.size for g in groups)
    host = owned.OwnedHost(capacity)
    reader = ring.LockedFile(path, ident)
    assert type(reader) is ring.LinuxLockedFile
    r = ring.Ring(reader, groups, capacity, allocator=lambda n: host.tensor)
    stream = torch.cuda.Stream()
    r.submit(0)
    for group in groups:
        r.begin(group.block, None)
        dests = []
        for spec in group.specs:
            dest = torch.empty(spec.shape, dtype=torch.bfloat16, device='cuda')
            r.transfer(spec, dest, stream)
            dests.append((spec, dest))
        r.retire()
        if group.block+1 < len(groups):
            r.submit(group.block+1)
        stream.synchronize()
        for spec, dest in dests:
            assert dest.view(torch.uint8).reshape(-1).cpu().numpy().tobytes() == data[spec.offset:spec.offset+spec.size]
    r.drain()
    assert r.counts['copies'] == 6 and r.counts['read_bytes'] == sum(g.size for g in groups)
    report = owned.release(r, host, lambda: 0)
    assert report['released_registered_bytes'] == capacity and r.closed and reader.handle is None and host.closed

    # A modified or replaced checkpoint must be refused.
    reader = ring.LockedFile(path, ident)
    with path.open('ab') as f:
        f.write(b'x')
    assert refused(reader.check)
    reader.close()
    path.write_bytes(data)
    assert refused(lambda: ring.LockedFile(path, ident))
    ident = ring.identity(path)
    reader = ring.LockedFile(path, ident)
    os.replace(scratch/'other.bin', path)
    assert refused(reader.check)
    reader.close()


if __name__ == '__main__':
    assert sys.platform == 'linux' and torch.cuda.is_available()
    with tempfile.TemporaryDirectory(dir=sys.argv[1] if len(sys.argv) > 1 else None) as d:
        (Path(d)/'other.bin').write_bytes(b'0'*8192)
        test_owned_host()
        test_reader_and_ring(Path(d))
    print('PASS: Linux O_DIRECT reader, registered host buffer and ring transfers.')
