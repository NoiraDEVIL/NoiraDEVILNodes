"""Build the NoiraDEVIL mixed BF16 + INT8 MiniMax H3 FL2VA checkpoint from the official Comfy-Org files.

usage:
  python make_mixed_fl2va.py minimax_h3_fl2va_bf16.safetensors minimax_h3_fl2va_int8_convrot.safetensors NoiraDEVIL_H3_FL2VA_Mixed_BF16-INT8.safetensors
  python make_mixed_fl2va.py minimax_h3_fl2va_bf16.safetensors minimax_h3_fl2va_pruned_int8_convrot.safetensors NoiraDEVIL_H3_FL2VA_Pruned_Mixed_BF16-INT8.safetensors

The INT8 ConvRot file is the base. These layers are copied in BF16 from the original BF16 file; their
weight_scale / comfy_quant entries are dropped, so ComfyUI loads them as plain BF16:
  * every blocks.N.attn.out_proj         (attention output)
  * all linears of blocks 0, 1, 48 and 49
  * every blocks.N.adaln_proj.linear      (full INT8 base only; the pruned base keeps its curve-form AdaLN)
Everything else stays INT8 ConvRot. The script copies raw bytes in 64 MiB chunks and needs little RAM.
This file is a modification of MiniMax H3 weights; see the MiniMax H3 Community License.
"""
import json, os, struct, sys, time

FULL_BLOCKS = (0, 1, 48, 49)
CHUNK = 64 << 20


def header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        h = json.loads(f.read(n))
    return h, 8 + n


def want_bf16(layer):
    # layer like 'blocks.12.attn.out_proj'
    p = layer.split('.')
    if p[0] != 'blocks':
        return False
    b = int(p[1])
    if b in FULL_BLOCKS:
        return True
    return layer.endswith('.adaln_proj.linear') or layer.endswith('.attn.out_proj')


def main():
    bf_path, i8_path, out = sys.argv[1:4]
    bf, bf_off = header(bf_path)
    i8, i8_off = header(i8_path)
    meta = i8.pop('__metadata__', {})
    bf.pop('__metadata__', None)
    layers = {k[:-len('.comfy_quant')] for k in i8 if k.endswith('.comfy_quant')}
    swap = {l for l in layers if want_bf16(l)}
    plan = []  # (name, dtype, shape, src_path, src_abs_start, nbytes)
    for name, t in sorted(i8.items(), key=lambda kv: kv[1]['data_offsets'][0]):
        layer = name.rsplit('.', 1)[0]
        if layer in swap:
            if name.endswith(('.weight_scale', '.comfy_quant')):
                continue
            if name.endswith('.weight'):
                s = bf[name]
                assert s['dtype'] == 'BF16' and s['shape'] == t['shape'], name
                a, b = s['data_offsets']
                plan.append((name, 'BF16', s['shape'], bf_path, bf_off + a, b - a))
                continue
        a, b = t['data_offsets']
        plan.append((name, t['dtype'], t['shape'], i8_path, i8_off + a, b - a))
    hdr = {'__metadata__': dict(meta, noiradevil_mixed=json.dumps({'bf16_layers': sorted(swap), 'base': os.path.basename(i8_path), 'bf16_source': os.path.basename(bf_path)}))}
    pos = 0
    for name, dt, shape, _, _, n in plan:
        hdr[name] = {'dtype': dt, 'shape': shape, 'data_offsets': [pos, pos + n]}
        pos += n
    hb = json.dumps(hdr, separators=(',', ':')).encode()
    hb += b' ' * (-len(hb) % 8)
    tmp = out + '.part'
    t0 = time.time(); done = 0
    srcs = {bf_path: open(bf_path, 'rb'), i8_path: open(i8_path, 'rb')}
    with open(tmp, 'wb') as w:
        w.write(struct.pack('<Q', len(hb))); w.write(hb)
        for name, dt, shape, src, start, n in plan:
            f = srcs[src]; f.seek(start); left = n
            while left:
                buf = f.read(min(CHUNK, left)); w.write(buf); left -= len(buf)
            done += n
            if len(plan) and plan.index((name, dt, shape, src, start, n)) % 100 == 0:
                print(f'{done / 1e9:7.1f} / {pos / 1e9:.1f} GB  {time.time() - t0:6.0f}s', flush=True)
    os.replace(tmp, out)
    print(f'DONE {out} {pos / 1e9:.2f} GB, bf16 layers {len(swap)}, int8 layers {len(layers) - len(swap)}, {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
