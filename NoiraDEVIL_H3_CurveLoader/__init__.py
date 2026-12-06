"""NoiraDEVILNodes | Curve Loader.

Loads a full (dense AdaLN) MiniMax H3 FL2VA checkpoint, such as NoiraDEVIL Mixed,
in the curve form that pruned checkpoints and the pi-H3 adapters use.

In a dense checkpoint every AdaLN projection reads silu(time_embedder(t)).
Over the time grid t_j = j/1024 that vector is, to a relative error of about
1.5e-5, an affine function of the 8 curve coordinates in adaln_t_table:

    silu(time_embedder(t)) ~= c + V @ adaln_t_table(t)

so each dense projection (W, b) becomes the curve projection
(W @ V, b + W @ c). The time embedder is dropped and adaln_t_table is added,
which makes ComfyUI build the model in curve form. All other tensors (the
BF16 and INT8 layers) are passed through untouched.

The converted projections are small (about 80 MB for all 51) and are stored in
curve_store/ next to this file, so only the first load reads the dense AdaLN.
"""
import hashlib
import json
import logging
import math
import os
import struct

import torch
from safetensors.torch import load_file, save_file

import comfy.sd
import comfy.utils
import folder_paths

from .. import NoiraDEVIL_banner as _banner

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE_PATH = os.path.join(HERE, "fl2va_adaln_t_table.safetensors")
TABLE_SHA = "ac8727cdec52137c73878d004de5bd2a0e19227e8311e29ab3b68f328310e34e"
STORE = os.path.join(HERE, "curve_store")
TE_KEYS = ("time_embedder.proj_in.weight", "time_embedder.proj_in.bias",
           "time_embedder.proj_out.weight", "time_embedder.proj_out.bias")
MAX_FIT_RESIDUAL = 1e-3
LOG = logging.getLogger("NoiraDEVILNodes")
_DT = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}


def _prefix(keys):
    for p in ("model.diffusion_model.", "diffusion_model.", "model."):
        if any(k.startswith(p + "blocks.") for k in keys):
            return p
    return ""


class _Reader:
    """Reads single tensors with plain file reads (no mmap of the whole file)."""

    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        header = json.loads(self.f.read(n))
        self.base = 8 + n
        # some checkpoints store keys as model.diffusion_model.blocks... ; work with bare names
        self.prefix = _prefix(header)
        self.header = {k[len(self.prefix):]: v for k, v in header.items() if k.startswith(self.prefix)}

    def get(self, key):
        e = self.header[key]
        a, b = e["data_offsets"]
        self.f.seek(self.base + a)
        buf = bytearray(self.f.read(b - a))
        return torch.frombuffer(buf, dtype=_DT[e["dtype"]]).reshape(e["shape"])

    def close(self):
        self.f.close()


def _load_table():
    table = load_file(TABLE_PATH)["adaln_t_table"].to(torch.float32)
    sha = hashlib.sha256(table.contiguous().numpy().tobytes()).hexdigest()
    if sha != TABLE_SHA:
        raise RuntimeError("NoiraDEVIL Curve Loader: fl2va_adaln_t_table.safetensors is damaged (sha mismatch)")
    return table


def _fit_basis(te, table):
    """Least-squares (c, V) with silu(time_embedder(t_j)) ~= c + V @ table[j]."""
    win, bin_, wout, bout = (x.double() for x in te)
    rows = table.shape[0]
    half = win.shape[1] // 2
    t = torch.arange(rows, dtype=torch.float64) / (rows - 1)
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float64) / half)
    args = t[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    u = torch.nn.functional.silu(torch.nn.functional.silu(emb @ win.T + bin_) @ wout.T + bout)
    X = torch.cat([torch.ones(rows, 1, dtype=torch.float64), table.double()], dim=1)
    sol = torch.linalg.pinv(X) @ u
    resid = float(torch.linalg.norm(X @ sol - u) / torch.linalg.norm(u))
    return sol[0].contiguous(), sol[1:].T.contiguous(), resid


def _adaln_prefixes(keys):
    return sorted(k[:-len(".weight")] for k in keys
                  if k.endswith("adaln_proj.linear.weight"))


def _store_path(path):
    st = os.stat(path)
    tag = hashlib.sha256(f"{os.path.basename(path)}|{st.st_size}|{st.st_mtime_ns}|{TABLE_SHA}".encode()).hexdigest()[:16]
    name = os.path.splitext(os.path.basename(path))[0]
    return os.path.join(STORE, f"{name}.{tag}.curve.safetensors")


def build_curve_tensors(path):
    """Returns {key: tensor} for adaln_t_table and every curve-form AdaLN projection."""
    cache = _store_path(path)
    if os.path.isfile(cache):
        return load_file(cache)
    table = _load_table()
    r = _Reader(path)
    try:
        missing = [k for k in TE_KEYS if k not in r.header]
        if missing:
            raise RuntimeError(f"NoiraDEVIL Curve Loader: no time embedder in this checkpoint ({missing[0]})")
        c, V, resid = _fit_basis([r.get(k).float() for k in TE_KEYS], table)
        if resid > MAX_FIT_RESIDUAL:
            raise RuntimeError(f"NoiraDEVIL Curve Loader: time embedder does not match the FL2VA curve table "
                               f"(fit residual {resid:.2e}); only MiniMax H3 FL2VA checkpoints are supported")
        dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        Vd, cd = V.to(dev, torch.float32), c.to(dev, torch.float32)
        out = {"adaln_t_table": table.contiguous()}
        prefixes = _adaln_prefixes(r.header)
        for p in prefixes:
            if r.header[p + ".weight"]["dtype"] not in _DT:
                raise RuntimeError(f"NoiraDEVIL Curve Loader: {p} is quantized; the dense AdaLN must be BF16/F16/F32")
            W = r.get(p + ".weight").to(dev, torch.float32)
            b = r.get(p + ".bias").to(dev, torch.float32)
            out[p + ".weight"] = (W @ Vd).to(torch.float16).cpu().contiguous()
            out[p + ".bias"] = (b + W @ cd).to(torch.float16).cpu().contiguous()
            del W, b
    finally:
        r.close()
    os.makedirs(STORE, exist_ok=True)
    tmp = cache + ".tmp"
    save_file(out, tmp, metadata={"source": os.path.basename(path), "fit_residual": f"{resid:.3e}",
                                  "projections": str(len(prefixes))})
    os.replace(tmp, cache)
    LOG.info("NoiraDEVIL Curve Loader: converted %d AdaLN projections (fit residual %.2e) -> %s",
             len(prefixes), resid, cache)
    return out


def _curve_form_trunk(path):
    """None for a dense checkpoint; for one already in curve form, whether its table is the FL2VA one."""
    r = _Reader(path)
    try:
        if "adaln_t_table" not in r.header:
            return None
        t = r.get("adaln_t_table").to(torch.float32).contiguous()
        return "fl2va" if hashlib.sha256(t.numpy().tobytes()).hexdigest() == TABLE_SHA else "other"
    finally:
        r.close()


def load_curve_model(path, model_options={}):
    trunk = _curve_form_trunk(path)
    if trunk is not None:
        # pruned / curve-form checkpoints already have what pi-H3 needs: load them unchanged
        if trunk != "fl2va":
            LOG.warning("NoiraDEVIL Curve Loader: %s uses a different AdaLN curve table than MiniMax H3 FL2VA "
                        "(for example a Ref2VA model). It loads, but pi-H3 adapters were trained on FL2VA "
                        "and may give broken results with it.", os.path.basename(path))
        else:
            LOG.info("NoiraDEVIL Curve Loader: %s is already in curve form; loading it unchanged",
                     os.path.basename(path))
        model = comfy.sd.load_diffusion_model(path, model_options=model_options)
        return model
    curve = build_curve_tensors(path)
    sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    p = _prefix(sd.keys())
    if p:
        sd = {k[len(p):]: v for k, v in sd.items() if k.startswith(p)}
    for k in list(sd.keys()):
        if k.startswith("time_embedder.") or (k in curve):
            del sd[k]
    sd.update(curve)
    if metadata:
        # the dense config describes a time embedder that is no longer there
        metadata = {k: v for k, v in metadata.items() if k != "config"}
    model = comfy.sd.load_diffusion_model_state_dict(sd, model_options=model_options, metadata=metadata)
    if model is None:
        raise RuntimeError(f"NoiraDEVIL Curve Loader: could not build a model from {path}")
    model.cached_patcher_init = (load_curve_model, (path, model_options))
    return model


class NoiraDEVILH3CurveLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "unet_name": (folder_paths.get_filename_list("diffusion_models"),
                          {"tooltip": "MiniMax H3 checkpoint. Full (dense AdaLN) FL2VA files such as NoiraDEVIL Mixed are converted; pruned (curve-form) files load unchanged."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    DESCRIPTION = ("Loads a full MiniMax H3 FL2VA checkpoint in the curve AdaLN form used by pruned "
                   "checkpoints and pi-H3 adapters. Lets one NoiraDEVIL Mixed file serve both the "
                   "50-step and the pi-H3 turbo workflows.")

    def load(self, unet_name):
        path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        return (_banner.attach(load_curve_model(path)),)
