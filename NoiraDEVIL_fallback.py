"""Automatic fallback to stock ComfyUI on ComfyUI versions the accelerated paths were not reviewed for.

The accelerated nodes check the ComfyUI functions they hook (NoiraDEVIL_reviewed.py): an update that
leaves those functions unchanged keeps the acceleration. This module runs the same check once at
start-up. When a reviewed function differs, the affected nodes pass the model
through unchanged (the V105 loader becomes the stock UNETLoader), so every workflow still renders
correctly, at stock ComfyUI speed, instead of stopping with an error. Setting the environment
variable NOIRADEVIL_STOCK=1 forces this stock mode.
"""
import hashlib
import json
import logging
import os
from pathlib import Path

import folder_paths

from . import NoiraDEVIL_reviewed as reviewed

LOG = logging.getLogger("NoiraDEVILNodes")
PKG = Path(__file__).resolve().parent
COMFY = Path(folder_paths.base_path)
LOCK = json.loads((PKG / "compatibility.json").read_text(encoding="utf-8"))
V4_FILES = ("comfy/ldm/minimax/model.py", "comfy/model_prefetch.py")
FORCED = os.environ.get("NOIRADEVIL_STOCK", "").strip() not in ("", "0")


def _locate(rel):
    if rel.startswith("custom_nodes/"):
        tail = rel[len("custom_nodes/"):]
        for base in folder_paths.get_folder_paths("custom_nodes"):
            if (Path(base) / tail).is_file():
                return Path(base) / tail
    return COMFY / rel


def _changed():
    also = LOCK.get("also_reviewed_sha256", {})
    changed = []
    for rel, expected in LOCK["guarded_upstream_sha256"].items():
        if rel in reviewed.data()["files"]:
            if not reviewed.ok(rel, COMFY):
                changed.append(rel)
            continue
        try:
            digest = hashlib.sha256(_locate(rel).read_bytes()).hexdigest()
        except OSError:
            changed.append(rel)
            continue
        if digest != expected and digest not in also.get(rel, ()):
            changed.append(rel)
    return changed


CHANGED = ["NOIRADEVIL_STOCK"] if FORCED else _changed()
V4_OK = not FORCED and not any(rel in CHANGED for rel in V4_FILES)
V105_OK = not CHANGED
_told = set()


def _tell(key, text):
    if key not in _told:
        _told.add(key)
        LOG.warning("NoiraDEVILNodes: %s Running at stock ComfyUI speed; the result is correct, only slower. "
                    "Run NoiraDEVIL_CHECK.cmd for details.", text)


def _why():
    if FORCED:
        return "NOIRADEVIL_STOCK is set."
    return "this ComfyUI version was not reviewed for it (differs in " + ", ".join(CHANGED[:4]) + (" ..." if len(CHANGED) > 4 else "") + ")."


def _stock_loader(unet_name, weight_dtype):
    import nodes
    return nodes.UNETLoader().load_unet(unet_name, weight_dtype)


def _v105_active(model, v105):
    try:
        return model.model.diffusion_model in v105.PROVENANCE
    except Exception:
        return False


def gate(name, cls, v105=None):
    """Return a subclass of a node class whose function falls back to stock behaviour when needed."""
    fn = cls.FUNCTION
    original = getattr(cls, fn)

    if name in ("NoiraDEVILH3HyperDriveV4", "NoiraDEVILH3HyperDriveV4Curve"):
        def gated(self, model, *args, **kwargs):
            if not V4_OK:
                _tell("v4", "the V4 cache is off: " + _why())
                return (model,)
            return original(self, model, *args, **kwargs)
    elif name == "NoiraDEVILH3GroupReadAheadLoaderV105":
        def gated(self, unet_name, weight_dtype):
            if not V105_OK:
                _tell("v105", "the V105 BF16 loader uses the stock loader: " + _why())
                return _stock_loader(unet_name, weight_dtype)
            if unet_name != v105.NAME or weight_dtype != "default":
                _tell("v105name:" + unet_name, f"V105 accelerates only {v105.NAME} with weight_dtype default; {unet_name} is loaded with the stock loader.")
                return _stock_loader(unet_name, weight_dtype)
            try:
                return original(self, unet_name, weight_dtype)
            except RuntimeError as e:
                _tell("v105load", f"the V105 loader refused this setup ({e}); the stock loader is used.")
                return _stock_loader(unet_name, weight_dtype)
    elif name in ("NoiraDEVILH3AdaLNPinRetirementV75", "NoiraDEVILH3GroupReadAheadV105"):
        def gated(self, model, *args, **kwargs):
            if not V105_OK:
                _tell("v105", "the V105 BF16 path is off: " + _why())
                return (model,)
            if not _v105_active(model, v105):
                _tell("v105model", "V75 and V105 are off because the model was not loaded by the V105 loader.")
                return (model,)
            return original(self, model, *args, **kwargs)
    else:
        return cls
    return type(cls.__name__, (cls,), {fn: gated, "__module__": cls.__module__})


class _Passthrough:
    """Stand-in for an accelerated node whose module could not be imported on this ComfyUI."""
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "run"
    reason = ""

    def run(self, model, **kwargs):
        _tell("import:" + type(self).__name__, f"{type(self).__name__} could not load ({self.reason}).")
        return (model,)


def _model_node(inputs):
    return {"required": {"model": ("MODEL",), **inputs}}


_INPUTS = {
    "NoiraDEVILH3GroupReadAheadV105": {"enabled": ("BOOLEAN", {"default": False}), "run_id": ("STRING", {"default": "native_001"})},
    "NoiraDEVILH3AdaLNPinRetirementV75": {"mode": (["observe", "release"], {"default": "observe"}), "run_id": ("STRING", {"default": "unique_run_001"})},
    "NoiraDEVILH3ExactAdaLN": {"enabled": ("BOOLEAN", {"default": True}), "cache_mib": ("INT", {"default": 1200, "min": 256, "max": 2048, "step": 64}),
                               "verify_each_block": ("BOOLEAN", {"default": True})},
}
_V4_INPUTS = {
    "threshold": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 0.5, "step": 0.01}),
    "start_percent": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 1.0, "step": 0.01}),
    "end_percent": ("FLOAT", {"default": 0.92, "min": 0.0, "max": 1.0, "step": 0.01}),
    "max_consecutive_hits": ("INT", {"default": 4, "min": 1, "max": 12}),
    "temporal_guard": ("BOOLEAN", {"default": True}),
    "verbose": ("BOOLEAN", {"default": True}),
}
_INPUTS["NoiraDEVILH3HyperDriveV4"] = _V4_INPUTS
_INPUTS["NoiraDEVILH3HyperDriveV4Curve"] = _V4_INPUTS


class _StockLoader:
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_unet"
    reason = ""

    @classmethod
    def INPUT_TYPES(cls):
        import nodes
        return nodes.UNETLoader.INPUT_TYPES()

    def load_unet(self, unet_name, weight_dtype):
        _tell("import:loader", f"the V105 loader could not load ({self.reason}); the stock loader is used.")
        return _stock_loader(unet_name, weight_dtype)


def stand_in(name, reason):
    """A pass-through node with the same name and inputs, for a module that failed to import."""
    if name == "NoiraDEVILH3GroupReadAheadLoaderV105":
        return type(name, (_StockLoader,), {"reason": reason})
    if name in _INPUTS:
        inputs = _model_node(_INPUTS[name])
        return type(name, (_Passthrough,), {"reason": reason, "INPUT_TYPES": classmethod(lambda cls: inputs)})
    return None
