"""NoiraDEVILNodes: guarded MiniMax H3 acceleration on Windows.

On a ComfyUI version the accelerated paths were not reviewed for, the nodes fall back to stock
ComfyUI behaviour instead of stopping the workflow (see NoiraDEVIL_fallback.py).
"""
import importlib
import logging

from . import NoiraDEVIL_fallback as _fallback

_LOG = logging.getLogger("NoiraDEVILNodes")
_MODULES = {}
for _name in ("NoiraDEVIL_H3_NativeCriticalPath_V74", "NoiraDEVIL_H3_HybridReserve_V105", "NoiraDEVIL_H3_AdaLNPinRetirement_V75",
              "NoiraDEVIL_H3_HyperDriveV4", "NoiraDEVIL_H3_HyperDriveV4Curve", "NoiraDEVIL_H3_CurveLoader",
              "NoiraDEVIL_H3_ExactAdaLN", "NoiraDEVIL_H3_AutoRunID"):
    try:
        _MODULES[_name] = importlib.import_module("." + _name, __name__)
    except Exception as _e:
        _MODULES[_name] = _e
        _LOG.warning("NoiraDEVILNodes: %s could not be loaded on this ComfyUI (%s: %s)", _name, type(_e).__name__, _e)

_NODES = {  # node name: (module, class name)
    "NoiraDEVILH3GroupReadAheadLoaderV105": ("NoiraDEVIL_H3_HybridReserve_V105", "NoiraDEVILH3GroupReadAheadLoaderV105"),
    "NoiraDEVILH3GroupReadAheadV105": ("NoiraDEVIL_H3_HybridReserve_V105", "NoiraDEVILH3GroupReadAheadV105"),
    "NoiraDEVILH3AdaLNPinRetirementV75": ("NoiraDEVIL_H3_AdaLNPinRetirement_V75", "NoiraDEVILH3AdaLNPinRetirementV75"),
    "NoiraDEVILH3HyperDriveV4": ("NoiraDEVIL_H3_HyperDriveV4", "NoiraDEVILH3HyperDriveV4"),
    "NoiraDEVILH3HyperDriveV4Curve": ("NoiraDEVIL_H3_HyperDriveV4Curve", "NoiraDEVILH3HyperDriveV4Curve"),
    "NoiraDEVILH3CurveLoader": ("NoiraDEVIL_H3_CurveLoader", "NoiraDEVILH3CurveLoader"),
    "NoiraDEVILH3ExactAdaLN": ("NoiraDEVIL_H3_ExactAdaLN", "NoiraDEVILExactAdaLN"),
    "NoiraDEVILH3AutoRunID": ("NoiraDEVIL_H3_AutoRunID", "NoiraDEVILH3AutoRunID"),
}
_V105 = _MODULES["NoiraDEVIL_H3_HybridReserve_V105"]
_V105 = None if isinstance(_V105, Exception) else _V105

NODE_CLASS_MAPPINGS = {}
for _node, (_module, _cls) in _NODES.items():
    _mod = _MODULES[_module]
    if isinstance(_mod, Exception):
        _stand_in = _fallback.stand_in(_node, f"{type(_mod).__name__}: {_mod}")
        if _stand_in is not None:
            NODE_CLASS_MAPPINGS[_node] = _stand_in
        continue
    NODE_CLASS_MAPPINGS[_node] = _fallback.gate(_node, getattr(_mod, _cls), _V105)

NODE_DISPLAY_NAME_MAPPINGS = {
    "NoiraDEVILH3GroupReadAheadLoaderV105": "NoiraDEVILNodes | Full BF16 Loader V105",
    "NoiraDEVILH3GroupReadAheadV105": "NoiraDEVILNodes | Adaptive Raw Read-Ahead V105",
    "NoiraDEVILH3AdaLNPinRetirementV75": "NoiraDEVILNodes | AdaLN Pin Retirement V75",
    "NoiraDEVILH3HyperDriveV4": "NoiraDEVILNodes | Guarded Boundary Cache V4",
    "NoiraDEVILH3HyperDriveV4Curve": "NoiraDEVILNodes | Cache V4 Curve (mixed, INT8, pruned)",
    "NoiraDEVILH3CurveLoader": "NoiraDEVILNodes | Curve Loader (full model for pi-H3)",
    "NoiraDEVILH3ExactAdaLN": "NoiraDEVILNodes | Exact AdaLN (optional)",
    "NoiraDEVILH3AutoRunID": "NoiraDEVILNodes | Automatic Run ID",
}
NODE_DISPLAY_NAME_MAPPINGS = {k: v for k, v in NODE_DISPLAY_NAME_MAPPINGS.items() if k in NODE_CLASS_MAPPINGS}
for _class in NODE_CLASS_MAPPINGS.values():
    _class.CATEGORY = "NoiraDEVILNodes/H3"

if _fallback.V105_OK:
    _LOG.info("NoiraDEVILNodes: reviewed ComfyUI sources, V4 cache and V105 BF16 path available")
elif _fallback.V4_OK:
    _LOG.warning("NoiraDEVILNodes: V105 BF16 path in stock mode (%s); V4 cache available", ", ".join(_fallback.CHANGED[:4]))
else:
    _LOG.warning("NoiraDEVILNodes: stock mode for V4 and V105 (%s); workflows run at stock ComfyUI speed", ", ".join(_fallback.CHANGED[:4]))
