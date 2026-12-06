"""NoiraDEVILNodes: guarded MiniMax H3 acceleration on Windows."""
from . import NoiraDEVIL_H3_NativeCriticalPath_V74 as _witness
from . import NoiraDEVIL_H3_HybridReserve_V105 as _v105
from . import NoiraDEVIL_H3_AdaLNPinRetirement_V75 as _v75
from . import NoiraDEVIL_H3_HyperDriveV4 as _v4
from . import NoiraDEVIL_H3_HyperDriveV4Curve as _v4c
from . import NoiraDEVIL_H3_CurveLoader as _curve
from . import NoiraDEVIL_H3_ExactAdaLN as _exact
from . import NoiraDEVIL_H3_AutoRunID as _id

NODE_CLASS_MAPPINGS = {
    "NoiraDEVILH3GroupReadAheadLoaderV105": _v105.NoiraDEVILH3GroupReadAheadLoaderV105,
    "NoiraDEVILH3GroupReadAheadV105": _v105.NoiraDEVILH3GroupReadAheadV105,
    "NoiraDEVILH3AdaLNPinRetirementV75": _v75.NoiraDEVILH3AdaLNPinRetirementV75,
    "NoiraDEVILH3HyperDriveV4": _v4.NoiraDEVILH3HyperDriveV4,
    "NoiraDEVILH3HyperDriveV4Curve": _v4c.NoiraDEVILH3HyperDriveV4Curve,
    "NoiraDEVILH3CurveLoader": _curve.NoiraDEVILH3CurveLoader,
    "NoiraDEVILH3ExactAdaLN": _exact.NODE_CLASS_MAPPINGS["NoiraDEVILH3ExactAdaLN"],
    "NoiraDEVILH3AutoRunID": _id.NoiraDEVILH3AutoRunID,
}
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
for _class in NODE_CLASS_MAPPINGS.values():
    _class.CATEGORY = "NoiraDEVILNodes/H3"
