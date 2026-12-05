"""Shell-Main Architecture for DT-4V Track B: M_geo affine calibrator + 16x24 W_grid."""
from src.shell.controller import ShellContext, ShellController, TapTransformResult
from src.shell.geo_calibrator import GeoCalibrator, orientation_bucket_from_shape
from src.shell.grid_matrix import GridWeightMatrix, compute_skeleton_hash
from src.shell.route_policy import RoutePolicyMatrix
from src.shell.store import ShellMemoryStore

__all__ = [
    "GeoCalibrator",
    "GridWeightMatrix",
    "RoutePolicyMatrix",
    "ShellContext",
    "ShellController",
    "ShellMemoryStore",
    "TapTransformResult",
    "compute_skeleton_hash",
    "orientation_bucket_from_shape",
]
