"""Low-compute perception and local mapping for an autonomous sweeper."""

from .camera_calibration import GroundControlPoint, calibrate_ground_extrinsics
from .dynamic_tracking import (
    DynamicObservation,
    DynamicObstacleTracker,
    DynamicTrackPrediction,
    DynamicTrackerConfig,
    DynamicTrackerUpdate,
)
from .geometry import CameraModel, GroundPlane, Pose2D
from .global_navigation import AtlasGridNavigationConfig, AtlasGridNavigationPlanner
from .global_navigation_evaluation import (
    GlobalNavigationAcceptance,
    GlobalNavigationAcceptanceConfig,
    evaluate_global_navigation,
)
from .global_planning import GlobalServiceScheduler, GlobalServiceSchedulerConfig
from .ground_plane import (
    GroundPlaneBuffer,
    GroundPlaneBufferConfig,
    GroundPlaneLookup,
    GroundPlaneUnavailableError,
)
from .ground_plane_estimation import (
    GroundPlaneEstimate,
    GroundPlaneEstimationError,
    GroundPlaneEstimatorConfig,
    estimate_ground_plane,
)
from .mapping import SemanticOccupancyGrid
from .tiled_mapping import GlobalLitterRegion, TiledMapWindow, TiledSemanticMap
from .planning import EnergyAwarePlanner, PlannerConfig, RoutePlan
from .pose_buffer import PoseBuffer, PoseBufferConfig, PoseLookup, PoseUnavailableError
from .runtime_scheduler import CapturedFrame, LatestFrameScheduler, RuntimeSchedulerConfig
from .safety import SpatialSafetyEnvelope
from .speed_calibration import SpeedCalibrationGates, analyze_speed_and_cleaning_trials
from .types import Detection

__all__ = [
    "CameraModel", "Detection", "EnergyAwarePlanner", "PlannerConfig",
    "Pose2D", "RoutePlan", "SemanticOccupancyGrid", "TiledMapWindow",
    "TiledSemanticMap", "GlobalLitterRegion", "CapturedFrame",
    "LatestFrameScheduler", "RuntimeSchedulerConfig", "PoseBuffer",
    "PoseBufferConfig", "PoseLookup", "PoseUnavailableError",
    "GroundControlPoint", "calibrate_ground_extrinsics",
    "SpatialSafetyEnvelope",
    "GroundPlane", "GroundPlaneBuffer", "GroundPlaneBufferConfig",
    "GroundPlaneLookup", "GroundPlaneUnavailableError",
    "GroundPlaneEstimate", "GroundPlaneEstimationError",
    "GroundPlaneEstimatorConfig", "estimate_ground_plane",
    "DynamicObservation", "DynamicObstacleTracker", "DynamicTrackPrediction",
    "DynamicTrackerConfig", "DynamicTrackerUpdate",
    "SpeedCalibrationGates", "analyze_speed_and_cleaning_trials",
    "GlobalServiceScheduler", "GlobalServiceSchedulerConfig",
    "AtlasGridNavigationConfig", "AtlasGridNavigationPlanner",
    "GlobalNavigationAcceptance", "GlobalNavigationAcceptanceConfig",
    "evaluate_global_navigation",
]
