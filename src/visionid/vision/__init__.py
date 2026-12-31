"""Computer vision primitives: YuNet detection, 5-landmark pose estimation, SFace recognition."""

from visionid.vision.detector import FaceCandidate, FaceDetector, FrameAnalysis
from visionid.vision.pose import POSE_LABELS, PoseEstimate, estimate_pose
from visionid.vision.recognizer import FaceRecognizer, GalleryEntry, MatchResult

__all__ = [
    "FaceCandidate",
    "FaceDetector",
    "FaceRecognizer",
    "FrameAnalysis",
    "GalleryEntry",
    "MatchResult",
    "POSE_LABELS",
    "PoseEstimate",
    "estimate_pose",
]
