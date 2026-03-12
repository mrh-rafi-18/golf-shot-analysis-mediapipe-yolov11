"""Pose-related data models"""
from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum


class LandmarkType(str, Enum):
    """MediaPipe Pose landmark types"""
    NOSE = "nose"
    LEFT_EYE_INNER = "left_eye_inner"
    LEFT_EYE = "left_eye"
    LEFT_EYE_OUTER = "left_eye_outer"
    RIGHT_EYE_INNER = "right_eye_inner"
    RIGHT_EYE = "right_eye"
    RIGHT_EYE_OUTER = "right_eye_outer"
    LEFT_EAR = "left_ear"
    RIGHT_EAR = "right_ear"
    MOUTH_LEFT = "mouth_left"
    MOUTH_RIGHT = "mouth_right"
    LEFT_SHOULDER = "left_shoulder"
    RIGHT_SHOULDER = "right_shoulder"
    LEFT_ELBOW = "left_elbow"
    RIGHT_ELBOW = "right_elbow"
    LEFT_WRIST = "left_wrist"
    RIGHT_WRIST = "right_wrist"
    LEFT_PINKY = "left_pinky"
    RIGHT_PINKY = "right_pinky"
    LEFT_INDEX = "left_index"
    RIGHT_INDEX = "right_index"
    LEFT_THUMB = "left_thumb"
    RIGHT_THUMB = "right_thumb"
    LEFT_HIP = "left_hip"
    RIGHT_HIP = "right_hip"
    LEFT_KNEE = "left_knee"
    RIGHT_KNEE = "right_knee"
    LEFT_ANKLE = "left_ankle"
    RIGHT_ANKLE = "right_ankle"
    LEFT_HEEL = "left_heel"
    RIGHT_HEEL = "right_heel"
    LEFT_FOOT_INDEX = "left_foot_index"
    RIGHT_FOOT_INDEX = "right_foot_index"


class PoseLandmark(BaseModel):
    """Single pose landmark with 3D coordinates"""
    
    x: float = Field(..., description="Normalized x coordinate (0-1)")
    y: float = Field(..., description="Normalized y coordinate (0-1)")
    z: float = Field(..., description="Normalized z coordinate (depth)")
    visibility: float = Field(..., description="Visibility confidence (0-1)")
    
    def is_visible(self, threshold: float = 0.5) -> bool:
        """Check if landmark is visible above threshold"""
        return self.visibility >= threshold


class PoseData(BaseModel):
    """Complete pose data for a single frame"""
    
    frame_number: int
    timestamp_ms: float
    landmarks: List[PoseLandmark] = Field(..., min_length=33, max_length=33)
    detected: bool = True
    
    def get_landmark(self, index: int) -> Optional[PoseLandmark]:
        """Get landmark by index (0-32)"""
        if 0 <= index < len(self.landmarks):
            return self.landmarks[index]
        return None
    
    def get_landmark_coords(self, index: int) -> Optional[tuple]:
        """Get (x, y, z) coordinates for landmark"""
        landmark = self.get_landmark(index)
        if landmark:
            return (landmark.x, landmark.y, landmark.z)
        return None


class PoseQuality(BaseModel):
    """Quality metrics for pose detection"""
    
    frame_number: int
    overall_confidence: float = Field(..., ge=0, le=1)
    visible_landmarks_count: int
    total_landmarks: int = 33
    avg_visibility: float
    has_full_body: bool
    quality_score: float = Field(..., ge=0, le=100)
    
    def is_good_quality(self, threshold: float = 0.6) -> bool:
        """Check if pose quality is above threshold"""
        return self.overall_confidence >= threshold
