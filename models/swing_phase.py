"""Swing phase detection data models"""
from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum


class SwingPhase(str, Enum):
    """Golf swing phases"""
    SETUP = "setup"
    TAKEAWAY = "takeaway"
    BACKSWING = "backswing"
    TOP = "top"
    DOWNSWING = "downswing"
    IMPACT = "impact"
    FOLLOW_THROUGH = "follow_through"
    FINISH = "finish"
    UNKNOWN = "unknown"


class SwingPhaseData(BaseModel):
    """Swing phase data for a single frame"""
    
    frame_number: int
    timestamp_ms: float
    phase: SwingPhase
    confidence: float = Field(..., ge=0, le=1, description="Phase detection confidence")
    wrist_velocity: float = 0.0
    shoulder_velocity: float = 0.0
    hip_velocity: float = 0.0
    
    def to_dict(self):
        return {
            "frame_number": self.frame_number,
            "timestamp_ms": round(self.timestamp_ms, 2),
            "phase": self.phase.value,
            "confidence": round(self.confidence, 2),
            "wrist_velocity": round(self.wrist_velocity, 2),
            "shoulder_velocity": round(self.shoulder_velocity, 2),
            "hip_velocity": round(self.hip_velocity, 2)
        }


class PhaseTimingMetrics(BaseModel):
    """Timing metrics for swing phases"""
    
    setup_duration_ms: float = 0.0
    takeaway_duration_ms: float = 0.0
    backswing_duration_ms: float = 0.0
    top_duration_ms: float = 0.0
    downswing_duration_ms: float = 0.0
    impact_duration_ms: float = 0.0
    follow_through_duration_ms: float = 0.0
    finish_duration_ms: float = 0.0
    
    total_swing_duration_ms: float = 0.0
    backswing_time_ms: float = 0.0
    downswing_time_ms: float = 0.0
    tempo_ratio: float = Field(..., description="Backswing to downswing ratio (ideal ~3:1)")
    transition_speed: float = 0.0
    
    # Frame ranges for each phase
    setup_frames: Optional[tuple] = None
    takeaway_frames: Optional[tuple] = None
    backswing_frames: Optional[tuple] = None
    top_frames: Optional[tuple] = None
    downswing_frames: Optional[tuple] = None
    impact_frame: Optional[int] = None
    follow_through_frames: Optional[tuple] = None
    finish_frames: Optional[tuple] = None
    
    class Config:
        arbitrary_types_allowed = True
    
    def to_dict(self):
        return {
            "setup_duration_ms": round(self.setup_duration_ms, 2),
            "takeaway_duration_ms": round(self.takeaway_duration_ms, 2),
            "backswing_duration_ms": round(self.backswing_duration_ms, 2),
            "top_duration_ms": round(self.top_duration_ms, 2),
            "downswing_duration_ms": round(self.downswing_duration_ms, 2),
            "impact_duration_ms": round(self.impact_duration_ms, 2),
            "follow_through_duration_ms": round(self.follow_through_duration_ms, 2),
            "finish_duration_ms": round(self.finish_duration_ms, 2),
            "total_swing_duration_ms": round(self.total_swing_duration_ms, 2),
            "backswing_time_ms": round(self.backswing_time_ms, 2),
            "downswing_time_ms": round(self.downswing_time_ms, 2),
            "tempo_ratio": round(self.tempo_ratio, 2),
            "transition_speed": round(self.transition_speed, 2),
            "impact_frame": self.impact_frame
        }
