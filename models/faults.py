"""Fault detection data models"""
from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum


class FaultType(str, Enum):
    """Types of swing faults"""
    OVER_THE_TOP = "over_the_top"
    EARLY_EXTENSION = "early_extension"
    CASTING = "casting"
    REVERSE_PIVOT = "reverse_pivot"
    HEAD_MOVEMENT = "head_movement"
    POOR_WEIGHT_TRANSFER = "poor_weight_transfer"
    FLAT_SWING_PLANE = "flat_swing_plane"
    STEEP_SWING_PLANE = "steep_swing_plane"
    LOSS_OF_POSTURE = "loss_of_posture"
    CHICKEN_WING = "chicken_wing"
    SWAY = "sway"
    SLIDE = "slide"


class Fault(BaseModel):
    """Individual fault detection"""
    
    fault_type: FaultType
    severity: float = Field(..., ge=0, le=1, description="Fault severity (0=minor, 1=severe)")
    confidence: float = Field(..., ge=0, le=1, description="Detection confidence")
    frame_range: tuple = Field(..., description="(start_frame, end_frame) where fault occurs")
    description: str
    impact: str = Field(..., description="Impact on swing performance")
    
    class Config:
        arbitrary_types_allowed = True
    
    def to_dict(self):
        return {
            "fault_type": self.fault_type.value,
            "severity": round(self.severity, 2),
            "confidence": round(self.confidence, 2),
            "frame_range": self.frame_range,
            "description": self.description,
            "impact": self.impact
        }


class FaultData(BaseModel):
    """Complete fault detection results"""
    
    detected_faults: List[Fault] = []
    total_faults: int = 0
    critical_faults: List[Fault] = []
    moderate_faults: List[Fault] = []
    minor_faults: List[Fault] = []
    fault_free: bool = True
    overall_fault_score: float = Field(..., ge=0, le=100, description="100=perfect, 0=many faults")
    
    def categorize_faults(self):
        """Categorize faults by severity"""
        self.critical_faults = [f for f in self.detected_faults if f.severity >= 0.7]
        self.moderate_faults = [f for f in self.detected_faults if 0.4 <= f.severity < 0.7]
        self.minor_faults = [f for f in self.detected_faults if f.severity < 0.4]
        self.total_faults = len(self.detected_faults)
        self.fault_free = self.total_faults == 0
    
    def to_dict(self):
        return {
            "detected_faults": [f.to_dict() for f in self.detected_faults],
            "total_faults": self.total_faults,
            "critical_faults": [f.to_dict() for f in self.critical_faults],
            "moderate_faults": [f.to_dict() for f in self.moderate_faults],
            "minor_faults": [f.to_dict() for f in self.minor_faults],
            "fault_free": self.fault_free,
            "overall_fault_score": round(self.overall_fault_score, 2)
        }
