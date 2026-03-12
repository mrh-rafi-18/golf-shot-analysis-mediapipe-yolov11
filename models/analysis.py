"""Analysis request and response models"""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from enum import Enum
from datetime import datetime


class AnalysisStatus(str, Enum):
    """Analysis job status"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class AnalysisRequest(BaseModel):
    """Request model for swing analysis"""
    
    video_path: str
    job_id: str
    language: str = "en"  # en, bn, banglish
    include_coaching: bool = True
    include_drills: bool = True
    compare_to_benchmark: bool = True
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }

class drills(BaseModel):
    """Drills and performing step"""

    drill_name: str
    execution_step: List[str]=[]


class CoachingFeedback(BaseModel):
    """AI-generated coaching feedback"""
    
    overall_summary: str
    key_strengths: List[str] = []
    improvement_areas: List[str] = []
    coaching_tips: List[str] = []
    practice_focus: List[str] = []
    drill_recommendations: List[drills]=[]
    
    def to_dict(self):
        return {
            "overall_summary": self.overall_summary,
            "key_strengths": self.key_strengths,
            "improvement_areas": self.improvement_areas,
            "coaching_tips": self.coaching_tips,
            "practice_focus": self.practice_focus,
            "drill_recommendations": self.drill_recommendations
        }


class AnalysisResponse(BaseModel):
    """Complete analysis response"""
    
    job_id: str
    status: AnalysisStatus
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    
    # Video metadata
    video_metadata: Optional[Dict] = None
    
    # Analysis results
    swing_phases: Optional[List[Dict]] = None
    phase_timing: Optional[Dict] = None
    biomechanics: Optional[List[Dict]] = None
    detected_faults: Optional[Dict] = None
    scores: Optional[Dict] = None
    coaching_feedback: Optional[Dict] = None
    
    # Processing info
    total_frames_processed: int = 0
    processing_time_sec: float = 0.0
    error_message: Optional[str] = None
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }
    
    def to_dict(self):
        """Convert to dictionary for JSON serialization"""
        return {
            "job_id": self.job_id,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "video_metadata": self.video_metadata,
            "swing_phases": self.swing_phases,
            "phase_timing": self.phase_timing,
            "biomechanics": self.biomechanics,
            "detected_faults": self.detected_faults,
            "scores": self.scores,
            "coaching_feedback": self.coaching_feedback,
            "total_frames_processed": self.total_frames_processed,
            "processing_time_sec": round(self.processing_time_sec, 2),
            "error_message": self.error_message
        }
