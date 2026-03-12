"""Video-related data models"""
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime
import numpy as np


class VideoMetadata(BaseModel):
    """Metadata for uploaded video"""
    
    filename: str
    file_size_mb: float
    duration_sec: float
    fps: float
    width: int
    height: int
    total_frames: int
    format: str
    uploaded_at: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class Frame(BaseModel):
    """Individual video frame data"""
    
    frame_number: int
    timestamp_ms: float
    width: int
    height: int
    is_valid: bool = True
    blur_score: Optional[float] = None
    brightness_score: Optional[float] = None
    
    class Config:
        arbitrary_types_allowed = True
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            "frame_number": self.frame_number,
            "timestamp_ms": self.timestamp_ms,
            "width": self.width,
            "height": self.height,
            "is_valid": self.is_valid,
            "blur_score": self.blur_score,
            "brightness_score": self.brightness_score
        }
