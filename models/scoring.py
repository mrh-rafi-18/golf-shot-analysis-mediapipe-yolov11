"""Scoring and benchmarking data models"""
from pydantic import BaseModel, Field
from typing import Optional, Dict


class ScoreCard(BaseModel):
    """Complete scoring for swing analysis"""
    
    overall_score: float = Field(..., ge=0, le=100, description="Overall swing score")
    tempo_score: float = Field(..., ge=0, le=100)
    power_score: float = Field(..., ge=0, le=100)
    balance_score: float = Field(..., ge=0, le=100)
    consistency_score: float = Field(..., ge=0, le=100)
    mechanics_score: float = Field(..., ge=0, le=100)
    
    # Component breakdowns
    rotation_quality: float = Field(0.0, ge=0, le=100)
    posture_quality: float = Field(0.0, ge=0, le=100)
    timing_quality: float = Field(0.0, ge=0, le=100)
    sequencing_quality: float = Field(0.0, ge=0, le=100)
    
    # Performance level
    skill_level: str = "beginner"  # beginner, intermediate, advanced, pro
    percentile: Optional[float] = None
    
    def calculate_overall_score(
        self,
        tempo_weight: float = 0.2,
        power_weight: float = 0.25,
        balance_weight: float = 0.25,
        consistency_weight: float = 0.3
    ):
        """Calculate weighted overall score"""
        self.overall_score = (
            self.tempo_score * tempo_weight +
            self.power_score * power_weight +
            self.balance_score * balance_weight +
            self.consistency_score * consistency_weight
        )
        
        # Determine skill level
        if self.overall_score >= 85:
            self.skill_level = "pro"
        elif self.overall_score >= 70:
            self.skill_level = "advanced"
        elif self.overall_score >= 50:
            self.skill_level = "intermediate"
        else:
            self.skill_level = "beginner"
    
    def to_dict(self):
        return {
            "overall_score": round(self.overall_score, 2),
            "tempo_score": round(self.tempo_score, 2),
            "power_score": round(self.power_score, 2),
            "balance_score": round(self.balance_score, 2),
            "consistency_score": round(self.consistency_score, 2),
            "mechanics_score": round(self.mechanics_score, 2),
            "rotation_quality": round(self.rotation_quality, 2),
            "posture_quality": round(self.posture_quality, 2),
            "timing_quality": round(self.timing_quality, 2),
            "sequencing_quality": round(self.sequencing_quality, 2),
            "skill_level": self.skill_level,
            "percentile": round(self.percentile, 2) if self.percentile else None
        }


class BenchmarkData(BaseModel):
    """Benchmark ranges for different skill levels"""
    
    metric_name: str
    beginner_range: tuple = (0.0, 40.0)
    intermediate_range: tuple = (40.0, 70.0)
    advanced_range: tuple = (70.0, 85.0)
    pro_range: tuple = (85.0, 100.0)
    
    class Config:
        arbitrary_types_allowed = True
    
    def get_level(self, value: float) -> str:
        """Determine skill level for a given value"""
        if self.pro_range[0] <= value <= self.pro_range[1]:
            return "pro"
        elif self.advanced_range[0] <= value < self.advanced_range[1]:
            return "advanced"
        elif self.intermediate_range[0] <= value < self.intermediate_range[1]:
            return "intermediate"
        else:
            return "beginner"
