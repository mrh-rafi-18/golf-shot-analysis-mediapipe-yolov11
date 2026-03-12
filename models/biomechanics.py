"""Biomechanical analysis data models"""
from pydantic import BaseModel, Field
from typing import Optional


class RotationMetrics(BaseModel):
    """Rotation metrics for shoulders and hips"""
    
    shoulder_rotation: float = Field(..., description="Shoulder rotation in degrees")
    hip_rotation: float = Field(..., description="Hip rotation in degrees")
    x_factor: float = Field(..., description="Separation between shoulders and hips")
    max_shoulder_rotation: float = 0.0
    max_hip_rotation: float = 0.0
    max_x_factor: float = 0.0
    
    def to_dict(self):
        return {
            "shoulder_rotation": round(self.shoulder_rotation, 2),
            "hip_rotation": round(self.hip_rotation, 2),
            "x_factor": round(self.x_factor, 2),
            "max_shoulder_rotation": round(self.max_shoulder_rotation, 2),
            "max_hip_rotation": round(self.max_hip_rotation, 2),
            "max_x_factor": round(self.max_x_factor, 2)
        }


class BalanceMetrics(BaseModel):
    """Balance and stability metrics"""
    
    head_movement_x: float = Field(..., description="Head horizontal movement in pixels")
    head_movement_y: float = Field(..., description="Head vertical movement in pixels")
    total_head_movement: float = Field(..., description="Total head displacement")
    lateral_sway: float = Field(..., description="Lateral body sway")
    center_of_mass_x: float = 0.0
    center_of_mass_y: float = 0.0
    balance_score: float = Field(..., ge=0, le=100)
    
    def to_dict(self):
        return {
            "head_movement_x": round(self.head_movement_x, 2),
            "head_movement_y": round(self.head_movement_y, 2),
            "total_head_movement": round(self.total_head_movement, 2),
            "lateral_sway": round(self.lateral_sway, 2),
            "center_of_mass_x": round(self.center_of_mass_x, 2),
            "center_of_mass_y": round(self.center_of_mass_y, 2),
            "balance_score": round(self.balance_score, 2)
        }


class ArmMetrics(BaseModel):
    """Arm and wrist mechanics"""
    
    left_elbow_angle: float = Field(..., description="Left elbow angle in degrees")
    right_elbow_angle: float = Field(..., description="Right elbow angle in degrees")
    left_wrist_hinge: float = Field(..., description="Left wrist hinge angle")
    right_wrist_hinge: float = Field(..., description="Right wrist hinge angle")
    lead_arm_extension: float = 0.0
    trail_arm_extension: float = 0.0
    
    def to_dict(self):
        return {
            "left_elbow_angle": round(self.left_elbow_angle, 2),
            "right_elbow_angle": round(self.right_elbow_angle, 2),
            "left_wrist_hinge": round(self.left_wrist_hinge, 2),
            "right_wrist_hinge": round(self.right_wrist_hinge, 2),
            "lead_arm_extension": round(self.lead_arm_extension, 2),
            "trail_arm_extension": round(self.trail_arm_extension, 2)
        }


class LowerBodyMetrics(BaseModel):
    """Lower body mechanics"""
    
    left_knee_flex: float = Field(..., description="Left knee flex angle in degrees")
    right_knee_flex: float = Field(..., description="Right knee flex angle in degrees")
    squat_depth: float = 0.0
    weight_shift: float = Field(..., description="Weight shift measurement")
    hip_tilt: float = 0.0
    
    def to_dict(self):
        return {
            "left_knee_flex": round(self.left_knee_flex, 2),
            "right_knee_flex": round(self.right_knee_flex, 2),
            "squat_depth": round(self.squat_depth, 2),
            "weight_shift": round(self.weight_shift, 2),
            "hip_tilt": round(self.hip_tilt, 2)
        }


class BiomechanicalData(BaseModel):
    """Complete biomechanical analysis for a frame"""
    
    frame_number: int
    timestamp_ms: float
    rotation: RotationMetrics
    balance: BalanceMetrics
    arms: ArmMetrics
    lower_body: LowerBodyMetrics
    torso_tilt: float = 0.0
    spine_angle: float = 0.0
    
    def to_dict(self):
        return {
            "frame_number": self.frame_number,
            "timestamp_ms": round(self.timestamp_ms, 2),
            "rotation": self.rotation.to_dict(),
            "balance": self.balance.to_dict(),
            "arms": self.arms.to_dict(),
            "lower_body": self.lower_body.to_dict(),
            "torso_tilt": round(self.torso_tilt, 2),
            "spine_angle": round(self.spine_angle, 2)
        }
