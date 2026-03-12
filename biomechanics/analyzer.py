"""Biomechanical analysis module"""
import numpy as np
from typing import List, Optional, Tuple
import logging

from models.pose import PoseData
from models.biomechanics import (
    RotationMetrics,
    BalanceMetrics,
    ArmMetrics,
    LowerBodyMetrics,
    BiomechanicalData
)
from .utils import (
    calculate_angle,
    calculate_rotation_angle,
    calculate_distance,
    calculate_center_of_mass
)

logger = logging.getLogger(__name__)


class BiomechanicsAnalyzer:
    """Analyze biomechanical metrics from pose data"""
    
    # MediaPipe landmark indices
    NOSE = 0
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    
    def __init__(self):
        """Initialize analyzer"""
        self.reference_head_pos = None
    
    def analyze_frame(
        self,
        pose_data: PoseData,
        image_width: int = 720,
        image_height: int = 1280
    ) -> Optional[BiomechanicalData]:
        """
        Analyze biomechanics for a single frame
        
        Args:
            pose_data: PoseData object
            image_width: Image width for coordinate conversion
            image_height: Image height for coordinate conversion
            
        Returns:
            BiomechanicalData object or None
        """
        if not pose_data.detected:
            return None
        
        try:
            # Extract rotation metrics
            rotation = self._calculate_rotation_metrics(pose_data, image_width, image_height)
            
            # Extract balance metrics
            balance = self._calculate_balance_metrics(pose_data, image_width, image_height)
            
            # Extract arm metrics
            arms = self._calculate_arm_metrics(pose_data, image_width, image_height)
            
            # Extract lower body metrics
            lower_body = self._calculate_lower_body_metrics(pose_data, image_width, image_height)
            
            # Calculate torso tilt
            torso_tilt = self._calculate_torso_tilt(pose_data)
            
            # Calculate spine angle
            spine_angle = self._calculate_spine_angle(pose_data)
            
            return BiomechanicalData(
                frame_number=pose_data.frame_number,
                timestamp_ms=pose_data.timestamp_ms,
                rotation=rotation,
                balance=balance,
                arms=arms,
                lower_body=lower_body,
                torso_tilt=torso_tilt,
                spine_angle=spine_angle
            )
        
        except Exception as e:
            logger.error(f"Error analyzing frame {pose_data.frame_number}: {e}")
            return None
    
    def _calculate_rotation_metrics(
        self,
        pose_data: PoseData,
        width: int,
        height: int
    ) -> RotationMetrics:
        """Calculate shoulder and hip rotation"""
        # Get shoulder landmarks
        left_shoulder = pose_data.get_landmark_coords(self.LEFT_SHOULDER)
        right_shoulder = pose_data.get_landmark_coords(self.RIGHT_SHOULDER)
        
        # Get hip landmarks
        left_hip = pose_data.get_landmark_coords(self.LEFT_HIP)
        right_hip = pose_data.get_landmark_coords(self.RIGHT_HIP)
        
        # Convert to pixel coordinates
        ls_px = (left_shoulder[0] * width, left_shoulder[1] * height)
        rs_px = (right_shoulder[0] * width, right_shoulder[1] * height)
        lh_px = (left_hip[0] * width, left_hip[1] * height)
        rh_px = (right_hip[0] * width, right_hip[1] * height)
        
        # Calculate rotation angles
        shoulder_rotation = calculate_rotation_angle(ls_px, rs_px)
        hip_rotation = calculate_rotation_angle(lh_px, rh_px)
        
        # Calculate X-Factor (shoulder-hip separation)
        x_factor = abs(shoulder_rotation - hip_rotation)
        
        return RotationMetrics(
            shoulder_rotation=shoulder_rotation,
            hip_rotation=hip_rotation,
            x_factor=x_factor
        )
    
    def _calculate_balance_metrics(
        self,
        pose_data: PoseData,
        width: int,
        height: int
    ) -> BalanceMetrics:
        """Calculate balance and stability metrics"""
        # Get head position (nose)
        nose = pose_data.get_landmark_coords(self.NOSE)
        nose_px = (nose[0] * width, nose[1] * height)
        
        # Initialize reference if not set
        if self.reference_head_pos is None:
            self.reference_head_pos = nose_px
        
        # Calculate head movement
        head_movement_x = abs(nose_px[0] - self.reference_head_pos[0])
        head_movement_y = abs(nose_px[1] - self.reference_head_pos[1])
        total_head_movement = calculate_distance(nose_px, self.reference_head_pos)
        
        # Calculate center of mass (simplified)
        left_shoulder = pose_data.get_landmark_coords(self.LEFT_SHOULDER)
        right_shoulder = pose_data.get_landmark_coords(self.RIGHT_SHOULDER)
        left_hip = pose_data.get_landmark_coords(self.LEFT_HIP)
        right_hip = pose_data.get_landmark_coords(self.RIGHT_HIP)
        
        points = [
            (left_shoulder[0] * width, left_shoulder[1] * height),
            (right_shoulder[0] * width, right_shoulder[1] * height),
            (left_hip[0] * width, left_hip[1] * height),
            (right_hip[0] * width, right_hip[1] * height)
        ]
        
        com = calculate_center_of_mass(points)
        
        # Calculate lateral sway (horizontal COM movement)
        lateral_sway = abs(com[0] - width / 2)
        
        # Calculate balance score (inverse of head movement)
        balance_score = max(0, 100 - (total_head_movement / 5.0))
        
        return BalanceMetrics(
            head_movement_x=head_movement_x,
            head_movement_y=head_movement_y,
            total_head_movement=total_head_movement,
            lateral_sway=lateral_sway,
            center_of_mass_x=com[0],
            center_of_mass_y=com[1],
            balance_score=balance_score
        )
    
    def _calculate_arm_metrics(
        self,
        pose_data: PoseData,
        width: int,
        height: int
    ) -> ArmMetrics:
        """Calculate arm and wrist mechanics"""
        # Get arm landmarks
        left_shoulder = pose_data.get_landmark_coords(self.LEFT_SHOULDER)
        right_shoulder = pose_data.get_landmark_coords(self.RIGHT_SHOULDER)
        left_elbow = pose_data.get_landmark_coords(self.LEFT_ELBOW)
        right_elbow = pose_data.get_landmark_coords(self.RIGHT_ELBOW)
        left_wrist = pose_data.get_landmark_coords(self.LEFT_WRIST)
        right_wrist = pose_data.get_landmark_coords(self.RIGHT_WRIST)
        
        # Convert to pixel coordinates
        ls_px = (left_shoulder[0] * width, left_shoulder[1] * height)
        rs_px = (right_shoulder[0] * width, right_shoulder[1] * height)
        le_px = (left_elbow[0] * width, left_elbow[1] * height)
        re_px = (right_elbow[0] * width, right_elbow[1] * height)
        lw_px = (left_wrist[0] * width, left_wrist[1] * height)
        rw_px = (right_wrist[0] * width, right_wrist[1] * height)
        
        # Calculate elbow angles
        left_elbow_angle = calculate_angle(ls_px, le_px, lw_px)
        right_elbow_angle = calculate_angle(rs_px, re_px, rw_px)
        
        # Calculate wrist hinge (simplified - using elbow-wrist-hand angle)
        # Since we don't have hand landmarks, use elbow-wrist angle
        left_wrist_hinge = 180.0 - left_elbow_angle
        right_wrist_hinge = 180.0 - right_elbow_angle
        
        return ArmMetrics(
            left_elbow_angle=left_elbow_angle,
            right_elbow_angle=right_elbow_angle,
            left_wrist_hinge=left_wrist_hinge,
            right_wrist_hinge=right_wrist_hinge
        )
    
    def _calculate_lower_body_metrics(
        self,
        pose_data: PoseData,
        width: int,
        height: int
    ) -> LowerBodyMetrics:
        """Calculate lower body mechanics"""
        # Get lower body landmarks
        left_hip = pose_data.get_landmark_coords(self.LEFT_HIP)
        right_hip = pose_data.get_landmark_coords(self.RIGHT_HIP)
        left_knee = pose_data.get_landmark_coords(self.LEFT_KNEE)
        right_knee = pose_data.get_landmark_coords(self.RIGHT_KNEE)
        left_ankle = pose_data.get_landmark_coords(self.LEFT_ANKLE)
        right_ankle = pose_data.get_landmark_coords(self.RIGHT_ANKLE)
        
        # Convert to pixel coordinates
        lh_px = (left_hip[0] * width, left_hip[1] * height)
        rh_px = (right_hip[0] * width, right_hip[1] * height)
        lk_px = (left_knee[0] * width, left_knee[1] * height)
        rk_px = (right_knee[0] * width, right_knee[1] * height)
        la_px = (left_ankle[0] * width, left_ankle[1] * height)
        ra_px = (right_ankle[0] * width, right_ankle[1] * height)
        
        # Calculate knee flex angles
        left_knee_flex = calculate_angle(lh_px, lk_px, la_px)
        right_knee_flex = calculate_angle(rh_px, rk_px, ra_px)
        
        # Calculate weight shift (hip position relative to ankles)
        ankle_center = calculate_center_of_mass([la_px, ra_px])
        hip_center = calculate_center_of_mass([lh_px, rh_px])
        weight_shift = hip_center[0] - ankle_center[0]
        
        return LowerBodyMetrics(
            left_knee_flex=left_knee_flex,
            right_knee_flex=right_knee_flex,
            weight_shift=weight_shift
        )
    
    def _calculate_torso_tilt(self, pose_data: PoseData) -> float:
        """Calculate torso tilt angle"""
        # Get shoulder and hip centers
        left_shoulder = pose_data.get_landmark_coords(self.LEFT_SHOULDER)
        right_shoulder = pose_data.get_landmark_coords(self.RIGHT_SHOULDER)
        left_hip = pose_data.get_landmark_coords(self.LEFT_HIP)
        right_hip = pose_data.get_landmark_coords(self.RIGHT_HIP)
        
        shoulder_center = calculate_center_of_mass([left_shoulder, right_shoulder])
        hip_center = calculate_center_of_mass([left_hip, right_hip])
        
        # Calculate tilt from vertical
        dx = shoulder_center[0] - hip_center[0]
        dy = shoulder_center[1] - hip_center[1]
        
        if dy == 0:
            return 0.0
        
        tilt = np.degrees(np.arctan(dx / dy))
        return tilt
    
    def _calculate_spine_angle(self, pose_data: PoseData) -> float:
        """Calculate spine angle"""
        # Similar to torso tilt but measured differently
        nose = pose_data.get_landmark_coords(self.NOSE)
        left_hip = pose_data.get_landmark_coords(self.LEFT_HIP)
        right_hip = pose_data.get_landmark_coords(self.RIGHT_HIP)
        
        hip_center = calculate_center_of_mass([left_hip, right_hip])
        
        # Calculate angle from vertical
        dx = nose[0] - hip_center[0]
        dy = nose[1] - hip_center[1]
        
        if dy == 0:
            return 90.0
        
        angle = np.degrees(np.arctan(dx / dy))
        return angle
    
    def batch_analyze(
        self,
        pose_sequence: List[PoseData],
        image_width: int = 720,
        image_height: int = 1280
    ) -> List[Optional[BiomechanicalData]]:
        """
        Analyze biomechanics for a sequence of poses
        
        Args:
            pose_sequence: List of PoseData objects
            image_width: Image width
            image_height: Image height
            
        Returns:
            List of BiomechanicalData objects
        """
        # Reset reference position
        self.reference_head_pos = None
        
        results = []
        for pose_data in pose_sequence:
            bio_data = self.analyze_frame(pose_data, image_width, image_height)
            results.append(bio_data)
        
        # Calculate max values
        self._calculate_max_values(results)
        
        logger.info(f"Analyzed {len(results)} frames")
        return results
    
    def _calculate_max_values(self, bio_sequence: List[Optional[BiomechanicalData]]):
        """Calculate maximum values across the sequence"""
        valid_data = [b for b in bio_sequence if b is not None]
        
        if not valid_data:
            return
        
        max_shoulder = max(abs(b.rotation.shoulder_rotation) for b in valid_data)
        max_hip = max(abs(b.rotation.hip_rotation) for b in valid_data)
        max_x_factor = max(b.rotation.x_factor for b in valid_data)
        
        for bio_data in valid_data:
            bio_data.rotation.max_shoulder_rotation = max_shoulder
            bio_data.rotation.max_hip_rotation = max_hip
            bio_data.rotation.max_x_factor = max_x_factor
