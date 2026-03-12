"""Swing phase detection module"""
import numpy as np
from typing import List, Optional, Dict, Tuple
import logging

from models.pose import PoseData
from models.biomechanics import BiomechanicalData
from models.swing_phase import SwingPhase, SwingPhaseData, PhaseTimingMetrics
from biomechanics.utils import calculate_velocity

logger = logging.getLogger(__name__)


class SwingPhaseDetector:
    """Detect golf swing phases using rule-based analysis"""
    
    def __init__(self):
        """Initialize detector"""
        self.phase_history = []
    
    def detect_phases(
        self,
        pose_sequence: List[PoseData],
        bio_sequence: List[Optional[BiomechanicalData]]
    ) -> Tuple[List[SwingPhaseData], PhaseTimingMetrics]:
        """
        Detect swing phases for entire sequence
        
        Args:
            pose_sequence: List of PoseData objects
            bio_sequence: List of BiomechanicalData objects
            
        Returns:
            (List of SwingPhaseData, PhaseTimingMetrics)
        """
        if not pose_sequence or not bio_sequence:
            logger.warning("Empty pose or biomechanics sequence")
            return [], PhaseTimingMetrics(tempo_ratio=0.0)
        
        # Calculate velocities
        wrist_velocities = self._calculate_wrist_velocities(pose_sequence)
        shoulder_velocities = self._calculate_shoulder_velocities(bio_sequence)
        hip_velocities = self._calculate_hip_velocities(bio_sequence)
        
        # Detect phases
        phase_data = self._rule_based_detection(
            pose_sequence,
            bio_sequence,
            wrist_velocities,
            shoulder_velocities,
            hip_velocities
        )
        
        # Calculate timing metrics
        timing_metrics = self._calculate_timing_metrics(phase_data)
        
        logger.info(f"Detected {len(phase_data)} phase transitions")
        return phase_data, timing_metrics
    
    def _calculate_wrist_velocities(self, pose_sequence: List[PoseData]) -> List[float]:
        """Calculate wrist velocities across frames"""
        velocities = [0.0]  # First frame has zero velocity
        
        # Use right wrist (index 16) for right-handed golfer
        for i in range(1, len(pose_sequence)):
            prev_pose = pose_sequence[i - 1]
            curr_pose = pose_sequence[i]
            
            if not prev_pose or not curr_pose:
                velocities.append(0.0)
                continue
            
            prev_wrist = prev_pose.get_landmark_coords(16)  # Right wrist
            curr_wrist = curr_pose.get_landmark_coords(16)
            
            if prev_wrist and curr_wrist:
                time_diff = curr_pose.timestamp_ms - prev_pose.timestamp_ms
                velocity = calculate_velocity(
                    (prev_wrist[0], prev_wrist[1]),
                    (curr_wrist[0], curr_wrist[1]),
                    time_diff
                )
                velocities.append(velocity)
            else:
                velocities.append(0.0)
        
        return velocities
    
    def _calculate_shoulder_velocities(
        self,
        bio_sequence: List[Optional[BiomechanicalData]]
    ) -> List[float]:
        """Calculate shoulder rotation velocities"""
        velocities = [0.0]
        
        for i in range(1, len(bio_sequence)):
            prev_bio = bio_sequence[i - 1]
            curr_bio = bio_sequence[i]
            
            if not prev_bio or not curr_bio:
                velocities.append(0.0)
                continue
            
            rotation_diff = abs(
                curr_bio.rotation.shoulder_rotation - prev_bio.rotation.shoulder_rotation
            )
            time_diff = curr_bio.timestamp_ms - prev_bio.timestamp_ms
            
            if time_diff > 0:
                velocity = (rotation_diff / time_diff) * 1000  # degrees per second
                velocities.append(velocity)
            else:
                velocities.append(0.0)
        
        return velocities
    
    def _calculate_hip_velocities(
        self,
        bio_sequence: List[Optional[BiomechanicalData]]
    ) -> List[float]:
        """Calculate hip rotation velocities"""
        velocities = [0.0]
        
        for i in range(1, len(bio_sequence)):
            prev_bio = bio_sequence[i - 1]
            curr_bio = bio_sequence[i]
            
            if not prev_bio or not curr_bio:
                velocities.append(0.0)
                continue
            
            rotation_diff = abs(
                curr_bio.rotation.hip_rotation - prev_bio.rotation.hip_rotation
            )
            time_diff = curr_bio.timestamp_ms - prev_bio.timestamp_ms
            
            if time_diff > 0:
                velocity = (rotation_diff / time_diff) * 1000
                velocities.append(velocity)
            else:
                velocities.append(0.0)
        
        return velocities
    
    def _rule_based_detection(
        self,
        pose_sequence: List[PoseData],
        bio_sequence: List[Optional[BiomechanicalData]],
        wrist_vel: List[float],
        shoulder_vel: List[float],
        hip_vel: List[float]
    ) -> List[SwingPhaseData]:
        """
        Rule-based phase detection
        
        Phases:
        - SETUP: Low velocity, minimal rotation
        - TAKEAWAY: Increasing wrist velocity, beginning rotation
        - BACKSWING: High shoulder rotation, moderate velocity
        - TOP: Velocity drops, max rotation reached
        - DOWNSWING: Rapidly increasing velocity, decreasing rotation
        - IMPACT: Peak wrist velocity
        - FOLLOW_THROUGH: Decreasing velocity, continued rotation
        - FINISH: Low velocity, stable position
        """
        phase_data = []
        current_phase = SwingPhase.SETUP
        
        # Thresholds
        LOW_VEL_THRESHOLD = 0.5
        MED_VEL_THRESHOLD = 2.0
        HIGH_VEL_THRESHOLD = 5.0
        MIN_ROTATION_THRESHOLD = 20.0
        MAX_ROTATION_THRESHOLD = 60.0
        
        for i, (pose, bio) in enumerate(zip(pose_sequence, bio_sequence)):
            if not bio:
                phase_data.append(SwingPhaseData(
                    frame_number=pose.frame_number,
                    timestamp_ms=pose.timestamp_ms,
                    phase=SwingPhase.UNKNOWN,
                    confidence=0.0
                ))
                continue
            
            w_vel = wrist_vel[i] if i < len(wrist_vel) else 0.0
            s_vel = shoulder_vel[i] if i < len(shoulder_vel) else 0.0
            h_vel = hip_vel[i] if i < len(hip_vel) else 0.0
            
            shoulder_rot = abs(bio.rotation.shoulder_rotation)
            
            # Phase detection logic
            if current_phase == SwingPhase.SETUP:
                if w_vel > LOW_VEL_THRESHOLD and shoulder_rot > 5.0:
                    current_phase = SwingPhase.TAKEAWAY
            
            elif current_phase == SwingPhase.TAKEAWAY:
                if shoulder_rot > MIN_ROTATION_THRESHOLD:
                    current_phase = SwingPhase.BACKSWING
            
            elif current_phase == SwingPhase.BACKSWING:
                if shoulder_rot > MAX_ROTATION_THRESHOLD and w_vel < MED_VEL_THRESHOLD:
                    current_phase = SwingPhase.TOP
            
            elif current_phase == SwingPhase.TOP:
                if w_vel > HIGH_VEL_THRESHOLD:
                    current_phase = SwingPhase.DOWNSWING
            
            elif current_phase == SwingPhase.DOWNSWING:
                # Detect impact as peak velocity
                if i > 0 and w_vel > wrist_vel[i-1] * 1.2:
                    # Check if this is near peak
                    if i < len(wrist_vel) - 1 and w_vel > wrist_vel[i+1]:
                        current_phase = SwingPhase.IMPACT
            
            elif current_phase == SwingPhase.IMPACT:
                if w_vel < HIGH_VEL_THRESHOLD:
                    current_phase = SwingPhase.FOLLOW_THROUGH
            
            elif current_phase == SwingPhase.FOLLOW_THROUGH:
                if w_vel < LOW_VEL_THRESHOLD:
                    current_phase = SwingPhase.FINISH
            
            # Calculate confidence based on velocity and rotation consistency
            confidence = self._calculate_phase_confidence(
                current_phase, w_vel, shoulder_rot
            )
            
            phase_data.append(SwingPhaseData(
                frame_number=pose.frame_number,
                timestamp_ms=pose.timestamp_ms,
                phase=current_phase,
                confidence=confidence,
                wrist_velocity=w_vel,
                shoulder_velocity=s_vel,
                hip_velocity=h_vel
            ))
        
        return phase_data
    
    def _calculate_phase_confidence(
        self,
        phase: SwingPhase,
        wrist_vel: float,
        shoulder_rot: float
    ) -> float:
        """Calculate confidence for phase detection"""
        # Simple heuristic - can be improved
        if phase == SwingPhase.SETUP:
            return 0.9 if wrist_vel < 1.0 else 0.5
        elif phase == SwingPhase.IMPACT:
            return 0.8 if wrist_vel > 5.0 else 0.6
        elif phase == SwingPhase.TOP:
            return 0.8 if shoulder_rot > 60.0 else 0.6
        else:
            return 0.75
    
    def _calculate_timing_metrics(
        self,
        phase_data: List[SwingPhaseData]
    ) -> PhaseTimingMetrics:
        """Calculate timing metrics from phase data"""
        if not phase_data:
            return PhaseTimingMetrics(tempo_ratio=0.0)
        
        # Group frames by phase
        phase_groups: Dict[SwingPhase, List[SwingPhaseData]] = {}
        for data in phase_data:
            if data.phase not in phase_groups:
                phase_groups[data.phase] = []
            phase_groups[data.phase].append(data)
        
        # Calculate durations
        metrics = PhaseTimingMetrics(tempo_ratio=0.0)
        
        for phase, frames in phase_groups.items():
            if not frames:
                continue
            
            duration = frames[-1].timestamp_ms - frames[0].timestamp_ms
            frame_range = (frames[0].frame_number, frames[-1].frame_number)
            
            if phase == SwingPhase.SETUP:
                metrics.setup_duration_ms = duration
                metrics.setup_frames = frame_range
            elif phase == SwingPhase.TAKEAWAY:
                metrics.takeaway_duration_ms = duration
                metrics.takeaway_frames = frame_range
            elif phase == SwingPhase.BACKSWING:
                metrics.backswing_duration_ms = duration
                metrics.backswing_frames = frame_range
            elif phase == SwingPhase.TOP:
                metrics.top_duration_ms = duration
                metrics.top_frames = frame_range
            elif phase == SwingPhase.DOWNSWING:
                metrics.downswing_duration_ms = duration
                metrics.downswing_frames = frame_range
            elif phase == SwingPhase.IMPACT:
                metrics.impact_duration_ms = duration
                metrics.impact_frame = frames[0].frame_number
            elif phase == SwingPhase.FOLLOW_THROUGH:
                metrics.follow_through_duration_ms = duration
                metrics.follow_through_frames = frame_range
            elif phase == SwingPhase.FINISH:
                metrics.finish_duration_ms = duration
                metrics.finish_frames = frame_range
        
        # Calculate total swing duration
        metrics.total_swing_duration_ms = (
            phase_data[-1].timestamp_ms - phase_data[0].timestamp_ms
        )
        
        # Calculate backswing and downswing times
        metrics.backswing_time_ms = (
            metrics.takeaway_duration_ms +
            metrics.backswing_duration_ms +
            metrics.top_duration_ms
        )
        
        metrics.downswing_time_ms = (
            metrics.downswing_duration_ms +
            metrics.impact_duration_ms
        )
        
        # Calculate tempo ratio (ideal is ~3:1)
        if metrics.downswing_time_ms > 0:
            metrics.tempo_ratio = metrics.backswing_time_ms / metrics.downswing_time_ms
        else:
            metrics.tempo_ratio = 0.0
        
        # Calculate transition speed (top to impact)
        if metrics.impact_frame and metrics.top_frames:
            transition_frames = metrics.impact_frame - metrics.top_frames[1]
            metrics.transition_speed = transition_frames
        
        return metrics
    
    def detect_phase_realtime(
        self,
        recent_biomech: List[BiomechanicalData],
        current_phase: str = "setup"
    ) -> Dict:
        """
        Detect current swing phase in real-time using recent frames
        
        Args:
            recent_biomech: Last 5-10 biomechanical data frames
            current_phase: Current phase name
            
        Returns:
            Dict with phase name and confidence
        """
        if not recent_biomech or len(recent_biomech) < 2:
            return {'phase': current_phase, 'confidence': 0.5}
        
        # Get latest data
        latest = recent_biomech[-1]
        
        # Calculate velocities from recent frames
        wrist_vel = 0.0
        shoulder_vel = 0.0
        
        if len(recent_biomech) >= 2:
            prev = recent_biomech[-2]
            
            # Estimate velocities (simplified)
            if latest.arms and prev.arms:
                # Use wrist hinge angle for velocity estimation
                wrist_vel = abs(latest.arms.left_wrist_hinge - prev.arms.left_wrist_hinge)
            
            if latest.rotation and prev.rotation:
                shoulder_vel = abs(latest.rotation.shoulder_rotation - prev.rotation.shoulder_rotation)
        
        # Phase transition logic
        phase = current_phase
        confidence = 0.7
        
        if current_phase == "setup":
            if wrist_vel > 0.5 or shoulder_vel > 20:
                phase = "takeaway"
                confidence = 0.75
        
        elif current_phase == "takeaway":
            if shoulder_vel > 50:
                phase = "backswing"
                confidence = 0.75
        
        elif current_phase == "backswing":
            if wrist_vel < 0.5 and shoulder_vel < 30:
                phase = "top"
                confidence = 0.8
        
        elif current_phase == "top":
            if wrist_vel > 1.0 or shoulder_vel > 100:
                phase = "downswing"
                confidence = 0.8
        
        elif current_phase == "downswing":
            if wrist_vel > 3.0:
                phase = "impact"
                confidence = 0.9
        
        elif current_phase == "impact":
            if wrist_vel < 1.0:
                phase = "follow_through"
                confidence = 0.85
        
        elif current_phase == "follow_through":
            if wrist_vel < 0.3 and shoulder_vel < 20:
                phase = "finish"
                confidence = 0.9
        
        return {
            'phase': phase,
            'confidence': confidence,
            'wrist_velocity': wrist_vel,
            'shoulder_velocity': shoulder_vel
        }
