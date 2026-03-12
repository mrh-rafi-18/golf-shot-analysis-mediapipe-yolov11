"""Fault detection module"""
import numpy as np
from typing import List, Optional
import logging

from models.biomechanics import BiomechanicalData
from models.swing_phase import SwingPhaseData, SwingPhase
from models.faults import Fault, FaultType, FaultData
from core.config import settings

logger = logging.getLogger(__name__)


class FaultDetector:
    """Detect common golf swing faults"""
    
    def __init__(self):
        """Initialize fault detector"""
        self.detected_faults = []
    
    def detect_faults(
        self,
        bio_sequence: List[Optional[BiomechanicalData]],
        phase_sequence: List[SwingPhaseData]
    ) -> FaultData:
        """
        Detect faults in swing
        
        Args:
            bio_sequence: List of BiomechanicalData
            phase_sequence: List of SwingPhaseData
            
        Returns:
            FaultData object
        """
        self.detected_faults = []
        
        # Detect various faults
        self._detect_over_the_top(bio_sequence, phase_sequence)
        self._detect_early_extension(bio_sequence, phase_sequence)
        self._detect_casting(bio_sequence, phase_sequence)
        self._detect_reverse_pivot(bio_sequence, phase_sequence)
        self._detect_head_movement(bio_sequence)
        self._detect_poor_weight_transfer(bio_sequence, phase_sequence)
        self._detect_swing_plane_issues(bio_sequence, phase_sequence)
        self._detect_loss_of_posture(bio_sequence, phase_sequence)
        
        # Create fault data
        fault_data = FaultData(
            detected_faults=self.detected_faults,
            overall_fault_score=100.0
        )
        
        # Categorize and score
        fault_data.categorize_faults()
        fault_data.overall_fault_score = self._calculate_fault_score(fault_data)
        
        logger.info(f"Detected {fault_data.total_faults} faults")
        return fault_data
    
    def _detect_over_the_top(
        self,
        bio_sequence: List[Optional[BiomechanicalData]],
        phase_sequence: List[SwingPhaseData]
    ):
        """Detect over-the-top fault"""
        # Over-the-top: Shoulders rotate outward during downswing
        downswing_frames = [
            i for i, p in enumerate(phase_sequence)
            if p.phase == SwingPhase.DOWNSWING
        ]
        
        if not downswing_frames:
            return
        
        # Check shoulder rotation during downswing
        shoulder_rotations = []
        for i in downswing_frames:
            if bio_sequence[i]:
                shoulder_rotations.append(bio_sequence[i].rotation.shoulder_rotation)
        
        if not shoulder_rotations:
            return
        
        # Detect if shoulder rotation increases during downswing
        if len(shoulder_rotations) > 2:
            early = np.mean(shoulder_rotations[:len(shoulder_rotations)//2])
            late = np.mean(shoulder_rotations[len(shoulder_rotations)//2:])
            
            if late > early + settings.OVER_THE_TOP_THRESHOLD:
                severity = min((late - early) / 30.0, 1.0)
                self.detected_faults.append(Fault(
                    fault_type=FaultType.OVER_THE_TOP,
                    severity=severity,
                    confidence=0.8,
                    frame_range=(downswing_frames[0], downswing_frames[-1]),
                    description="Shoulders rotating outward during downswing (over-the-top)",
                    impact="Causes slice and loss of power"
                ))
    
    def _detect_early_extension(
        self,
        bio_sequence: List[Optional[BiomechanicalData]],
        phase_sequence: List[SwingPhaseData]
    ):
        """Detect early extension"""
        # Early extension: Hips thrust forward during downswing
        downswing_frames = [
            i for i, p in enumerate(phase_sequence)
            if p.phase == SwingPhase.DOWNSWING
        ]
        
        if not downswing_frames or len(downswing_frames) < 3:
            return
        
        # Check hip movement (weight shift)
        hip_shifts = []
        for i in downswing_frames:
            if bio_sequence[i]:
                hip_shifts.append(bio_sequence[i].lower_body.weight_shift)
        
        if not hip_shifts or len(hip_shifts) < 2:
            return
        
        # Check if hips move forward excessively
        shift_change = hip_shifts[-1] - hip_shifts[0]
        
        if shift_change > settings.EARLY_EXTENSION_THRESHOLD * 10:
            severity = min(shift_change / 100.0, 1.0)
            self.detected_faults.append(Fault(
                fault_type=FaultType.EARLY_EXTENSION,
                severity=severity,
                confidence=0.75,
                frame_range=(downswing_frames[0], downswing_frames[-1]),
                description="Hips thrusting forward during downswing (early extension)",
                impact="Inconsistent contact and loss of power"
            ))
    
    def _detect_casting(
        self,
        bio_sequence: List[Optional[BiomechanicalData]],
        phase_sequence: List[SwingPhaseData]
    ):
        """Detect casting (early release)"""
        # Casting: Wrist angle releases too early
        downswing_frames = [
            i for i, p in enumerate(phase_sequence)
            if p.phase == SwingPhase.DOWNSWING
        ]
        
        if not downswing_frames or len(downswing_frames) < 3:
            return
        
        # Check wrist angles
        wrist_angles = []
        for i in downswing_frames:
            if bio_sequence[i]:
                # Use right wrist hinge
                wrist_angles.append(bio_sequence[i].arms.right_wrist_hinge)
        
        if not wrist_angles or len(wrist_angles) < 2:
            return
        
        # Check if wrist releases early (angle increases too soon)
        early_angle = wrist_angles[0]
        mid_angle = wrist_angles[len(wrist_angles)//2] if len(wrist_angles) > 1 else early_angle
        
        if mid_angle < early_angle - settings.CASTING_THRESHOLD:
            severity = min((early_angle - mid_angle) / 40.0, 1.0)
            self.detected_faults.append(Fault(
                fault_type=FaultType.CASTING,
                severity=severity,
                confidence=0.7,
                frame_range=(downswing_frames[0], downswing_frames[len(downswing_frames)//2]),
                description="Wrist releasing too early (casting)",
                impact="Loss of power and inconsistent ball striking"
            ))
    
    def _detect_reverse_pivot(
        self,
        bio_sequence: List[Optional[BiomechanicalData]],
        phase_sequence: List[SwingPhaseData]
    ):
        """Detect reverse pivot"""
        # Reverse pivot: Weight stays on front foot during backswing
        backswing_frames = [
            i for i, p in enumerate(phase_sequence)
            if p.phase in [SwingPhase.BACKSWING, SwingPhase.TOP]
        ]
        
        if not backswing_frames:
            return
        
        # Check weight shift during backswing
        weight_shifts = []
        for i in backswing_frames:
            if bio_sequence[i]:
                weight_shifts.append(bio_sequence[i].lower_body.weight_shift)
        
        if not weight_shifts:
            return
        
        # In proper swing, weight should shift back (negative)
        avg_shift = np.mean(weight_shifts)
        
        if avg_shift > 10:  # Positive means weight stayed forward
            severity = min(avg_shift / 50.0, 1.0)
            self.detected_faults.append(Fault(
                fault_type=FaultType.REVERSE_PIVOT,
                severity=severity,
                confidence=0.7,
                frame_range=(backswing_frames[0], backswing_frames[-1]),
                description="Weight staying on front foot during backswing (reverse pivot)",
                impact="Reduces power and causes inconsistent contact"
            ))
    
    def _detect_head_movement(self, bio_sequence: List[Optional[BiomechanicalData]]):
        """Detect excessive head movement"""
        head_movements = []
        
        for bio in bio_sequence:
            if bio:
                head_movements.append(bio.balance.total_head_movement)
        
        if not head_movements:
            return
        
        max_head_movement = max(head_movements)
        
        if max_head_movement > settings.HEAD_MOVEMENT_THRESHOLD:
            severity = min(max_head_movement / 100.0, 1.0)
            self.detected_faults.append(Fault(
                fault_type=FaultType.HEAD_MOVEMENT,
                severity=severity,
                confidence=0.8,
                frame_range=(0, len(bio_sequence) - 1),
                description="Excessive head movement during swing",
                impact="Inconsistent contact and loss of balance"
            ))
    
    def _detect_poor_weight_transfer(
        self,
        bio_sequence: List[Optional[BiomechanicalData]],
        phase_sequence: List[SwingPhaseData]
    ):
        """Detect poor weight transfer"""
        # Check weight shift from backswing to downswing
        backswing_frames = [
            i for i, p in enumerate(phase_sequence)
            if p.phase == SwingPhase.BACKSWING
        ]
        
        downswing_frames = [
            i for i, p in enumerate(phase_sequence)
            if p.phase == SwingPhase.DOWNSWING
        ]
        
        if not backswing_frames or not downswing_frames:
            return
        
        # Get average weight shift in each phase
        back_shifts = [bio_sequence[i].lower_body.weight_shift 
                      for i in backswing_frames if bio_sequence[i]]
        down_shifts = [bio_sequence[i].lower_body.weight_shift 
                      for i in downswing_frames if bio_sequence[i]]
        
        if not back_shifts or not down_shifts:
            return
        
        avg_back = np.mean(back_shifts)
        avg_down = np.mean(down_shifts)
        
        # Should see significant shift from back to forward
        shift_change = avg_down - avg_back
        
        if shift_change < 20:  # Insufficient weight transfer
            severity = max(0.3, 1.0 - shift_change / 50.0)
            self.detected_faults.append(Fault(
                fault_type=FaultType.POOR_WEIGHT_TRANSFER,
                severity=severity,
                confidence=0.7,
                frame_range=(backswing_frames[0], downswing_frames[-1]),
                description="Insufficient weight transfer from back to front",
                impact="Reduced power and inconsistent ball striking"
            ))
    
    def _detect_swing_plane_issues(
        self,
        bio_sequence: List[Optional[BiomechanicalData]],
        phase_sequence: List[SwingPhaseData]
    ):
        """Detect flat or steep swing plane"""
        # Check spine angle as proxy for swing plane
        downswing_frames = [
            i for i, p in enumerate(phase_sequence)
            if p.phase == SwingPhase.DOWNSWING
        ]
        
        if not downswing_frames:
            return
        
        spine_angles = []
        for i in downswing_frames:
            if bio_sequence[i]:
                spine_angles.append(bio_sequence[i].spine_angle)
        
        if not spine_angles:
            return
        
        avg_spine = np.mean(spine_angles)
        
        # Too flat (spine too upright)
        if avg_spine < 20:
            severity = (20 - avg_spine) / 20.0
            self.detected_faults.append(Fault(
                fault_type=FaultType.FLAT_SWING_PLANE,
                severity=severity,
                confidence=0.6,
                frame_range=(downswing_frames[0], downswing_frames[-1]),
                description="Swing plane too flat",
                impact="Can cause hooks and inconsistent contact"
            ))
        
        # Too steep (spine too bent)
        elif avg_spine > 60:
            severity = (avg_spine - 60) / 30.0
            self.detected_faults.append(Fault(
                fault_type=FaultType.STEEP_SWING_PLANE,
                severity=severity,
                confidence=0.6,
                frame_range=(downswing_frames[0], downswing_frames[-1]),
                description="Swing plane too steep",
                impact="Can cause slices and topped shots"
            ))
    
    def _detect_loss_of_posture(
        self,
        bio_sequence: List[Optional[BiomechanicalData]],
        phase_sequence: List[SwingPhaseData]
    ):
        """Detect loss of posture"""
        # Check torso tilt consistency
        setup_frames = [
            i for i, p in enumerate(phase_sequence)
            if p.phase == SwingPhase.SETUP
        ]
        
        downswing_frames = [
            i for i, p in enumerate(phase_sequence)
            if p.phase == SwingPhase.DOWNSWING
        ]
        
        if not setup_frames or not downswing_frames:
            return
        
        setup_tilts = [bio_sequence[i].torso_tilt 
                      for i in setup_frames if bio_sequence[i]]
        down_tilts = [bio_sequence[i].torso_tilt 
                     for i in downswing_frames if bio_sequence[i]]
        
        if not setup_tilts or not down_tilts:
            return
        
        avg_setup_tilt = np.mean(setup_tilts)
        avg_down_tilt = np.mean(down_tilts)
        
        tilt_change = abs(avg_down_tilt - avg_setup_tilt)
        
        if tilt_change > 15:  # Significant posture change
            severity = min(tilt_change / 30.0, 1.0)
            self.detected_faults.append(Fault(
                fault_type=FaultType.LOSS_OF_POSTURE,
                severity=severity,
                confidence=0.75,
                frame_range=(setup_frames[0], downswing_frames[-1]),
                description="Loss of posture during swing",
                impact="Inconsistent contact and reduced power"
            ))
    
    def _calculate_fault_score(self, fault_data: FaultData) -> float:
        """Calculate overall fault score (100 = perfect)"""
        if fault_data.total_faults == 0:
            return 100.0
        
        # Deduct points based on fault severity
        total_deduction = 0.0
        
        for fault in fault_data.detected_faults:
            # Critical faults deduct more
            if fault.severity >= 0.7:
                total_deduction += 15 * fault.severity
            elif fault.severity >= 0.4:
                total_deduction += 10 * fault.severity
            else:
                total_deduction += 5 * fault.severity
        
        score = max(0, 100 - total_deduction)
        return score
