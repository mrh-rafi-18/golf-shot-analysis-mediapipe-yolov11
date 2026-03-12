"""Scoring module for golf swing analysis"""
import numpy as np
from typing import List, Optional
import logging

from models.biomechanics import BiomechanicalData
from models.swing_phase import PhaseTimingMetrics
from models.faults import FaultData
from models.scoring import ScoreCard, BenchmarkData
from core.config import settings

logger = logging.getLogger(__name__)


class SwingScorer:
    """Score golf swing performance"""
    
    # Benchmark ranges for different metrics
    TEMPO_BENCHMARKS = {
        "pro": (2.5, 3.5),
        "advanced": (2.0, 4.0),
        "intermediate": (1.5, 4.5),
        "beginner": (0.0, 10.0)
    }
    
    X_FACTOR_BENCHMARKS = {
        "pro": (35, 50),
        "advanced": (25, 45),
        "intermediate": (15, 35),
        "beginner": (0, 25)
    }
    
    def __init__(self):
        """Initialize scorer"""
        pass
    
    def calculate_scores(
        self,
        bio_sequence: List[Optional[BiomechanicalData]],
        timing_metrics: PhaseTimingMetrics,
        fault_data: FaultData
    ) -> ScoreCard:
        """
        Calculate comprehensive scoring
        
        Args:
            bio_sequence: Biomechanical data sequence
            timing_metrics: Phase timing metrics
            fault_data: Detected faults
            
        Returns:
            ScoreCard with all scores
        """
        # Calculate component scores
        tempo_score = self._calculate_tempo_score(timing_metrics)
        power_score = self._calculate_power_score(bio_sequence)
        balance_score = self._calculate_balance_score(bio_sequence)
        consistency_score = self._calculate_consistency_score(bio_sequence)
        mechanics_score = fault_data.overall_fault_score
        
        # Calculate quality scores
        rotation_quality = self._calculate_rotation_quality(bio_sequence)
        posture_quality = self._calculate_posture_quality(bio_sequence)
        timing_quality = self._calculate_timing_quality(timing_metrics)
        sequencing_quality = self._calculate_sequencing_quality(bio_sequence)
        
        # Create scorecard
        scorecard = ScoreCard(
            overall_score=0.0,
            tempo_score=tempo_score,
            power_score=power_score,
            balance_score=balance_score,
            consistency_score=consistency_score,
            mechanics_score=mechanics_score,
            rotation_quality=rotation_quality,
            posture_quality=posture_quality,
            timing_quality=timing_quality,
            sequencing_quality=sequencing_quality
        )
        
        # Calculate weighted overall score
        scorecard.calculate_overall_score(
            tempo_weight=settings.TEMPO_WEIGHT,
            power_weight=settings.POWER_WEIGHT,
            balance_weight=settings.BALANCE_WEIGHT,
            consistency_weight=settings.CONSISTENCY_WEIGHT
        )
        
        logger.info(f"Overall score: {scorecard.overall_score:.2f}")
        return scorecard
    
    def _calculate_tempo_score(self, timing_metrics: PhaseTimingMetrics) -> float:
        """
        Calculate tempo score based on backswing:downswing ratio
        
        Ideal ratio is 3:1
        """
        if timing_metrics.tempo_ratio == 0:
            return 50.0
        
        ideal_ratio = 3.0
        diff = abs(timing_metrics.tempo_ratio - ideal_ratio)
        
        # Score based on deviation from ideal
        if diff < 0.5:
            score = 100.0
        elif diff < 1.0:
            score = 90.0
        elif diff < 1.5:
            score = 75.0
        elif diff < 2.0:
            score = 60.0
        else:
            score = max(40.0, 100 - diff * 15)
        
        return score
    
    def _calculate_power_score(
        self,
        bio_sequence: List[Optional[BiomechanicalData]]
    ) -> float:
        """
        Calculate power score based on rotation metrics
        
        Higher X-factor and shoulder rotation = more power potential
        """
        valid_bio = [b for b in bio_sequence if b is not None]
        
        if not valid_bio:
            return 50.0
        
        # Get max X-factor
        max_x_factor = max(b.rotation.x_factor for b in valid_bio)
        max_shoulder = max(abs(b.rotation.shoulder_rotation) for b in valid_bio)
        
        # Score X-factor (ideal: 35-50 degrees)
        x_factor_score = self._score_against_range(max_x_factor, 35, 50, 25, 60)
        
        # Score shoulder rotation (ideal: 90-110 degrees)
        shoulder_score = self._score_against_range(max_shoulder, 90, 110, 60, 130)
        
        # Combined power score
        power_score = (x_factor_score * 0.6 + shoulder_score * 0.4)
        
        return power_score
    
    def _calculate_balance_score(
        self,
        bio_sequence: List[Optional[BiomechanicalData]]
    ) -> float:
        """Calculate balance score based on stability metrics"""
        valid_bio = [b for b in bio_sequence if b is not None]
        
        if not valid_bio:
            return 50.0
        
        # Average balance scores from biomechanics
        balance_scores = [b.balance.balance_score for b in valid_bio]
        avg_balance = np.mean(balance_scores)
        
        # Check head movement
        head_movements = [b.balance.total_head_movement for b in valid_bio]
        max_head_movement = max(head_movements)
        
        # Penalize excessive head movement
        head_penalty = min(max_head_movement / 2.0, 30.0)
        
        final_score = max(0, avg_balance - head_penalty)
        
        return final_score
    
    def _calculate_consistency_score(
        self,
        bio_sequence: List[Optional[BiomechanicalData]]
    ) -> float:
        """
        Calculate consistency score based on variability
        
        Lower variability = higher consistency
        """
        valid_bio = [b for b in bio_sequence if b is not None]
        
        if len(valid_bio) < 3:
            return 50.0
        
        # Calculate variability in key metrics
        shoulder_rotations = [b.rotation.shoulder_rotation for b in valid_bio]
        hip_rotations = [b.rotation.hip_rotation for b in valid_bio]
        spine_angles = [b.spine_angle for b in valid_bio]
        
        # Standard deviations
        shoulder_std = np.std(shoulder_rotations)
        hip_std = np.std(hip_rotations)
        spine_std = np.std(spine_angles)
        
        # Score based on variability (lower is better)
        shoulder_consistency = max(0, 100 - shoulder_std * 2)
        hip_consistency = max(0, 100 - hip_std * 3)
        spine_consistency = max(0, 100 - spine_std * 3)
        
        # Combined consistency score
        consistency = (
            shoulder_consistency * 0.4 +
            hip_consistency * 0.3 +
            spine_consistency * 0.3
        )
        
        return consistency
    
    def _calculate_rotation_quality(
        self,
        bio_sequence: List[Optional[BiomechanicalData]]
    ) -> float:
        """Calculate rotation quality score"""
        valid_bio = [b for b in bio_sequence if b is not None]
        
        if not valid_bio:
            return 50.0
        
        max_x_factor = max(b.rotation.x_factor for b in valid_bio)
        
        # Score against ideal range
        score = self._score_against_range(max_x_factor, 30, 45, 15, 55)
        
        return score
    
    def _calculate_posture_quality(
        self,
        bio_sequence: List[Optional[BiomechanicalData]]
    ) -> float:
        """Calculate posture quality score"""
        valid_bio = [b for b in bio_sequence if b is not None]
        
        if not valid_bio:
            return 50.0
        
        # Check spine angle consistency
        spine_angles = [b.spine_angle for b in valid_bio]
        avg_spine = np.mean(spine_angles)
        spine_std = np.std(spine_angles)
        
        # Ideal spine angle: 30-45 degrees
        angle_score = self._score_against_range(avg_spine, 30, 45, 15, 60)
        
        # Penalize variability
        consistency_penalty = min(spine_std * 2, 30)
        
        final_score = max(0, angle_score - consistency_penalty)
        
        return final_score
    
    def _calculate_timing_quality(self, timing_metrics: PhaseTimingMetrics) -> float:
        """Calculate timing quality score"""
        # Based on tempo ratio
        if timing_metrics.tempo_ratio == 0:
            return 50.0
        
        ideal_ratio = 3.0
        diff = abs(timing_metrics.tempo_ratio - ideal_ratio)
        
        score = max(0, 100 - diff * 20)
        
        return score
    
    def _calculate_sequencing_quality(
        self,
        bio_sequence: List[Optional[BiomechanicalData]]
    ) -> float:
        """
        Calculate sequencing quality score
        
        Good sequencing: hips lead shoulders
        """
        valid_bio = [b for b in bio_sequence if b is not None]
        
        if len(valid_bio) < 5:
            return 50.0
        
        # Check if X-factor exists (separation between shoulders and hips)
        x_factors = [b.rotation.x_factor for b in valid_bio]
        avg_x_factor = np.mean(x_factors)
        
        # Higher X-factor indicates better sequencing
        if avg_x_factor > 30:
            score = 100.0
        elif avg_x_factor > 20:
            score = 85.0
        elif avg_x_factor > 10:
            score = 70.0
        else:
            score = 50.0
        
        return score
    
    def _score_against_range(
        self,
        value: float,
        ideal_min: float,
        ideal_max: float,
        acceptable_min: float,
        acceptable_max: float
    ) -> float:
        """
        Score a value against ideal and acceptable ranges
        
        Args:
            value: Value to score
            ideal_min: Ideal range minimum
            ideal_max: Ideal range maximum
            acceptable_min: Acceptable range minimum
            acceptable_max: Acceptable range maximum
            
        Returns:
            Score (0-100)
        """
        # Perfect score in ideal range
        if ideal_min <= value <= ideal_max:
            return 100.0
        
        # Good score in acceptable range
        if acceptable_min <= value <= acceptable_max:
            if value < ideal_min:
                # Linear interpolation
                return 70 + 30 * (value - acceptable_min) / (ideal_min - acceptable_min)
            else:
                return 70 + 30 * (acceptable_max - value) / (acceptable_max - ideal_max)
        
        # Poor score outside acceptable range
        if value < acceptable_min:
            penalty = (acceptable_min - value) / acceptable_min
            return max(0, 70 - penalty * 70)
        else:
            penalty = (value - acceptable_max) / acceptable_max
            return max(0, 70 - penalty * 70)
    
    def compare_to_benchmark(
        self,
        scorecard: ScoreCard,
        skill_level: str = "intermediate"
    ) -> dict:
        """
        Compare scores to benchmark ranges
        
        Args:
            scorecard: ScoreCard to compare
            skill_level: Target skill level
            
        Returns:
            Comparison results
        """
        comparisons = {}
        
        # Overall score comparison
        comparisons["overall"] = {
            "score": scorecard.overall_score,
            "level": scorecard.skill_level,
            "target_level": skill_level
        }
        
        # Component comparisons
        components = {
            "tempo": scorecard.tempo_score,
            "power": scorecard.power_score,
            "balance": scorecard.balance_score,
            "consistency": scorecard.consistency_score,
            "mechanics": scorecard.mechanics_score
        }
        
        for component, score in components.items():
            comparisons[component] = {
                "score": score,
                "rating": self._get_rating(score)
            }
        
        return comparisons
    
    def _get_rating(self, score: float) -> str:
        """Get rating from score"""
        if score >= 90:
            return "Excellent"
        elif score >= 75:
            return "Good"
        elif score >= 60:
            return "Average"
        elif score >= 45:
            return "Below Average"
        else:
            return "Needs Improvement"
