"""Main analysis pipeline for golf swing analysis"""
import os
import time
import logging
from typing import Dict, Optional
from datetime import datetime

from video import VideoProcessor
from pose import PoseDetector
from biomechanics import BiomechanicsAnalyzer
from swing_phase import SwingPhaseDetector
from fault_detection import FaultDetector
from scoring import SwingScorer
from ai import CoachingAI
from models.analysis import AnalysisResponse, AnalysisStatus
from core.config import settings

logger = logging.getLogger(__name__)


class AnalysisPipeline:
    """Main pipeline for golf swing video analysis"""
    
    def __init__(self):
        """Initialize all components"""
        self.video_processor = VideoProcessor()
        self.pose_detector = PoseDetector()
        self.biomech_analyzer = BiomechanicsAnalyzer()
        self.phase_detector = SwingPhaseDetector()
        self.fault_detector = FaultDetector()
        self.scorer = SwingScorer()
        self.coaching_ai = CoachingAI()
    
    def analyze_video(
        self,
        video_path: str,
        job_id: str,
        language: str = "en",
        include_coaching: bool = True
    ) -> AnalysisResponse:
        """
        Run complete analysis pipeline
        
        Args:
            video_path: Path to video file
            job_id: Unique job identifier
            language: Language for coaching (en, bn, banglish)
            include_coaching: Whether to generate AI coaching
            
        Returns:
            AnalysisResponse with complete results
        """
        start_time = time.time()
        
        response = AnalysisResponse(
            job_id=job_id,
            status=AnalysisStatus.PROCESSING
        )
        
        try:
            # Step 1: Validate and extract video metadata
            logger.info(f"[{job_id}] Step 1: Validating video")
            is_valid, error_msg = self.video_processor.validate_video(video_path)
            if not is_valid:
                response.status = AnalysisStatus.FAILED
                response.error_message = error_msg
                return response
            
            metadata = self.video_processor.extract_metadata(video_path)
            response.video_metadata = metadata.model_dump()
            
            # Step 2: Extract frames
            logger.info(f"[{job_id}] Step 2: Extracting frames")
            frames = self.video_processor.extract_frames(video_path)
            response.total_frames_processed = len(frames)
            
            if not frames:
                response.status = AnalysisStatus.FAILED
                response.error_message = "No valid frames extracted"
                return response
            
            # Step 3: Detect pose landmarks
            logger.info(f"[{job_id}] Step 3: Detecting pose landmarks")
            pose_sequence = self.pose_detector.batch_process(frames)
            
            # Filter out None values
            valid_poses = [p for p in pose_sequence if p is not None]
            if not valid_poses:
                response.status = AnalysisStatus.FAILED
                response.error_message = "No pose detected in video"
                return response
            
            # Smooth landmarks
            smoothed_poses = self.pose_detector.smooth_landmarks(valid_poses)
            
            # Step 4: Analyze biomechanics
            logger.info(f"[{job_id}] Step 4: Analyzing biomechanics")
            image_width = frames[0][1].width
            image_height = frames[0][1].height
            bio_sequence = self.biomech_analyzer.batch_analyze(
                smoothed_poses,
                image_width,
                image_height
            )
            
            # Step 5: Detect swing phases
            logger.info(f"[{job_id}] Step 5: Detecting swing phases")
            phase_sequence, timing_metrics = self.phase_detector.detect_phases(
                smoothed_poses,
                bio_sequence
            )
            
            # Step 6: Detect faults
            logger.info(f"[{job_id}] Step 6: Detecting faults")
            fault_data = self.fault_detector.detect_faults(
                bio_sequence,
                phase_sequence
            )
            
            # Step 7: Calculate scores
            logger.info(f"[{job_id}] Step 7: Calculating scores")
            scorecard = self.scorer.calculate_scores(
                bio_sequence,
                timing_metrics,
                fault_data
            )
            
            # Step 8: Generate AI coaching (if enabled)
            coaching_feedback = None
            if include_coaching:
                logger.info(f"[{job_id}] Step 8: Generating AI coaching")
                coaching_feedback = self.coaching_ai.generate_feedback(
                    timing_metrics,
                    fault_data,
                    scorecard,
                    language
                )
            
            # Compile results
            response.swing_phases = [p.to_dict() for p in phase_sequence]
            response.phase_timing = timing_metrics.to_dict()
            response.biomechanics = [b.to_dict() for b in bio_sequence if b]
            response.detected_faults = fault_data.to_dict()
            response.scores = scorecard.to_dict()
            
            if coaching_feedback:
                response.coaching_feedback = coaching_feedback.to_dict()
            
            # Mark as completed
            response.status = AnalysisStatus.COMPLETED
            response.completed_at = datetime.utcnow()
            response.processing_time_sec = time.time() - start_time
            
            logger.info(f"[{job_id}] Analysis completed in {response.processing_time_sec:.2f}s")
            
        except Exception as e:
            logger.error(f"[{job_id}] Analysis failed: {e}", exc_info=True)
            response.status = AnalysisStatus.FAILED
            response.error_message = str(e)
            response.processing_time_sec = time.time() - start_time
        
        finally:
            # Cleanup
            self.pose_detector.close()    
        
        return response
    

    
    def quick_analysis(
        self,
        video_path: str,
        job_id: str
    ) -> Dict:
        """
        Quick analysis without AI coaching (faster)
        
        Args:
            video_path: Path to video file
            job_id: Unique job identifier
            
        Returns:
            Basic analysis results
        """
        return self.analyze_video(
            video_path,
            job_id,
            language="en",
            include_coaching=False
        )
