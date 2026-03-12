"""MediaPipe Pose detection module"""
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from typing import List, Optional, Tuple
import logging
import os
import urllib.request
from pathlib import Path

from models.pose import PoseLandmark, PoseData, PoseQuality
from core.config import settings

logger = logging.getLogger(__name__)

# Model URL
POSE_LANDMARKER_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"


class PoseDetector:
    """Detect and extract pose landmarks using MediaPipe"""
    
    def __init__(self):
        """Initialize MediaPipe Pose"""
        # Download model if not exists
        model_path = self._get_model_path()
        
        # Create options for pose landmarker
        base_options = python.BaseOptions(model_asset_path=str(model_path))
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            min_pose_detection_confidence=settings.MEDIAPIPE_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=settings.MEDIAPIPE_MIN_TRACKING_CONFIDENCE
        )
        
        self.pose = vision.PoseLandmarker.create_from_options(options)
        self.mp_pose = vision.PoseLandmarksConnections
        
        logger.info("MediaPipe Pose initialized")
    
    def _get_model_path(self) -> Path:
        """Download and return path to pose landmarker model"""
        model_dir = Path("models_cache")
        model_dir.mkdir(exist_ok=True)
        
        model_path = model_dir / "pose_landmarker_heavy.task"
        
        if not model_path.exists():
            logger.info(f"Downloading pose landmarker model...")
            try:
                urllib.request.urlretrieve(POSE_LANDMARKER_MODEL_URL, model_path)
                logger.info(f"Model downloaded to {model_path}")
            except Exception as e:
                logger.error(f"Failed to download model: {e}")
                raise
        
        return model_path
    
    def detect_pose(
        self,
        frame: np.ndarray,
        frame_number: int,
        timestamp_ms: float
    ) -> Optional[PoseData]:
        """
        Detect pose landmarks in a frame
        
        Args:
            frame: Input frame (BGR format)
            frame_number: Frame number
            timestamp_ms: Timestamp in milliseconds
            
        Returns:
            PoseData object or None if no pose detected
        """
        # Convert BGR to RGB
        rgb_frame = np.ascontiguousarray(frame[:, :, ::-1])
        
        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Process frame with timestamp
        timestamp_ms_int = int(timestamp_ms)
        results = self.pose.detect_for_video(mp_image, timestamp_ms_int)
        
        if not results.pose_landmarks or len(results.pose_landmarks) == 0:
            logger.warning(f"No pose detected in frame {frame_number}")
            return None
        
        # Extract landmarks from first detected pose
        landmarks = []
        for landmark in results.pose_landmarks[0]:
            landmarks.append(
                PoseLandmark(
                    x=landmark.x,
                    y=landmark.y,
                    z=landmark.z,
                    visibility=landmark.visibility if hasattr(landmark, 'visibility') else 1.0
                )
            )
        
        return PoseData(
            frame_number=frame_number,
            timestamp_ms=timestamp_ms,
            landmarks=landmarks,
            detected=True
        )
    
    def calculate_pose_quality(
        self,
        pose_data: PoseData,
        min_visibility: float = None
    ) -> PoseQuality:
        """
        Calculate pose quality metrics
        
        Args:
            pose_data: PoseData object
            min_visibility: Minimum visibility threshold
            
        Returns:
            PoseQuality object
        """
        if min_visibility is None:
            min_visibility = settings.MIN_VISIBILITY
        
        visible_count = sum(1 for lm in pose_data.landmarks if lm.visibility >= min_visibility)
        avg_visibility = sum(lm.visibility for lm in pose_data.landmarks) / len(pose_data.landmarks)
        
        # Check for full body (key landmarks visible)
        key_landmarks = [11, 12, 23, 24, 25, 26]  # Shoulders, hips, knees
        has_full_body = all(
            pose_data.landmarks[i].visibility >= min_visibility
            for i in key_landmarks
        )
        
        # Calculate overall confidence
        overall_confidence = avg_visibility
        
        # Calculate quality score (0-100)
        quality_score = (
            (visible_count / 33.0) * 0.4 +
            avg_visibility * 0.4 +
            (1.0 if has_full_body else 0.0) * 0.2
        ) * 100
        
        return PoseQuality(
            frame_number=pose_data.frame_number,
            overall_confidence=overall_confidence,
            visible_landmarks_count=visible_count,
            avg_visibility=avg_visibility,
            has_full_body=has_full_body,
            quality_score=quality_score
        )
    
    def smooth_landmarks(
        self,
        pose_sequence: List[PoseData],
        window_size: int = 5
    ) -> List[PoseData]:
        """
        Smooth pose landmarks across frames using moving average
        
        Args:
            pose_sequence: List of PoseData objects
            window_size: Window size for smoothing
            
        Returns:
            Smoothed pose sequence
        """
        if len(pose_sequence) < window_size:
            return pose_sequence
        
        smoothed_sequence = []
        
        for i, pose_data in enumerate(pose_sequence):
            # Determine window bounds
            start = max(0, i - window_size // 2)
            end = min(len(pose_sequence), i + window_size // 2 + 1)
            
            # Average landmarks in window
            smoothed_landmarks = []
            for lm_idx in range(33):
                x_sum = y_sum = z_sum = vis_sum = 0.0
                count = 0
                
                for j in range(start, end):
                    lm = pose_sequence[j].landmarks[lm_idx]
                    x_sum += lm.x
                    y_sum += lm.y
                    z_sum += lm.z
                    vis_sum += lm.visibility
                    count += 1
                
                smoothed_landmarks.append(
                    PoseLandmark(
                        x=x_sum / count,
                        y=y_sum / count,
                        z=z_sum / count,
                        visibility=vis_sum / count
                    )
                )
            
            smoothed_sequence.append(
                PoseData(
                    frame_number=pose_data.frame_number,
                    timestamp_ms=pose_data.timestamp_ms,
                    landmarks=smoothed_landmarks,
                    detected=True
                )
            )
        
        logger.info(f"Smoothed {len(smoothed_sequence)} poses with window size {window_size}")
        return smoothed_sequence
    
    def get_landmark_coords(
        self,
        pose_data: PoseData,
        landmark_idx: int,
        image_width: int,
        image_height: int
    ) -> Optional[Tuple[int, int]]:
        """
        Get pixel coordinates for a landmark
        
        Args:
            pose_data: PoseData object
            landmark_idx: Landmark index (0-32)
            image_width: Image width in pixels
            image_height: Image height in pixels
            
        Returns:
            (x, y) pixel coordinates or None
        """
        landmark = pose_data.get_landmark(landmark_idx)
        if not landmark or not landmark.is_visible():
            return None
        
        x = int(landmark.x * image_width)
        y = int(landmark.y * image_height)
        
        return (x, y)
    
    def draw_pose(
        self,
        frame: np.ndarray,
        pose_data: PoseData
    ) -> np.ndarray:
        """
        Draw pose landmarks on frame
        
        Args:
            frame: Input frame
            pose_data: PoseData object
            
        Returns:
            Frame with drawn pose
        """
        # Convert landmarks back to MediaPipe format
        mp_landmarks = self.mp_pose.PoseLandmark
        
        # Create landmark list
        landmark_list = []
        for lm in pose_data.landmarks:
            landmark_list.append(
                type('Landmark', (), {
                    'x': lm.x,
                    'y': lm.y,
                    'z': lm.z,
                    'visibility': lm.visibility
                })()
            )
        
        # Create pose landmarks object
        pose_landmarks = type('PoseLandmarks', (), {
            'landmark': landmark_list
        })()
        
        # Draw landmarks
        annotated_frame = frame.copy()
        self.mp_drawing.draw_landmarks(
            annotated_frame,
            pose_landmarks,
            self.mp_pose.POSE_CONNECTIONS
        )
        
        return annotated_frame
    
    def batch_process(
        self,
        frames: List[Tuple[np.ndarray, object]]
    ) -> List[Optional[PoseData]]:
        """
        Process multiple frames in batch
        
        Args:
            frames: List of (frame, metadata) tuples
            
        Returns:
            List of PoseData objects (None for failed detections)
        """
        pose_results = []
        
        for frame, meta in frames:
            pose_data = self.detect_pose(
                frame,
                meta.frame_number,
                meta.timestamp_ms
            )
            pose_results.append(pose_data)
        
        logger.info(f"Processed {len(frames)} frames, detected {sum(1 for p in pose_results if p)} poses")
        return pose_results
    
    def close(self):
        """Release resources"""
        self.pose.close()
        logger.info("MediaPipe Pose closed")
