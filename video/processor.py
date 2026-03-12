"""Video processing module for golf swing analysis"""
import cv2
import numpy as np
from typing import List, Tuple, Optional
import os
from pathlib import Path
import logging

from models.video import VideoMetadata, Frame
from core.config import settings

logger = logging.getLogger(__name__)


class VideoProcessor:
    """Process uploaded golf swing videos"""
    
    def __init__(self):
        self.target_fps = settings.TARGET_FPS
        self.target_height = settings.TARGET_HEIGHT
        self.frame_skip = settings.FRAME_SKIP
    
    def validate_video(self, file_path: str) -> Tuple[bool, Optional[str]]:
        """
        Validate uploaded video file
        
        Args:
            file_path: Path to video file
            
        Returns:
            (is_valid, error_message)
        """
        if not os.path.exists(file_path):
            return False, "Video file not found"
        
        # Check file extension
        ext = Path(file_path).suffix.lower()
        if ext not in settings.ALLOWED_VIDEO_FORMATS:
            return False, f"Invalid format. Allowed: {settings.ALLOWED_VIDEO_FORMATS}"
        
        # Check file size
        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
        if file_size_mb > settings.MAX_VIDEO_SIZE_MB:
            return False, f"File too large. Max: {settings.MAX_VIDEO_SIZE_MB}MB"
        
        # Check video properties
        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            return False, "Cannot open video file"
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0
        
        cap.release()
        
        if duration > settings.MAX_VIDEO_DURATION_SEC:
            return False, f"Video too long. Max: {settings.MAX_VIDEO_DURATION_SEC}s"
        
        if duration < 1.0:
            return False, "Video too short (minimum 1 second)"
        
        return True, None
    
    def extract_metadata(self, file_path: str) -> VideoMetadata:
        """
        Extract video metadata
        
        Args:
            file_path: Path to video file
            
        Returns:
            VideoMetadata object
        """
        cap = cv2.VideoCapture(file_path)
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0
        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
        
        cap.release()
        
        return VideoMetadata(
            filename=os.path.basename(file_path),
            file_size_mb=round(file_size_mb, 2),
            duration_sec=round(duration, 2),
            fps=fps,
            width=width,
            height=height,
            total_frames=frame_count,
            format=Path(file_path).suffix.lower()
        )
    
    def normalize_fps(self, file_path: str, output_path: str) -> str:
        """
        Normalize video FPS to target FPS
        
        Args:
            file_path: Input video path
            output_path: Output video path
            
        Returns:
            Path to normalized video
        """
        cap = cv2.VideoCapture(file_path)
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        
        if abs(original_fps - self.target_fps) < 1:
            cap.release()
            return file_path
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, self.target_fps, (width, height))
        
        frame_interval = original_fps / self.target_fps
        frame_index = 0
        next_frame = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_index >= next_frame:
                out.write(frame)
                next_frame += frame_interval
            
            frame_index += 1
        
        cap.release()
        out.release()
        
        logger.info(f"Normalized FPS from {original_fps} to {self.target_fps}")
        return output_path
    
    def resize_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Resize frame to target height while maintaining aspect ratio
        
        Args:
            frame: Input frame
            
        Returns:
            Resized frame
        """
        height, width = frame.shape[:2]
        
        if height == self.target_height:
            return frame
        
        aspect_ratio = width / height
        new_width = int(self.target_height * aspect_ratio)
        
        resized = cv2.resize(frame, (new_width, self.target_height))
        return resized
    
    def check_frame_quality(self, frame: np.ndarray) -> Tuple[float, float]:
        """
        Check frame quality (blur and brightness)
        
        Args:
            frame: Input frame
            
        Returns:
            (blur_score, brightness_score)
        """
        # Blur detection using Laplacian variance
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        blur_score = min(laplacian_var / 100.0, 1.0)  # Normalize to 0-1
        
        # Brightness check
        brightness = np.mean(gray)
        brightness_score = min(brightness / 255.0, 1.0)
        
        return blur_score, brightness_score
    
    def extract_frames(
        self,
        file_path: str,
        skip_frames: Optional[int] = None
    ) -> List[Tuple[np.ndarray, Frame]]:
        """
        Extract frames from video with metadata
        
        Args:
            file_path: Path to video file
            skip_frames: Process every Nth frame (default: from settings)
            
        Returns:
            List of (frame_array, Frame) tuples
        """
        skip = skip_frames if skip_frames is not None else self.frame_skip
        
        cap = cv2.VideoCapture(file_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        frames = []
        frame_number = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_number % skip == 0:
                # Resize frame
                resized_frame = self.resize_frame(frame)
                
                # Check quality
                blur_score, brightness_score = self.check_frame_quality(resized_frame)
                
                # Calculate timestamp
                timestamp_ms = (frame_number / fps) * 1000
                
                # Create Frame metadata
                frame_meta = Frame(
                    frame_number=frame_number,
                    timestamp_ms=timestamp_ms,
                    width=resized_frame.shape[1],
                    height=resized_frame.shape[0],
                    is_valid=blur_score > 0.1 and brightness_score > 0.1,
                    blur_score=blur_score,
                    brightness_score=brightness_score
                )
                
                frames.append((resized_frame, frame_meta))
            
            frame_number += 1
        
        cap.release()
        logger.info(f"Extracted {len(frames)} frames from {frame_number} total frames")
        
        return frames
    
    def detect_player(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Detect player bounding box (basic implementation)
        
        Args:
            frame: Input frame
            
        Returns:
            (x, y, width, height) or None
        """
        # Simple implementation using center region
        # For production, use person detection model
        height, width = frame.shape[:2]
        
        # Assume player is in center 60% of frame
        x = int(width * 0.2)
        y = int(height * 0.1)
        w = int(width * 0.6)
        h = int(height * 0.8)
        
        return (x, y, w, h)
    
    def crop_to_player(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """
        Crop frame to player region
        
        Args:
            frame: Input frame
            bbox: Bounding box (x, y, width, height)
            
        Returns:
            Cropped frame
        """
        x, y, w, h = bbox
        return frame[y:y+h, x:x+w]
    
    def save_frame(self, frame: np.ndarray, output_path: str) -> bool:
        """
        Save frame to disk
        
        Args:
            frame: Frame to save
            output_path: Output file path
            
        Returns:
            Success status
        """
        try:
            cv2.imwrite(output_path, frame)
            return True
        except Exception as e:
            logger.error(f"Error saving frame: {e}")
            return False
