"""
Real-Time Camera Analysis for Golf Swing
Captures video from camera and analyzes in real-time
"""
import cv2
import numpy as np
from typing import Optional, Callable, Dict, Any
import time
import logging
from collections import deque

from pose import PoseDetector
from biomechanics import BiomechanicsAnalyzer
from swing_phase import SwingPhaseDetector
from fault_detection import FaultDetector
from models.pose import PoseData

logger = logging.getLogger(__name__)


class RealtimeAnalyzer:
    """Real-time golf swing analysis from camera feed"""
    
    def __init__(
        self,
        camera_id: int = 0,
        fps_target: int = 30,
        show_skeleton: bool = True,
        show_metrics: bool = True
    ):
        """
        Initialize real-time analyzer
        
        Args:
            camera_id: Camera device ID (0 for default webcam)
            fps_target: Target FPS for processing
            show_skeleton: Whether to draw pose skeleton
            show_metrics: Whether to show metrics overlay
        """
        self.camera_id = camera_id
        self.fps_target = fps_target
        self.show_skeleton = show_skeleton
        self.show_metrics = show_metrics
        
        # Initialize components
        self.pose_detector = PoseDetector()
        self.biomech_analyzer = BiomechanicsAnalyzer()
        self.phase_detector = SwingPhaseDetector()
        self.fault_detector = FaultDetector()
        
        # State tracking
        self.frame_count = 0
        self.pose_history = deque(maxlen=100)  # Last 100 poses
        self.biomech_history = deque(maxlen=100)
        self.current_phase = "setup"
        self.detected_faults = []
        self.is_recording = False
        self.recorded_frames = []
        
        # Performance metrics
        self.fps_actual = 0
        self.processing_times = deque(maxlen=30)
        
        logger.info("Real-time analyzer initialized")
    
    def start(self, on_frame_callback: Optional[Callable] = None):
        """
        Start real-time analysis
        
        Args:
            on_frame_callback: Optional callback for each processed frame
        """
        cap = cv2.VideoCapture(self.camera_id)
        
        if not cap.isOpened():
            logger.error(f"Cannot open camera {self.camera_id}")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FPS, self.fps_target)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("\n" + "="*80)
        print("REAL-TIME GOLF SWING ANALYSIS")
        print("="*80)
        print("Controls:")
        print("  SPACE - Start/Stop recording swing")
        print("  R     - Reset analysis")
        print("  S     - Toggle skeleton overlay")
        print("  M     - Toggle metrics display")
        print("  Q     - Quit")
        print("="*80 + "\n")
        
        try:
            while True:
                start_time = time.time()
                
                ret, frame = cap.read()
                if not ret:
                    logger.warning("Failed to read frame from camera")
                    break
                
                # Process frame
                processed_frame, analysis_data = self._process_frame(frame)
                
                # Callback
                if on_frame_callback:
                    on_frame_callback(processed_frame, analysis_data)
                
                # Display
                cv2.imshow('Golf Swing Analysis - Real-Time', processed_frame)
                
                # Calculate FPS
                processing_time = time.time() - start_time
                self.processing_times.append(processing_time)
                self.fps_actual = 1.0 / (sum(self.processing_times) / len(self.processing_times))
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord(' '):  # Space - toggle recording
                    self._toggle_recording()
                elif key == ord('r'):  # R - reset
                    self._reset()
                elif key == ord('s'):  # S - toggle skeleton
                    self.show_skeleton = not self.show_skeleton
                elif key == ord('m'):  # M - toggle metrics
                    self.show_metrics = not self.show_metrics
                
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.pose_detector.close()
            logger.info("Real-time analysis stopped")
    
    def _process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, Dict[str, Any]]:
        """
        Process a single frame
        
        Args:
            frame: Input frame from camera
            
        Returns:
            Processed frame with overlays and analysis data
        """
        self.frame_count += 1
        timestamp_ms = self.frame_count * (1000.0 / self.fps_target)
        
        # Create display frame
        display_frame = frame.copy()
        h, w = frame.shape[:2]
        
        analysis_data = {
            'frame_number': self.frame_count,
            'timestamp_ms': timestamp_ms,
            'pose_detected': False,
            'current_phase': self.current_phase,
            'faults': [],
            'metrics': {}
        }
        
        # Detect pose
        pose_data = self.pose_detector.detect_pose(frame, self.frame_count, timestamp_ms)
        
        if pose_data and pose_data.detected:
            analysis_data['pose_detected'] = True
            self.pose_history.append(pose_data)
            
            # Analyze biomechanics
            biomech_data = self.biomech_analyzer.analyze_frame(pose_data)
            self.biomech_history.append(biomech_data)
            
            # Detect swing phase if we have enough history
            if len(self.biomech_history) >= 5:
                phase_result = self.phase_detector.detect_phase_realtime(
                    list(self.biomech_history)[-5:],
                    self.current_phase
                )
                self.current_phase = phase_result.get('phase', self.current_phase)
                analysis_data['current_phase'] = self.current_phase
            
            # Draw skeleton
            if self.show_skeleton:
                display_frame = self._draw_skeleton(display_frame, pose_data)
            
            # Store metrics
            analysis_data['metrics'] = {
                'shoulder_rotation': biomech_data.rotation.shoulder_rotation if biomech_data.rotation else 0,
                'hip_rotation': biomech_data.rotation.hip_rotation if biomech_data.rotation else 0,
                'x_factor': biomech_data.rotation.x_factor if biomech_data.rotation else 0,
                'balance_score': biomech_data.balance.balance_score if biomech_data.balance else 0
            }
            
            # Record if active
            if self.is_recording:
                self.recorded_frames.append({
                    'frame': frame.copy(),
                    'pose': pose_data,
                    'biomech': biomech_data,
                    'phase': self.current_phase
                })
        
        # Draw overlays
        if self.show_metrics:
            display_frame = self._draw_metrics(display_frame, analysis_data)
        
        # Draw recording indicator
        if self.is_recording:
            cv2.circle(display_frame, (w - 30, 30), 10, (0, 0, 255), -1)
            cv2.putText(display_frame, "REC", (w - 80, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        return display_frame, analysis_data
    
    def _draw_skeleton(self, frame: np.ndarray, pose_data: PoseData) -> np.ndarray:
        """Draw pose skeleton on frame"""
        h, w = frame.shape[:2]
        
        # Define connections (MediaPipe pose connections)
        connections = [
            # Face
            (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
            # Torso
            (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
            (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
            # Upper body
            (11, 23), (12, 24), (23, 24),
            # Lower body
            (23, 25), (25, 27), (27, 29), (27, 31),
            (24, 26), (26, 28), (28, 30), (28, 32)
        ]
        
        # Draw connections
        for start_idx, end_idx in connections:
            if start_idx < len(pose_data.landmarks) and end_idx < len(pose_data.landmarks):
                start = pose_data.landmarks[start_idx]
                end = pose_data.landmarks[end_idx]
                
                # Only draw if both points are visible
                if start.visibility > 0.5 and end.visibility > 0.5:
                    start_point = (int(start.x * w), int(start.y * h))
                    end_point = (int(end.x * w), int(end.y * h))
                    cv2.line(frame, start_point, end_point, (0, 255, 0), 2)
        
        # Draw landmarks
        for landmark in pose_data.landmarks:
            if landmark.visibility > 0.5:
                point = (int(landmark.x * w), int(landmark.y * h))
                cv2.circle(frame, point, 4, (0, 0, 255), -1)
        
        return frame
    
    def _draw_metrics(self, frame: np.ndarray, data: Dict[str, Any]) -> np.ndarray:
        """Draw metrics overlay on frame"""
        h, w = frame.shape[:2]
        
        # Semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (400, 200), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        y_offset = 40
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # FPS
        cv2.putText(frame, f"FPS: {self.fps_actual:.1f}", (20, y_offset),
                   font, 0.6, (0, 255, 0), 2)
        y_offset += 30
        
        # Pose status
        status_color = (0, 255, 0) if data['pose_detected'] else (0, 0, 255)
        status_text = "Pose: Detected" if data['pose_detected'] else "Pose: Not Detected"
        cv2.putText(frame, status_text, (20, y_offset), font, 0.6, status_color, 2)
        y_offset += 30
        
        # Current phase
        cv2.putText(frame, f"Phase: {data['current_phase'].upper()}", (20, y_offset),
                   font, 0.6, (255, 255, 0), 2)
        y_offset += 30
        
        # Metrics
        if data['pose_detected'] and data['metrics']:
            metrics = data['metrics']
            cv2.putText(frame, f"Shoulder: {metrics.get('shoulder_rotation', 0):.1f}deg",
                       (20, y_offset), font, 0.5, (255, 255, 255), 1)
            y_offset += 25
            cv2.putText(frame, f"Hip: {metrics.get('hip_rotation', 0):.1f}deg",
                       (20, y_offset), font, 0.5, (255, 255, 255), 1)
            y_offset += 25
            cv2.putText(frame, f"X-Factor: {metrics.get('x_factor', 0):.1f}deg",
                       (20, y_offset), font, 0.5, (255, 255, 255), 1)
        
        return frame
    
    def _toggle_recording(self):
        """Toggle recording state"""
        if self.is_recording:
            # Stop recording and analyze
            print(f"\n[STOP] Recording stopped. {len(self.recorded_frames)} frames captured.")
            if len(self.recorded_frames) > 10:
                print("[INFO] Analyzing recorded swing...")
                self._analyze_recording()
            self.recorded_frames = []
        else:
            # Start recording
            print("\n[START] Recording swing...")
        
        self.is_recording = not self.is_recording
    
    def _analyze_recording(self):
        """Analyze the recorded swing"""
        if not self.recorded_frames:
            return
        
        # Extract data
        poses = [f['pose'] for f in self.recorded_frames]
        biomechs = [f['biomech'] for f in self.recorded_frames]
        
        # Detect swing phases
        phase_data = self.phase_detector.detect_phases(biomechs)
        
        # Detect faults
        fault_data = self.fault_detector.detect_faults(biomechs, phase_data)
        
        # Print summary
        print("\n" + "="*60)
        print("SWING ANALYSIS SUMMARY")
        print("="*60)
        print(f"Total Frames: {len(self.recorded_frames)}")
        print(f"Duration: {len(self.recorded_frames) / self.fps_target:.2f}s")
        print(f"\nPhases Detected: {len(phase_data.phases)}")
        for phase in phase_data.phases[:5]:  # Show first 5
            print(f"  - {phase.phase_name.upper()} (frame {phase.start_frame})")
        
        print(f"\nFaults Detected: {len(fault_data.faults)}")
        for fault in fault_data.faults:
            print(f"  - {fault.fault_type.upper()}: severity {fault.severity:.2f}")
        print("="*60 + "\n")
    
    def _reset(self):
        """Reset analysis state"""
        self.pose_history.clear()
        self.biomech_history.clear()
        self.current_phase = "setup"
        self.detected_faults = []
        self.recorded_frames = []
        self.is_recording = False
        print("\n[RESET] Analysis state cleared.\n")


def main():
    """Run real-time analysis"""
    analyzer = RealtimeAnalyzer(
        camera_id=0,  # Default webcam
        fps_target=30,
        show_skeleton=True,
        show_metrics=True
    )
    
    analyzer.start()


if __name__ == "__main__":
    main()
