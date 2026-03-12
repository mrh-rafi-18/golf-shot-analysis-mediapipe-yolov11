"""
Real-Time Golf Swing Analysis with AI Coaching Overlay
Shows video with live detection, metrics, and AI coaching feedback
"""
import sys
from pathlib import Path
from datetime import datetime
sys.path.insert(0, str(Path(__file__).parent))
import cv2
import numpy as np
import json
from analysis.pipeline import AnalysisPipeline
from pose.detector import PoseDetector
from golf_club_detection.detect_club import club_detector
from collections import deque


def draw_text_box(frame, text, position, font_scale=0.6, thickness=2, bg_color=(0, 0, 0), text_color=(255, 255, 255), padding=10):
    """Draw text with background box"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    
    x, y = position
    # Draw background rectangle
    cv2.rectangle(frame, 
                  (x - padding, y - text_height - padding),
                  (x + text_width + padding, y + baseline + padding),
                  bg_color, -1)
    # Draw text
    cv2.putText(frame, text, (x, y), font, font_scale, text_color, thickness)
    
    return text_height + baseline + 2 * padding


def show_ai_coaching_overlay(video_path, analysis_result):
    """Display video with AI coaching overlay and MediaPipe skeleton"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Cannot open video: {video_path}")
        return

    # Get current date and time
    now = datetime.now()
    timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_delay = int(1000 / fps) if fps > 0 else 33
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    filename = f"golf-swing-analysis-{timestamp}.mp4"
    out = cv2.VideoWriter(filename, fourcc, fps, (frame_width, frame_height))
    
    # Initialize pose detector for skeleton overlay
    pose_detector = PoseDetector()
    trail_points = deque(maxlen=30)  # Store last 30 club head positions for trail effect
    
    # Create window first
    window_name = 'Golf Swing Analysis with AI Coaching'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)
    
    paused = False
    
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("End of video reached.")
                break
            
            height, width = frame.shape[:2]
            
            # Detect pose and draw skeleton
            frame_number = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            pose_data = pose_detector.detect_pose(frame, frame_number, timestamp_ms)
            frame, trail_points = club_detector(frame,trail_points)
            if pose_data and pose_data.detected:
                # Draw skeleton on frame
                landmark_list = pose_data.landmarks
                
                # Draw landmarks
                for landmark in landmark_list:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)
                    cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
                
                # Draw connections
                connections = [
                    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),  # Arms
                    (11, 23), (12, 24), (23, 24),  # Torso
                    (23, 25), (25, 27), (24, 26), (26, 28),  # Legs
                    (27, 29), (29, 31), (28, 30), (30, 32)  # Feet
                ]
                
                for connection in connections:
                    start_idx, end_idx = connection
                    if start_idx < len(landmark_list) and end_idx < len(landmark_list):
                        start = landmark_list[start_idx]
                        end = landmark_list[end_idx]
                        start_point = (int(start.x * width), int(start.y * height))
                        end_point = (int(end.x * width), int(end.y * height))
                        cv2.line(frame, start_point, end_point, (0, 255, 255), 2)
            
            
            # Create overlay
            overlay = frame.copy()

            # Right panel - AI Coaching
            panel_width = 450
            panel_x = width - panel_width - 10
            y_offset = 100
            
 
            # Blend overlay
            alpha = 0.85
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            
            # Show frame
            out.write(frame)

            
        # Handle keyboard
        key = cv2.waitKey(frame_delay) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
            print("PAUSED" if paused else "PLAYING")
    
    cap.release()
    cv2.destroyAllWindows()
    out.release()
    pose_detector.close()


def video_analysis(video_path):
    
    if not Path(video_path).exists():
        print(f"\nError: Video not found: {video_path}\n")
        return
    

    pipeline = AnalysisPipeline()
    result = pipeline.analyze_video(
        video_path=video_path,
        job_id="visual_analysis",
        language="en",
        include_coaching=True
    )
    
    # Show video with overlay
    show_ai_coaching_overlay(video_path, result)

    return result



