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
    
    # Extract coaching data
    coaching = analysis_result.coaching_feedback or {}
    scores = analysis_result.scores or {}
    faults = analysis_result.detected_faults.get('detected_faults', []) if analysis_result.detected_faults else []
    
    print("\n" + "="*80)
    print("AI COACHING OVERLAY - Press Q to exit, P to Pause")
    print("="*80)
    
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
            '''
            # Top banner - Overall Score
            cv2.rectangle(overlay, (0, 0), (width, 80), (0, 0, 0), -1)
            score_text = f"OVERALL SCORE: {scores.get('overall_score', 0):.1f}/100"
            skill_text = f"Skill Level: {scores.get('skill_level', 'Unknown').upper()}"
            cv2.putText(overlay, score_text, (20, 35), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 255), 3)
            cv2.putText(overlay, skill_text, (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            '''
            # Right panel - AI Coaching
            panel_width = 450
            panel_x = width - panel_width - 10
            y_offset = 100
            
            # AI Summary
            '''
            if coaching.get('overall_summary'):
                summary = coaching['overall_summary']
                # Word wrap
                words = summary.split()
                lines = []
                current_line = ""
                for word in words:
                    test_line = current_line + " " + word if current_line else word
                    (text_width, _), _ = cv2.getTextSize(test_line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    if text_width < panel_width - 40:
                        current_line = test_line
                    else:
                        lines.append(current_line)
                        current_line = word
                if current_line:
                    lines.append(current_line)
                
                # Draw summary box
                box_height = len(lines) * 25 + 40
                cv2.rectangle(overlay, (panel_x, y_offset), (width - 10, y_offset + box_height), (40, 40, 40), -1)
                cv2.putText(overlay, "AI SUMMARY:", (panel_x + 10, y_offset + 25), 
                           cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 255), 2)
                
                for i, line in enumerate(lines[:4]):  # Max 4 lines
                    cv2.putText(overlay, line, (panel_x + 10, y_offset + 55 + i * 25),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                y_offset += box_height + 15
            
            # Key Strengths
            if coaching.get('key_strengths'):
                strengths = coaching['key_strengths'][:2]
                box_height = len(strengths) * 30 + 40
                cv2.rectangle(overlay, (panel_x, y_offset), (width - 10, y_offset + box_height), (0, 80, 0), -1)
                cv2.putText(overlay, "STRENGTHS:", (panel_x + 10, y_offset + 25),
                           cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 0), 2)
                
                for i, strength in enumerate(strengths):
                    # Truncate if too long
                    display_text = strength[:50] + "..." if len(strength) > 50 else strength
                    cv2.putText(overlay, f"+ {display_text}", (panel_x + 10, y_offset + 55 + i * 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 255, 200), 1)
                
                y_offset += box_height + 15
            
            # Improvement Areas
            if coaching.get('improvement_areas'):
                areas = coaching['improvement_areas'][:2]
                box_height = len(areas) * 30 + 40
                cv2.rectangle(overlay, (panel_x, y_offset), (width - 10, y_offset + box_height), (0, 0, 80), -1)
                cv2.putText(overlay, "IMPROVE:", (panel_x + 10, y_offset + 25),
                           cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 100, 255), 2)
                
                for i, area in enumerate(areas):
                    display_text = area[:50] + "..." if len(area) > 50 else area
                    cv2.putText(overlay, f"- {display_text}", (panel_x + 10, y_offset + 55 + i * 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 150, 255), 1)
                
                y_offset += box_height + 15
            
            # Coaching Tips
            if coaching.get('coaching_tips'):
                tips = coaching['coaching_tips'][:2]
                box_height = len(tips) * 30 + 40
                cv2.rectangle(overlay, (panel_x, y_offset), (width - 10, y_offset + box_height), (80, 40, 0), -1)
                cv2.putText(overlay, "TIPS:", (panel_x + 10, y_offset + 25),
                           cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 200, 255), 2)
                
                for i, tip in enumerate(tips):
                    display_text = tip[:50] + "..." if len(tip) > 50 else tip
                    cv2.putText(overlay, f"* {display_text}", (panel_x + 10, y_offset + 55 + i * 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 220, 255), 1)
                
                y_offset += box_height + 15
            
            # Bottom - Detected Faults
            if faults:
                fault_bar_height = 60
                cv2.rectangle(overlay, (0, height - fault_bar_height), (width, height), (0, 0, 100), -1)
                cv2.putText(overlay, f"FAULTS DETECTED: {len(faults)}", (20, height - 35),
                           cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 0, 255), 2)
                
                fault_names = ", ".join([f['fault_type'].replace('_', ' ').upper() for f in faults[:3]])
                cv2.putText(overlay, fault_names[:80], (20, height - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 100), 1)
            '''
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
    
    print("\n" + "="*80)
    print("GOLF SWING ANALYSIS WITH AI COACHING OVERLAY")
    print("="*80)
    print(f"\nStep 1: Analyzing video: {Path(video_path).name}")
    print("This may take a few seconds...\n")
    
    # Analyze video
    pipeline = AnalysisPipeline()
    result = pipeline.analyze_video(
        video_path=video_path,
        job_id="visual_analysis",
        language="en",
        include_coaching=True
    )
    
    if result.status.value != "completed":
        print(f"\nError: Analysis failed with status: {result.status.value}")
        if result.error_message:
            print(f"Error: {result.error_message}")
        return
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)

    # Video Info
    if result.video_metadata:
        vm = result.video_metadata
        print(f"\n📹 VIDEO INFO:")
        print(f"   Duration: {vm.get('duration_sec', 0):.2f}s")
        print(f"   FPS: {vm.get('fps', 0):.1f}")
        print(f"   Resolution: {vm.get('width', 0)}x{vm.get('height', 0)}")
        print(f"   Total Frames: {vm.get('total_frames', 0)}")
    
    # Swing Phases
    if result.swing_phases:
        print(f"\n🏌️ SWING PHASES: {len(result.swing_phases)} detected")
        phase_names = set([p.get('phase', 'unknown') for p in result.swing_phases[:10]])
        print(f"   Phases: {', '.join(phase_names)}")
    
    # Phase Timing
    if result.phase_timing:
        pt = result.phase_timing
        print(f"\n⏱️ TIMING:")
        print(f"   Tempo Ratio: {pt.get('tempo_ratio', 0):.2f} (ideal: 3.0)")
        print(f"   Backswing: {pt.get('backswing_time_ms', 0):.0f}ms")
        print(f"   Downswing: {pt.get('downswing_time_ms', 0):.0f}ms")
    
    # Faults
    if result.detected_faults:
        faults = result.detected_faults.get('detected_faults', [])
        print(f"\n⚠️ FAULTS DETECTED: {len(faults)}")
        for fault in faults[:5]:
            print(f"   - {fault.get('fault_type', 'unknown').upper()}: {fault.get('description', 'N/A')}")
            print(f"     Severity: {fault.get('severity', 0):.2f}, Impact: {fault.get('impact', 'N/A')}")
    
    # Scores
    if result.scores:
        scores = result.scores
        print(f"\n📊 SCORES:")
        print(f"   Overall: {scores.get('overall_score', 0):.1f}/100")
        print(f"   Tempo: {scores.get('tempo_score', 0):.1f}/100")
        print(f"   Power: {scores.get('power_score', 0):.1f}/100")
        print(f"   Balance: {scores.get('balance_score', 0):.1f}/100")
        print(f"   Consistency: {scores.get('consistency_score', 0):.1f}/100")
        print(f"   Mechanics: {scores.get('mechanics_score', 0):.1f}/100")
        print(f"   Skill Level: {scores.get('skill_level', 'unknown').upper()}")
    
    # AI Coaching
    if result.coaching_feedback:
        coaching = result.coaching_feedback
        print(f"\n🤖 AI COACHING FEEDBACK:")
        print(f"\n   Summary:")
        print(f"   {coaching.get('overall_summary', 'N/A')}")
        
        if coaching.get('key_strengths'):
            print(f"\n   ✅ Key Strengths:")
            for strength in coaching.get('key_strengths', [])[:3]:
                print(f"      • {strength}")
        
        if coaching.get('improvement_areas'):
            print(f"\n   🎯 Areas for Improvement:")
            for area in coaching.get('improvement_areas', [])[:3]:
                print(f"      • {area}")
        
        if coaching.get('coaching_tips'):
            print(f"\n   💡 Coaching Tips:")
            for tip in coaching.get('coaching_tips', [])[:3]:
                print(f"      • {tip}")
        
        if coaching.get('practice_focus'):
            print(f"\n   🎓 Practice Focus:")
            for focus in coaching.get('practice_focus', []):
                print(f"      • {focus}")
        if coaching.get("drill_recommendations"):
            print(f"\n   🎓 drill_recommendations:")
            for drill in coaching.get('drill_recommendations', []):
                print(f"      • {drill.drill_name}")        # use dot notation
                for step in drill.execution_step:           # use dot notation
                    print("-", step)
    else:
        print(f"\n⚠️ AI COACHING: Not available (check OPENAI_API_KEY in .env)")
    
    # Processing Info
    print(f"\n⚡ PROCESSING:")
    print(f"   Frames Processed: {result.total_frames_processed}")
    print(f"   Time: {result.processing_time_sec:.2f}s")
    print(f"   Status: {result.status}")
    
    print("\n" + "="*80 + "\n")
    
   
    
    # Show video with overlay
    show_ai_coaching_overlay(video_path, result)
    
    print("\n✅ Analysis complete!\n")

    return result



