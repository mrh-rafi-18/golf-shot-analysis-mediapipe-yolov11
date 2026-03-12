"""
Simple Test Script for Golf Swing Analysis
Just provide the video path and run!
"""
import os
import sys
import time
import json
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from analysis.pipeline import AnalysisPipeline
from models.analysis import AnalysisStatus


def print_header(text):
    """Print formatted header"""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70 + "\n")


def test_video_analysis(video_path: str, language: str = "en"):
    """
    Test golf swing video analysis
    
    Args:
        video_path: Path to your golf swing video
        language: Language for coaching (en, bn, banglish)
    """
    
    # Check if video exists
    if not os.path.exists(video_path):
        print(f"❌ ERROR: Video file not found: {video_path}")
        print("Please provide a valid video file path.")
        return
    
    print_header("Golf Swing Video Analysis Test")
    
    print(f"📹 Video File: {video_path}")
    print(f"📏 File Size: {os.path.getsize(video_path) / (1024*1024):.2f} MB")
    print(f"🌍 Language: {language}")
    
    # Create pipeline
    print("\n🔧 Initializing analysis pipeline...")
    pipeline = AnalysisPipeline()
    
    # Generate job ID
    job_id = f"test_{int(time.time())}"
    print(f"🆔 Job ID: {job_id}")
    
    # Run analysis
    print_header("Running Analysis")
    print("⏳ This may take 15-30 seconds depending on video length...")
    print("🔍 Processing steps:")
    print("   1. Validating video...")
    print("   2. Extracting frames...")
    print("   3. Detecting pose landmarks...")
    print("   4. Analyzing biomechanics...")
    print("   5. Detecting swing phases...")
    print("   6. Identifying faults...")
    print("   7. Calculating scores...")
    print("   8. Generating AI coaching...")
    
    start_time = time.time()
    
    try:
        result = pipeline.analyze_video(
            video_path=video_path,
            job_id=job_id,
            language=language,
            include_coaching=True
        )
        
        elapsed = time.time() - start_time
        
        # Check status
        if result.status == AnalysisStatus.FAILED:
            print_header("Analysis Failed")
            print(f"❌ Error: {result.error_message}")
            return
        
        # Display results
        print_header("Analysis Complete!")
        print(f"✅ Processing Time: {elapsed:.2f} seconds\n")
        
        # Video Info
        print("📹 Video Information:")
        if result.video_metadata:
            vm = result.video_metadata
            print(f"   • Filename: {vm['filename']}")
            print(f"   • Duration: {vm['duration_sec']:.2f}s")
            print(f"   • FPS: {vm['fps']}")
            print(f"   • Resolution: {vm['width']}x{vm['height']}")
            print(f"   • Frames Processed: {result.total_frames_processed}")
        
        # Scores
        print_header("Performance Scores")
        if result.scores:
            scores = result.scores
            print(f"   🎯 Overall Score: {scores['overall_score']:.1f}/100")
            print(f"   📊 Skill Level: {scores['skill_level'].upper()}\n")
            print(f"   ⏱️  Tempo Score: {scores['tempo_score']:.1f}/100")
            print(f"   💪 Power Score: {scores['power_score']:.1f}/100")
            print(f"   ⚖️  Balance Score: {scores['balance_score']:.1f}/100")
            print(f"   🎲 Consistency Score: {scores['consistency_score']:.1f}/100")
            print(f"   🔧 Mechanics Score: {scores['mechanics_score']:.1f}/100")
        
        # Timing
        print_header("Swing Timing")
        if result.phase_timing:
            timing = result.phase_timing
            print(f"   • Tempo Ratio: {timing['tempo_ratio']:.2f} (ideal: 3.0)")
            print(f"   • Backswing Time: {timing['backswing_time_ms']:.0f}ms")
            print(f"   • Downswing Time: {timing['downswing_time_ms']:.0f}ms")
            print(f"   • Total Duration: {timing['total_swing_duration_ms']:.0f}ms")
        
        # Faults
        print_header("Detected Faults")
        if result.detected_faults:
            faults = result.detected_faults
            
            if faults['total_faults'] == 0:
                print("   ✅ No major faults detected! Great swing!")
            else:
                print(f"   ⚠️  Total Faults Found: {faults['total_faults']}\n")
                
                if faults['critical_faults']:
                    print("   🔴 CRITICAL Faults:")
                    for fault in faults['critical_faults']:
                        print(f"      • {fault['fault_type'].upper()}")
                        print(f"        - {fault['description']}")
                        print(f"        - Severity: {fault['severity']:.2f}")
                        print(f"        - Impact: {fault['impact']}\n")
                
                if faults['moderate_faults']:
                    print("   🟡 MODERATE Faults:")
                    for fault in faults['moderate_faults']:
                        print(f"      • {fault['fault_type'].upper()}: {fault['description']}\n")
                
                if faults['minor_faults']:
                    print("   🟢 MINOR Faults:")
                    for fault in faults['minor_faults']:
                        print(f"      • {fault['fault_type'].upper()}: {fault['description']}\n")
        
        # AI Coaching
        if result.coaching_feedback:
            print_header("AI Coaching Feedback")
            coaching = result.coaching_feedback
            
            print(f"📝 {coaching['overall_summary']}\n")
            
            if coaching['key_strengths']:
                print("💪 Key Strengths:")
                for i, strength in enumerate(coaching['key_strengths'], 1):
                    print(f"   {i}. {strength}")
            
            if coaching['improvement_areas']:
                print("\n🎯 Areas for Improvement:")
                for i, area in enumerate(coaching['improvement_areas'], 1):
                    print(f"   {i}. {area}")
            
            if coaching['coaching_tips']:
                print("\n💡 Coaching Tips:")
                for i, tip in enumerate(coaching['coaching_tips'], 1):
                    print(f"   {i}. {tip}")
            
            if coaching['drill_recommendations']:
                print("\n🏋️ Recommended Drills:")
                for i, drill in enumerate(coaching['drill_recommendations'], 1):
                    print(f"   {i}. {drill}")
        
        # Save report
        print_header("Saving Report")
        output_file = f"test_report_{job_id}.json"
        output_path = os.path.join("data", "outputs", output_file)
        
        with open(output_path, 'w') as f:
            json.dump(result.to_dict(), f, indent=2)
        
        print(f"💾 Full JSON report saved to: {output_path}")
        
        print_header("Test Complete!")
        print(f"✅ Analysis successful!")
        print(f"⏱️  Total time: {elapsed:.2f} seconds")
        
    except Exception as e:
        print_header("Analysis Error")
        print(f"❌ An error occurred: {str(e)}")
        import traceback
        traceback.print_exc()


def main():
    """Main function"""
    print_header("Golf Swing Analysis - Test Script")
    
    # =================================================================
    # 🎯 CONFIGURATION: Set your video path here
    # =================================================================
    
    VIDEO_PATH = "path/to/your/golf_swing_video.mp4"  # ← CHANGE THIS
    LANGUAGE = "en"  # Options: en, bn, banglish
    
    # =================================================================
    
    # Check if video path was changed
    if VIDEO_PATH == "path/to/your/golf_swing_video.mp4":
        print("⚠️  WARNING: Please set your video path in the script!\n")
        print("Edit the VIDEO_PATH variable in this script:")
        print(f"   File: {__file__}")
        print(f"   Line: ~165\n")
        
        # Try to use command line argument
        if len(sys.argv) > 1:
            VIDEO_PATH = sys.argv[1]
            print(f"✅ Using video path from command line: {VIDEO_PATH}\n")
        else:
            print("Usage Options:")
            print(f"  1. Edit VIDEO_PATH in {os.path.basename(__file__)}")
            print(f"  2. Run: python {os.path.basename(__file__)} <video_path>")
            print(f"  3. Run: python {os.path.basename(__file__)} <video_path> <language>\n")
            return
    
    # Get language from command line if provided
    if len(sys.argv) > 2:
        LANGUAGE = sys.argv[2]
    
    # Run test
    test_video_analysis(VIDEO_PATH, LANGUAGE)


if __name__ == "__main__":
    main()
