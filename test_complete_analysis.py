"""
Complete Analysis Test with AI Coaching
Tests the full pipeline including OpenAI coaching feedback
"""
import sys
from pathlib import Path
import asyncio

sys.path.insert(0, str(Path(__file__).parent))

from analysis.pipeline import AnalysisPipeline


async def test_with_ai_coaching(video_path: str):
    """Test complete analysis with AI coaching"""
    
    print("\n" + "="*80)
    print("COMPLETE GOLF SWING ANALYSIS - WITH AI COACHING")
    print("="*80)
    print(f"\nVideo: {video_path}")
    print("Processing...")
    
    # Initialize pipeline
    pipeline = AnalysisPipeline()
    
    # Run analysis with AI coaching
    result = pipeline.analyze_video(
        video_path=video_path,
        job_id="test_with_ai",
        language="en",
        include_coaching=True  # Enable AI coaching
    )


    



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
    
    return result


async def main():
    """Main entry point"""
    if len(sys.argv) < 2:
        print("\nUsage: python test_complete_analysis.py <path_to_video>")
        print("\nExample:")
        print('  python test_complete_analysis.py "output_video_0PuF8duUo1A.mp4"')
        print("\nNote: Make sure OPENAI_API_KEY is set in .env file for AI coaching\n")
        return
    
    video_path = sys.argv[1]
    
    if not Path(video_path).exists():
        print(f"\n❌ Error: Video file not found: {video_path}\n")
        return
    
    await test_with_ai_coaching(video_path)


if __name__ == "__main__":
    asyncio.run(main())

