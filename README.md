# Golf Swing AI Analysis System

A comprehensive AI-powered golf swing analysis system that uses computer vision and biomechanical analysis to provide detailed swing feedback, fault detection, and AI coaching.

## Features

🎥 **Video Analysis**
- Automatic golf swing detection and frame extraction
- Support for MP4 and common video formats
- Real-time video processing with metadata extraction

🧠 **AI-Powered Pose Detection**
- MediaPipe-based pose landmark detection
- 33-point pose tracking for precise biomechanical analysis
- Frame-by-frame pose sequence analysis

⛳ **Biomechanical Analysis**
- Rotation metrics (hip, shoulder, knee rotation)
- Balance and weight transfer analysis
- Arm position and club head tracking
- Lower body mechanics evaluation

🏌️ **Swing Phase Detection**
- Automatic detection of swing phases:
  - Setup
  - Backswing
  - Top of swing
  - Downswing
  - Impact
  - Follow-through
- Phase timing and tempo analysis

🔍 **Fault Detection**
- Over-the-top swing
- Early extension
- Casting (early release)
- Reverse pivot
- Head movement issues
- Poor weight transfer
- Swing plane issues
- Loss of posture

🎯 **Performance Scoring**
- Overall swing quality score (0-100)
- Skill level classification (Beginner, Intermediate, Advanced, Professional)
- Benchmark-based scoring system

🤖 **AI Coaching**
- OpenAI-powered coaching feedback
- Multi-language support (English, Bengali, Banglish)
- Personalized improvement recommendations
- Video overlay with coaching insights

## Requirements

### System Requirements
- Python 3.9+
- 8GB RAM minimum (16GB recommended)
- GPU (NVIDIA/CUDA) recommended for faster processing

### Python Dependencies
- **Core**: pydantic, python-multipart, python-dotenv
- **Computer Vision**: opencv-python, mediapipe, numpy
- **AI/ML**: openai, langchain, ultralytics (YOLOv11)
- **Optional**: redis (for caching), celery (for task queue)

## Installation

### 1. Clone the Repository
```bash
git clone <repository-url>
cd golf-ai-home/golf\ ai/ai-main
```

### 2. Create Virtual Environment
```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n golf-ai python=3.11
conda activate golf-ai
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download Model Files
Models are automatically downloaded on first use. Pre-trained models are stored in `models_cache/`:
- `pose_landmarker_heavy.task` - MediaPipe pose detection model
- `yolov11-golf-club-detection.pt` - YOLO golf club detector

### 5. Environment Configuration
Create a `.env` file in the project root:
```env
# OpenAI Configuration
OPENAI_API_KEY=your_api_key_here

# MediaPipe settings
MEDIAPIPE_MIN_DETECTION_CONFIDENCE=0.5
MEDIAPIPE_MIN_TRACKING_CONFIDENCE=0.5

# Processing settings
MAX_FRAME_WIDTH=1280
MAX_FRAME_HEIGHT=720
TARGET_FPS=30

# Cache settings (optional)
REDIS_URL=redis://localhost:6379
ENABLE_CACHING=true
```

## Quick Start

### Basic Video Analysis

```python
from analysis.pipeline import AnalysisPipeline

# Initialize pipeline
pipeline = AnalysisPipeline()

# Analyze a golf swing video
result = pipeline.analyze_video(
    video_path="path/to/golf_swing.mp4",
    job_id="unique_job_id",
    language="en",
    include_coaching=True
)

# Access results
print(f"Overall Score: {result.scores['overall_score']}")
print(f"Skill Level: {result.scores['skill_level']}")
print(f"Detected Faults: {[f['fault_type'] for f in result.detected_faults]}")
print(f"Coaching Feedback: {result.coaching_feedback['summary']}")
```

### Test Script
```bash
python test_analysis.py path/to/video.mp4 en
```

### Real-Time Webcam Analysis
```python
from realtime.camera import RealtimeAnalyzer

# Analyze live webcam feed
analyzer = RealtimeAnalyzer(
    camera_id=0,
    fps_target=30,
    show_skeleton=True,
    show_metrics=True
)

analyzer.run()
```

## Project Structure

```
golf-ai/
├── analysis/              # Main analysis pipeline
│   └── pipeline.py       # AnalysisPipeline orchestrator
│
├── models/               # Data models
│   ├── analysis.py      # Request/response models
│   ├── biomechanics.py  # Biomechanical metrics
│   ├── swing_phase.py   # Swing phase data
│   ├── faults.py        # Fault detection models
│   ├── scoring.py       # Scoring models
│   ├── pose.py          # Pose data structures
│   └── video.py         # Video metadata
│
├── video/               # Video processing
│   └── processor.py     # VideoProcessor (extraction, validation)
│
├── pose/                # Pose detection
│   └── detector.py      # PoseDetector (MediaPipe integration)
│
├── biomechanics/        # Biomechanical analysis
│   ├── analyzer.py      # BiomechanicsAnalyzer
│   └── utils.py         # Mathematical utilities
│
├── swing_phase/         # Swing phase detection
│   └── detector.py      # SwingPhaseDetector
│
├── fault_detection/     # Fault detection
│   └── detector.py      # FaultDetector
│
├── golf_club_detection/ # Club detection
│   └── detect_club.py   # Club detection with YOLO
│
├── scoring/             # Performance scoring
│   └── scorer.py        # SwingScorer
│
├── ai/                  # AI coaching
│   └── coaching.py      # CoachingAI (OpenAI integration)
│
├── realtime/            # Real-time analysis
│   └── camera.py        # RealtimeAnalyzer
│
├── create_analyzed_video/ # Video output
│   └── analyzed_video.py # VideoAnalyzer (overlay generation)
│
├── core/                # Core configuration
│   └── config.py        # Settings and constants
│
├── data/                # Data directories
│   ├── uploads/         # Input videos
│   ├── outputs/         # Output videos
│   └── cache/           # Cache storage
│
├── models_cache/        # Pre-trained models
│   ├── pose_landmarker_heavy.task
│   └── yolov11-golf-club-detection.pt
│
└── test files           # Testing scripts
    ├── test_analysis.py
    ├── test_complete_analysis.py
    ├── analyzed_video_test.py
    └── execute_analysis.py
```

## Usage Examples

### Example 1: Basic Analysis
```python
from analysis.pipeline import AnalysisPipeline

pipeline = AnalysisPipeline()
result = pipeline.analyze_video(
    video_path="golf_swing.mp4",
    job_id="swing_001"
)

# Results available in result object:
print(result.video_metadata)      # Video info
print(result.swing_phases)         # Detected phases
print(result.detected_faults)      # Faults found
print(result.scores)               # Performance scores
print(result.coaching_feedback)    # AI coaching
```

### Example 2: Multi-Language Coaching
```python
# English
result_en = pipeline.analyze_video("video.mp4", "job_1", language="en")

# Bengali
result_bn = pipeline.analyze_video("video.mp4", "job_2", language="bn")

# Banglish (Bengali in Latin script)
result_banglish = pipeline.analyze_video("video.mp4", "job_3", language="banglish")
```

### Example 3: Component-Level Usage
```python
from video.processor import VideoProcessor
from pose.detector import PoseDetector
from biomechanics.analyzer import BiomechanicsAnalyzer
from swing_phase.detector import SwingPhaseDetector
from fault_detection.detector import FaultDetector
from scoring.scorer import SwingScorer

# Step-by-step analysis
video_processor = VideoProcessor()
frames = video_processor.extract_frames("video.mp4")

pose_detector = PoseDetector()
pose_sequence = pose_detector.batch_process(frames)

biomech_analyzer = BiomechanicsAnalyzer()
bio_sequence = biomech_analyzer.analyze_sequence(pose_sequence)

phase_detector = SwingPhaseDetector()
phases, timing = phase_detector.detect_phases(pose_sequence, bio_sequence)

fault_detector = FaultDetector()
faults = fault_detector.detect_faults(bio_sequence, phases)

scorer = SwingScorer()
scorecard = scorer.score_swing(bio_sequence, phases, faults, timing)
```

### Example 4: Real-Time Analysis
```python
from realtime.camera import RealtimeAnalyzer

# Start real-time webcam analysis
analyzer = RealtimeAnalyzer(
    camera_id=0,
    fps_target=30,
    show_skeleton=True,
    show_metrics=True
)

analyzer.run()
# Press 'q' to quit, 'p' to pause
```

### Example 5: Create Analyzed Video with Overlay
```python
from create_analyzed_video.analyzed_video import video_analysis

result = video_analysis("input_video.mp4")
# Outputs analyzed video with skeleton overlay and coaching feedback
# File saved as: golf-swing-analysis-YYYY-MM-DD_HH-MM-SS.mp4
```

## API Response Structure

### AnalysisResponse Object
```python
{
    "status": "COMPLETED",  # PENDING, PROCESSING, COMPLETED, FAILED
    "job_id": "job_123",
    "error_message": null,
    "processing_time_sec": 25.5,
    "total_frames_processed": 450,
    
    "video_metadata": {
        "filename": "swing.mp4",
        "duration_sec": 2.5,
        "fps": 30,
        "width": 1920,
        "height": 1080,
        "total_frames": 75
    },
    
    "swing_phases": [
        {
            "frame_number": 10,
            "phase": "SETUP",
            "timestamp_ms": 333,
            "confidence": 0.95,
            "wrist_velocity": 0.5,
            "shoulder_velocity": 0.3
        },
        ...
    ],
    
    "phase_timing": {
        "setup_duration_ms": 500,
        "backswing_duration_ms": 800,
        "transition_duration_ms": 50,
        "downswing_duration_ms": 400,
        "impact_frame": 45,
        "tempo_ratio": 1.4
    },
    
    "biomechanics": [
        {
            "frame_number": 10,
            "hip_rotation": 45.2,
            "shoulder_rotation": 85.5,
            "knee_flex": 15.3,
            "balance_center": 0.48,
            "weight_distribution": "balanced",
            ...
        },
        ...
    ],
    
    "detected_faults": {
        "primary_fault": "over_the_top",
        "faults": [
            {
                "fault_type": "over_the_top",
                "severity": "HIGH",
                "frames": [35, 36, 37],
                "confidence": 0.92
            },
            ...
        ]
    },
    
    "scores": {
        "overall_score": 72.5,
        "skill_level": "INTERMEDIATE",
        "rotation_score": 78,
        "balance_score": 68,
        "tempo_score": 75,
        "swing_plane_score": 70
    },
    
    "coaching_feedback": {
        "summary": "Good swing with room for improvement...",
        "strengths": ["Good rotation", "Consistent tempo"],
        "areas_for_improvement": ["Reduce over-the-top motion", "Improve weight transfer"],
        "specific_recommendations": [
            "Focus on keeping external rotation angle below 85 degrees",
            "Work on hip-shoulder separation during downswing"
        ],
        "practice_drills": [
            "Align stick drill for swing plane",
            "Weight transfer drills with stability ball"
        ]
    }
}
```

## Configuration

Edit `core/config.py` to adjust:

```python
# Video processing thresholds
MAX_FRAME_WIDTH = 1280
MAX_FRAME_HEIGHT = 720
TARGET_FPS = 30

# MediaPipe settings
MEDIAPIPE_MIN_DETECTION_CONFIDENCE = 0.5
MEDIAPIPE_MIN_TRACKING_CONFIDENCE = 0.5

# Biomechanics thresholds
MAX_ROTATION_THRESHOLD = 120.0
HIGH_VEL_THRESHOLD = 5.0
MED_VEL_THRESHOLD = 2.0

# Fault detection thresholds
EARLY_EXTENSION_KNEE_THRESHOLD = 20.0
```

## Troubleshooting

### Common Issues

**Issue: "Model not found" error**
```
Solution: Models are downloaded automatically on first use. 
Ensure internet connection and sufficient disk space (~1.5GB).
```

**Issue: Low pose detection confidence**
```
Adjust MEDIAPIPE_MIN_DETECTION_CONFIDENCE in .env
Ensure good lighting and clear full-body visibility in video.
```

**Issue: Slow processing**
```
- Reduce video resolution
- Skip frames during extraction
- Use GPU if available (CUDA)
- Enable Redis caching for multiple analyses
```

**Issue: Inaccurate phase detection**
```
- Ensure video has clear, complete swing
- Check FPS (30+ recommended)
- Verify good video quality and lighting
```

## Performance Tips

1. **GPU Acceleration**: Install CUDA for faster processing
2. **Caching**: Enable Redis caching for batch processing
3. **Frame Skipping**: Use `skip_frames` parameter for faster initial analysis
4. **Resolution**: Process at 1280x720 for good balance of speed/quality
5. **Async Processing**: Use Celery for handling multiple analyses

## Development

### Running Tests
```bash
pytest                          # Run all tests
pytest -v                       # Verbose output
pytest test_analysis.py        # Specific test
```

### Running Test Scripts
```bash
# Basic analysis test
python test_analysis.py path/to/video.mp4

# Complete analysis with AI coaching
python test_complete_analysis.py

# Real-time analysis
python -c "from realtime.camera import RealtimeAnalyzer; RealtimeAnalyzer().run()"
```

## License

[Add your license here]

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## Support

For issues and questions:
- GitHub Issues: [Link]
- Email: [Contact]
- Documentation: [Link]

## Acknowledgments

- MediaPipe for pose detection
- OpenAI for AI coaching
- Ultralytics for YOLOv11 golf club detection
