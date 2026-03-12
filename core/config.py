"""
Configuration settings for the Golf Swing Analysis System
"""
from pydantic_settings import BaseSettings
from typing import List
import os
from pydantic import Field




class Settings(BaseSettings):
    """Application settings"""
    
    # Application
    APP_NAME: str = "Golf Swing Analysis API"
    DEBUG: bool = True
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    # CORS
    ALLOWED_ORIGINS: List[str] = ["*"]
    
    # File Upload
    MAX_VIDEO_SIZE_MB: int = 100
    MAX_VIDEO_DURATION_SEC: int = 30
    ALLOWED_VIDEO_FORMATS: List[str] = [".mp4", ".mov", ".avi"]
    UPLOAD_DIR: str = "data/uploads"
    OUTPUT_DIR: str = "data/outputs"
    CACHE_DIR: str = "data/cache"
    
    # Video Processing
    TARGET_FPS: int = 30
    TARGET_HEIGHT: int = 720
    FRAME_SKIP: int = 1  # Process every Nth frame (1 = all frames)
    
    # MediaPipe
    MEDIAPIPE_MODEL_COMPLEXITY: int = 2  # 0, 1, or 2 (higher = more accurate)
    MEDIAPIPE_MIN_DETECTION_CONFIDENCE: float = 0.5
    MEDIAPIPE_MIN_TRACKING_CONFIDENCE: float = 0.5
    MEDIAPIPE_SMOOTH_LANDMARKS: bool = True
    
    # Pose Quality Thresholds
    MIN_POSE_CONFIDENCE: float = 0.6
    MIN_VISIBILITY: float = 0.5
    
    # Biomechanics Thresholds
    MIN_SHOULDER_ROTATION: float = 45.0  # degrees
    MAX_SHOULDER_ROTATION: float = 120.0
    MIN_HIP_ROTATION: float = 30.0
    MAX_HIP_ROTATION: float = 60.0
    MIN_X_FACTOR: float = 10.0
    MAX_X_FACTOR: float = 40.0
    
    # Fault Detection Thresholds
    OVER_THE_TOP_THRESHOLD: float = 15.0  # degrees
    EARLY_EXTENSION_THRESHOLD: float = 10.0
    CASTING_THRESHOLD: float = 20.0
    HEAD_MOVEMENT_THRESHOLD: float = 50.0  # pixels
    
    # Scoring Weights
    TEMPO_WEIGHT: float = 0.2
    POWER_WEIGHT: float = 0.25
    BALANCE_WEIGHT: float = 0.25
    CONSISTENCY_WEIGHT: float = 0.3
    
    # OpenAI
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL: str = "gpt-4o"
    OPENAI_MAX_TOKENS: int = 1500
    OPENAI_TEMPERATURE: float = 0.7
    


    # Gemini
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = "gemini-2.5-flash"
    GEMINI_MAX_TOKENS: int = 1500
    GEMINI_TEMPERATURE: float = 0.7


    # Processing
    USE_GPU: bool = True
    MAX_WORKERS: int = 4
    
    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()


# Create necessary directories
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(settings.OUTPUT_DIR, exist_ok=True)
os.makedirs(settings.CACHE_DIR, exist_ok=True)
