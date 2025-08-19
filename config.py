# config.py - Configuration Management
"""
Configuration management for Automated Attendance System
Quản lý cấu hình cho hệ thống điểm danh tự động
"""

import os
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field

class DatabaseSettings(BaseSettings):
    """Database configuration"""
    host: str = Field(default="localhost", description="MySQL host")
    port: int = Field(default=3306, description="MySQL port")
    user: str = Field(default="root", description="MySQL username")
    password: str = Field(default="", description="MySQL password")
    database: str = Field(default="face_attendance", description="Database name")

    class Config:
        env_prefix = "DB_"

class AttendanceSettings(BaseSettings):
    """Attendance timing configuration"""
    early_arrival_window: int = Field(default=30, description="Minutes before class to allow attendance")
    late_threshold: int = Field(default=15, description="Minutes after class start to mark as late")
    attendance_window: int = Field(default=60, description="Total attendance window in minutes")
    auto_mark_absent: bool = Field(default=True, description="Auto mark students as absent")

    class Config:
        env_prefix = "ATTENDANCE_"

class RecognitionSettings(BaseSettings):
    """Face recognition configuration"""
    threshold: float = Field(default=0.6, description="Recognition confidence threshold")
    min_face_size: int = Field(default=80, description="Minimum face size in pixels")
    confirmation_frames: int = Field(default=3, description="Frames needed to confirm recognition")
    use_gpu: bool = Field(default=True, description="Use GPU acceleration")
    use_tensorrt: bool = Field(default=False, description="Use TensorRT optimization")
    gpu_device_id: int = Field(default=0, description="GPU device ID")

    class Config:
        env_prefix = "RECOGNITION_"

class CameraSettings(BaseSettings):
    """Camera configuration"""
    max_fps: int = Field(default=30, description="Maximum FPS")
    frame_width: int = Field(default=1280, description="Frame width")
    frame_height: int = Field(default=720, description="Frame height")
    jpeg_quality: int = Field(default=85, description="JPEG compression quality")
    detection_interval: float = Field(default=0.1, description="Seconds between detections")

    class Config:
        env_prefix = "CAMERA_"

class SystemSettings(BaseSettings):
    """System-wide configuration"""
    environment: str = Field(default="development", description="Environment: development, production")
    debug: bool = Field(default=True, description="Debug mode")
    log_level: str = Field(default="INFO", description="Logging level")
    secret_key: str = Field(default="your-secret-key-here", description="Secret key for JWT")
    timezone: str = Field(default="Asia/Ho_Chi_Minh", description="System timezone")

    class Config:
        env_prefix = "SYSTEM_"

class AppConfig:
    """Main application configuration"""

    def __init__(self):
        self.db = DatabaseSettings()
        self.attendance = AttendanceSettings()
        self.recognition = RecognitionSettings()
        self.camera = CameraSettings()
        self.system = SystemSettings()

        # Create logs directory
        os.makedirs("logs", exist_ok=True)
        os.makedirs("static", exist_ok=True)
        os.makedirs("templates", exist_ok=True)

    def get_database_url(self) -> str:
        """Get database connection URL"""
        return f"mysql+pymysql://{self.db.user}:{self.db.password}@{self.db.host}:{self.db.port}/{self.db.database}"

    def get_mysql_connection_params(self) -> dict:
        """Get MySQL connection parameters for PyMySQL"""
        return {
            'host': self.db.host,
            'port': self.db.port,
            'user': self.db.user,
            'password': self.db.password,
            'database': self.db.database,
            'charset': 'utf8mb4',
            'autocommit': True
        }

    def is_production(self) -> bool:
        """Check if running in production"""
        return self.system.environment.lower() == "production"

    def get_log_config(self) -> dict:
        """Get logging configuration"""
        return {
            'version': 1,
            'disable_existing_loggers': False,
            'formatters': {
                'default': {
                    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                },
                'detailed': {
                    'format': '%(asctime)s - %(name)s - %(levelname)s - %(module)s - %(funcName)s - %(message)s',
                },
            },
            'handlers': {
                'console': {
                    'class': 'logging.StreamHandler',
                    'level': self.system.log_level,
                    'formatter': 'default',
                },
                'file': {
                    'class': 'logging.handlers.RotatingFileHandler',
                    'filename': 'logs/attendance_system.log',
                    'maxBytes': 10485760,  # 10MB
                    'backupCount': 5,
                    'level': self.system.log_level,
                    'formatter': 'detailed',
                    'encoding': 'utf-8',
                },
            },
            'loggers': {
                '': {  # Root logger
                    'handlers': ['console', 'file'],
                    'level': self.system.log_level,
                    'propagate': False,
                },
                'uvicorn': {
                    'handlers': ['console', 'file'],
                    'level': 'INFO',
                    'propagate': False,
                },
            },
        }

# Global config instance
config = AppConfig()

# === .env Template ===
ENV_TEMPLATE = """
# Database Configuration
DB_HOST=localhost
DB_PORT=3306
DB_USER=root
DB_PASSWORD=your_mysql_password
DB_DATABASE=face_attendance_legacy

# Attendance Settings
ATTENDANCE_EARLY_ARRIVAL_WINDOW=30
ATTENDANCE_LATE_THRESHOLD=15
ATTENDANCE_ATTENDANCE_WINDOW=60
ATTENDANCE_AUTO_MARK_ABSENT=true

# Recognition Settings
RECOGNITION_THRESHOLD=0.6
RECOGNITION_MIN_FACE_SIZE=80
RECOGNITION_CONFIRMATION_FRAMES=3
RECOGNITION_USE_GPU=true
RECOGNITION_USE_TENSORRT=false
RECOGNITION_GPU_DEVICE_ID=0

# Camera Settings
CAMERA_MAX_FPS=30
CAMERA_FRAME_WIDTH=1280
CAMERA_FRAME_HEIGHT=720
CAMERA_JPEG_QUALITY=85
CAMERA_DETECTION_INTERVAL=0.1

# System Settings
SYSTEM_ENVIRONMENT=development
SYSTEM_DEBUG=true
SYSTEM_LOG_LEVEL=INFO
SYSTEM_SECRET_KEY=your-secret-key-change-this-in-production
SYSTEM_TIMEZONE=Asia/Ho_Chi_Minh
"""

def create_env_file():
    """Create .env file if it doesn't exist"""
    if not os.path.exists('.env'):
        with open('.env', 'w', encoding='utf-8') as f:
            f.write(ENV_TEMPLATE.strip())
        print("✅ Created .env file with default configuration")
        print("⚠️  Please update the database password and other settings")
    else:
        print("📁 .env file already exists")

if __name__ == "__main__":
    # Run this to create .env file
    create_env_file()

    # Test configuration
    print("\n📋 Current Configuration:")
    print(f"Database: {config.db.host}:{config.db.port}/{config.db.database}")
    print(f"Environment: {config.system.environment}")
    print(f"Debug: {config.system.debug}")
    print(f"Recognition threshold: {config.recognition.threshold}")
    print(f"GPU enabled: {config.recognition.use_gpu}")
    print(f"Early arrival window: {config.attendance.early_arrival_window} minutes")
    print(f"Late threshold: {config.attendance.late_threshold} minutes")