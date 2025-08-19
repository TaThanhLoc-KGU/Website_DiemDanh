"""
Configuration file for Face Attendance System
Database: face_attendance_legacy
"""

# === DATABASE CONFIGURATION ===
MYSQL_HOST = "localhost"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = ""
MYSQL_DATABASE = "face_attendance_legacy"

# === ATTENDANCE SETTINGS ===
# Thời gian cho phép vào trước giờ học (phút)
EARLY_ARRIVAL_WINDOW = 40

# Ngưỡng tính trễ sau giờ bắt đầu (phút)
LATE_THRESHOLD = 15

# Ngưỡng confidence để nhận diện khuôn mặt
FACE_RECOGNITION_THRESHOLD = 0.5

# === CAMERA SETTINGS ===
# Kích thước khung hình camera
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# FPS camera
CAMERA_FPS = 15

# === FACE TRACKING SETTINGS ===
# Số frame tối đa trước khi xóa face khỏi tracker
MAX_DISAPPEARED_FRAMES = 10

# Ngưỡng IoU cho face tracking
FACE_TRACKING_IOU_THRESHOLD = 0.3

# Số frame tối thiểu để xác nhận attendance
MIN_FRAMES_FOR_ATTENDANCE = 5

# === LOGGING SETTINGS ===
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# === API SETTINGS ===
API_HOST = "0.0.0.0"
API_PORT = 8000

# === TEMPLATE DIRECTORIES ===
TEMPLATE_DIR = "templates"
STATIC_DIR = "static"