"""
Automated Attendance System - Enhanced Version with Buffalo_L, CUDA, Face Pose Detection
Hệ thống điểm danh tự động nâng cao với Buffalo_L, CUDA, phát hiện góc mặt và tracking tiên tiến
"""

import asyncio
import base64
import json
import logging
import os
import queue
import threading
import time
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, date, time as time_obj, timedelta
from typing import Optional, Dict, List, Set, Tuple, Any
import traceback
from enum import Enum
from scipy.optimize import linear_sum_assignment

import cv2
import numpy as np
import pymysql
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request, Depends
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

# Computer Vision
try:
    INSIGHTFACE_AVAILABLE = True
    from insightface.app import FaceAnalysis
    from insightface.model_zoo import get_model
    import onnxruntime as ort
except ImportError:
    INSIGHTFACE_AVAILABLE = False
    print("⚠️ InsightFace not available, using mock recognition")

# === PYDANTIC MODELS ===
class StartSessionRequest(BaseModel):
    """Request model for starting a session"""
    camera_source: str = "0"
    force_webcam: bool = False

# === ENUMS ===
class AttendanceStatus(Enum):
    CO_MAT = "CO_MAT"           # Có mặt
    DI_TRE = "DI_TRE"           # Đi trễ
    VANG_MAT = "VANG_MAT"       # Vắng mặt
    VANG_CO_PHEP = "VANG_CO_PHEP"  # Vắng có phép

class CameraMode(Enum):
    FIXED_CAMERA = "FIXED_CAMERA"      # Camera cố định
    WEBCAM_BACKUP = "WEBCAM_BACKUP"    # Webcam dự phòng

# === CONFIGURATION ===
class Config:
    # MySQL Database
    MYSQL_HOST = "localhost"
    MYSQL_PORT = 3306
    MYSQL_USER = "root"
    MYSQL_PASSWORD = ""
    MYSQL_DATABASE = "face_attendance_legacy"

    # Attendance timing (minutes)
    EARLY_ARRIVAL_WINDOW = 30  # Có thể điểm danh sớm 30 phút
    LATE_THRESHOLD = 15  # Quá 15 phút = đi trễ
    ATTENDANCE_WINDOW = 60  # Cửa sổ điểm danh tối đa 60 phút

    # Recognition settings
    RECOGNITION_THRESHOLD = 0.65
    MIN_FACE_SIZE = 100
    CONFIRMATION_FRAMES = 5
    MAX_FACE_ANGLE = 45
    MIN_FACE_QUALITY = 0.6

    # Performance
    MAX_FPS = 30
    DETECTION_INTERVAL = 0.1

    # Video settings
    FRAME_WIDTH = 1280
    FRAME_HEIGHT = 720
    JPEG_QUALITY = 85

    # Advanced tracking settings
    MAX_TRACKING_DISTANCE = 100
    MAX_TRACK_AGE = 30
    MIN_TRACK_HITS = 3

    # *** THÊM MỚI: Time Mapping cho lịch học ***
    TIET_TIME_MAPPING = {
        # Buổi sáng
        1: ("07:00", "07:50"),
        2: ("07:50", "08:40"),
        3: ("08:50", "09:40"),
        4: ("09:50", "10:40"),
        5: ("10:40", "11:30"),

        # Buổi chiều
        6: ("13:00", "13:50"),
        7: ("13:50", "14:40"),
        8: ("14:50", "15:40"),
        9: ("15:50", "16:40"),
        10: ("16:40", "17:30"),

        # Buổi tối
        11: ("18:15", "19:05"),
        12: ("19:05", "19:55"),
        13: ("20:05", "20:55")
    }

config = Config()

# === LOGGING ===
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('logs/automated_attendance.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)

# === ENHANCED FACE RECOGNITION CLASSES ===

@dataclass
class FaceQuality:
    """Enhanced face quality metrics with pose information"""
    # Pose angles (degrees)
    yaw: float = 0.0          # Left-right rotation (-90 to 90)
    pitch: float = 0.0        # Up-down rotation (-90 to 90)
    roll: float = 0.0         # Tilt rotation (-90 to 90)

    # Quality metrics
    brightness: float = 0.0    # Face brightness (0-255)
    sharpness: float = 0.0     # Face sharpness (0-1)
    face_area: int = 0         # Face bounding box area
    detection_score: float = 0.0  # Detection confidence

    # Computed quality
    pose_quality: float = 0.0  # Pose quality score (0-1)
    overall_quality: float = 0.0  # Overall quality score (0-1)

    def is_frontal_face(self, yaw_threshold=35, pitch_threshold=25, roll_threshold=25) -> bool:
        """Check if face is roughly frontal"""
        return (abs(self.yaw) <= yaw_threshold and
                abs(self.pitch) <= pitch_threshold and
                abs(self.roll) <= roll_threshold)

    def compute_pose_quality(self) -> float:
        """Compute pose quality score based on face angles"""
        # Best quality when face is frontal (all angles near 0)
        yaw_score = max(0, 1 - abs(self.yaw) / 45.0)
        pitch_score = max(0, 1 - abs(self.pitch) / 30.0)
        roll_score = max(0, 1 - abs(self.roll) / 30.0)

        self.pose_quality = (yaw_score + pitch_score + roll_score) / 3.0
        return self.pose_quality

    def compute_overall_quality(self) -> float:
        """Compute overall face quality score"""
        pose_score = self.compute_pose_quality()
        brightness_score = min(1.0, max(0.0, (self.brightness - 50) / 150.0))  # Optimal brightness 50-200
        area_score = min(1.0, self.face_area / 15000.0)  # Normalized area
        detection_score = self.detection_score

        self.overall_quality = (pose_score * 0.4 +
                               brightness_score * 0.2 +
                               area_score * 0.2 +
                               detection_score * 0.2)

        return self.overall_quality

@dataclass
class FaceDetection:
    """Enhanced face detection with pose and quality info"""
    bbox: Tuple[int, int, int, int]  # (x, y, width, height)
    embedding: np.ndarray
    confidence: float
    landmarks: Optional[np.ndarray] = None
    quality: Optional[FaceQuality] = None

    # Tracking info
    tracking_id: Optional[int] = None
    frame_count: int = 0
    confirmed: bool = False
    last_seen: float = field(default_factory=time.time)

    # Recognition info
    student_id: Optional[str] = None
    student_name: Optional[str] = None
    recognition_confidence: Optional[float] = None
    recognition_history: List[Tuple[str, float]] = field(default_factory=list)

class EnhancedFaceTracker:
    """Advanced face tracker with Hungarian algorithm and quality-based matching"""

    def __init__(self, max_distance_threshold=100, max_age=30, min_hits=3):
        self.tracks: Dict[int, FaceDetection] = {}
        self.next_track_id = 1
        self.max_distance_threshold = max_distance_threshold
        self.max_age = max_age
        self.min_hits = min_hits

        # History for motion prediction
        self.track_history: Dict[int, deque] = {}

        logger.info(f"🎯 Enhanced Face Tracker initialized")

    def update_tracks(self, detections: List[FaceDetection]) -> List[FaceDetection]:
        """Update tracks using Hungarian algorithm for optimal assignment"""
        current_time = time.time()

        # Age existing tracks
        self._age_tracks()

        if not detections:
            return list(self.tracks.values())

        # Compute cost matrix for assignment
        cost_matrix = self._compute_cost_matrix(detections)

        if len(self.tracks) > 0 and cost_matrix.size > 0:
            # Use Hungarian algorithm for optimal assignment
            try:
                track_indices, detection_indices = linear_sum_assignment(cost_matrix)

                # Update matched tracks
                matched_detections = set()
                for track_idx, det_idx in zip(track_indices, detection_indices):
                    if cost_matrix[track_idx, det_idx] <= self.max_distance_threshold:
                        track_id = list(self.tracks.keys())[track_idx]
                        detection = detections[det_idx]

                        self._update_existing_track(track_id, detection, current_time)
                        matched_detections.add(det_idx)
            except Exception as e:
                logger.debug(f"Hungarian assignment error: {e}")
                matched_detections = set()
        else:
            matched_detections = set()

        # Create new tracks for unmatched detections
        for i, detection in enumerate(detections):
            if i not in matched_detections:
                self._create_new_track(detection, current_time)

        # Clean up old tracks
        self._cleanup_old_tracks()

        return list(self.tracks.values())

    def _compute_cost_matrix(self, detections: List[FaceDetection]) -> np.ndarray:
        """Compute cost matrix for track-detection assignment"""
        if not self.tracks or not detections:
            return np.array([])

        num_tracks = len(self.tracks)
        num_detections = len(detections)
        cost_matrix = np.zeros((num_tracks, num_detections))

        track_ids = list(self.tracks.keys())

        for i, track_id in enumerate(track_ids):
            track = self.tracks[track_id]
            for j, detection in enumerate(detections):
                # Primary cost: spatial distance
                spatial_cost = self._compute_spatial_distance(track, detection)

                # Secondary cost: embedding similarity (if both have embeddings)
                embedding_cost = 0
                if (track.embedding is not None and detection.embedding is not None and
                    track.embedding.size > 0 and detection.embedding.size > 0):
                    try:
                        similarity = np.dot(track.embedding, detection.embedding) / (
                            np.linalg.norm(track.embedding) * np.linalg.norm(detection.embedding)
                        )
                        embedding_cost = (1 - similarity) * 50
                    except:
                        embedding_cost = 0

                # Quality-based cost adjustment
                quality_bonus = 0
                if detection.quality and detection.quality.overall_quality > 0.7:
                    quality_bonus = -10

                total_cost = spatial_cost + embedding_cost + quality_bonus
                cost_matrix[i, j] = total_cost

        return cost_matrix

    def _compute_spatial_distance(self, track: FaceDetection, detection: FaceDetection) -> float:
        """Compute spatial distance between track and detection"""
        track_center = (track.bbox[0] + track.bbox[2] // 2, track.bbox[1] + track.bbox[3] // 2)
        detection_center = (detection.bbox[0] + detection.bbox[2] // 2,
                          detection.bbox[1] + detection.bbox[3] // 2)

        distance = np.sqrt((track_center[0] - detection_center[0])**2 +
                          (track_center[1] - detection_center[1])**2)

        return distance

    def _update_existing_track(self, track_id: int, detection: FaceDetection, current_time: float):
        """Update existing track with new detection"""
        detection.tracking_id = track_id
        detection.frame_count = self.tracks[track_id].frame_count + 1
        detection.last_seen = current_time

        # Preserve recognition info if detection doesn't have it
        old_track = self.tracks[track_id]
        if not detection.student_id and old_track.student_id:
            detection.student_id = old_track.student_id
            detection.student_name = old_track.student_name
            detection.recognition_confidence = old_track.recognition_confidence

        # Update recognition history
        if detection.student_id and detection.recognition_confidence:
            detection.recognition_history = old_track.recognition_history.copy()
            detection.recognition_history.append((detection.student_id, detection.recognition_confidence))
            if len(detection.recognition_history) > 10:
                detection.recognition_history = detection.recognition_history[-10:]

        # Enhanced confirmation logic
        if (detection.frame_count >= config.MIN_TRACK_HITS and
            detection.quality and detection.quality.overall_quality > config.MIN_FACE_QUALITY and
            detection.student_id and detection.recognition_confidence and
            detection.recognition_confidence > config.RECOGNITION_THRESHOLD):
            detection.confirmed = True
            if not old_track.confirmed:
                logger.info(f"✅ Track {track_id} CONFIRMED: {detection.student_name} "
                           f"(frames: {detection.frame_count}, quality: {detection.quality.overall_quality:.2f})")

        # Update track history
        if track_id not in self.track_history:
            self.track_history[track_id] = deque(maxlen=5)

        center = (detection.bbox[0] + detection.bbox[2] // 2,
                 detection.bbox[1] + detection.bbox[3] // 2)
        self.track_history[track_id].append((center, current_time))

        self.tracks[track_id] = detection

    def _create_new_track(self, detection: FaceDetection, current_time: float):
        """Create new track for unmatched detection"""
        detection.tracking_id = self.next_track_id
        detection.frame_count = 1
        detection.confirmed = False
        detection.last_seen = current_time

        self.tracks[self.next_track_id] = detection
        self.track_history[self.next_track_id] = deque(maxlen=5)

        center = (detection.bbox[0] + detection.bbox[2] // 2,
                 detection.bbox[1] + detection.bbox[3] // 2)
        self.track_history[self.next_track_id].append((center, current_time))

        logger.debug(f"🆕 New track created: ID {self.next_track_id}")
        self.next_track_id += 1

    def _age_tracks(self):
        """Age tracks that haven't been matched"""
        current_time = time.time()
        to_remove = []

        for track_id, track in self.tracks.items():
            age = current_time - track.last_seen
            if age > self.max_age:
                to_remove.append(track_id)

        for track_id in to_remove:
            logger.debug(f"🗑️ Removing aged track: ID {track_id}")
            del self.tracks[track_id]
            if track_id in self.track_history:
                del self.track_history[track_id]

    def _cleanup_old_tracks(self):
        """Clean up tracks that are too old or have poor quality"""
        current_time = time.time()
        to_remove = []

        for track_id, track in self.tracks.items():
            age = current_time - track.last_seen
            if age > self.max_age:
                to_remove.append(track_id)
                continue

            # Remove tracks with consistently poor quality
            if (track.frame_count > 15 and
                track.quality and track.quality.overall_quality < 0.3 and
                not track.confirmed):
                to_remove.append(track_id)

        for track_id in to_remove:
            if track_id in self.tracks:
                del self.tracks[track_id]
            if track_id in self.track_history:
                del self.track_history[track_id]

# === DATA CLASSES (keeping existing ones) ===
@dataclass
class ClassSchedule:
    """Lịch học của lớp"""
    ma_lich: str
    ma_lhp: str
    ma_phong: str
    ma_gv: str
    ten_lhp: str
    ten_mon_hoc: str
    ten_giang_vien: str
    ten_phong: str
    ngay_cu_the: date
    tiet_bat_dau: int
    so_tiet: int
    gio_bat_dau: time_obj
    gio_ket_thuc: time_obj
    sinh_vien_list: List[str]

@dataclass
class RoomStatus:
    """Trạng thái phòng học"""
    ma_phong: str
    ten_phong: str
    camera_id: Optional[int]
    camera_ip: Optional[str]
    is_active: bool
    current_schedule: Optional[ClassSchedule]
    next_schedule: Optional[ClassSchedule]
    camera_mode: CameraMode
    attendance_session_active: bool

@dataclass
class AttendanceRecord:
    ma_sv: str
    ho_ten: str
    ma_lhp: str
    ma_lich: str
    ma_phong: str
    ngay_diem_danh: date
    thoi_gian_vao: time_obj
    trang_thai: AttendanceStatus
    confidence: float
    camera_mode: CameraMode

# === DATABASE SERVICES (keeping existing ones) ===
class ScheduleService:
    """Service xử lý lịch học"""

    def __init__(self, db_connection):
        self.db = db_connection

    def get_current_and_next_schedule(self, ma_phong: str) -> Tuple[Optional[ClassSchedule], Optional[ClassSchedule]]:
        """Lấy lịch hiện tại và lịch tiếp theo của phòng - UPDATED WITH NEW TIME MAPPING"""
        try:
            today = date.today()
            current_weekday = today.weekday() + 2  # Monday = 2, Sunday = 8
            now = datetime.now().time()

            logger.info(f"🔍 Searching schedules for room {ma_phong} on weekday {current_weekday} at {now}")

            # Query đơn giản hơn - không tính toán time trong SQL
            query = """
                    SELECT lh.ma_lich,
                           lh.ma_lhp,
                           lh.ma_phong,
                           lhp.ma_gv,
                           lh.tiet_bat_dau,
                           lh.so_tiet,
                           lh.thu,
                           mh.ten_mh,
                           gv.ho_ten AS ten_giang_vien,
                           ph.ten_phong
                    FROM lichhoc lh
                             JOIN lophocphan lhp ON lh.ma_lhp = lhp.ma_lhp
                             JOIN monhoc mh ON lhp.ma_mh = mh.ma_mh
                             JOIN giangvien gv ON lhp.ma_gv = gv.ma_gv
                             JOIN phonghoc ph ON lh.ma_phong = ph.ma_phong
                    WHERE lh.ma_phong = %s
                      AND lh.thu = %s
                      AND lh.is_active = 1
                      AND lhp.is_active = 1
                    ORDER BY lh.tiet_bat_dau;
                    """

            with self.db.cursor() as cursor:
                cursor.execute(query, (ma_phong, current_weekday))
                schedules = cursor.fetchall()

                logger.info(f"📚 Found {len(schedules)} schedules for room {ma_phong}")

                current_schedule = None
                next_schedule = None

                for schedule_data in schedules:
                    schedule = self._create_schedule_object_with_new_timing(schedule_data, today)

                    if not schedule:  # Skip nếu không map được thời gian
                        continue

                    # Kiểm tra lịch hiện tại (đang trong giờ học + cửa sổ điểm danh)
                    attendance_start = (datetime.combine(today, schedule.gio_bat_dau) -
                                        timedelta(minutes=config.EARLY_ARRIVAL_WINDOW)).time()
                    attendance_end = (datetime.combine(today, schedule.gio_ket_thuc) +
                                      timedelta(minutes=config.LATE_THRESHOLD)).time()

                    logger.debug(f"Schedule {schedule.ma_lich}: {attendance_start} <= {now} <= {attendance_end}")

                    if attendance_start <= now <= attendance_end:
                        current_schedule = schedule
                        logger.info(
                            f"✅ Current schedule: {schedule.ten_lhp} ({schedule.gio_bat_dau} - {schedule.gio_ket_thuc})")
                    elif schedule.gio_bat_dau > now and next_schedule is None:
                        next_schedule = schedule
                        logger.info(
                            f"📅 Next schedule: {schedule.ten_lhp} ({schedule.gio_bat_dau} - {schedule.gio_ket_thuc})")

                return current_schedule, next_schedule

        except Exception as e:
            logger.error(f"❌ Error getting schedule for room {ma_phong}: {e}")
            import traceback
            traceback.print_exc()
            return None, None

    def _create_schedule_object_with_new_timing(self, schedule_data, ngay_cu_the: date) -> Optional[ClassSchedule]:
        """Tạo ClassSchedule object với time mapping mới"""
        try:
            # Unpack data từ query
            (ma_lich, ma_lhp, ma_phong, ma_gv, tiet_bat_dau, so_tiet, thu,
             ten_mh, ten_giang_vien, ten_phong) = schedule_data

            # Tính thời gian bắt đầu và kết thúc dựa trên mapping mới
            gio_bat_dau, gio_ket_thuc = self._calculate_class_time(tiet_bat_dau, so_tiet)

            if not gio_bat_dau or not gio_ket_thuc:
                logger.warning(f"⚠️ Cannot calculate time for tiet {tiet_bat_dau}, so_tiet {so_tiet}")
                return None

            # Lấy danh sách sinh viên
            sinh_vien_list = self._get_students_in_class(ma_lhp)

            return ClassSchedule(
                ma_lich=ma_lich,
                ma_lhp=ma_lhp,
                ma_phong=ma_phong,
                ma_gv=ma_gv,
                ten_lhp=f"{ten_mh} - Nhóm {ma_lhp.split('_')[-1] if '_' in ma_lhp else '1'}",
                ten_mon_hoc=ten_mh,
                ten_giang_vien=ten_giang_vien,
                ten_phong=ten_phong,
                ngay_cu_the=ngay_cu_the,
                tiet_bat_dau=tiet_bat_dau,
                so_tiet=so_tiet,
                gio_bat_dau=gio_bat_dau,
                gio_ket_thuc=gio_ket_thuc,
                sinh_vien_list=sinh_vien_list
            )

        except Exception as e:
            logger.error(f"❌ Error creating schedule object: {e}")
            return None

    def _calculate_class_time(self, tiet_bat_dau: int, so_tiet: int) -> Tuple[Optional[time_obj], Optional[time_obj]]:
        """Tính thời gian bắt đầu và kết thúc dựa trên mapping mới"""
        try:
            # Lấy thời gian bắt đầu từ mapping
            if tiet_bat_dau not in config.TIET_TIME_MAPPING:
                logger.warning(f"⚠️ Tiết {tiet_bat_dau} not found in mapping")
                return None, None

            start_time_str, _ = config.TIET_TIME_MAPPING[tiet_bat_dau]

            # Parse thời gian bắt đầu
            start_hour, start_minute = map(int, start_time_str.split(':'))
            gio_bat_dau = time_obj(start_hour, start_minute)

            # Tính thời gian kết thúc dựa trên số tiết
            tiet_ket_thuc = tiet_bat_dau + so_tiet - 1

            if tiet_ket_thuc not in config.TIET_TIME_MAPPING:
                logger.warning(f"⚠️ Tiết kết thúc {tiet_ket_thuc} not found in mapping")
                return None, None

            _, end_time_str = config.TIET_TIME_MAPPING[tiet_ket_thuc]

            # Parse thời gian kết thúc
            end_hour, end_minute = map(int, end_time_str.split(':'))
            gio_ket_thuc = time_obj(end_hour, end_minute)

            logger.debug(f"✅ Calculated time: Tiết {tiet_bat_dau}-{tiet_ket_thuc} = {gio_bat_dau} - {gio_ket_thuc}")

            return gio_bat_dau, gio_ket_thuc

        except Exception as e:
            logger.error(f"❌ Error calculating class time: {e}")
            return None, None

    def _create_schedule_object(self, schedule_data, ngay_cu_the: date) -> ClassSchedule:
        """Tạo ClassSchedule object từ database row"""
        (ma_lich, ma_lhp, ma_phong, ma_gv, tiet_bat_dau, so_tiet, thu,
         ten_mh, ten_giang_vien, ten_phong, gio_bat_dau, gio_ket_thuc) = schedule_data

        sinh_vien_list = self._get_students_in_class(ma_lhp)

        def _to_time(val):
            if isinstance(val, timedelta):
                total_seconds = int(val.total_seconds())
                hours = total_seconds // 3600
                minutes = (total_seconds % 3600) // 60
                seconds = total_seconds % 60
                return time_obj(hour=hours, minute=minutes, second=seconds)
            elif isinstance(val, time_obj):
                return val
            elif isinstance(val, str):
                parts = val.split(':')
                return time_obj(int(parts[0]), int(parts[1]), int(parts[2]) if len(parts) > 2 else 0)
            return val

        return ClassSchedule(
            ma_lich=ma_lich,
            ma_lhp=ma_lhp,
            ma_phong=ma_phong,
            ma_gv=ma_gv,
            ten_lhp=f"{ten_mh} - Nhóm {ma_lhp.split('_')[-1] if '_' in ma_lhp else '1'}",
            ten_mon_hoc=ten_mh,
            ten_giang_vien=ten_giang_vien,
            ten_phong=ten_phong,
            ngay_cu_the=ngay_cu_the,
            tiet_bat_dau=tiet_bat_dau,
            so_tiet=so_tiet,
            gio_bat_dau=_to_time(gio_bat_dau),
            gio_ket_thuc=_to_time(gio_ket_thuc),
            sinh_vien_list=sinh_vien_list
        )

    def _get_students_in_class(self, ma_lhp: str) -> List[str]:
        """Lấy danh sách sinh viên trong lớp - KHÔNG THAY ĐỔI"""
        try:
            query = """
            SELECT sv.ma_sv
            FROM lhp_sinhvien lsv
            JOIN sinhvien sv ON lsv.ma_sv = sv.ma_sv
            WHERE lsv.ma_lhp = %s 
                AND lsv.is_active = 1
                AND sv.is_active = 1
            """

            with self.db.cursor() as cursor:
                cursor.execute(query, (ma_lhp,))
                return [row[0] for row in cursor.fetchall()]

        except Exception as e:
            logger.error(f"❌ Error getting students for class {ma_lhp}: {e}")
            return []

    def get_tiet_time_info(self, tiet_so: int) -> Optional[Dict]:
        """Utility method để lấy thông tin thời gian của một tiết"""
        if tiet_so in config.TIET_TIME_MAPPING:
            start_str, end_str = config.TIET_TIME_MAPPING[tiet_so]

            # Xác định buổi học
            if 1 <= tiet_so <= 5:
                buoi = "Sáng"
            elif 6 <= tiet_so <= 10:
                buoi = "Chiều"
            elif 11 <= tiet_so <= 13:
                buoi = "Tối"
            else:
                buoi = "Unknown"

            return {
                'tiet_so': tiet_so,
                'gio_bat_dau': start_str,
                'gio_ket_thuc': end_str,
                'buoi': buoi
            }
        return None

class RoomService:
    """Service quản lý phòng học"""

    def __init__(self, db_connection):
        self.db = db_connection
        self.schedule_service = ScheduleService(db_connection)

    def get_all_rooms(self) -> List[RoomStatus]:
        """Lấy tất cả phòng học và trạng thái"""
        try:
            query = """
            SELECT 
                ph.ma_phong,
                ph.ten_phong,
                c.id as camera_id,
                c.ip_address,
                ph.is_active
            FROM phonghoc ph
            LEFT JOIN camera c ON ph.ma_phong = c.ma_phong AND c.is_active = 1
            WHERE ph.is_active = 1
            ORDER BY ph.ten_phong
            """

            with self.db.cursor() as cursor:
                cursor.execute(query)
                rooms_data = cursor.fetchall()

                rooms = []
                for room_data in rooms_data:
                    ma_phong, ten_phong, camera_id, camera_ip, is_active = room_data

                    current_schedule, next_schedule = self.schedule_service.get_current_and_next_schedule(ma_phong)

                    room_status = RoomStatus(
                        ma_phong=ma_phong,
                        ten_phong=ten_phong,
                        camera_id=camera_id,
                        camera_ip=camera_ip,
                        is_active=is_active,
                        current_schedule=current_schedule,
                        next_schedule=next_schedule,
                        camera_mode=CameraMode.FIXED_CAMERA if camera_id else CameraMode.WEBCAM_BACKUP,
                        attendance_session_active=current_schedule is not None
                    )

                    rooms.append(room_status)

                return rooms

        except Exception as e:
            logger.error(f"❌ Error getting rooms: {e}")
            return []

    def get_room_status(self, ma_phong: str) -> Optional[RoomStatus]:
        """Lấy trạng thái chi tiết của một phòng"""
        rooms = self.get_all_rooms()
        for room in rooms:
            if room.ma_phong == ma_phong:
                return room
        return None

class AttendanceService:
    """Service xử lý điểm danh"""

    def __init__(self, db_connection):
        self.db = db_connection

    def record_attendance(self, ma_sv: str, schedule: ClassSchedule,
                          confidence: float, camera_mode: CameraMode) -> AttendanceRecord:
        """Ghi điểm danh cho sinh viên"""
        try:
            now = datetime.now()
            current_time = now.time()

            status = self._calculate_attendance_status(current_time, schedule)

            student_info = self._get_student_info(ma_sv)
            if not student_info:
                raise Exception(f"Student {ma_sv} not found")

            existing_attendance = self._check_existing_attendance(ma_sv, schedule.ma_lich)
            if existing_attendance:
                logger.info(f"Student {ma_sv} already attended for {schedule.ma_lich}")
                return existing_attendance

            record = AttendanceRecord(
                ma_sv=ma_sv,
                ho_ten=student_info['ho_ten'],
                ma_lhp=schedule.ma_lhp,
                ma_lich=schedule.ma_lich,
                ma_phong=schedule.ma_phong,
                ngay_diem_danh=schedule.ngay_cu_the,
                thoi_gian_vao=current_time,
                trang_thai=status,
                confidence=confidence,
                camera_mode=camera_mode
            )

            self._save_attendance_record(record)

            logger.info(f"📝 ATTENDANCE: {student_info['ho_ten']} ({ma_sv}) - {status.value} - {confidence:.3f}")

            return record

        except Exception as e:
            logger.error(f"❌ Error recording attendance for {ma_sv}: {e}")
            raise

    def _calculate_attendance_status(self, current_time: time_obj, schedule: ClassSchedule) -> AttendanceStatus:
        """Tính trạng thái điểm danh dựa trên thời gian"""
        class_start = schedule.gio_bat_dau
        late_threshold = (datetime.combine(date.today(), class_start) +
                         timedelta(minutes=config.LATE_THRESHOLD)).time()

        if current_time <= class_start:
            return AttendanceStatus.CO_MAT
        elif current_time <= late_threshold:
            return AttendanceStatus.DI_TRE
        else:
            return AttendanceStatus.DI_TRE

    def _get_student_info(self, ma_sv: str) -> Optional[Dict]:
        """Lấy thông tin sinh viên"""
        try:
            query = """
            SELECT ma_sv, ho_ten, email, ma_lop
            FROM sinhvien 
            WHERE ma_sv = %s AND is_active = 1
            """

            with self.db.cursor() as cursor:
                cursor.execute(query, (ma_sv,))
                result = cursor.fetchone()

                if result:
                    return {
                        'ma_sv': result[0],
                        'ho_ten': result[1],
                        'email': result[2],
                        'ma_lop': result[3]
                    }

        except Exception as e:
            logger.error(f"❌ Error getting student info for {ma_sv}: {e}")

        return None

    def _check_existing_attendance(self, ma_sv: str, ma_lich: str) -> Optional[AttendanceRecord]:
        """Kiểm tra sinh viên đã điểm danh chưa"""
        try:
            query = """
                    SELECT dd.ma_sv, \
                           sv.ho_ten, \
                           lh.ma_lhp, \
                           dd.ma_lich, \
                           lh.ma_phong,
                           dd.ngay_diem_danh, \
                           dd.thoi_gian_vao, \
                           dd.trang_thai
                    FROM diemdanh dd
                             JOIN sinhvien sv ON dd.ma_sv = sv.ma_sv
                             JOIN lichhoc lh ON dd.ma_lich = lh.ma_lich
                    WHERE dd.ma_sv = %s \
                      AND dd.ma_lich = %s \
                    """

            with self.db.cursor() as cursor:
                cursor.execute(query, (ma_sv, ma_lich))
                result = cursor.fetchone()

                if result:
                    return AttendanceRecord(
                        ma_sv=result[0],
                        ho_ten=result[1],
                        ma_lhp=result[2],
                        ma_lich=result[3],
                        ma_phong=result[4],
                        ngay_diem_danh=result[5],
                        thoi_gian_vao=result[6],
                        trang_thai=AttendanceStatus(result[7]),
                        confidence=1.0,
                        camera_mode=CameraMode.FIXED_CAMERA
                    )

        except Exception as e:
            logger.error(f"❌ Error checking existing attendance: {e}")

        return None

    def _save_attendance_record(self, record: AttendanceRecord):
        """Lưu bản ghi điểm danh vào database"""
        try:
            query = """
            INSERT INTO diemdanh (
                ma_sv, ma_lich, ngay_diem_danh, thoi_gian_vao, 
                trang_thai, ghi_chu, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s)
            """

            ghi_chu = f"Face Recognition - {record.camera_mode.value} - Confidence: {record.confidence:.3f}"

            with self.db.cursor() as cursor:
                cursor.execute(query, (
                    record.ma_sv,
                    record.ma_lich,
                    record.ngay_diem_danh,
                    record.thoi_gian_vao,
                    record.trang_thai.value,
                    ghi_chu,
                    datetime.now()
                ))

        except Exception as e:
            logger.error(f"❌ Error saving attendance record: {e}")
            raise

    def get_attendance_summary(self, ma_lich: str, ngay_diem_danh: date = None) -> Dict:
        """Lấy tóm tắt điểm danh của lớp"""
        try:
            if ngay_diem_danh is None:
                ngay_diem_danh = date.today()

            query_students = """
                             SELECT COUNT(DISTINCT sv.ma_sv) as total_students
                             FROM lichhoc lh
                                      JOIN lhp_sinhvien lsv ON lh.ma_lhp = lsv.ma_lhp
                                      JOIN sinhvien sv ON lsv.ma_sv = sv.ma_sv
                             WHERE lh.ma_lich = %s
                               AND lsv.is_active = 1
                               AND sv.is_active = 1 \
                             """

            query_attendance = """
                               SELECT COUNT(CASE WHEN dd.trang_thai = 'CO_MAT' THEN 1 END)       as present,
                                      COUNT(CASE WHEN dd.trang_thai = 'DI_TRE' THEN 1 END)       as late,
                                      COUNT(CASE WHEN dd.trang_thai = 'VANG_MAT' THEN 1 END)     as absent,
                                      COUNT(CASE WHEN dd.trang_thai = 'VANG_CO_PHEP' THEN 1 END) as excused
                               FROM diemdanh dd
                               WHERE dd.ma_lich = %s
                                 AND dd.ngay_diem_danh = %s \
                               """

            with self.db.cursor() as cursor:
                cursor.execute(query_students, (ma_lich,))
                result = cursor.fetchone()
                total_students = result[0] if result else 0

                cursor.execute(query_attendance, (ma_lich, ngay_diem_danh))
                attendance_stats = cursor.fetchone()

                if attendance_stats:
                    present = attendance_stats[0] or 0
                    late = attendance_stats[1] or 0
                    absent = attendance_stats[2] or 0
                    excused = attendance_stats[3] or 0
                else:
                    present = late = absent = excused = 0

                attendance_rate = (present + late) / total_students * 100 if total_students > 0 else 0

                return {
                    'total_students': int(total_students),
                    'present': int(present),
                    'late': int(late),
                    'absent': int(absent),
                    'excused': int(excused),
                    'attendance_rate': round(float(attendance_rate), 2)
                }

        except Exception as e:
            logger.error(f"❌ Error getting attendance summary: {e}")

        return {'total_students': 0, 'present': 0, 'late': 0, 'absent': 0, 'excused': 0, 'attendance_rate': 0.0}

# === ENHANCED FACE RECOGNITION SYSTEM ===
class AutomatedFaceRecognition:
    """Enhanced face recognition system with Buffalo_L, CUDA, and advanced tracking"""

    def __init__(self):
        # Database connection
        self.db = self._connect_database()

        # Services
        self.room_service = RoomService(self.db)
        self.schedule_service = ScheduleService(self.db)
        self.attendance_service = AttendanceService(self.db)

        # Enhanced face recognition
        self.face_db: Dict[str, np.ndarray] = {}
        self.student_info: Dict[str, Dict] = {}
        self.device = self._setup_device()
        self._init_face_analysis()
        self.load_face_database()

        # Current session
        self.current_room: Optional[str] = None
        self.current_schedule: Optional[ClassSchedule] = None
        self.camera_mode: CameraMode = CameraMode.FIXED_CAMERA

        # Camera and streaming
        self.camera = None
        self.is_streaming = False
        self.frame_queue = queue.Queue(maxsize=10)
        self.result_queue = queue.Queue(maxsize=50)
        self.detection_thread = None
        self.recognition_thread = None
        self.stop_event = threading.Event()

        # Enhanced tracking
        self.face_tracker = EnhancedFaceTracker(
            max_distance_threshold=config.MAX_TRACKING_DISTANCE,
            max_age=config.MAX_TRACK_AGE,
            min_hits=config.MIN_TRACK_HITS
        )
        self.attended_students: Set[str] = set()
        self.attendance_records: List[AttendanceRecord] = []

        # Enhanced stats
        self.stats = {
            'total_detections': 0,
            'total_recognitions': 0,
            'total_attendance': 0,
            'high_quality_detections': 0,
            'frontal_face_detections': 0,
            'session_start': None
        }

    def _connect_database(self):
        """Kết nối database"""
        try:
            connection = pymysql.connect(
                host=config.MYSQL_HOST,
                port=config.MYSQL_PORT,
                user=config.MYSQL_USER,
                password=config.MYSQL_PASSWORD,
                database=config.MYSQL_DATABASE,
                charset='utf8mb4',
                autocommit=True
            )
            logger.info(f"✅ Connected to database: {config.MYSQL_DATABASE}")
            return connection
        except Exception as e:
            logger.error(f"❌ Database connection failed: {e}")
            raise

    def _setup_device(self) -> str:
        """Setup CUDA device if available"""
        try:
            providers = ort.get_available_providers()
            if 'CUDAExecutionProvider' in providers:
                logger.info("✅ CUDA detected and will be used")
                return "cuda"
            else:
                logger.warning("⚠️ CUDA not available, using CPU")
                return "cpu"
        except Exception as e:
            logger.error(f"❌ Error checking CUDA: {e}")
            return "cpu"

    def _init_face_analysis(self):
        """Initialize InsightFace with Buffalo_L model and CUDA"""
        if not INSIGHTFACE_AVAILABLE:
            logger.warning("⚠️ InsightFace not available")
            self.app = None
            return

        try:
            # Setup providers based on device
            if self.device == "cuda":
                providers = [
                    ('CUDAExecutionProvider', {
                        'device_id': 0,
                        'arena_extend_strategy': 'kNextPowerOfTwo',
                        'gpu_mem_limit': 2 * 1024 * 1024 * 1024,  # 2GB
                        'cudnn_conv_algo_search': 'EXHAUSTIVE',
                        'do_copy_in_default_stream': True,
                    }),
                    'CPUExecutionProvider'
                ]
                ctx_id = 0  # GPU
            else:
                providers = ['CPUExecutionProvider']
                ctx_id = -1  # CPU

            # Initialize FaceAnalysis with Buffalo_L model
            self.app = FaceAnalysis(
                name='buffalo_l',  # Explicitly use Buffalo_L model
                providers=providers,
                allowed_modules=['detection', 'recognition']
            )

            # Prepare with specific context and detection size
            self.app.prepare(ctx_id=ctx_id, det_size=(640, 640))

            logger.info(f"✅ Face analysis initialized with Buffalo_L model")
            logger.info(f"🔧 Device: {self.device}")
            logger.info(f"🔧 Providers: {[p[0] if isinstance(p, tuple) else p for p in providers]}")

        except Exception as e:
            logger.error(f"❌ Face analysis initialization failed: {e}")
            self.app = None

    def load_face_database(self):
        """Load face database with enhanced validation"""
        try:
            query = """
                    SELECT sv.ma_sv, sv.ho_ten, sv.embedding, sv.ma_lop
                    FROM sinhvien sv
                    WHERE sv.is_active = 1
                      AND sv.embedding IS NOT NULL
                      AND sv.embedding != ''
                AND LENGTH(sv.embedding) > 10 \
                    """

            with self.db.cursor() as cursor:
                cursor.execute(query)
                results = cursor.fetchall()

                self.face_db = {}
                self.student_info = {}
                valid_count = 0
                error_count = 0

                logger.info(f"🔍 Loading face embeddings from {len(results)} students...")

                for row in results:
                    ma_sv, ho_ten, embedding_str, ma_lop = row

                    try:
                        embedding = self._parse_embedding(embedding_str)
                        if embedding is not None and self._validate_embedding(embedding):
                            # Normalize embedding for better recognition
                            normalized_embedding = embedding / np.linalg.norm(embedding)

                            self.face_db[ma_sv] = normalized_embedding
                            self.student_info[ma_sv] = {
                                'name': ho_ten,
                                'student_code': ma_sv,
                                'class_name': ma_lop or 'Unknown'
                            }
                            valid_count += 1
                            logger.debug(f"✅ Loaded embedding for {ma_sv}: {ho_ten}")
                        else:
                            logger.warning(f"❌ Invalid embedding for {ma_sv}: {ho_ten}")
                            error_count += 1
                    except Exception as e:
                        logger.error(f"❌ Error parsing embedding for {ma_sv}: {e}")
                        error_count += 1
                        continue

                logger.info(f"✅ Face database loaded: {valid_count} valid, {error_count} errors")

                self.embedding_stats = {
                    'total_students': len(results),
                    'valid_embeddings': valid_count,
                    'error_count': error_count,
                    'recognition_ready': valid_count > 0
                }

        except Exception as e:
            logger.error(f"❌ Error loading face database: {e}")
            self.embedding_stats = {
                'total_students': 0,
                'valid_embeddings': 0,
                'error_count': 0,
                'recognition_ready': False,
                'error': str(e)
            }

    def _parse_embedding(self, embedding_str: str) -> Optional[np.ndarray]:
        """Parse embedding string with enhanced validation"""
        try:
            if not embedding_str or len(embedding_str) < 10:
                return None

            embedding_str = embedding_str.strip()

            # Method 1: Base64 encoded
            if self._is_base64(embedding_str):
                try:
                    embedding_bytes = base64.b64decode(embedding_str)
                    embedding = np.frombuffer(embedding_bytes, dtype=np.float32)
                    if len(embedding) >= 128:
                        return embedding
                except Exception:
                    pass

            # Method 2: JSON array format
            if embedding_str.startswith('[') and embedding_str.endswith(']'):
                try:
                    import json
                    embedding_list = json.loads(embedding_str)
                    if isinstance(embedding_list, list) and len(embedding_list) >= 128:
                        return np.array(embedding_list, dtype=np.float32)
                except Exception:
                    pass

            # Method 3: Comma separated values
            if ',' in embedding_str:
                try:
                    clean_str = embedding_str.strip('[](){}').replace('\n', '').replace('\r', '')
                    values = []
                    for part in clean_str.split(','):
                        part = part.strip()
                        if part:
                            values.append(float(part))

                    if len(values) >= 128:
                        return np.array(values, dtype=np.float32)
                except Exception:
                    pass

            return None

        except Exception as e:
            logger.error(f"❌ Embedding parsing error: {e}")
            return None

    def _is_base64(self, s: str) -> bool:
        try:
            if len(s) % 4 != 0:
                return False
            base64.b64decode(s, validate=True)
            return True
        except:
            return False

    def _validate_embedding(self, embedding: np.ndarray) -> bool:
        """Enhanced embedding validation"""
        try:
            return (embedding.ndim == 1 and
                   128 <= embedding.size <= 2048 and
                   not np.any(np.isnan(embedding)) and
                   not np.any(np.isinf(embedding)) and
                   np.linalg.norm(embedding) > 0)
        except:
            return False

    def start_room_session(self, ma_phong: str, camera_source: str = '0',
                           force_webcam: bool = False) -> Dict:
        """Bắt đầu session điểm danh với enhanced recognition và time mapping mới"""
        try:
            # Get room info
            room_status = self.room_service.get_room_status(ma_phong)
            if not room_status:
                logger.error(f"❌ Room {ma_phong} not found")
                return {"success": False, "message": f"Room {ma_phong} not found"}

            logger.info(f"🏪 Starting enhanced session for room: {room_status.ten_phong}")

            # Check schedule (for test, allow without schedule)
            if not room_status.current_schedule:
                logger.warning(f"⚠️ No active schedule for room {ma_phong}, creating test schedule")

                # Tạo mock schedule với time mapping mới
                mock_schedule = self._create_mock_schedule_with_new_timing(ma_phong, room_status.ten_phong)
                room_status.current_schedule = mock_schedule
                logger.info(
                    f"🧪 Created mock schedule: {mock_schedule.ten_lhp} ({mock_schedule.gio_bat_dau} - {mock_schedule.gio_ket_thuc})")
                logger.info(f"🧪 Mock schedule has {len(mock_schedule.sinh_vien_list)} students for testing")

            # Stop existing session if any
            if self.is_streaming:
                logger.info("🔄 Stopping existing session...")
                self.stop_session()
                time.sleep(1)

            # Setup session
            self.current_room = ma_phong
            self.current_schedule = room_status.current_schedule

            # Determine camera mode
            if force_webcam or not room_status.camera_id:
                self.camera_mode = CameraMode.WEBCAM_BACKUP
                camera_source = camera_source
                logger.info(f"📹 Using webcam mode: {camera_source}")
            else:
                self.camera_mode = CameraMode.FIXED_CAMERA
                camera_source = room_status.camera_ip or camera_source
                logger.info(f"📷 Using fixed camera: {camera_source}")

            # Reset enhanced stats
            self.stats = {
                'total_detections': 0,
                'total_recognitions': 0,
                'total_attendance': 0,
                'high_quality_detections': 0,
                'frontal_face_detections': 0,
                'session_start': datetime.now()
            }
            self.attended_students.clear()
            self.attendance_records.clear()

            # Start camera
            if self._start_camera(camera_source):
                logger.info(f"✅ Enhanced session started successfully for room {ma_phong}")
                logger.info(f"🦬 Using Buffalo_L model with {self.device.upper()}")
                logger.info(f"📚 Class: {self.current_schedule.ten_lhp}")
                logger.info(f"👥 Students in class: {len(self.current_schedule.sinh_vien_list)}")
                logger.info(f"🧠 Students with embeddings: {len([s for s in self.current_schedule.sinh_vien_list if s in self.face_db])}")

                return {
                    "success": True,
                    "message": f"Enhanced session started for {room_status.ten_phong}",
                    "room_info": {
                        "ma_phong": str(ma_phong),
                        "ten_phong": str(room_status.ten_phong),
                        "camera_mode": str(self.camera_mode.value),
                        "camera_source": str(camera_source)
                    },
                    "schedule_info": {
                        "ma_lich": str(self.current_schedule.ma_lich),
                        "ten_lhp": str(self.current_schedule.ten_lhp),
                        "ten_mon_hoc": str(self.current_schedule.ten_mon_hoc),
                        "total_students": int(len(self.current_schedule.sinh_vien_list)),
                        "students_with_embeddings": int(len([s for s in self.current_schedule.sinh_vien_list if s in self.face_db]))
                    },
                    "recognition_info": {
                        "model": "buffalo_l",
                        "device": self.device,
                        "recognition_threshold": config.RECOGNITION_THRESHOLD,
                        "min_face_quality": config.MIN_FACE_QUALITY
                    }
                }
            else:
                logger.error(f"❌ Failed to start camera for room {ma_phong}")
                return {"success": False, "message": "Failed to start camera"}

        except Exception as e:
            logger.error(f"❌ Error starting enhanced session: {e}")
            import traceback
            traceback.print_exc()
            return {"success": False, "message": str(e)}

    def _create_mock_schedule_with_new_timing(self, ma_phong: str, ten_phong: str) -> ClassSchedule:
        """Tạo mock schedule với time mapping mới cho test mode"""
        from datetime import time as time_obj, date

        # Determine current time để chọn tiết phù hợp cho test
        now = datetime.now().time()
        current_hour = now.hour

        # Logic chọn tiết test dựa trên giờ hiện tại
        if 6 <= current_hour < 12:
            # Buổi sáng: chọn tiết trong khoảng sáng
            test_tiet = 2  # Tiết 2: 07:50 - 08:40
            buoi_test = "sáng"
        elif 12 <= current_hour < 18:
            # Buổi chiều: chọn tiết trong khoảng chiều
            test_tiet = 7  # Tiết 7: 13:50 - 14:40
            buoi_test = "chiều"
        else:
            # Buổi tối hoặc ngoài giờ: chọn tiết tối
            test_tiet = 12  # Tiết 12: 19:05 - 19:55
            buoi_test = "tối"

        # Lấy thời gian từ mapping
        if test_tiet in config.TIET_TIME_MAPPING:
            start_str, end_str = config.TIET_TIME_MAPPING[test_tiet]

            # Parse time strings
            start_hour, start_minute = map(int, start_str.split(':'))
            end_hour, end_minute = map(int, end_str.split(':'))

            gio_bat_dau = time_obj(start_hour, start_minute)
            gio_ket_thuc = time_obj(end_hour, end_minute)
        else:
            # Fallback nếu không có mapping
            gio_bat_dau = time_obj(8, 0)
            gio_ket_thuc = time_obj(10, 0)
            test_tiet = 1

        # Tạo mock schedule
        mock_schedule = ClassSchedule(
            ma_lich=f"test_{ma_phong}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            ma_lhp=f"TEST_LHP_{ma_phong}",
            ma_phong=ma_phong,
            ma_gv="TEST_GV",
            ten_lhp=f"Test Class - {buoi_test.title()} (Tiết {test_tiet})",
            ten_mon_hoc="Enhanced Face Recognition Test",
            ten_giang_vien="Test Teacher",
            ten_phong=ten_phong,
            ngay_cu_the=date.today(),
            tiet_bat_dau=test_tiet,
            so_tiet=1,  # 1 tiết cho test
            gio_bat_dau=gio_bat_dau,
            gio_ket_thuc=gio_ket_thuc,
            sinh_vien_list=list(self.face_db.keys())[:20]  # First 20 students from face_db for test
        )

        logger.info(f"📅 Mock schedule created for {buoi_test} - Tiết {test_tiet}: {start_str} - {end_str}")

        return mock_schedule

    def get_current_session_info(self) -> Dict:
        """Lấy thông tin session hiện tại với time mapping mới"""
        if not self.current_schedule:
            return {"active": False}

        # Thông tin chi tiết về tiết học
        tiet_info = None
        if hasattr(config, 'TIET_TIME_MAPPING') and self.current_schedule.tiet_bat_dau in config.TIET_TIME_MAPPING:
            start_str, end_str = config.TIET_TIME_MAPPING[self.current_schedule.tiet_bat_dau]

            # Xác định buổi
            tiet_so = self.current_schedule.tiet_bat_dau
            if 1 <= tiet_so <= 5:
                buoi = "Sáng"
            elif 6 <= tiet_so <= 10:
                buoi = "Chiều"
            elif 11 <= tiet_so <= 13:
                buoi = "Tối"
            else:
                buoi = "Unknown"

            tiet_info = {
                'tiet_so': tiet_so,
                'buoi': buoi,
                'gio_bat_dau_str': start_str,
                'gio_ket_thuc_str': end_str
            }

        return {
            "active": True,
            "room": self.current_room,
            "schedule": {
                "ma_lich": self.current_schedule.ma_lich,
                "ten_lhp": self.current_schedule.ten_lhp,
                "ten_giang_vien": self.current_schedule.ten_giang_vien,
                "gio_bat_dau": self.current_schedule.gio_bat_dau.strftime('%H:%M'),
                "gio_ket_thuc": self.current_schedule.gio_ket_thuc.strftime('%H:%M'),
                "tiet_info": tiet_info
            }
        }

    def _start_camera(self, source: str) -> bool:
        """Start camera with enhanced settings"""
        try:
            self.stop_event.clear()

            if source.isdigit():
                source = int(source)

            self.camera = cv2.VideoCapture(source)
            if not self.camera.isOpened():
                return False

            # Enhanced camera settings
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
            self.camera.set(cv2.CAP_PROP_FPS, config.MAX_FPS)
            self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.camera.set(cv2.CAP_PROP_AUTOFOCUS, 1)
            self.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)

            # Start enhanced threads
            self.detection_thread = threading.Thread(target=self._enhanced_detection_worker)
            self.recognition_thread = threading.Thread(target=self._enhanced_recognition_worker)

            self.detection_thread.start()
            self.recognition_thread.start()

            self.is_streaming = True
            return True

        except Exception as e:
            logger.error(f"❌ Error starting camera: {e}")
            return False

    def _enhanced_detection_worker(self):
        """Enhanced detection worker with quality filtering"""
        logger.info("🔍 Enhanced detection worker started")
        last_detection_time = 0

        while not self.stop_event.is_set() and self.camera:
            try:
                current_time = time.time()

                if current_time - last_detection_time < config.DETECTION_INTERVAL:
                    time.sleep(0.01)
                    continue

                ret, frame = self.camera.read()
                if not ret:
                    continue

                if self.frame_queue.qsize() >= 5:
                    continue

                self.frame_queue.put((frame, current_time))
                last_detection_time = current_time

            except Exception as e:
                logger.error(f"❌ Enhanced detection worker error: {e}")
                time.sleep(0.1)

    def _enhanced_recognition_worker(self):
        """Enhanced recognition worker with Buffalo_L and pose detection"""
        logger.info("🧠 Enhanced recognition worker started with Buffalo_L")

        while not self.stop_event.is_set():
            try:
                frame, frame_time = self.frame_queue.get(timeout=1)

                detections = []

                if self.app:
                    faces = self.app.get(frame)

                    for face in faces:
                        bbox = face.bbox.astype(int)
                        face_width = bbox[2] - bbox[0]
                        face_height = bbox[3] - bbox[1]

                        # Enhanced size filter
                        if face_width < config.MIN_FACE_SIZE or face_height < config.MIN_FACE_SIZE:
                            continue

                        # Calculate enhanced face quality
                        quality = self._calculate_enhanced_face_quality(frame, bbox, face)

                        # Filter by overall quality
                        if quality.overall_quality < 0.4:  # Minimum quality threshold
                            continue

                        # Create enhanced detection object
                        detection = FaceDetection(
                            bbox=(bbox[0], bbox[1], face_width, face_height),
                            embedding=face.normed_embedding if hasattr(face, 'normed_embedding') else face.embedding,
                            confidence=float(face.det_score),
                            landmarks=getattr(face, 'landmark_2d_106', None),
                            quality=quality
                        )

                        # Enhanced face recognition with quality filtering
                        if (self.face_db and
                            quality.is_frontal_face() and
                            quality.overall_quality > config.MIN_FACE_QUALITY):

                            match = self._enhanced_recognize_face(detection.embedding)
                            if match:
                                detection.student_id = match['student_id']
                                detection.student_name = match['student_name']
                                detection.recognition_confidence = match['confidence']

                        detections.append(detection)
                        self.stats['total_detections'] += 1

                        # Update quality stats
                        if quality.overall_quality > 0.7:
                            self.stats['high_quality_detections'] += 1
                        if quality.is_frontal_face():
                            self.stats['frontal_face_detections'] += 1

                # Enhanced tracking update
                tracked_detections = self.face_tracker.update_tracks(detections)

                # Enhanced attendance recording with stricter criteria
                for detection in tracked_detections:
                    if (detection.confirmed and
                        detection.student_id and
                        detection.student_id not in self.attended_students and
                        self.current_schedule and
                        detection.quality and
                        detection.quality.overall_quality > config.MIN_FACE_QUALITY and
                        detection.recognition_confidence and
                        detection.recognition_confidence > config.RECOGNITION_THRESHOLD):

                        # Check if student is in class
                        if detection.student_id in self.current_schedule.sinh_vien_list:
                            try:
                                record = self.attendance_service.record_attendance(
                                    detection.student_id,
                                    self.current_schedule,
                                    detection.recognition_confidence,
                                    self.camera_mode
                                )

                                # Add to attended set IMMEDIATELY
                                self.attended_students.add(detection.student_id)
                                self.attendance_records.append(record)
                                self.stats['total_attendance'] += 1

                                logger.info(f"✅ ENHANCED ATTENDANCE: {detection.student_name} ({detection.student_id}) "
                                           f"- Quality: {detection.quality.overall_quality:.2f} "
                                           f"- Confidence: {detection.recognition_confidence:.3f}")

                            except Exception as e:
                                logger.error(f"❌ Error recording attendance for {detection.student_id}: {e}")

                # Put results
                result = {
                    'frame': frame,
                    'detections': tracked_detections,
                    'timestamp': frame_time
                }

                if self.result_queue.qsize() < 10:
                    self.result_queue.put(result)

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"❌ Enhanced recognition worker error: {e}")
                time.sleep(0.1)

    def _calculate_enhanced_face_quality(self, frame: np.ndarray, bbox: np.ndarray, face: Any) -> FaceQuality:
        """Calculate enhanced face quality with pose detection"""
        x, y, w, h = bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]

        quality = FaceQuality()

        # Basic measurements
        quality.face_area = w * h
        quality.detection_score = float(face.det_score) if hasattr(face, 'det_score') else 1.0

        # Extract face region for analysis
        face_region = frame[max(0, y):min(frame.shape[0], y + h),
                           max(0, x):min(frame.shape[1], x + w)]

        if face_region.size > 0:
            # Calculate brightness
            gray_face = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY) if len(face_region.shape) == 3 else face_region
            quality.brightness = float(np.mean(gray_face))

            # Calculate sharpness using Laplacian variance
            laplacian = cv2.Laplacian(gray_face, cv2.CV_64F)
            quality.sharpness = float(laplacian.var()) / 1000.0  # Normalize

        # Extract pose information from InsightFace
        if hasattr(face, 'pose') and face.pose is not None:
            pose = face.pose
            quality.yaw = float(pose[0]) if len(pose) > 0 else 0.0
            quality.pitch = float(pose[1]) if len(pose) > 1 else 0.0
            quality.roll = float(pose[2]) if len(pose) > 2 else 0.0
        else:
            # Estimate pose from landmarks if available
            if hasattr(face, 'landmark_2d_106') and face.landmark_2d_106 is not None:
                quality.yaw, quality.pitch, quality.roll = self._estimate_pose_from_landmarks(face.landmark_2d_106)

        # Compute quality scores
        quality.compute_pose_quality()
        quality.compute_overall_quality()

        return quality

    def _estimate_pose_from_landmarks(self, landmarks: np.ndarray) -> Tuple[float, float, float]:
        """Estimate head pose from facial landmarks"""
        try:
            if landmarks is None or len(landmarks) < 5:
                return 0.0, 0.0, 0.0

            # Use key landmark points for basic pose estimation
            # This is simplified - InsightFace's built-in pose is preferred

            # Get eye and nose points
            left_eye = landmarks[0] if len(landmarks) > 0 else landmarks[0]
            right_eye = landmarks[1] if len(landmarks) > 1 else landmarks[0]
            nose_tip = landmarks[2] if len(landmarks) > 2 else landmarks[0]

            # Calculate basic angles
            eye_center_x = (left_eye[0] + right_eye[0]) / 2
            nose_x = nose_tip[0]
            yaw = (nose_x - eye_center_x) * 0.5

            # Simplified pitch and roll
            eye_vector = right_eye - left_eye
            roll = np.arctan2(eye_vector[1], eye_vector[0]) * 180 / np.pi
            pitch = 0.0  # Simplified

            return float(yaw), float(pitch), float(roll)

        except Exception:
            return 0.0, 0.0, 0.0

    def _enhanced_recognize_face(self, embedding: np.ndarray) -> Optional[Dict]:
        """Enhanced face recognition with better matching"""
        try:
            best_similarity = -1
            best_match = None

            for student_id, stored_embedding in self.face_db.items():
                try:
                    if embedding.shape != stored_embedding.shape:
                        continue

                    # Enhanced cosine similarity
                    similarity = np.dot(embedding, stored_embedding) / (
                        np.linalg.norm(embedding) * np.linalg.norm(stored_embedding)
                    )

                    if similarity > best_similarity and similarity > config.RECOGNITION_THRESHOLD:
                        best_similarity = similarity
                        student_info = self.student_info[student_id]
                        best_match = {
                            'student_id': student_id,
                            'student_name': student_info['name'],
                            'student_code': student_info['student_code'],
                            'confidence': float(similarity)
                        }
                except Exception:
                    continue

            if best_match:
                self.stats['total_recognitions'] += 1

            return best_match

        except Exception as e:
            logger.error(f"❌ Enhanced recognition error: {e}")
            return None

    def generate_frames(self):
        """Generate enhanced annotated video frames"""
        while self.is_streaming:
            try:
                if self.result_queue.empty():
                    time.sleep(0.01)
                    continue

                result = self.result_queue.get()
                frame = result['frame']
                detections = result['detections']

                # Draw enhanced annotations
                self._draw_enhanced_annotations(frame, detections)

                # Encode frame
                ret, buffer = cv2.imencode('.jpg', frame,
                                         [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                          b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

            except Exception as e:
                logger.error(f"❌ Enhanced frame generation error: {e}")
                break

    def _draw_enhanced_annotations(self, frame: np.ndarray, detections: List[FaceDetection]):
        """Draw enhanced annotations with pose and quality information"""
        try:
            # Draw session info
            if self.current_schedule:
                cv2.putText(frame, f"Buffalo_L + {self.device.upper()}: {self.current_schedule.ten_lhp}",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                cv2.putText(frame, f"Room: {self.current_schedule.ten_phong}",
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                cv2.putText(frame, f"Enhanced Mode - Quality Threshold: {config.MIN_FACE_QUALITY}",
                           (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            # Draw face detections with enhanced info
            for detection in detections:
                x, y, w, h = detection.bbox

                # Enhanced color coding
                if detection.confirmed and detection.student_id:
                    color = (0, 255, 0)  # Green - confirmed
                    status = "CONFIRMED"
                elif detection.student_id and detection.quality and detection.quality.overall_quality > config.MIN_FACE_QUALITY:
                    color = (0, 255, 255)  # Yellow - high quality recognition
                    status = f"HIGH-Q ({detection.frame_count})"
                elif detection.student_id:
                    color = (255, 165, 0)  # Orange - recognized but low quality
                    status = f"LOW-Q ({detection.frame_count})"
                elif detection.tracking_id:
                    color = (255, 100, 100)  # Light red - tracking
                    status = f"TRACKING ({detection.frame_count})"
                else:
                    color = (0, 0, 255)  # Red - just detected
                    status = "DETECTED"

                # Draw bounding box
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

                # Draw tracking ID
                if detection.tracking_id:
                    cv2.putText(frame, f"ID:{detection.tracking_id}",
                               (x, y - 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # Draw student information
                if detection.student_name:
                    cv2.putText(frame, detection.student_name,
                               (x, y - 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                    if detection.student_id:
                        cv2.putText(frame, f"MSSV: {detection.student_id}",
                                   (x, y - 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                # Draw enhanced pose and quality information
                if detection.quality:
                    # Pose angles
                    pose_text = f"Y:{detection.quality.yaw:.0f}° P:{detection.quality.pitch:.0f}° R:{detection.quality.roll:.0f}°"
                    cv2.putText(frame, pose_text, (x, y - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

                    # Quality scores
                    quality_text = f"Q:{detection.quality.overall_quality:.2f} | Pose:{detection.quality.pose_quality:.2f}"
                    cv2.putText(frame, quality_text, (x, y - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

                    # Face quality indicators
                    frontal_indicator = "FRONTAL" if detection.quality.is_frontal_face() else "SIDE"
                    cv2.putText(frame, frontal_indicator, (x, y - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                               (0, 255, 0) if detection.quality.is_frontal_face() else (0, 100, 255), 1)

                # Draw recognition confidence
                if detection.recognition_confidence:
                    conf_text = f"{detection.recognition_confidence:.3f}"
                    cv2.putText(frame, conf_text, (x + w - 80, y - 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                # Draw status
                cv2.putText(frame, status, (x, y + h + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                # Draw pose visualization arrows
                if detection.quality and detection.quality.yaw != 0:
                    self._draw_pose_arrows(frame, detection)

            # Enhanced stats
            stats_y = frame.shape[0] - 120
            cv2.putText(frame, f"Attended: {len(self.attended_students)}",
                       (10, stats_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.putText(frame, f"Detections: {self.stats['total_detections']} | HQ: {self.stats['high_quality_detections']}",
                       (10, stats_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            cv2.putText(frame, f"Recognitions: {self.stats['total_recognitions']} | Frontal: {self.stats['frontal_face_detections']}",
                       (10, stats_y + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            cv2.putText(frame, f"Buffalo_L Model on {self.device.upper()}",
                       (10, stats_y + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        except Exception as e:
            logger.error(f"❌ Enhanced annotation error: {e}")

    def _draw_pose_arrows(self, frame: np.ndarray, detection: FaceDetection):
        """Draw pose direction arrows"""
        try:
            if not detection.quality:
                return

            x, y, w, h = detection.bbox
            center_x = x + w // 2
            center_y = y + h // 2

            # Draw yaw arrow (left-right)
            if abs(detection.quality.yaw) > 5:  # Only draw if significant angle
                arrow_length = min(w, h) // 4
                direction = 1 if detection.quality.yaw > 0 else -1
                end_x = center_x + int(arrow_length * direction)
                cv2.arrowedLine(frame, (center_x, center_y), (end_x, center_y), (0, 255, 255), 2)

            # Draw pitch arrow (up-down)
            if abs(detection.quality.pitch) > 5:
                arrow_length = min(w, h) // 4
                direction = 1 if detection.quality.pitch > 0 else -1
                end_y = center_y + int(arrow_length * direction)
                cv2.arrowedLine(frame, (center_x, center_y), (center_x, end_y), (255, 0, 255), 2)

        except Exception as e:
            logger.debug(f"Pose arrow drawing error: {e}")

    def stop_session(self):
        """Dừng enhanced session"""
        try:
            self.is_streaming = False
            self.stop_event.set()

            if self.detection_thread:
                self.detection_thread.join(timeout=2)
            if self.recognition_thread:
                self.recognition_thread.join(timeout=2)

            if self.camera:
                self.camera.release()
                self.camera = None

            # Clear queues
            while not self.frame_queue.empty():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    break

            while not self.result_queue.empty():
                try:
                    self.result_queue.get_nowait()
                except queue.Empty:
                    break

            # Log enhanced session summary
            if self.current_schedule:
                summary = self.attendance_service.get_attendance_summary(self.current_schedule.ma_lich)
                quality_rate = (self.stats['high_quality_detections'] / max(self.stats['total_detections'], 1)) * 100
                frontal_rate = (self.stats['frontal_face_detections'] / max(self.stats['total_detections'], 1)) * 100

                logger.info(f"📊 Enhanced session ended:")
                logger.info(f"   - Attendance: {summary['present']} present, {summary['late']} late")
                logger.info(f"   - Quality rate: {quality_rate:.1f}% high quality detections")
                logger.info(f"   - Frontal rate: {frontal_rate:.1f}% frontal faces")

            self.current_room = None
            self.current_schedule = None

            logger.info("🔴 Enhanced attendance session stopped")

        except Exception as e:
            logger.error(f"❌ Error stopping enhanced session: {e}")

    def get_rooms_overview(self) -> List[Dict]:
        """Lấy tổng quan tất cả phòng học"""
        rooms = self.room_service.get_all_rooms()
        return [self._room_status_to_dict(room) for room in rooms]

    def _room_status_to_dict(self, room: RoomStatus) -> Dict:
        """Convert RoomStatus to dict with enhanced info"""
        result = {
            'ma_phong': str(room.ma_phong),
            'ten_phong': str(room.ten_phong),
            'camera_id': int(room.camera_id) if room.camera_id else None,
            'camera_ip': str(room.camera_ip) if room.camera_ip else None,
            'is_active': bool(room.is_active),
            'camera_mode': str(room.camera_mode.value),
            'attendance_session_active': bool(room.attendance_session_active),
            'current_schedule': None,
            'next_schedule': None
        }

        if room.current_schedule:
            result['current_schedule'] = {
                'ma_lich': str(room.current_schedule.ma_lich),
                'ten_lhp': str(room.current_schedule.ten_lhp),
                'ten_mon_hoc': str(room.current_schedule.ten_mon_hoc),
                'ten_giang_vien': str(room.current_schedule.ten_giang_vien),
                'gio_bat_dau': str(room.current_schedule.gio_bat_dau.strftime('%H:%M')),
                'gio_ket_thuc': str(room.current_schedule.gio_ket_thuc.strftime('%H:%M')),
                'sinh_vien_count': int(len(room.current_schedule.sinh_vien_list))
            }

        if room.next_schedule:
            result['next_schedule'] = {
                'ten_lhp': str(room.next_schedule.ten_lhp),
                'gio_bat_dau': str(room.next_schedule.gio_bat_dau.strftime('%H:%M')),
                'gio_ket_thuc': str(room.next_schedule.gio_ket_thuc.strftime('%H:%M'))
            }

        return result

    def get_session_status(self) -> Dict:
        """Lấy trạng thái enhanced session"""
        base_stats = {
            'embedding_stats': getattr(self, 'embedding_stats', {
                'total_students': 0,
                'valid_embeddings': len(self.face_db),
                'error_count': 0,
                'recognition_ready': len(self.face_db) > 0
            }),
            'face_db_size': len(self.face_db),
            'face_db_loaded': len(self.face_db) > 0,
            'device_info': {
                'device': self.device,
                'model': 'buffalo_l',
                'cuda_available': self.device == 'cuda'
            }
        }

        if not self.current_schedule:
            return {
                'active': False,
                **base_stats
            }

        # Get attendance summary
        try:
            attendance_summary = self.attendance_service.get_attendance_summary(self.current_schedule.ma_lich)
        except Exception as e:
            logger.error(f"❌ Error getting attendance summary: {e}")
            attendance_summary = {'total_students': 0, 'present': 0, 'late': 0, 'absent': 0, 'attendance_rate': 0}

        # Enhanced session data
        return {
            'active': True,
            'room': self.current_room,
            'camera_mode': self.camera_mode.value,
            'session_duration': (datetime.now() - self.stats.get('session_start',
                                                                 datetime.now())).total_seconds() if self.stats.get(
                'session_start') else 0,
            'schedule': {
                'ma_lich': self.current_schedule.ma_lich,
                'ten_lhp': self.current_schedule.ten_lhp,
                'ten_mon_hoc': self.current_schedule.ten_mon_hoc,
                'ten_giang_vien': self.current_schedule.ten_giang_vien,
                'gio_bat_dau': self.current_schedule.gio_bat_dau.strftime('%H:%M'),
                'gio_ket_thuc': self.current_schedule.gio_ket_thuc.strftime('%H:%M'),
                'total_students': len(self.current_schedule.sinh_vien_list)
            },
            'attendance_summary': attendance_summary,
            'recent_attendance': [
                {
                    'ma_sv': record.ma_sv,
                    'ho_ten': record.ho_ten,
                    'thoi_gian_vao': record.thoi_gian_vao.strftime('%H:%M:%S'),
                    'trang_thai': record.trang_thai.value,
                    'confidence': round(record.confidence, 3)
                }
                for record in self.attendance_records[-15:]
            ],
            'stats': {
                **self.stats,
                'recognition_rate': (self.stats['total_recognitions'] / max(self.stats['total_detections'], 1)) * 100,
                'attendance_rate': len(self.attended_students) / len(
                    self.current_schedule.sinh_vien_list) * 100 if self.current_schedule.sinh_vien_list else 0,
                'quality_rate': (self.stats['high_quality_detections'] / max(self.stats['total_detections'], 1)) * 100,
                'frontal_rate': (self.stats['frontal_face_detections'] / max(self.stats['total_detections'], 1)) * 100
            },
            'tracking_info': [
                {
                    'tracking_id': det.tracking_id,
                    'student_name': det.student_name or 'Unknown',
                    'student_id': det.student_id or 'N/A',
                    'frame_count': det.frame_count,
                    'confirmed': det.confirmed,
                    'recognition_confidence': getattr(det, 'recognition_confidence', 0) or 0,
                    'bbox': det.bbox,
                    'detection_confidence': det.confidence,
                    'quality_score': det.quality.overall_quality if det.quality else 0,
                    'pose_quality': det.quality.pose_quality if det.quality else 0,
                    'is_frontal': det.quality.is_frontal_face() if det.quality else False,
                    'pose_angles': {
                        'yaw': det.quality.yaw if det.quality else 0,
                        'pitch': det.quality.pitch if det.quality else 0,
                        'roll': det.quality.roll if det.quality else 0
                    }
                }
                for det in self.face_tracker.tracks.values()
            ],
            'students_with_embeddings': len([s for s in self.current_schedule.sinh_vien_list if s in self.face_db]),
            'attended_students': list(self.attended_students),
            'students_in_class': self.current_schedule.sinh_vien_list,
            'recognition_readiness': (len([s for s in self.current_schedule.sinh_vien_list if s in self.face_db]) / len(
                self.current_schedule.sinh_vien_list) * 100) if self.current_schedule.sinh_vien_list else 0,
            **base_stats
        }

# === FASTAPI APPLICATION ===
os.makedirs("static", exist_ok=True)
os.makedirs("templates", exist_ok=True)
os.makedirs("logs", exist_ok=True)

face_system = AutomatedFaceRecognition()
app = FastAPI(title="Enhanced Automated Attendance System with Buffalo_L")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Trang chủ - danh sách phòng học"""
    rooms = face_system.get_rooms_overview()
    return templates.TemplateResponse("rooms_overview.html", {
        "request": request,
        "rooms": rooms,
        "current_time": datetime.now().strftime('%H:%M:%S')
    })

@app.get("/room/{ma_phong}", response_class=HTMLResponse)
async def room_detail(request: Request, ma_phong: str):
    """Trang chi tiết phòng học"""
    room_status = face_system.room_service.get_room_status(ma_phong)
    if not room_status:
        raise HTTPException(status_code=404, detail="Room not found")

    session_status = face_system.get_session_status()

    return templates.TemplateResponse("room_detail.html", {
        "request": request,
        "room": face_system._room_status_to_dict(room_status),
        "session": session_status
    })

@app.get("/test", response_class=HTMLResponse)
async def serve_test_page(request: Request):
    """Serve enhanced test.html page"""
    return templates.TemplateResponse("test.html", {"request": request})

@app.post("/api/rooms/{ma_phong}/start")
async def start_room_session_api(ma_phong: str, request_data: StartSessionRequest):
    """Enhanced API endpoint with Buffalo_L and CUDA support"""
    try:
        logger.info(f"🚀 Enhanced API: Starting session for room {ma_phong}")
        logger.info(f"📋 Enhanced API: Request data: {request_data.dict()}")

        # Extract parameters from Pydantic model
        camera_source = request_data.camera_source
        force_webcam = request_data.force_webcam

        # Call enhanced class method
        result = face_system.start_room_session(ma_phong, camera_source, force_webcam)

        logger.info(f"📤 Enhanced API: Result: {result}")
        return result

    except Exception as e:
        error_msg = f"Enhanced API Error: {str(e)}"
        logger.error(f"❌ Enhanced API: {error_msg}")
        import traceback
        traceback.print_exc()
        return {"success": False, "message": error_msg}

@app.post("/api/session/stop")
async def stop_session():
    """Dừng enhanced session"""
    face_system.stop_session()
    return {"success": True, "message": "Enhanced session stopped"}

@app.get("/api/rooms")
async def get_rooms():
    """API lấy danh sách phòng"""
    return face_system.get_rooms_overview()

@app.get("/api/session/status")
async def get_session_status():
    """API lấy trạng thái enhanced session"""
    return face_system.get_session_status()

@app.get("/video_feed")
async def video_feed():
    """Enhanced video stream"""
    if not face_system.is_streaming:
        raise HTTPException(status_code=404, detail="No active session")

    return StreamingResponse(
        face_system.generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

# @app.websocket("/ws")
# async def websocket_endpoint(websocket: WebSocket):
#     """Enhanced WebSocket cho cập nhật real-time"""
#     await websocket.accept()
#     try:
#         while True:
#             status = face_system.get_session_status()
#             await websocket.send_text(json.dumps(status))
#             await asyncio.sleep(1)
#     except WebSocketDisconnect:
#         pass

@app.get("/api/room/{ma_phong}/embedding-stats")
async def get_room_embedding_stats(ma_phong: str):
    """Enhanced API lấy thống kê embedding"""
    try:
        room_status = face_system.room_service.get_room_status(ma_phong)
        if not room_status:
            return {
                "error": "Room not found",
                "embedding_stats": getattr(face_system, 'embedding_stats', {}),
                "class_students": [],
                "students_with_embeddings": 0,
                "recognition_readiness": 0
            }

        global_stats = getattr(face_system, 'embedding_stats', {
            'total_students': 0,
            'valid_embeddings': len(face_system.face_db),
            'error_count': 0,
            'recognition_ready': len(face_system.face_db) > 0
        })

        if not room_status.current_schedule:
            return {
                "embedding_stats": global_stats,
                "class_students": [],
                "total_students_in_class": 0,
                "students_with_embeddings": 0,
                "recognition_readiness": 0,
                "missing_embeddings": [],
                "room_has_schedule": False,
                "device_info": {
                    "device": face_system.device,
                    "model": "buffalo_l"
                }
            }

        class_students = room_status.current_schedule.sinh_vien_list
        students_with_embeddings = sum(1 for student_id in class_students if student_id in face_system.face_db)
        readiness = (students_with_embeddings / len(class_students) * 100) if class_students else 0
        missing_embeddings = [sid for sid in class_students if sid not in face_system.face_db]

        return {
            "embedding_stats": global_stats,
            "class_students": class_students,
            "total_students_in_class": len(class_students),
            "students_with_embeddings": students_with_embeddings,
            "recognition_readiness": round(readiness, 1),
            "missing_embeddings": missing_embeddings,
            "room_has_schedule": True,
            "device_info": {
                "device": face_system.device,
                "model": "buffalo_l",
                "cuda_available": face_system.device == 'cuda'
            },
            "schedule_info": {
                "ten_lhp": room_status.current_schedule.ten_lhp,
                "ten_mon_hoc": room_status.current_schedule.ten_mon_hoc,
                "ten_giang_vien": room_status.current_schedule.ten_giang_vien,
                "gio_bat_dau": room_status.current_schedule.gio_bat_dau.strftime('%H:%M'),
                "gio_ket_thuc": room_status.current_schedule.gio_ket_thuc.strftime('%H:%M')
            }
        }

    except Exception as e:
        logger.error(f"❌ Error getting enhanced room embedding stats: {e}")
        return {
            "error": str(e),
            "embedding_stats": {},
            "class_students": [],
            "students_with_embeddings": 0,
            "recognition_readiness": 0
        }

def test_schedule_service():
    """Test function để debug schedule service"""
    try:
        connection = pymysql.connect(
            host="localhost",
            port=3306,
            user="root",
            password="",
            database="face_attendance_legacy",
            charset='utf8mb4',
            autocommit=True
        )

        service = ScheduleService(connection)
        current, next_sch = service.get_current_and_next_schedule('A507')

        print("\n" + "=" * 60)
        print("ENHANCED FACE RECOGNITION TEST RESULT:")
        print("=" * 60)
        if current:
            print(f"✅ Current Schedule:")
            print(f"   - Class: {current.ten_lhp}")
            print(f"   - Time: {current.gio_bat_dau} - {current.gio_ket_thuc}")
            print(f"   - Teacher: {current.ten_giang_vien}")
            print(f"   - Students: {len(current.sinh_vien_list)}")
        else:
            print("❌ No current schedule found")

        if next_sch:
            print(f"📅 Next Schedule:")
            print(f"   - Class: {next_sch.ten_lhp}")
            print(f"   - Time: {next_sch.gio_bat_dau} - {next_sch.gio_ket_thuc}")
        else:
            print("❌ No next schedule found")

        connection.close()

    except Exception as e:
        print(f"❌ Enhanced test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    import uvicorn

    logger.info("🚀 Starting Enhanced Automated Attendance System")
    logger.info("🦬 Buffalo_L Model + CUDA + Advanced Face Tracking")
    logger.info("🏫 Scheduled-based attendance with multi-room support")

    test_schedule_service()
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")