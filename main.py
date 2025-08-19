"""
Automated Attendance System - Complete Version
Hệ thống điểm danh tự động hoàn chỉnh dựa trên lịch học
"""

import asyncio
import base64
import json
import logging
import os
import queue
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, date, time as time_obj, timedelta
from typing import Optional, Dict, List, Set, Tuple
import traceback
from enum import Enum

import cv2
import numpy as np
import pymysql
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request, Body, Depends
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# Computer Vision
try:
    INSIGHTFACE_AVAILABLE = True
    from insightface.app import FaceAnalysis
    import onnxruntime as rt
except ImportError:
    INSIGHTFACE_AVAILABLE = False
    print("⚠️ InsightFace not available, using mock recognition")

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
    EARLY_ARRIVAL_WINDOW = 30      # Có thể điểm danh sớm 30 phút
    LATE_THRESHOLD = 15            # Quá 15 phút = đi trễ
    ATTENDANCE_WINDOW = 60         # Cửa sổ điểm danh tối đa 60 phút

    # Recognition settings
    RECOGNITION_THRESHOLD = 0.6
    MIN_FACE_SIZE = 80
    CONFIRMATION_FRAMES = 3

    # Performance
    MAX_FPS = 30
    DETECTION_INTERVAL = 0.1

    # Video settings
    FRAME_WIDTH = 1280
    FRAME_HEIGHT = 720
    JPEG_QUALITY = 85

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

# === DATA CLASSES ===
@dataclass
class ClassSchedule:
    """Lịch học của một lớp"""
    ma_instance: str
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
    sinh_vien_list: List[str]  # Danh sách mã sinh viên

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
    ma_instance: str
    ma_phong: str
    ngay_diem_danh: date
    thoi_gian_vao: time_obj
    trang_thai: AttendanceStatus
    confidence: float
    camera_mode: CameraMode

# === DATABASE SERVICES ===
class ScheduleService:
    """Service xử lý lịch học"""

    def __init__(self, db_connection):
        self.db = db_connection

    def get_current_and_next_schedule(self, ma_phong: str) -> Tuple[Optional[ClassSchedule], Optional[ClassSchedule]]:
        """Lấy lịch hiện tại và lịch tiếp theo của phòng"""
        try:
            today = date.today()
            now = datetime.now().time()

            # Query lấy lịch học hôm nay của phòng
            query = """
            SELECT 
                si.ma_instance,
                si.ma_template,
                lhp.ma_lhp,
                lhp.ma_mh,
                lhp.ma_gv,
                si.ngay_cu_the,
                COALESCE(si.tiet_bat_dau_override, ws.tiet_bat_dau) as tiet_bat_dau,
                COALESCE(si.so_tiet_override, ws.so_tiet) as so_tiet,
                COALESCE(si.ma_phong_override, ws.ma_phong_mac_dinh) as ma_phong,
                COALESCE(si.ma_gv_override, lhp.ma_gv) as ma_gv_final,
                
                -- Tên các thành phần
                mh.ten_mh,
                gv.ho_ten as ten_giang_vien,
                ph.ten_phong,
                
                -- Tính giờ bắt đầu và kết thúc
                ADDTIME('06:45:00', INTERVAL (COALESCE(si.tiet_bat_dau_override, ws.tiet_bat_dau) - 1) * 50 MINUTE) as gio_bat_dau,
                ADDTIME('06:45:00', INTERVAL (COALESCE(si.tiet_bat_dau_override, ws.tiet_bat_dau) + COALESCE(si.so_tiet_override, ws.so_tiet) - 1) * 50 MINUTE) as gio_ket_thuc
                
            FROM schedule_instance si
            JOIN weekly_schedule ws ON si.ma_template = ws.ma_template
            JOIN lophocphan lhp ON ws.ma_lhp = lhp.ma_lhp
            JOIN monhoc mh ON lhp.ma_mh = mh.ma_mh
            JOIN giangvien gv ON COALESCE(si.ma_gv_override, lhp.ma_gv) = gv.ma_gv
            JOIN phonghoc ph ON COALESCE(si.ma_phong_override, ws.ma_phong_mac_dinh) = ph.ma_phong
            
            WHERE si.ngay_cu_the = %s
                AND COALESCE(si.ma_phong_override, ws.ma_phong_mac_dinh) = %s
                AND si.is_active = 1
                AND si.trang_thai = 'SCHEDULED'
            
            ORDER BY tiet_bat_dau
            """

            with self.db.cursor() as cursor:
                cursor.execute(query, (today, ma_phong))
                schedules = cursor.fetchall()

                current_schedule = None
                next_schedule = None

                for schedule_data in schedules:
                    schedule = self._create_schedule_object(schedule_data)

                    # Kiểm tra lịch hiện tại (đang trong giờ học + cửa sổ điểm danh)
                    attendance_start = (datetime.combine(today, schedule.gio_bat_dau) -
                                      timedelta(minutes=config.EARLY_ARRIVAL_WINDOW)).time()
                    attendance_end = (datetime.combine(today, schedule.gio_ket_thuc) +
                                    timedelta(minutes=config.LATE_THRESHOLD)).time()

                    if attendance_start <= now <= attendance_end:
                        current_schedule = schedule
                    elif schedule.gio_bat_dau > now and next_schedule is None:
                        next_schedule = schedule

                return current_schedule, next_schedule

        except Exception as e:
            logger.error(f"❌ Error getting schedule for room {ma_phong}: {e}")
            return None, None

    def _create_schedule_object(self, schedule_data) -> ClassSchedule:
        """Tạo ClassSchedule object từ database row"""
        (ma_instance, ma_template, ma_lhp, ma_mh, ma_gv, ngay_cu_the,
         tiet_bat_dau, so_tiet, ma_phong, ma_gv_final,
         ten_mh, ten_giang_vien, ten_phong, gio_bat_dau, gio_ket_thuc) = schedule_data

        # Lấy danh sách sinh viên
        sinh_vien_list = self._get_students_in_class(ma_lhp)

        return ClassSchedule(
            ma_instance=ma_instance,
            ma_lhp=ma_lhp,
            ma_phong=ma_phong,
            ma_gv=ma_gv_final,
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

    def _get_students_in_class(self, ma_lhp: str) -> List[str]:
        """Lấy danh sách sinh viên trong lớp"""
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

                    # Lấy lịch hiện tại và tiếp theo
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

            # Tính trạng thái điểm danh
            status = self._calculate_attendance_status(current_time, schedule)

            # Lấy thông tin sinh viên
            student_info = self._get_student_info(ma_sv)
            if not student_info:
                raise Exception(f"Student {ma_sv} not found")

            # Kiểm tra đã điểm danh chưa
            existing_attendance = self._check_existing_attendance(ma_sv, schedule.ma_instance)
            if existing_attendance:
                logger.info(f"Student {ma_sv} already attended for {schedule.ma_instance}")
                return existing_attendance

            # Tạo record
            record = AttendanceRecord(
                ma_sv=ma_sv,
                ho_ten=student_info['ho_ten'],
                ma_lhp=schedule.ma_lhp,
                ma_instance=schedule.ma_instance,
                ma_phong=schedule.ma_phong,
                ngay_diem_danh=schedule.ngay_cu_the,
                thoi_gian_vao=current_time,
                trang_thai=status,
                confidence=confidence,
                camera_mode=camera_mode
            )

            # Lưu vào database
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
            return AttendanceStatus.DI_TRE  # Vẫn cho phép điểm danh nhưng là đi trễ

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

    def _check_existing_attendance(self, ma_sv: str, ma_instance: str) -> Optional[AttendanceRecord]:
        """Kiểm tra sinh viên đã điểm danh chưa"""
        try:
            query = """
            SELECT ma_sv, ngay_diem_danh, thoi_gian_vao, trang_thai, ghi_chu
            FROM diemdanh
            WHERE ma_sv = %s AND ma_instance = %s
            """

            with self.db.cursor() as cursor:
                cursor.execute(query, (ma_sv, ma_instance))
                result = cursor.fetchone()

                if result:
                    # Trả về record đã có (simplified)
                    return True

        except Exception as e:
            logger.error(f"❌ Error checking existing attendance: {e}")

        return None

    def _save_attendance_record(self, record: AttendanceRecord):
        """Lưu bản ghi điểm danh vào database"""
        try:
            query = """
            INSERT INTO diemdanh (
                ma_sv, ma_instance, ngay_diem_danh, thoi_gian_vao, 
                trang_thai, ghi_chu, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s)
            """

            ghi_chu = f"Face Recognition - {record.camera_mode.value} - Confidence: {record.confidence:.3f}"

            with self.db.cursor() as cursor:
                cursor.execute(query, (
                    record.ma_sv,
                    record.ma_instance,
                    record.ngay_diem_danh,
                    record.thoi_gian_vao,
                    record.trang_thai.value,
                    ghi_chu,
                    datetime.now()
                ))

        except Exception as e:
            logger.error(f"❌ Error saving attendance record: {e}")
            raise

    def get_attendance_summary(self, ma_instance: str) -> Dict:
        """Lấy tổng kết điểm danh của một lớp"""
        try:
            query = """
            SELECT 
                COUNT(*) as total_students,
                COUNT(CASE WHEN trang_thai = 'CO_MAT' THEN 1 END) as present,
                COUNT(CASE WHEN trang_thai = 'DI_TRE' THEN 1 END) as late,
                COUNT(CASE WHEN trang_thai = 'VANG_MAT' THEN 1 END) as absent
            FROM diemdanh
            WHERE ma_instance = %s
            """

            with self.db.cursor() as cursor:
                cursor.execute(query, (ma_instance,))
                result = cursor.fetchone()

                if result:
                    total, present, late, absent = result
                    return {
                        'total_students': total,
                        'present': present,
                        'late': late,
                        'absent': absent,
                        'attendance_rate': (present + late) / max(total, 1) * 100
                    }

        except Exception as e:
            logger.error(f"❌ Error getting attendance summary: {e}")

        return {'total_students': 0, 'present': 0, 'late': 0, 'absent': 0, 'attendance_rate': 0}

# === FACE RECOGNITION SYSTEM ===
@dataclass
class FaceDetection:
    bbox: Tuple[int, int, int, int]
    embedding: np.ndarray
    confidence: float
    tracking_id: Optional[int] = None
    student_id: Optional[str] = None
    student_name: Optional[str] = None
    recognition_confidence: Optional[float] = None
    frame_count: int = 0
    confirmed: bool = False

class AutomatedFaceRecognition:
    """Hệ thống nhận diện tự động với quản lý lịch học"""

    def __init__(self):
        # Database connection
        self.db = self._connect_database()

        # Services
        self.room_service = RoomService(self.db)
        self.schedule_service = ScheduleService(self.db)
        self.attendance_service = AttendanceService(self.db)

        # Face recognition
        self.face_db: Dict[str, np.ndarray] = {}
        self.student_info: Dict[str, Dict] = {}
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

        # Tracking
        self.face_tracker = FaceTracker()
        self.attended_students: Set[str] = set()
        self.attendance_records: List[AttendanceRecord] = []

        # Stats
        self.stats = {
            'total_detections': 0,
            'total_recognitions': 0,
            'total_attendance': 0,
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

    def _init_face_analysis(self):
        """Initialize face analysis"""
        if not INSIGHTFACE_AVAILABLE:
            logger.warning("⚠️ InsightFace not available")
            self.app = None
            return

        try:
            providers = ['CPUExecutionProvider']
            self.app = FaceAnalysis(providers=providers)
            self.app.prepare(ctx_id=-1, det_size=(640, 640))
            logger.info("✅ Face analysis initialized")
        except Exception as e:
            logger.error(f"❌ Face analysis init error: {e}")
            self.app = None

    def load_face_database(self):
        """Load face database"""
        try:
            query = """
            SELECT ma_sv, ho_ten, embedding, ma_lop
            FROM sinhvien sv
            LEFT JOIN lop l ON sv.ma_lop = l.ma_lop
            WHERE sv.is_active = 1 
                AND sv.embedding IS NOT NULL 
                AND sv.embedding != ''
            """

            with self.db.cursor() as cursor:
                cursor.execute(query)
                results = cursor.fetchall()

                self.face_db = {}
                self.student_info = {}
                valid_count = 0

                for row in results:
                    ma_sv, ho_ten, embedding_str, ma_lop = row

                    try:
                        embedding = self._parse_embedding(embedding_str)
                        if embedding is not None and self._validate_embedding(embedding):
                            self.face_db[ma_sv] = embedding
                            self.student_info[ma_sv] = {
                                'name': ho_ten,
                                'student_code': ma_sv,
                                'class_name': ma_lop or 'Unknown'
                            }
                            valid_count += 1
                    except Exception as e:
                        continue

                logger.info(f"✅ Loaded {valid_count} face embeddings")

        except Exception as e:
            logger.error(f"❌ Error loading face database: {e}")

    def _parse_embedding(self, embedding_str: str) -> Optional[np.ndarray]:
        """Parse embedding string"""
        try:
            # Base64
            if self._is_base64(embedding_str):
                embedding_bytes = base64.b64decode(embedding_str)
                return np.frombuffer(embedding_bytes, dtype=np.float32)

            # JSON array
            if embedding_str.startswith('['):
                import json
                embedding_list = json.loads(embedding_str)
                return np.array(embedding_list, dtype=np.float32)

            # Comma separated
            if ',' in embedding_str:
                clean_str = embedding_str.strip('[](){}')
                values = [float(x.strip()) for x in clean_str.split(',') if x.strip()]
                return np.array(values, dtype=np.float32)

            return None

        except Exception:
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
        """Validate embedding"""
        try:
            return (embedding.ndim == 1 and
                   128 <= embedding.size <= 2048 and
                   not np.any(np.isnan(embedding)) and
                   not np.any(np.isinf(embedding)))
        except:
            return False

    def start_room_session(self, ma_phong: str, camera_source: str = '0',
                          force_webcam: bool = False) -> Dict:
        """Bắt đầu session điểm danh cho phòng"""
        try:
            # Lấy thông tin phòng
            room_status = self.room_service.get_room_status(ma_phong)
            if not room_status:
                return {"success": False, "message": f"Room {ma_phong} not found"}

            # Kiểm tra có lịch học không
            if not room_status.current_schedule:
                return {"success": False, "message": f"No active schedule for room {ma_phong}"}

            # Dừng session cũ nếu có
            if self.is_streaming:
                self.stop_session()
                time.sleep(1)

            # Setup session
            self.current_room = ma_phong
            self.current_schedule = room_status.current_schedule

            # Xác định camera mode
            if force_webcam or not room_status.camera_id:
                self.camera_mode = CameraMode.WEBCAM_BACKUP
                camera_source = camera_source  # Webcam
            else:
                self.camera_mode = CameraMode.FIXED_CAMERA
                camera_source = room_status.camera_ip or camera_source

            # Reset stats
            self.stats = {
                'total_detections': 0,
                'total_recognitions': 0,
                'total_attendance': 0,
                'session_start': datetime.now()
            }
            self.attended_students.clear()
            self.attendance_records.clear()

            # Start camera
            if self._start_camera(camera_source):
                logger.info(f"✅ Started attendance session for room {ma_phong}")
                logger.info(f"📚 Class: {self.current_schedule.ten_lhp}")
                logger.info(f"👨‍🏫 Teacher: {self.current_schedule.ten_giang_vien}")
                logger.info(f"📹 Camera mode: {self.camera_mode.value}")

                return {
                    "success": True,
                    "message": f"Started session for {room_status.ten_phong}",
                    "room_status": self._room_status_to_dict(room_status),
                    "camera_mode": self.camera_mode.value
                }
            else:
                return {"success": False, "message": "Failed to start camera"}

        except Exception as e:
            logger.error(f"❌ Error starting room session: {e}")
            return {"success": False, "message": str(e)}

    def _start_camera(self, source: str) -> bool:
        """Start camera"""
        try:
            self.stop_event.clear()

            if source.isdigit():
                source = int(source)

            self.camera = cv2.VideoCapture(source)
            if not self.camera.isOpened():
                return False

            # Camera settings
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
            self.camera.set(cv2.CAP_PROP_FPS, config.MAX_FPS)
            self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Start threads
            self.detection_thread = threading.Thread(target=self._detection_worker)
            self.recognition_thread = threading.Thread(target=self._recognition_worker)

            self.detection_thread.start()
            self.recognition_thread.start()

            self.is_streaming = True
            return True

        except Exception as e:
            logger.error(f"❌ Error starting camera: {e}")
            return False

    def stop_session(self):
        """Dừng session điểm danh"""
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

            # Log session summary
            if self.current_schedule:
                summary = self.attendance_service.get_attendance_summary(self.current_schedule.ma_instance)
                logger.info(f"📊 Session ended - Attendance: {summary['present']} present, {summary['late']} late")

            self.current_room = None
            self.current_schedule = None

            logger.info("📴 Attendance session stopped")

        except Exception as e:
            logger.error(f"❌ Error stopping session: {e}")

    def _detection_worker(self):
        """Detection worker thread"""
        logger.info("🔍 Detection worker started")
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
                logger.error(f"❌ Detection worker error: {e}")
                time.sleep(0.1)

    def _recognition_worker(self):
        """Recognition worker thread"""
        logger.info("🧠 Recognition worker started")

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

                        if face_width < config.MIN_FACE_SIZE or face_height < config.MIN_FACE_SIZE:
                            continue

                        detection = FaceDetection(
                            bbox=(bbox[0], bbox[1], face_width, face_height),
                            embedding=face.embedding,
                            confidence=float(face.det_score)
                        )

                        # Face recognition
                        if self.face_db:
                            match = self._recognize_face(face.embedding)
                            if match:
                                detection.student_id = match['student_id']
                                detection.student_name = match['student_name']
                                detection.recognition_confidence = match['confidence']

                        detections.append(detection)
                        self.stats['total_detections'] += 1

                # Update tracking
                tracked_detections = self.face_tracker.update_tracks(detections)

                # Check confirmed recognitions và ghi điểm danh
                for detection in tracked_detections:
                    if (detection.confirmed and detection.student_id and
                        detection.student_id not in self.attended_students and
                        self.current_schedule):

                        # Kiểm tra sinh viên có trong lớp không
                        if detection.student_id in self.current_schedule.sinh_vien_list:
                            try:
                                record = self.attendance_service.record_attendance(
                                    detection.student_id,
                                    self.current_schedule,
                                    detection.recognition_confidence,
                                    self.camera_mode
                                )

                                self.attended_students.add(detection.student_id)
                                self.attendance_records.append(record)
                                self.stats['total_attendance'] += 1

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
                logger.error(f"❌ Recognition worker error: {e}")
                time.sleep(0.1)

    def _recognize_face(self, embedding: np.ndarray) -> Optional[Dict]:
        """Face recognition"""
        try:
            best_similarity = -1
            best_match = None

            for student_id, stored_embedding in self.face_db.items():
                try:
                    if embedding.shape != stored_embedding.shape:
                        continue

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
            logger.error(f"❌ Recognition error: {e}")
            return None

    def generate_frames(self):
        """Generate annotated video frames"""
        while self.is_streaming:
            try:
                if self.result_queue.empty():
                    time.sleep(0.01)
                    continue

                result = self.result_queue.get()
                frame = result['frame']
                detections = result['detections']

                # Draw annotations
                self._draw_annotations(frame, detections)

                # Encode frame
                ret, buffer = cv2.imencode('.jpg', frame,
                                         [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                          b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

            except Exception as e:
                logger.error(f"❌ Frame generation error: {e}")
                break

    def _draw_annotations(self, frame: np.ndarray, detections: List[FaceDetection]):
        """Draw annotations on frame"""
        try:
            # Draw session info
            if self.current_schedule:
                # Class info
                cv2.putText(frame, f"Class: {self.current_schedule.ten_lhp}",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                cv2.putText(frame, f"Room: {self.current_schedule.ten_phong}",
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                cv2.putText(frame, f"Time: {self.current_schedule.gio_bat_dau} - {self.current_schedule.gio_ket_thuc}",
                           (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                cv2.putText(frame, f"Mode: {self.camera_mode.value}",
                           (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # Draw face detections
            for detection in detections:
                x, y, w, h = detection.bbox

                # Color based on status
                if detection.confirmed and detection.student_id:
                    color = (0, 255, 0)  # Green - confirmed
                    status = "ATTENDED"
                elif detection.student_id:
                    color = (0, 255, 255)  # Yellow - tracking
                    status = f"TRACKING ({detection.frame_count})"
                else:
                    color = (0, 0, 255)  # Red - detecting
                    status = "DETECTING"

                # Draw bounding box
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

                # Draw tracking ID
                if detection.tracking_id:
                    cv2.putText(frame, f"ID:{detection.tracking_id}",
                              (x, y - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # Draw student info
                if detection.student_name:
                    cv2.putText(frame, detection.student_name,
                              (x, y - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                    if detection.student_id:
                        cv2.putText(frame, f"MSSV: {detection.student_id}",
                                  (x, y - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                    if detection.recognition_confidence:
                        conf_text = f"{detection.recognition_confidence:.2f}"
                        cv2.putText(frame, conf_text, (x + w - 60, y - 20),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # Status
                cv2.putText(frame, status, (x, y + h + 20),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            # Stats
            stats_y = frame.shape[0] - 100
            cv2.putText(frame, f"Attended: {len(self.attended_students)}",
                       (10, stats_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.putText(frame, f"Detections: {self.stats['total_detections']}",
                       (10, stats_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.putText(frame, f"Recognitions: {self.stats['total_recognitions']}",
                       (10, stats_y + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        except Exception as e:
            logger.error(f"❌ Annotation error: {e}")

    def get_rooms_overview(self) -> List[Dict]:
        """Lấy tổng quan tất cả phòng học"""
        rooms = self.room_service.get_all_rooms()
        return [self._room_status_to_dict(room) for room in rooms]

    def _room_status_to_dict(self, room: RoomStatus) -> Dict:
        """Convert RoomStatus to dict"""
        result = {
            'ma_phong': room.ma_phong,
            'ten_phong': room.ten_phong,
            'camera_id': room.camera_id,
            'camera_ip': room.camera_ip,
            'is_active': room.is_active,
            'camera_mode': room.camera_mode.value,
            'attendance_session_active': room.attendance_session_active,
            'current_schedule': None,
            'next_schedule': None
        }

        if room.current_schedule:
            result['current_schedule'] = {
                'ma_instance': room.current_schedule.ma_instance,
                'ten_lhp': room.current_schedule.ten_lhp,
                'ten_mon_hoc': room.current_schedule.ten_mon_hoc,
                'ten_giang_vien': room.current_schedule.ten_giang_vien,
                'gio_bat_dau': room.current_schedule.gio_bat_dau.strftime('%H:%M'),
                'gio_ket_thuc': room.current_schedule.gio_ket_thuc.strftime('%H:%M'),
                'sinh_vien_count': len(room.current_schedule.sinh_vien_list)
            }

        if room.next_schedule:
            result['next_schedule'] = {
                'ten_lhp': room.next_schedule.ten_lhp,
                'gio_bat_dau': room.next_schedule.gio_bat_dau.strftime('%H:%M'),
                'gio_ket_thuc': room.next_schedule.gio_ket_thuc.strftime('%H:%M')
            }

        return result

    def get_session_status(self) -> Dict:
        """Lấy trạng thái session hiện tại"""
        if not self.current_schedule:
            return {'active': False}

        # Attendance summary
        attendance_summary = self.attendance_service.get_attendance_summary(self.current_schedule.ma_instance)

        return {
            'active': True,
            'room': self.current_room,
            'camera_mode': self.camera_mode.value,
            'schedule': {
                'ma_instance': self.current_schedule.ma_instance,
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
                for record in self.attendance_records[-10:]  # 10 records mới nhất
            ],
            'stats': self.stats,
            'tracking_info': [
                {
                    'tracking_id': det.tracking_id,
                    'student_name': det.student_name or 'Unknown',
                    'student_id': det.student_id or 'N/A',
                    'frame_count': det.frame_count,
                    'confirmed': det.confirmed
                }
                for det in self.face_tracker.tracks.values()
            ]
        }

# Thêm FaceTracker class (đã có từ code trước)
class FaceTracker:
    def __init__(self):
        self.tracks: Dict[int, FaceDetection] = {}
        self.next_track_id = 1
        self.max_distance = 50

    def update_tracks(self, detections: List[FaceDetection]) -> List[FaceDetection]:
        if not detections:
            self._age_tracks()
            return list(self.tracks.values())

        matched_tracks = []
        unmatched_detections = detections.copy()

        for track_id, track in list(self.tracks.items()):
            best_match = None
            best_distance = float('inf')

            for detection in unmatched_detections:
                distance = self._calculate_distance(track, detection)
                if distance < best_distance and distance < self.max_distance:
                    best_distance = distance
                    best_match = detection

            if best_match:
                best_match.tracking_id = track_id
                best_match.frame_count = track.frame_count + 1
                best_match.student_id = track.student_id
                best_match.student_name = track.student_name
                best_match.recognition_confidence = track.recognition_confidence

                if (best_match.frame_count >= config.CONFIRMATION_FRAMES and
                    track.student_id and not track.confirmed):
                    best_match.confirmed = True

                self.tracks[track_id] = best_match
                matched_tracks.append(best_match)
                unmatched_detections.remove(best_match)

        for detection in unmatched_detections:
            detection.tracking_id = self.next_track_id
            detection.frame_count = 1
            self.tracks[self.next_track_id] = detection
            matched_tracks.append(detection)
            self.next_track_id += 1

        self._cleanup_old_tracks()
        return matched_tracks

    def _calculate_distance(self, track: FaceDetection, detection: FaceDetection) -> float:
        track_center = (track.bbox[0] + track.bbox[2] // 2,
                       track.bbox[1] + track.bbox[3] // 2)
        detection_center = (detection.bbox[0] + detection.bbox[2] // 2,
                          detection.bbox[1] + detection.bbox[3] // 2)

        return np.sqrt((track_center[0] - detection_center[0])**2 +
                      (track_center[1] - detection_center[1])**2)

    def _age_tracks(self):
        to_remove = []
        for track_id, track in self.tracks.items():
            if track.frame_count > 0:
                track.frame_count -= 1
                if track.frame_count <= 0:
                    to_remove.append(track_id)

        for track_id in to_remove:
            if track_id in self.tracks:
                del self.tracks[track_id]

    def _cleanup_old_tracks(self):
        to_remove = []
        for track_id, track in self.tracks.items():
            if track.frame_count > 30:  # TRACKING_MEMORY_FRAMES
                to_remove.append(track_id)

        for track_id in to_remove:
            if track_id in self.tracks:
                del self.tracks[track_id]

# === FASTAPI APPLICATION ===
os.makedirs("static", exist_ok=True)
os.makedirs("templates", exist_ok=True)
os.makedirs("logs", exist_ok=True)

face_system = AutomatedFaceRecognition()
app = FastAPI(title="Automated Attendance System")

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

@app.post("/api/rooms/{ma_phong}/start")
async def start_room_session(ma_phong: str, data: Dict = Body(...)):
    """Bắt đầu session điểm danh cho phòng"""
    camera_source = data.get('camera_source', '0')
    force_webcam = data.get('force_webcam', False)

    result = face_system.start_room_session(ma_phong, camera_source, force_webcam)
    return result

@app.post("/api/session/stop")
async def stop_session():
    """Dừng session điểm danh"""
    face_system.stop_session()
    return {"success": True, "message": "Session stopped"}

@app.get("/api/rooms")
async def get_rooms():
    """API lấy danh sách phòng"""
    return face_system.get_rooms_overview()

@app.get("/api/session/status")
async def get_session_status():
    """API lấy trạng thái session"""
    return face_system.get_session_status()

@app.get("/video_feed")
async def video_feed():
    """Stream video"""
    if not face_system.is_streaming:
        raise HTTPException(status_code=404, detail="No active session")

    return StreamingResponse(
        face_system.generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket cho cập nhật real-time"""
    await websocket.accept()
    try:
        while True:
            status = await get_session_status()
            await websocket.send_text(json.dumps(status))
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        pass

if __name__ == "__main__":
    import uvicorn

    logger.info("🚀 Starting Automated Attendance System")
    logger.info("🏫 Scheduled-based attendance with multi-room support")

    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")