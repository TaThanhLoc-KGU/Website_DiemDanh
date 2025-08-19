"""
Database Setup and Services for Face Attendance System
Compatible with face_attendance_legacy database structure
"""

import os
import sys
import logging
import pymysql
from datetime import datetime, date, time as time_obj, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# === ENUMS ===
class AttendanceStatus(Enum):
    CO_MAT = "CO_MAT"
    DI_TRE = "DI_TRE"
    VANG_MAT = "VANG_MAT"
    VANG_CO_PHEP = "VANG_CO_PHEP"


class CameraMode(Enum):
    FIXED_CAMERA = "fixed_camera"
    WEBCAM_BACKUP = "webcam_backup"


# === DATA CLASSES ===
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
    thu: int  # Thứ trong tuần (2-8)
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


# === DATABASE SERVICES ===
class ScheduleService:
    """Service xử lý lịch học"""

    def __init__(self, db_connection):
        self.db = db_connection

    def get_current_and_next_schedule(self, ma_phong: str) -> Tuple[Optional[ClassSchedule], Optional[ClassSchedule]]:
        """Lấy lịch hiện tại và lịch tiếp theo của phòng"""
        try:
            today = date.today()
            current_weekday = today.weekday() + 2  # Monday = 2, Sunday = 8
            now = datetime.now().time()

            # Query lấy lịch học hôm nay của phòng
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
                           ph.ten_phong,
                           SEC_TO_TIME(6 * 3600 + 45 * 60 + (lh.tiet_bat_dau - 1) * 45 * 60) AS gio_bat_dau,
                           SEC_TO_TIME(6 * 3600 + 45 * 60 + (lh.tiet_bat_dau + lh.so_tiet - 1) * 45 * 60) AS gio_ket_thuc
                    FROM lichhoc lh
                         JOIN lophocphan lhp ON lh.ma_lhp = lhp.ma_lhp
                         JOIN monhoc mh ON lhp.ma_mh = mh.ma_mh
                         JOIN giangvien gv ON lhp.ma_gv = gv.ma_gv
                         JOIN phonghoc ph ON lh.ma_phong = ph.ma_phong
                    WHERE lh.ma_phong = %s
                      AND lh.thu = %s
                      AND lh.is_active = 1
                      AND lhp.is_active = 1
                    ORDER BY lh.tiet_bat_dau
                    """

            with self.db.cursor() as cursor:
                cursor.execute(query, (ma_phong, current_weekday))
                schedules = cursor.fetchall()

                current_schedule = None
                next_schedule = None

                for schedule_data in schedules:
                    schedule = self._create_schedule_object(schedule_data)

                    # Kiểm tra lịch hiện tại (trong cửa sổ điểm danh)
                    attendance_start = (datetime.combine(today, schedule.gio_bat_dau) -
                                        timedelta(minutes=15)).time()  # 15 phút trước
                    attendance_end = (datetime.combine(today, schedule.gio_ket_thuc) +
                                      timedelta(minutes=30)).time()  # 30 phút sau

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
        (ma_lich, ma_lhp, ma_phong, ma_gv, tiet_bat_dau, so_tiet, thu,
         ten_mh, ten_giang_vien, ten_phong, gio_bat_dau, gio_ket_thuc) = schedule_data

        # Lấy danh sách sinh viên
        sinh_vien_list = self._get_students_in_class(ma_lhp)

        # Tạo tên lớp học phần
        ten_lhp = f"{ten_mh} - Nhóm {ma_lhp.split('_')[-1] if '_' in ma_lhp else '1'}"

        # Convert MySQL SEC_TO_TIME result (timedelta) to datetime.time
        def _to_time(val):
            if isinstance(val, timedelta):
                # Lấy số giây từ timedelta và convert thành time
                seconds = val.total_seconds()
                hours = int(seconds // 3600)
                minutes = int((seconds % 3600) // 60)
                seconds = int(seconds % 60)
                return time_obj(hour=hours, minute=minutes, second=seconds)
            return val  # đã là datetime.time thì giữ nguyên

        return ClassSchedule(
            ma_lich=ma_lich,
            ma_lhp=ma_lhp,
            ma_phong=ma_phong,
            ma_gv=ma_gv,
            ten_lhp=ten_lhp,
            ten_mon_hoc=ten_mh,
            ten_giang_vien=ten_giang_vien,
            ten_phong=ten_phong,
            thu=thu,
            tiet_bat_dau=tiet_bat_dau,
            so_tiet=so_tiet,
            gio_bat_dau=_to_time(gio_bat_dau),
            gio_ket_thuc=_to_time(gio_ket_thuc),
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
                      AND sv.is_active = 1 \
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
                    SELECT ph.ma_phong, \
                           ph.ten_phong, \
                           c.id as camera_id, \
                           c.ip_address, \
                           ph.is_active
                    FROM phonghoc ph
                             LEFT JOIN camera c ON ph.ma_phong = c.ma_phong AND c.is_active = 1
                    WHERE ph.is_active = 1
                    ORDER BY ph.ten_phong \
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
                        attendance_session_active=False  # Will be updated by main system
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
            today = date.today()

            # Tính trạng thái điểm danh
            status = self._calculate_attendance_status(current_time, schedule)

            # Lấy thông tin sinh viên
            student_info = self._get_student_info(ma_sv)
            if not student_info:
                raise Exception(f"Student {ma_sv} not found")

            # Kiểm tra đã điểm danh chưa
            existing_attendance = self._check_existing_attendance(ma_sv, schedule.ma_lich, today)
            if existing_attendance:
                logger.info(f"Student {ma_sv} already attended for {schedule.ma_lich}")
                return existing_attendance

            # Tạo record
            record = AttendanceRecord(
                ma_sv=ma_sv,
                ho_ten=student_info['ho_ten'],
                ma_lhp=schedule.ma_lhp,
                ma_lich=schedule.ma_lich,
                ma_phong=schedule.ma_phong,
                ngay_diem_danh=today,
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
                          timedelta(minutes=15)).time()  # 15 phút trễ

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
                    SELECT sv.ma_sv, sv.ho_ten, sv.email, sv.ma_lop
                    FROM sinhvien sv
                    WHERE sv.ma_sv = %s \
                      AND sv.is_active = 1 \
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

    def _check_existing_attendance(self, ma_sv: str, ma_lich: str, ngay_diem_danh: date) -> Optional[AttendanceRecord]:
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
                      AND dd.ngay_diem_danh = %s \
                    """

            with self.db.cursor() as cursor:
                cursor.execute(query, (ma_sv, ma_lich, ngay_diem_danh))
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
                        confidence=1.0,  # Existing record
                        camera_mode=CameraMode.FIXED_CAMERA
                    )

        except Exception as e:
            logger.error(f"❌ Error checking existing attendance: {e}")

        return None

    def _save_attendance_record(self, record: AttendanceRecord):
        """Lưu record điểm danh vào database"""
        try:
            query = """
                    INSERT INTO diemdanh (ma_sv, ma_lich, ngay_diem_danh, thoi_gian_vao, trang_thai)
                    VALUES (%s, %s, %s, %s, %s) \
                    """

            with self.db.cursor() as cursor:
                cursor.execute(query, (
                    record.ma_sv,
                    record.ma_lich,
                    record.ngay_diem_danh,
                    record.thoi_gian_vao,
                    record.trang_thai.value
                ))

        except Exception as e:
            logger.error(f"❌ Error saving attendance record: {e}")
            raise

    def get_attendance_summary(self, ma_lich: str, ngay_diem_danh: date) -> Dict:
        """Lấy tóm tắt điểm danh của lớp"""
        try:
            # Lấy danh sách sinh viên trong lớp
            query_students = """
                             SELECT COUNT(DISTINCT sv.ma_sv) as total_students
                             FROM lichhoc lh
                                      JOIN lhp_sinhvien lsv ON lh.ma_lhp = lsv.ma_lhp
                                      JOIN sinhvien sv ON lsv.ma_sv = sv.ma_sv
                             WHERE lh.ma_lich = %s \
                               AND lsv.is_active = 1 \
                               AND sv.is_active = 1 \
                             """

            # Lấy thống kê điểm danh
            query_attendance = """
                               SELECT COUNT(CASE WHEN dd.trang_thai = 'CO_MAT' THEN 1 END)       as present, \
                                      COUNT(CASE WHEN dd.trang_thai = 'DI_TRE' THEN 1 END)       as late, \
                                      COUNT(CASE WHEN dd.trang_thai = 'VANG_MAT' THEN 1 END)     as absent, \
                                      COUNT(CASE WHEN dd.trang_thai = 'VANG_CO_PHEP' THEN 1 END) as excused
                               FROM diemdanh dd
                               WHERE dd.ma_lich = %s \
                                 AND dd.ngay_diem_danh = %s \
                               """

            with self.db.cursor() as cursor:
                # Tổng số sinh viên
                cursor.execute(query_students, (ma_lich,))
                total_students = cursor.fetchone()[0] or 0

                # Thống kê điểm danh
                cursor.execute(query_attendance, (ma_lich, ngay_diem_danh))
                attendance_stats = cursor.fetchone()

                present = attendance_stats[0] or 0
                late = attendance_stats[1] or 0
                absent = attendance_stats[2] or 0
                excused = attendance_stats[3] or 0

                attendance_rate = (present + late) / total_students * 100 if total_students > 0 else 0

                return {
                    'total_students': total_students,
                    'present': present,
                    'late': late,
                    'absent': absent,
                    'excused': excused,
                    'attendance_rate': round(attendance_rate, 2)
                }

        except Exception as e:
            logger.error(f"❌ Error getting attendance summary: {e}")

        return {'total_students': 0, 'present': 0, 'late': 0, 'absent': 0, 'attendance_rate': 0}


# === DATABASE SETUP AND VALIDATION ===
class DatabaseSetup:
    """Database setup and validation"""

    def __init__(self):
        self.connection = None
        try:
            # Import config
            from config import (MYSQL_HOST, MYSQL_PORT, MYSQL_USER,
                                MYSQL_PASSWORD, MYSQL_DATABASE)

            self.config = {
                'host': MYSQL_HOST,
                'port': MYSQL_PORT,
                'user': MYSQL_USER,
                'password': MYSQL_PASSWORD,
                'database': MYSQL_DATABASE
            }
        except ImportError:
            logger.error("❌ Config file not found. Please create config.py")
            self.config = None

    def connect(self) -> bool:
        """Connect to database"""
        if not self.config:
            return False

        try:
            self.connection = pymysql.connect(
                host=self.config['host'],
                port=self.config['port'],
                user=self.config['user'],
                password=self.config['password'],
                database=self.config['database'],
                charset='utf8mb4',
                autocommit=True
            )
            logger.info(f"✅ Connected to database: {self.config['database']}")
            return True
        except Exception as e:
            logger.error(f"❌ Database connection failed: {e}")
            return False

    def validate_schema(self) -> Dict:
        """Validate database schema"""
        if not self.connection:
            return {'valid': False, 'errors': ['No database connection']}

        required_tables = [
            'sinhvien', 'phonghoc', 'camera', 'lichhoc', 'lophocphan',
            'monhoc', 'giangvien', 'lhp_sinhvien', 'diemdanh', 'lop',
            'khoa', 'nganh', 'khoahoc'
        ]

        errors = []
        warnings = []

        try:
            with self.connection.cursor() as cursor:
                # Check tables exist
                cursor.execute("SHOW TABLES")
                existing_tables = [row[0] for row in cursor.fetchall()]

                missing_tables = [table for table in required_tables if table not in existing_tables]
                if missing_tables:
                    errors.append(f"Missing tables: {', '.join(missing_tables)}")

                # Check critical columns
                critical_checks = [
                    ("sinhvien", ["ma_sv", "ho_ten", "embedding", "is_active"]),
                    ("phonghoc", ["ma_phong", "ten_phong", "is_active"]),
                    ("lichhoc", ["ma_lich", "ma_lhp", "ma_phong", "thu", "tiet_bat_dau", "so_tiet"]),
                    ("diemdanh", ["ma_sv", "ma_lich", "ngay_diem_danh", "thoi_gian_vao", "trang_thai"])
                ]

                for table, columns in critical_checks:
                    if table in existing_tables:
                        cursor.execute(f"DESCRIBE {table}")
                        table_columns = [row[0] for row in cursor.fetchall()]
                        missing_cols = [col for col in columns if col not in table_columns]
                        if missing_cols:
                            errors.append(f"Table {table} missing columns: {', '.join(missing_cols)}")

                # Check data integrity
                if 'sinhvien' in existing_tables:
                    cursor.execute("SELECT COUNT(*) FROM sinhvien WHERE is_active = 1")
                    active_students = cursor.fetchone()[0]
                    if active_students == 0:
                        warnings.append("No active students found")

                if 'phonghoc' in existing_tables:
                    cursor.execute("SELECT COUNT(*) FROM phonghoc WHERE is_active = 1")
                    active_rooms = cursor.fetchone()[0]
                    if active_rooms == 0:
                        warnings.append("No active rooms found")

        except Exception as e:
            errors.append(f"Schema validation error: {str(e)}")

        return {
            'valid': len(errors) == 0,
            'errors': errors,
            'warnings': warnings
        }

    def get_sample_data(self) -> Dict:
        """Get sample data for testing"""
        sample_data = {}

        try:
            with self.connection.cursor() as cursor:
                # Sample students
                cursor.execute("""
                               SELECT sv.ma_sv,
                                      sv.ho_ten,
                                      sv.ma_lop,
                                      CASE WHEN sv.embedding IS NOT NULL AND sv.embedding != '' THEN 'Yes' ELSE 'No' END as has_embedding
                               FROM sinhvien sv
                               WHERE sv.is_active = 1
                               ORDER BY sv.ma_sv LIMIT 5
                               """)
                sample_data['students'] = [
                    {'ma_sv': row[0], 'ho_ten': row[1], 'ma_lop': row[2], 'has_embedding': row[3]}
                    for row in cursor.fetchall()
                ]

                # Sample rooms
                cursor.execute("""
                               SELECT p.ma_phong,
                                      p.ten_phong,
                                      CASE WHEN c.id IS NOT NULL THEN 'Yes' ELSE 'No' END as has_camera
                               FROM phonghoc p
                                        LEFT JOIN camera c ON p.ma_phong = c.ma_phong AND c.is_active = 1
                               WHERE p.is_active = 1
                               ORDER BY p.ten_phong LIMIT 5
                               """)
                sample_data['rooms'] = [
                    {'ma_phong': row[0], 'ten_phong': row[1], 'has_camera': row[2]}
                    for row in cursor.fetchall()
                ]

                # Today's schedules
                today = date.today()
                weekday = today.weekday() + 2  # Monday = 2
                cursor.execute("""
                               SELECT lh.ma_lich,
                                      lh.tiet_bat_dau,
                                      lh.so_tiet,
                                      lh.ma_lhp,
                                      mh.ten_mh,
                                      gv.ho_ten as giang_vien,
                                      ph.ten_phong
                               FROM lichhoc lh
                                        JOIN lophocphan lhp ON lh.ma_lhp = lhp.ma_lhp
                                        JOIN monhoc mh ON lhp.ma_mh = mh.ma_mh
                                        JOIN giangvien gv ON lhp.ma_gv = gv.ma_gv
                                        JOIN phonghoc ph ON lh.ma_phong = ph.ma_phong
                               WHERE lh.thu = %s
                                 AND lh.is_active = 1
                               ORDER BY lh.tiet_bat_dau LIMIT 5
                               """, (weekday,))
                sample_data['today_schedules'] = [
                    {
                        'ma_lich': row[0], 'tiet_bat_dau': row[1], 'so_tiet': row[2],
                        'ma_lhp': row[3], 'ten_mh': row[4],
                        'giang_vien': row[5], 'ten_phong': row[6]
                    }
                    for row in cursor.fetchall()
                ]

        except Exception as e:
            logger.error(f"❌ Error getting sample data: {e}")

        return sample_data

    def test_service_queries(self) -> Dict:
        """Test service-related queries"""
        test_results = {}
        try:
            # Test room service
            room_service = RoomService(self.connection)
            rooms = room_service.get_all_rooms()
            test_results['rooms_found'] = len(rooms)

            # Test schedule service
            schedule_service = ScheduleService(self.connection)
            if rooms:
                current, next_sch = schedule_service.get_current_and_next_schedule(rooms[0].ma_phong)
                test_results[
                    'schedule_query'] = 'Success' if current is not None or next_sch is not None else 'No schedules'
            else:
                test_results['schedule_query'] = 'No rooms to test'

            # Test attendance service
            attendance_service = AttendanceService(self.connection)
            with self.connection.cursor() as cursor:
                cursor.execute("SELECT ma_lich FROM lichhoc WHERE is_active = 1 LIMIT 1")
                result = cursor.fetchone()
                if result:
                    summary = attendance_service.get_attendance_summary(result[0], date.today())
                    test_results['attendance_summary'] = f"Total students: {summary['total_students']}"
                else:
                    test_results['attendance_summary'] = 'No schedules to test'

        except Exception as e:
            test_results['error'] = str(e)

        return test_results

    def create_indexes(self) -> List[str]:
        """Create recommended indexes for performance"""
        indexes = [
            "CREATE INDEX IF NOT EXISTS idx_sinhvien_active_embedding ON sinhvien(is_active, ma_sv)",
            "CREATE INDEX IF NOT EXISTS idx_diemdanh_lich_date ON diemdanh(ma_lich, ngay_diem_danh)",
            "CREATE INDEX IF NOT EXISTS idx_lichhoc_phong_thu ON lichhoc(ma_phong, thu, is_active)",
            "CREATE INDEX IF NOT EXISTS idx_lhp_sinhvien_active ON lhp_sinhvien(ma_lhp, is_active)",
            "CREATE INDEX IF NOT EXISTS idx_phonghoc_active ON phonghoc(is_active)",
            "CREATE INDEX IF NOT EXISTS idx_camera_phong_active ON camera(ma_phong, is_active)"
        ]

        created = []
        try:
            with self.connection.cursor() as cursor:
                for index_sql in indexes:
                    try:
                        cursor.execute(index_sql)
                        created.append(index_sql.split("IF NOT EXISTS ")[1].split(" ON")[0])
                    except Exception as e:
                        logger.warning(f"Index creation warning: {e}")

        except Exception as e:
            logger.error(f"❌ Error creating indexes: {e}")

        return created

    def generate_report(self) -> str:
        """Generate comprehensive database report"""
        report = ["🗄️  DATABASE SETUP REPORT", "=" * 60, ""]

        # Connection test
        if self.connect():
            report.append("✅ Database connection: SUCCESS")

            # Schema validation
            validation = self.validate_schema()
            report.append(f"📋 Schema validation: {'✅ PASSED' if validation['valid'] else '❌ FAILED'}")

            if validation['errors']:
                report.append("❌ Errors:")
                for error in validation['errors']:
                    report.append(f"   - {error}")

            if validation['warnings']:
                report.append("⚠️ Warnings:")
                for warning in validation['warnings']:
                    report.append(f"   - {warning}")

            if validation['valid']:
                report.append("")
                report.append("📊 SAMPLE DATA")
                sample_data = self.get_sample_data()

                if sample_data.get('students'):
                    report.append("Students:")
                    for student in sample_data['students']:
                        report.append(
                            f"   - {student['ma_sv']}: {student['ho_ten']} ({student['ma_lop']}) - Embedding: {student['has_embedding']}")

                if sample_data.get('rooms'):
                    report.append("Rooms:")
                    for room in sample_data['rooms']:
                        report.append(f"   - {room['ma_phong']}: {room['ten_phong']} - Camera: {room['has_camera']}")

                if sample_data.get('today_schedules'):
                    report.append("Today's schedules:")
                    for schedule in sample_data['today_schedules']:
                        report.append(
                            f"   - {schedule['ten_mh']} ({schedule['ma_lhp']}) - {schedule['ten_phong']} - Tiết {schedule['tiet_bat_dau']}")

                report.append("")
                report.append("🧪 SERVICE TESTS")
                test_results = self.test_service_queries()
                for key, value in test_results.items():
                    report.append(f"   - {key}: {value}")

                report.append("")
                report.append("⚡ PERFORMANCE INDEXES")
                created_indexes = self.create_indexes()
                if created_indexes:
                    for index in created_indexes:
                        report.append(f"   ✅ {index}")
                else:
                    report.append("   - All indexes already exist")

        else:
            report.append("❌ Database connection: FAILED")

        report.extend(["", "=" * 60])
        return "\n".join(report)


def main():
    """Main function"""
    print("🔧 Database Setup & Validation Tool")
    print("=" * 50)

    # Check config file
    if not os.path.exists('config.py'):
        print("📁 Creating config.py template...")
        create_config_template()
        print("⚠️  Please update config.py with your database credentials and run again.")
        return

    # Run setup
    setup = DatabaseSetup()
    report = setup.generate_report()
    print(report)

    # Test services integration
    if setup.connection:
        print("\n🔗 TESTING SERVICE INTEGRATION")
        print("-" * 40)

        try:
            # Test room service
            room_service = RoomService(setup.connection)
            rooms = room_service.get_all_rooms()
            print(f"✅ RoomService: Found {len(rooms)} rooms")

            if rooms:
                room = rooms[0]
                print(f"   Sample room: {room.ten_phong} ({'Camera' if room.camera_id else 'Webcam'})")
                if room.current_schedule:
                    print(f"   Current class: {room.current_schedule.ten_mon_hoc}")

        except Exception as e:
            print(f"❌ Service integration error: {e}")

    print(f"\n{'✅ Setup completed successfully!' if setup.connection else '❌ Setup failed - check configuration'}")


def create_config_template():
    """Create config.py template"""
    config_template = '''"""
Database configuration for Face Attendance System
"""

# Database settings
MYSQL_HOST = "localhost"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = ""
MYSQL_DATABASE = "face_attendance_legacy"

# Attendance settings
EARLY_ARRIVAL_WINDOW = 15  # minutes before class
LATE_THRESHOLD = 15        # minutes after class start
'''

    with open('config.py', 'w', encoding='utf-8') as f:
        f.write(config_template)


if __name__ == "__main__":
    main()