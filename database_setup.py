#!/usr/bin/env python3
"""
Database Setup & Migration Script
Script thiết lập và kiểm tra database cho hệ thống điểm danh tự động
"""

import sys
import os
import pymysql
import logging
from datetime import datetime, date, time
from typing import Dict, List, Optional
import json

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from config import config
except ImportError:
    print("❌ Cannot import config. Make sure config.py exists and .env is configured.")
    sys.exit(1)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DatabaseSetup:
    """Database setup and validation"""

    def __init__(self):
        self.connection = None
        self.required_tables = [
            'sinhvien', 'giangvien', 'phonghoc', 'camera', 'monhoc',
            'lophocphan', 'lhp_sinhvien', 'weekly_schedule', 'schedule_instance',
            'diemdanh', 'lop', 'khoa', 'nganh', 'khoahoc'
        ]

    def connect(self) -> bool:
        """Connect to database"""
        try:
            self.connection = pymysql.connect(**config.get_mysql_connection_params())
            logger.info(f"✅ Connected to database: {config.db.database}")
            return True
        except Exception as e:
            logger.error(f"❌ Database connection failed: {e}")
            return False

    def check_database_exists(self) -> bool:
        """Check if database exists"""
        try:
            with self.connection.cursor() as cursor:
                cursor.execute(f"SHOW DATABASES LIKE '{config.db.database}'")
                result = cursor.fetchone()
                return result is not None
        except Exception as e:
            logger.error(f"❌ Error checking database: {e}")
            return False

    def check_tables_exist(self) -> Dict[str, bool]:
        """Check which required tables exist"""
        try:
            with self.connection.cursor() as cursor:
                cursor.execute("SHOW TABLES")
                existing_tables = [row[0] for row in cursor.fetchall()]

                table_status = {}
                for table in self.required_tables:
                    table_status[table] = table in existing_tables

                return table_status
        except Exception as e:
            logger.error(f"❌ Error checking tables: {e}")
            return {}

    def validate_schema(self) -> Dict[str, List[str]]:
        """Validate database schema"""
        issues = []
        warnings = []

        try:
            # Check tables
            table_status = self.check_tables_exist()
            missing_tables = [table for table, exists in table_status.items() if not exists]

            if missing_tables:
                issues.append(f"Missing tables: {', '.join(missing_tables)}")

            # Check critical columns in existing tables
            if table_status.get('sinhvien'):
                student_issues = self._check_sinhvien_table()
                issues.extend(student_issues)

            if table_status.get('diemdanh'):
                attendance_issues = self._check_diemdanh_table()
                issues.extend(attendance_issues)

            if table_status.get('schedule_instance'):
                schedule_issues = self._check_schedule_tables()
                issues.extend(schedule_issues)

            # Check data quality
            data_warnings = self._check_data_quality()
            warnings.extend(data_warnings)

        except Exception as e:
            issues.append(f"Schema validation error: {e}")

        return {'issues': issues, 'warnings': warnings}

    def _check_sinhvien_table(self) -> List[str]:
        """Check sinhvien table structure"""
        issues = []
        try:
            with self.connection.cursor() as cursor:
                cursor.execute("DESCRIBE sinhvien")
                columns = {row[0]: row[1] for row in cursor.fetchall()}

                required_columns = {
                    'ma_sv': 'varchar',
                    'ho_ten': 'varchar',
                    'embedding': 'text',
                    'is_active': 'bit',
                    'ma_lop': 'varchar'
                }

                for col, expected_type in required_columns.items():
                    if col not in columns:
                        issues.append(f"Missing column in sinhvien: {col}")
                    elif expected_type not in columns[col].lower():
                        issues.append(f"Wrong type for sinhvien.{col}: expected {expected_type}, got {columns[col]}")

        except Exception as e:
            issues.append(f"Error checking sinhvien table: {e}")

        return issues

    def _check_diemdanh_table(self) -> List[str]:
        """Check diemdanh table structure"""
        issues = []
        try:
            with self.connection.cursor() as cursor:
                cursor.execute("DESCRIBE diemdanh")
                columns = {row[0]: row[1] for row in cursor.fetchall()}

                required_columns = {
                    'ma_sv': 'varchar',
                    'ma_instance': 'varchar',
                    'ngay_diem_danh': 'date',
                    'thoi_gian_vao': 'time',
                    'trang_thai': 'enum'
                }

                for col, expected_type in required_columns.items():
                    if col not in columns:
                        issues.append(f"Missing column in diemdanh: {col}")

        except Exception as e:
            issues.append(f"Error checking diemdanh table: {e}")

        return issues

    def _check_schedule_tables(self) -> List[str]:
        """Check schedule-related tables"""
        issues = []
        try:
            # Check if schedule_instance and weekly_schedule tables have proper relationship
            with self.connection.cursor() as cursor:
                cursor.execute("""
                               SELECT COUNT(*)
                               FROM information_schema.KEY_COLUMN_USAGE
                               WHERE TABLE_SCHEMA = %s
                                 AND TABLE_NAME = 'schedule_instance'
                                 AND COLUMN_NAME = 'ma_template'
                                 AND REFERENCED_TABLE_NAME = 'weekly_schedule'
                               """, (config.db.database,))

                if cursor.fetchone()[0] == 0:
                    issues.append(
                        "Missing foreign key relationship: schedule_instance.ma_template -> weekly_schedule.ma_template")

        except Exception as e:
            issues.append(f"Error checking schedule tables: {e}")

        return issues

    def _check_data_quality(self) -> List[str]:
        """Check data quality issues"""
        warnings = []
        try:
            with self.connection.cursor() as cursor:
                # Check for students without embeddings
                cursor.execute("""
                               SELECT COUNT(*)
                               FROM sinhvien
                               WHERE is_active = 1
                                 AND (embedding IS NULL OR embedding = '')
                               """)
                no_embedding = cursor.fetchone()[0]
                if no_embedding > 0:
                    warnings.append(f"{no_embedding} active students without embeddings")

                # Check for rooms without cameras
                cursor.execute("""
                               SELECT COUNT(*)
                               FROM phonghoc p
                                        LEFT JOIN camera c ON p.ma_phong = c.ma_phong
                               WHERE p.is_active = 1
                                 AND c.id IS NULL
                               """)
                no_camera = cursor.fetchone()[0]
                if no_camera > 0:
                    warnings.append(f"{no_camera} active rooms without cameras")

                # Check for schedules today
                today = date.today()
                cursor.execute("""
                               SELECT COUNT(*)
                               FROM schedule_instance
                               WHERE ngay_cu_the = %s
                                 AND is_active = 1
                               """, (today,))
                today_schedules = cursor.fetchone()[0]
                if today_schedules == 0:
                    warnings.append("No schedules found for today")

        except Exception as e:
            warnings.append(f"Error checking data quality: {e}")

        return warnings

    def get_sample_data(self) -> Dict:
        """Get sample data for testing"""
        sample_data = {}
        try:
            with self.connection.cursor() as cursor:
                # Sample students with embeddings
                cursor.execute("""
                               SELECT ma_sv,
                                      ho_ten,
                                      ma_lop,
                                      CASE WHEN embedding IS NOT NULL AND embedding != '' THEN 'Yes' ELSE 'No' END as has_embedding
                               FROM sinhvien
                               WHERE is_active = 1
                               ORDER BY ho_ten LIMIT 5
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
                cursor.execute("""
                               SELECT si.ma_instance,
                                      si.ngay_cu_the,
                                      si.tiet_bat_dau_override,
                                      si.so_tiet_override,
                                      lhp.ma_lhp,
                                      mh.ten_mh,
                                      gv.ho_ten as giang_vien,
                                      ph.ten_phong
                               FROM schedule_instance si
                                        JOIN weekly_schedule ws ON si.ma_template = ws.ma_template
                                        JOIN lophocphan lhp ON ws.ma_lhp = lhp.ma_lhp
                                        JOIN monhoc mh ON lhp.ma_mh = mh.ma_mh
                                        JOIN giangvien gv ON lhp.ma_gv = gv.ma_gv
                                        JOIN phonghoc ph
                                             ON COALESCE(si.ma_phong_override, ws.ma_phong_mac_dinh) = ph.ma_phong
                               WHERE si.ngay_cu_the = %s
                                 AND si.is_active = 1
                               ORDER BY si.tiet_bat_dau_override LIMIT 5
                               """, (today,))
                sample_data['today_schedules'] = [
                    {
                        'ma_instance': row[0], 'ngay_cu_the': row[1].strftime('%Y-%m-%d'),
                        'tiet_bat_dau': row[2], 'so_tiet': row[3],
                        'ma_lhp': row[4], 'ten_mh': row[5],
                        'giang_vien': row[6], 'ten_phong': row[7]
                    }
                    for row in cursor.fetchall()
                ]

        except Exception as e:
            logger.error(f"❌ Error getting sample data: {e}")

        return sample_data

    def test_schedule_queries(self) -> Dict:
        """Test schedule-related queries"""
        test_results = {}
        try:
            with self.connection.cursor() as cursor:
                # Test getting current schedules for a room
                cursor.execute("""
                               SELECT COUNT(*)
                               FROM schedule_instance si
                                        JOIN weekly_schedule ws ON si.ma_template = ws.ma_template
                               WHERE si.ngay_cu_the = CURDATE()
                                 AND si.is_active = 1
                               """)
                test_results['schedules_today'] = cursor.fetchone()[0]

                # Test getting students in a class
                cursor.execute("""
                               SELECT COUNT(*)
                               FROM lhp_sinhvien lsv
                                        JOIN sinhvien sv ON lsv.ma_sv = sv.ma_sv
                               WHERE lsv.is_active = 1
                                 AND sv.is_active = 1
                               """)
                test_results['active_enrollments'] = cursor.fetchone()[0]

                # Test attendance records
                cursor.execute("""
                               SELECT COUNT(*)
                               FROM diemdanh
                               WHERE ngay_diem_danh = CURDATE()
                               """)
                test_results['attendance_today'] = cursor.fetchone()[0]

        except Exception as e:
            test_results['error'] = str(e)

        return test_results

    def create_indexes(self) -> List[str]:
        """Create recommended indexes for performance"""
        indexes = [
            "CREATE INDEX IF NOT EXISTS idx_sinhvien_active_embedding ON sinhvien(is_active, embedding(100))",
            "CREATE INDEX IF NOT EXISTS idx_diemdanh_instance_date ON diemdanh(ma_instance, ngay_diem_danh)",
            "CREATE INDEX IF NOT EXISTS idx_schedule_instance_date_active ON schedule_instance(ngay_cu_the, is_active)",
            "CREATE INDEX IF NOT EXISTS idx_lhp_sinhvien_active ON lhp_sinhvien(ma_lhp, is_active)",
        ]

        created = []
        try:
            with self.connection.cursor() as cursor:
                for index_sql in indexes:
                    try:
                        cursor.execute(index_sql)
                        index_name = index_sql.split('idx_')[1].split(' ')[0]
                        created.append(f"idx_{index_name}")
                        logger.info(f"✅ Created index: idx_{index_name}")
                    except Exception as e:
                        logger.warning(f"⚠️ Index creation skipped: {e}")

        except Exception as e:
            logger.error(f"❌ Error creating indexes: {e}")

        return created

    def generate_report(self) -> str:
        """Generate comprehensive database report"""
        report = []
        report.append("=" * 60)
        report.append("DATABASE SETUP REPORT")
        report.append("=" * 60)
        report.append(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Database: {config.db.host}:{config.db.port}/{config.db.database}")
        report.append("")

        # Connection test
        if self.connect():
            report.append("✅ Database connection: SUCCESS")

            # Check database exists
            if self.check_database_exists():
                report.append("✅ Database exists: SUCCESS")

                # Check tables
                table_status = self.check_tables_exist()
                existing_count = sum(table_status.values())
                total_count = len(self.required_tables)

                report.append(f"📊 Tables status: {existing_count}/{total_count}")
                for table, exists in table_status.items():
                    status = "✅" if exists else "❌"
                    report.append(f"   {status} {table}")

                if existing_count == total_count:
                    report.append("")
                    report.append("🔍 SCHEMA VALIDATION")
                    validation = self.validate_schema()

                    if validation['issues']:
                        report.append("❌ Issues found:")
                        for issue in validation['issues']:
                            report.append(f"   - {issue}")
                    else:
                        report.append("✅ No schema issues found")

                    if validation['warnings']:
                        report.append("⚠️ Warnings:")
                        for warning in validation['warnings']:
                            report.append(f"   - {warning}")

                    report.append("")
                    report.append("📋 SAMPLE DATA")
                    sample_data = self.get_sample_data()

                    if sample_data.get('students'):
                        report.append("Students:")
                        for student in sample_data['students']:
                            report.append(
                                f"   - {student['ma_sv']}: {student['ho_ten']} ({student['ma_lop']}) - Embedding: {student['has_embedding']}")

                    if sample_data.get('rooms'):
                        report.append("Rooms:")
                        for room in sample_data['rooms']:
                            report.append(
                                f"   - {room['ma_phong']}: {room['ten_phong']} - Camera: {room['has_camera']}")

                    if sample_data.get('today_schedules'):
                        report.append("Today's schedules:")
                        for schedule in sample_data['today_schedules']:
                            report.append(
                                f"   - {schedule['ten_mh']} ({schedule['ma_lhp']}) - {schedule['ten_phong']} - Tiết {schedule['tiet_bat_dau']}")

                    report.append("")
                    report.append("🧪 QUERY TESTS")
                    test_results = self.test_schedule_queries()
                    for key, value in test_results.items():
                        report.append(f"   - {key}: {value}")

                else:
                    report.append("❌ Missing required tables - cannot validate schema")
            else:
                report.append("❌ Database does not exist")
        else:
            report.append("❌ Database connection: FAILED")

        report.append("")
        report.append("=" * 60)

        return "\n".join(report)


def main():
    """Main function"""
    print("🔧 Database Setup & Validation Tool")
    print("=" * 50)

    # Create .env if needed
    if not os.path.exists('.env'):
        print("📁 Creating .env file...")
        from config import create_env_file
        create_env_file()
        print("⚠️  Please update .env file with your database credentials and run again.")
        return

    # Setup database
    db_setup = DatabaseSetup()

    # Generate and display report
    report = db_setup.generate_report()
    print(report)

    # Save report to file
    report_file = f"logs/database_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    try:
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\n📄 Report saved to: {report_file}")
    except Exception as e:
        print(f"⚠️ Could not save report: {e}")

    # Ask about creating indexes
    if db_setup.connection:
        print("\n🚀 Performance Optimization")
        response = input("Create recommended database indexes? (y/N): ")
        if response.lower() == 'y':
            created_indexes = db_setup.create_indexes()
            print(f"✅ Created {len(created_indexes)} indexes")

    print("\n✅ Database setup validation complete!")


if __name__ == "__main__":
    main()