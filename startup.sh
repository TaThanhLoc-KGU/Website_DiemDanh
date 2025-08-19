#!/bin/bash

# Automated Attendance System - Startup Script
# Script khởi động hệ thống điểm danh tự động

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Functions
print_header() {
    echo -e "${BLUE}"
    echo "=========================================="
    echo "  AUTOMATED ATTENDANCE SYSTEM STARTUP"
    echo "=========================================="
    echo -e "${NC}"
}

print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_step() {
    echo -e "${PURPLE}[STEP]${NC} $1"
}

# Check if running as root
check_permissions() {
    if [[ $EUID -eq 0 ]]; then
        print_warning "Running as root. Consider using a regular user account."
    fi
}

# Check Python version
check_python() {
    print_step "Checking Python installation..."

    if command -v python3 &> /dev/null; then
        PYTHON_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
        if python3 -c "import sys; exit(0 if sys.version_info >= (3, 8) else 1)"; then
            print_status "Python $PYTHON_VERSION found ✓"
        else
            print_error "Python 3.8+ required, found $PYTHON_VERSION"
            exit 1
        fi
    else
        print_error "Python 3 not found. Please install Python 3.8+"
        exit 1
    fi
}

# Setup virtual environment
setup_venv() {
    print_step "Setting up virtual environment..."

    if [ ! -d "venv" ]; then
        print_status "Creating virtual environment..."
        python3 -m venv venv
    else
        print_status "Virtual environment already exists"
    fi

    # Activate virtual environment
    source venv/bin/activate
    print_status "Virtual environment activated ✓"

    # Upgrade pip
    pip install --upgrade pip setuptools wheel
}

# Install dependencies
install_dependencies() {
    print_step "Installing Python dependencies..."

    if [ -f "requirements.txt" ]; then
        print_status "Installing from requirements.txt..."
        pip install -r requirements.txt
    else
        print_error "requirements.txt not found!"
        exit 1
    fi

    print_status "Dependencies installed ✓"
}

# Check GPU support
check_gpu() {
    print_step "Checking GPU support..."

    if command -v nvidia-smi &> /dev/null; then
        GPU_COUNT=$(nvidia-smi --query-gpu=count --format=csv,noheader,nounits | head -1)
        GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
        print_status "NVIDIA GPU detected: $GPU_NAME"

        # Check if we can use GPU with onnxruntime
        if python3 -c "import onnxruntime as rt; providers = rt.get_available_providers(); print('CUDAExecutionProvider' in providers)" 2>/dev/null | grep -q "True"; then
            print_status "GPU acceleration available ✓"
        else
            print_warning "GPU detected but not available for ONNXRuntime"
        fi
    else
        print_status "No GPU detected - will use CPU"
    fi
}

# Create configuration
setup_config() {
    print_step "Setting up configuration..."

    if [ ! -f ".env" ]; then
        print_status "Creating .env configuration file..."
        python3 -c "from config import create_env_file; create_env_file()"
        print_warning "Please edit .env file with your database credentials!"
    else
        print_status "Configuration file exists ✓"
    fi

    # Create required directories
    mkdir -p logs static templates
    print_status "Directories created ✓"
}

# Test database connection
test_database() {
    print_step "Testing database connection..."

    if python3 database_setup.py &> /dev/null; then
        print_status "Database connection test ✓"
    else
        print_error "Database connection failed!"
        print_error "Please check your database configuration in .env file"
        echo
        echo "Common issues:"
        echo "- MySQL server not running"
        echo "- Wrong database credentials"
        echo "- Database does not exist"
        echo "- Network connectivity issues"
        echo
        echo "Run 'python3 database_setup.py' for detailed diagnostics"
        exit 1
    fi
}

# Check camera access
check_camera() {
    print_step "Checking camera access..."

    if ls /dev/video* 1> /dev/null 2>&1; then
        CAMERAS=$(ls /dev/video* | wc -l)
        print_status "Found $CAMERAS camera device(s) ✓"

        # Test OpenCV camera access
        if python3 -c "
import cv2
cap = cv2.VideoCapture(0)
if cap.isOpened():
    cap.release()
    exit(0)
else:
    exit(1)
" 2>/dev/null; then
            print_status "Camera accessible via OpenCV ✓"
        else
            print_warning "Camera devices found but not accessible via OpenCV"
            print_warning "You may need to adjust camera permissions"
        fi
    else
        print_warning "No camera devices found"
        print_warning "System will work with IP cameras or external webcams"
    fi
}

# Start the application
start_application() {
    print_step "Starting Automated Attendance System..."

    # Check if port 8000 is available
    if lsof -Pi :8000 -sTCP:LISTEN -t >/dev/null 2>&1; then
        print_warning "Port 8000 is already in use"
        read -p "Kill existing process and continue? (y/N): " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            lsof -ti:8000 | xargs kill -9 2>/dev/null || true
            sleep 2
        else
            print_error "Cannot start - port 8000 is in use"
            exit 1
        fi
    fi

    print_status "Starting FastAPI server..."
    echo
    echo -e "${CYAN}🚀 System starting up...${NC}"
    echo -e "${CYAN}📱 Access the web interface at: http://localhost:8000${NC}"
    echo -e "${CYAN}📋 View rooms overview and manage attendance sessions${NC}"
    echo
    echo "Press Ctrl+C to stop the server"
    echo

    # Start with uvicorn
    python3 -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
}

# Cleanup function
cleanup() {
    echo
    print_status "Shutting down..."
    # Kill any background processes if needed
    exit 0
}

# Handle Ctrl+C
trap cleanup SIGINT SIGTERM

# Development mode
dev_mode() {
    print_step "Starting in development mode..."

    # Additional development tools
    if ! pip show pytest &> /dev/null; then
        print_status "Installing development dependencies..."
        pip install pytest pytest-asyncio black flake8
    fi

    print_status "Development mode active - auto-reload enabled"
    start_application
}

# Production mode
production_mode() {
    print_step "Starting in production mode..."

    # Production optimizations
    export SYSTEM_ENVIRONMENT=production
    export SYSTEM_DEBUG=false

    # Use gunicorn for production
    if ! pip show gunicorn &> /dev/null; then
        print_status "Installing gunicorn for production..."
        pip install gunicorn
    fi

    print_status "Production mode - using gunicorn"
    gunicorn main:app -w 1 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000 --access-logfile logs/access.log --error-logfile logs/error.log
}

# Service mode (systemd)
service_mode() {
    print_step "Setting up systemd service..."

    SERVICE_FILE="/etc/systemd/system/automated-attendance.service"
    CURRENT_DIR=$(pwd)
    USER=$(whoami)

    sudo tee $SERVICE_FILE > /dev/null << EOF
[Unit]
Description=Automated Attendance System
After=network.target mysql.service

[Service]
Type=simple
User=$USER
WorkingDirectory=$CURRENT_DIR
Environment=PATH=$CURRENT_DIR/venv/bin
ExecStart=$CURRENT_DIR/venv/bin/python -m uvicorn main:app --host 0.0.0.0 --port 8000
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

    sudo systemctl daemon-reload
    sudo systemctl enable automated-attendance.service

    print_status "Systemd service created ✓"
    print_status "Use 'sudo systemctl start automated-attendance' to start"
    print_status "Use 'sudo systemctl status automated-attendance' to check status"
}

# Main function
main() {
    print_header

    # Parse command line arguments
    MODE=${1:-"dev"}

    case $MODE in
        "dev"|"development")
            print_status "Mode: Development"
            ;;
        "prod"|"production")
            print_status "Mode: Production"
            ;;
        "service"|"systemd")
            print_status "Mode: Service Setup"
            ;;
        "test")
            print_status "Mode: Test Setup"
            ;;
        *)
            echo "Usage: $0 [dev|prod|service|test]"
            echo "  dev        - Development mode (default)"
            echo "  prod       - Production mode with gunicorn"
            echo "  service    - Setup systemd service"
            echo "  test       - Test setup without starting"
            exit 1
            ;;
    esac

    echo

    # Run checks
    check_permissions
    check_python
    setup_venv
    install_dependencies
    check_gpu
    setup_config

    # Only test database if not in service setup mode
    if [ "$MODE" != "service" ]; then
        test_database
        check_camera
    fi

    echo
    print_status "✅ All checks passed!"
    echo

    # Start based on mode
    case $MODE in
        "dev"|"development")
            dev_mode
            ;;
        "prod"|"production")
            production_mode
            ;;
        "service"|"systemd")
            service_mode
            ;;
        "test")
            print_status "Test setup complete - not starting application"
            ;;
    esac
}

# Run main function
main "$@"