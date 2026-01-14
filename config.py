import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
DB_PATH = os.path.join(DATA_DIR, "supermarket.db")
GAZE_CSV = os.path.join(DATA_DIR, "gaze.csv")

# TUIO: listen on all interfaces (more reliable on Windows)
TUIO_LISTEN_IP = "0.0.0.0"
TUIO_LISTEN_PORT = 3333

# Camera: Set to None to auto-detect, or specify index (0, 1, 2, etc.)
# IMPORTANT: Use a DIFFERENT camera than reacTIVision!
# 
# Recommended setup:
#   - If reacTIVision uses camera 0 → Set this to 1
#   - If reacTIVision uses camera 1 → Set this to 0
#   - If you only have 1 camera → Use OBS Virtual Camera or phone camera (see CAMERA_SETUP_GUIDE.md)
#
# Run 'python test_cameras.py' to find available cameras
CAMERA_INDEX = 1  # Change to 0, 1, 2, etc. - MUST be different from reacTIVision's camera!

FPS_TARGET = 30  # Increased for smoother video
MENU_ROTATE_DEG_PER_SEC = 4.0

CART_HIT_COOLDOWN_MS = 1200
THUMBS_COOLDOWN_MS = 1500

# Face verification tolerance (lower = stricter)
FACE_MATCH_THRESHOLD = 0.22
