"""
Pupil-based gaze tracking using MediaPipe FaceMesh iris detection
Based on MonitorTracking.py approach
"""
import cv2
import numpy as np
import math
import time
from collections import deque
try:
    from scipy.spatial.transform import Rotation as Rscipy
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

def _normalize(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v

def compute_scale(points_3d):
    """Use average pairwise distance for robustness"""
    n = len(points_3d)
    total = 0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(points_3d[i] - points_3d[j])
            total += dist
            count += 1
    return total / count if count > 0 else 1.0

def compute_coordinate_box(face_landmarks, indices, ref_matrix_container, w, h, color=(0, 255, 0), size=80):
    """Compute head center and rotation from nose region landmarks"""
    # Extract 3D positions of selected landmarks
    points_3d = np.array([
        [face_landmarks[i].x * w, face_landmarks[i].y * h, face_landmarks[i].z * w]
        for i in indices
    ])

    # Compute the average position as the center
    center = np.mean(points_3d, axis=0)

    # PCA-based orientation
    centered = points_3d - center
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvecs = eigvecs[:, np.argsort(-eigvals)]  # Sort by descending eigenvalue

    # Ensure right-handed
    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, 2] *= -1

    # Convert to rotation matrix
    if SCIPY_AVAILABLE:
        r = Rscipy.from_matrix(eigvecs)
        roll, pitch, yaw = r.as_euler('zyx', degrees=False)
        R_final = Rscipy.from_euler('zyx', [roll, pitch, yaw]).as_matrix()
    else:
        R_final = eigvecs

    # Stabilize rotation with reference matrix
    if ref_matrix_container[0] is None:
        ref_matrix_container[0] = R_final.copy()
    else:
        R_ref = ref_matrix_container[0]
        for i in range(3):
            if np.dot(R_final[:, i], R_ref[:, i]) < 0:
                R_final[:, i] *= -1

    return center, R_final, points_3d

def convert_gaze_to_screen_coordinates(combined_gaze_direction, calibration_offset_yaw=0, calibration_offset_pitch=0, 
                                      screen_width=1920, screen_height=1080):
    """
    Convert 3D gaze direction vector to 2D screen coordinates (normalized 0-1)
    Returns (screen_x, screen_y) where both are normalized 0-1
    """
    # Reference forward direction
    reference_forward = np.array([0, 0, -1])

    # Normalize the gaze direction
    avg_direction = combined_gaze_direction / np.linalg.norm(combined_gaze_direction)

    # Horizontal (yaw) angle from reference
    xz_proj = np.array([avg_direction[0], 0, avg_direction[2]])
    xz_proj /= np.linalg.norm(xz_proj)
    yaw_rad = math.acos(np.clip(np.dot(reference_forward, xz_proj), -1.0, 1.0))
    if avg_direction[0] < 0:
        yaw_rad = -yaw_rad

    # Vertical (pitch) angle from reference
    yz_proj = np.array([0, avg_direction[1], avg_direction[2]])
    yz_proj /= np.linalg.norm(yz_proj)
    pitch_rad = math.acos(np.clip(np.dot(reference_forward, yz_proj), -1.0, 1.0))
    if avg_direction[1] > 0:
        pitch_rad = -pitch_rad

    # Convert to degrees
    yaw_deg = np.degrees(yaw_rad)
    pitch_deg = np.degrees(pitch_rad)

    # Convert left rotations
    if yaw_deg < 0:
        yaw_deg = -(yaw_deg)
    elif yaw_deg > 0:
        yaw_deg = -yaw_deg

    raw_yaw_deg = yaw_deg
    raw_pitch_deg = pitch_deg

    # Specify degrees at which screen border will be reached
    # Increased sensitivity for more accurate tracking
    yawDegrees = 8 * 3  # 24 degrees left or right (increased from 15)
    pitchDegrees = 3.0 * 2.5  # 7.5 degrees up or down (increased from 5)

    # Apply calibration offsets
    yaw_deg += calibration_offset_yaw
    pitch_deg += calibration_offset_pitch

    # Map to normalized screen coordinates (0-1)
    screen_x = ((yaw_deg + yawDegrees) / (2 * yawDegrees))
    screen_y = ((pitchDegrees - pitch_deg) / (2 * pitchDegrees))

    # Clamp to 0-1
    screen_x = max(0.0, min(1.0, screen_x))
    screen_y = max(0.0, min(1.0, screen_y))
    
    # Reverse horizontal coordinate (camera is mirrored)
    screen_x = 1.0 - screen_x

    return screen_x, screen_y

class PupilTracker:
    """Pupil-based gaze tracking using MediaPipe FaceMesh iris detection"""
    
    def __init__(self):
        # Eye sphere tracking state (legacy - kept for compatibility)
        self.left_sphere_locked = False
        self.right_sphere_locked = False
        self.left_sphere_local_offset = None
        self.right_sphere_local_offset = None
        self.left_calibration_nose_scale = None
        self.right_calibration_nose_scale = None
        self.base_radius = 20
        self.R_ref_nose = None
        self.combined_gaze_directions = deque(maxlen=10)
        self.calibration_offset_yaw = 0
        self.calibration_offset_pitch = 0
        
        # Expression-independent tracking (using eye corners)
        self.left_iris_ref_offset = None
        self.right_iris_ref_offset = None
        
        # Nose indices for stable tracking (used only for head pose, not for gaze)
        self.nose_indices = [4, 45, 275, 220, 440, 1, 5, 51, 281, 44, 274, 241, 
                             461, 125, 354, 218, 438, 195, 167, 393, 165, 391,
                             3, 248]
        
        # Iris indices (MediaPipe FaceMesh) - actual pupil centers
        self.left_iris_idx = 468
        self.right_iris_idx = 473
        
        # Eye corner landmarks (stable, don't move with expressions)
        # Left eye: inner corner (33), outer corner (133)
        # Right eye: inner corner (362), outer corner (263)
        self.left_eye_inner = 33
        self.left_eye_outer = 133
        self.right_eye_inner = 362
        self.right_eye_outer = 263
        
        # Eye landmarks for openness detection
        # Upper and lower eyelid landmarks
        self.left_eye_top = 159  # Upper eyelid
        self.left_eye_bottom = 145  # Lower eyelid
        self.right_eye_top = 386  # Upper eyelid
        self.right_eye_bottom = 374  # Lower eyelid
        
        # Calibrated eye corner positions (stable reference)
        self.left_eye_corner_ref = None
        self.right_eye_corner_ref = None
        self.eye_corner_distance_ref = None
        
        # Auto-calibrate on first face detection
        self.auto_calibrate = True
        self.calibration_frames = 0
        self.calibration_frames_needed = 10  # Increased to 10 for better calibration accuracy
    
    def calibrate(self, face_landmarks, w, h):
        """Calibrate using eye corners as stable reference (expression-independent)"""
        try:
            # Get eye corner positions (these don't move with expressions)
            left_inner = face_landmarks[self.left_eye_inner]
            left_outer = face_landmarks[self.left_eye_outer]
            right_inner = face_landmarks[self.right_eye_inner]
            right_outer = face_landmarks[self.right_eye_outer]
            
            # Convert to 3D
            left_inner_3d = np.array([left_inner.x * w, left_inner.y * h, left_inner.z * w])
            left_outer_3d = np.array([left_outer.x * w, left_outer.y * h, left_outer.z * w])
            right_inner_3d = np.array([right_inner.x * w, right_inner.y * h, right_inner.z * w])
            right_outer_3d = np.array([right_outer.x * w, right_outer.y * h, right_outer.z * w])
            
            # Eye center is midpoint of corners (stable reference)
            left_eye_center_3d = (left_inner_3d + left_outer_3d) / 2
            right_eye_center_3d = (right_inner_3d + right_outer_3d) / 2
            
            # Store reference eye corner positions (these stay fixed)
            self.left_eye_corner_ref = left_eye_center_3d.copy()
            self.right_eye_corner_ref = right_eye_center_3d.copy()
            
            # Store reference distance between eye corners (for scale normalization)
            eye_corner_distance = np.linalg.norm(left_eye_center_3d - right_eye_center_3d)
            self.eye_corner_distance_ref = eye_corner_distance
            
            # Get iris positions at calibration (neutral expression)
            left_iris = face_landmarks[self.left_iris_idx]
            right_iris = face_landmarks[self.right_iris_idx]
            
            iris_3d_left = np.array([left_iris.x * w, left_iris.y * h, left_iris.z * w])
            iris_3d_right = np.array([right_iris.x * w, right_iris.y * h, right_iris.z * w])
            
            # Store iris position relative to eye center at calibration
            self.left_iris_ref_offset = iris_3d_left - left_eye_center_3d
            self.right_iris_ref_offset = iris_3d_right - right_eye_center_3d
            
            # Also set legacy flags for compatibility
            self.left_sphere_locked = True
            self.right_sphere_locked = True
            
            print(f"✓ Calibration complete: Using eye corners as stable reference (expression-independent)")
            return True
        except Exception as e:
            print(f"Calibration error: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def process(self, face_landmarks, w, h):
        """
        Process face landmarks and return gaze point (normalized 0-1)
        Returns (gaze_point, pupils_located) where gaze_point is (x, y) normalized 0-1
        """
        if not face_landmarks:
            return None, False
        
        try:
            # Auto-calibrate on first detection
            if self.auto_calibrate and not (self.left_sphere_locked and self.right_sphere_locked):
                if self.calibrate(face_landmarks, w, h):
                    self.calibration_frames += 1
                    if self.calibration_frames >= self.calibration_frames_needed:
                        self.auto_calibrate = False
                        print(f"✓ Pupil tracking calibrated automatically ({self.calibration_frames} frames)")
                # During calibration, return None (gaze not ready yet)
                if self.calibration_frames < self.calibration_frames_needed:
                    return None, False
            
            if not (self.left_sphere_locked and self.right_sphere_locked):
                return None, False
            
            # FIRST: Check if eyes are open (pupils must be visible)
            # Use eyelid landmarks to detect eye openness
            left_eye_top = face_landmarks[159]  # Upper eyelid
            left_eye_bottom = face_landmarks[145]  # Lower eyelid
            right_eye_top = face_landmarks[386]  # Upper eyelid
            right_eye_bottom = face_landmarks[374]  # Lower eyelid
            
            # Calculate eye openness (vertical distance between eyelids)
            left_eye_openness = abs(left_eye_top.y - left_eye_bottom.y) * h
            right_eye_openness = abs(right_eye_top.y - right_eye_bottom.y) * h
            
            # Eyes must be open (threshold: at least 12 pixels between eyelids - stricter)
            min_eye_openness = 12.0
            if left_eye_openness < min_eye_openness or right_eye_openness < min_eye_openness:
                # Eyes are closed - don't track gaze
                if not hasattr(self, '_last_eye_closed_debug'):
                    self._last_eye_closed_debug = 0
                if time.time() - self._last_eye_closed_debug > 2.0:
                    print(f"⚠ Eyes closed - not tracking gaze (left={left_eye_openness:.1f}, right={right_eye_openness:.1f})")
                    self._last_eye_closed_debug = time.time()
                return None, False
            
            # Use eye corners as stable reference (expression-independent)
            # Get current eye corner positions (these don't move with expressions)
            left_inner = face_landmarks[self.left_eye_inner]
            left_outer = face_landmarks[self.left_eye_outer]
            right_inner = face_landmarks[self.right_eye_inner]
            right_outer = face_landmarks[self.right_eye_outer]
            
            # Convert to 3D
            left_inner_3d = np.array([left_inner.x * w, left_inner.y * h, left_inner.z * w])
            left_outer_3d = np.array([left_outer.x * w, left_outer.y * h, left_outer.z * w])
            right_inner_3d = np.array([right_inner.x * w, right_inner.y * h, right_inner.z * w])
            right_outer_3d = np.array([right_outer.x * w, right_outer.y * h, right_outer.z * w])
            
            # Current eye centers (midpoint of corners - stable even when smiling)
            left_eye_center_3d = (left_inner_3d + left_outer_3d) / 2
            right_eye_center_3d = (right_inner_3d + right_outer_3d) / 2
            
            # Get current iris positions (pupils - these move when you look around)
            # Only track if eyes are open (checked above)
            left_iris = face_landmarks[self.left_iris_idx]
            right_iris = face_landmarks[self.right_iris_idx]
            
            iris_3d_left = np.array([left_iris.x * w, left_iris.y * h, left_iris.z * w])
            iris_3d_right = np.array([right_iris.x * w, right_iris.y * h, right_iris.z * w])
            
            # Verify iris positions are reasonable (within eye region)
            # If iris is too far from eye center, eyes might be closed or detection is wrong
            left_iris_to_center = np.linalg.norm(iris_3d_left - left_eye_center_3d)
            right_iris_to_center = np.linalg.norm(iris_3d_right - right_eye_center_3d)
            
            # Maximum reasonable distance from eye center (iris shouldn't be too far)
            # Stricter threshold - iris should be very close to eye center
            max_iris_distance = np.linalg.norm(left_eye_center_3d - right_eye_center_3d) * 0.2  # Reduced from 0.3 to 0.2
            if left_iris_to_center > max_iris_distance or right_iris_to_center > max_iris_distance:
                # Iris position seems invalid (eyes might be closed or detection error)
                if not hasattr(self, '_last_iris_invalid_debug'):
                    self._last_iris_invalid_debug = 0
                if time.time() - self._last_iris_invalid_debug > 2.0:
                    print(f"⚠ Invalid iris position - eyes may be closed (left_dist={left_iris_to_center:.1f}, right_dist={right_iris_to_center:.1f}, max={max_iris_distance:.1f})")
                    self._last_iris_invalid_debug = time.time()
                return None, False
            
            # Calculate iris offset from eye center (this changes with gaze, NOT with expressions)
            # Normalize by eye corner distance to account for head distance changes
            current_eye_distance = np.linalg.norm(left_eye_center_3d - right_eye_center_3d)
            scale_factor = self.eye_corner_distance_ref / current_eye_distance if current_eye_distance > 0 and self.eye_corner_distance_ref else 1.0
            
            left_iris_offset = (iris_3d_left - left_eye_center_3d) * scale_factor
            right_iris_offset = (iris_3d_right - right_eye_center_3d) * scale_factor
            
            # Calculate gaze DIRECTLY from iris position change (PURE pupil tracking)
            # This is INDEPENDENT of head movement - only tracks eye movement
            if self.left_iris_ref_offset is not None and self.right_iris_ref_offset is not None:
                # Calculate how much the iris has moved from calibration position
                # This change is PURELY from eye movement, NOT head movement
                left_gaze_change = left_iris_offset - self.left_iris_ref_offset
                right_gaze_change = right_iris_offset - self.right_iris_ref_offset
                
                # Average the two eyes for stability
                avg_gaze_change = (left_gaze_change + right_gaze_change) / 2
                
                # Normalize by eye size to make it scale-independent (distance-independent)
                eye_size = np.linalg.norm(left_eye_center_3d - right_eye_center_3d)
                if eye_size > 0:
                    # Normalize the change by eye size (makes it independent of head distance)
                    # Reduced scale factor from 0.3 to 0.25 for better sensitivity
                    normalized_change = avg_gaze_change / (eye_size * 0.25)  # Scale factor
                    
                    # Map directly to screen coordinates
                    # X: positive = looking right, negative = looking left
                    # Y: positive = looking down, negative = looking up
                    # Sensitivity controls how much eye movement maps to screen movement
                    # Increased sensitivity for better accuracy and responsiveness
                    sensitivity = 5.0  # Increased from 3.0 for better accuracy
                    
                    # Convert to normalized screen coordinates (0-1)
                    # Center is 0.5, 0.5 (where you were looking during calibration)
                    # Reverse X coordinate here (camera is mirrored) - do it once here, not in ui.py
                    screen_x = 0.5 - normalized_change[0] * sensitivity  # Reversed: negative change = right
                    screen_y = 0.5 + normalized_change[1] * sensitivity  # Positive change = down
                    
                    # Clamp to valid range
                    screen_x = max(0.0, min(1.0, screen_x))
                    screen_y = max(0.0, min(1.0, screen_y))
                    
                    # Debug: Print occasionally
                    if not hasattr(self, '_last_iris_debug'):
                        self._last_iris_debug = 0
                    if time.time() - self._last_iris_debug > 3.0:
                        print(f"✓ DEBUG: Pure pupil tracking (no head movement)")
                        print(f"  Iris change: ({normalized_change[0]:.3f}, {normalized_change[1]:.3f})")
                        print(f"  Screen coords: ({screen_x:.3f}, {screen_y:.3f})")
                        self._last_iris_debug = time.time()
                    
                    # Return directly - this is PURE pupil movement, no head pose involved
                    return (screen_x, screen_y), True
                else:
                    return None, False
            else:
                # Fallback if calibration not complete
                return None, False
            
        except Exception as e:
            # Debug: Print error with traceback
            if not hasattr(self, '_last_error'):
                self._last_error = 0
            if time.time() - self._last_error > 3.0:  # Print every 3 seconds
                print(f"Pupil tracking error: {e}")
                import traceback
                traceback.print_exc()
                self._last_error = time.time()
            return None, False

