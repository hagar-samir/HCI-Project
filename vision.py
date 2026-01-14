import cv2
import numpy as np
import os
import math
import time
from collections import deque

# Check MediaPipe installation
try:
    import mediapipe as mp
    # Verify MediaPipe has solutions module
    if not hasattr(mp, 'solutions'):
        raise ImportError("MediaPipe 'solutions' module not found. MediaPipe may be incorrectly installed.")
    MEDIAPIPE_AVAILABLE = True
except ImportError as e:
    MEDIAPIPE_AVAILABLE = False
    print(f"ERROR: MediaPipe not available: {e}")
    print("  Please install MediaPipe: pip install mediapipe")
    mp = None

try:
    from app.pupil_tracking import PupilTracker
    PUPIL_TRACKING_AVAILABLE = True
except ImportError as e:
    PUPIL_TRACKING_AVAILABLE = False
    print(f"Warning: Pupil tracking not available: {e}")

def clamp01(v):
    return max(0.0, min(1.0, float(v)))

class VisionEngine:
    def __init__(self, cam_index=0):
        print("Initializing VisionEngine...")
        
        # Check if MediaPipe is available
        if not MEDIAPIPE_AVAILABLE or mp is None:
            raise ImportError("MediaPipe is not available. Please install it: pip install mediapipe")
        
        # Initialize MediaPipe models first (always available)
        print("  Initializing MediaPipe FaceMesh...")
        try:
            self.face = mp.solutions.face_mesh.FaceMesh(
                refine_landmarks=True,
                max_num_faces=1,
                static_image_mode=False  # Enable tracking mode for better performance
            )
            print("  Initializing MediaPipe Hands...")
            self.hands = mp.solutions.hands.Hands(
                max_num_hands=2,  # Support both hands for finger counting
                min_detection_confidence=0.6,
                min_tracking_confidence=0.6
            )
            print("  MediaPipe models initialized")
        except AttributeError as e:
            raise ImportError(f"MediaPipe 'solutions' module not found. Error: {e}. Please reinstall MediaPipe: pip uninstall mediapipe && pip install mediapipe")
        # Initialize MediaPipe Object Detection using Objectron
        # Note: Objectron model loading can fail, so we'll use edge detection as primary method
        # Edge detection works better for arbitrary objects anyway
        self.object_detector = None
        self.object_detector_available = False
        
        # Try to initialize Objectron, but don't fail if it doesn't work
        # Edge detection is more reliable for arbitrary objects
        try:
            self.object_detector = mp.solutions.objectron.Objectron(
                static_image_mode=False,
                max_num_objects=5,
                min_detection_confidence=0.3,
                min_tracking_confidence=0.3,
                model_name='Cup'
            )
            self.object_detector_available = True
            print("MediaPipe Objectron initialized (optional - edge detection is primary)")
        except Exception as e:
            # Objectron failed to load - this is OK, we'll use edge detection
            self.object_detector = None
            self.object_detector_available = False
            print(f"MediaPipe Objectron model failed to load (this is OK): {e}")
            print("Using edge detection for object detection (works better for arbitrary objects)")
        self.thumbs_frames = 0
        
        # Initialize PupilTracker (MediaPipe-based iris tracking)
        self.pupil_tracker = None
        if PUPIL_TRACKING_AVAILABLE:
            try:
                self.pupil_tracker = PupilTracker()
                print("✓ PupilTracker initialized successfully (MediaPipe iris-based)")
            except Exception as e:
                print(f"Warning: PupilTracker initialization failed: {e}")
                self.pupil_tracker = None
        
        # Try to open camera, if fails try other indices
        print("  Attempting to open camera...")
        self.cap = None
        self.cam_index = cam_index
        self._try_open_camera()
        print("VisionEngine initialization complete")
    
    def _try_open_camera(self):
        """Try to open camera, testing multiple indices if needed"""
        import threading
        import queue
        
        def try_camera_with_timeout(cam_idx, timeout=2.0):
            """Try to open a camera with timeout"""
            result_queue = queue.Queue()
            
            def _try_open():
                try:
                    test_cap = cv2.VideoCapture(cam_idx)
                    if test_cap.isOpened():
                        # Optimize camera settings for smooth, low-latency video
                        test_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimal buffer to reduce lag
                        test_cap.set(cv2.CAP_PROP_FPS, 30)  # Request 30 FPS if supported
                        ret, _ = test_cap.read()
                        if ret:
                            result_queue.put(('success', test_cap, cam_idx))
                        else:
                            test_cap.release()
                            result_queue.put(('failed', None, cam_idx))
                    else:
                        result_queue.put(('failed', None, cam_idx))
                except Exception as e:
                    result_queue.put(('error', None, cam_idx, str(e)))
            
            thread = threading.Thread(target=_try_open, daemon=True)
            thread.start()
            thread.join(timeout=timeout)
            
            if thread.is_alive():
                # Timeout - camera is hanging
                return ('timeout', None, cam_idx)
            
            if not result_queue.empty():
                return result_queue.get()
            else:
                return ('timeout', None, cam_idx)
        
        # Try the specified index first
        if self.cam_index is not None:
            result = try_camera_with_timeout(self.cam_index)
            if result[0] == 'success':
                self.cap = result[1]
                # Optimize camera settings for smooth video
                try:
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimal buffer
                    self.cap.set(cv2.CAP_PROP_FPS, 30)  # Request 30 FPS
                except:
                    pass  # Some cameras don't support these settings
                print(f"✓ Camera opened successfully on index {self.cam_index}")
                return
            elif result[0] == 'timeout':
                print(f"⚠ Camera index {self.cam_index} timed out (may be busy or unavailable)")
        
        # Try other camera indices (0, 1, 2, 3, 4...)
        print(f"Trying other camera indices...")
        indices_to_try = [0, 1, 2, 3, 4] if self.cam_index != 0 else [1, 2, 3, 4, 0]
        
        for idx in indices_to_try:
            if idx == self.cam_index:
                continue  # Skip already tried index
            result = try_camera_with_timeout(idx)
            if result[0] == 'success':
                if self.cap:
                    try:
                        self.cap.release()
                    except:
                        pass
                self.cap = result[1]
                self.cam_index = idx
                # Optimize camera settings for smooth video
                try:
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimal buffer
                    self.cap.set(cv2.CAP_PROP_FPS, 30)  # Request 30 FPS
                except:
                    pass  # Some cameras don't support these settings
                print(f"✓ Camera opened successfully on index {idx}")
                return
            elif result[0] == 'timeout':
                print(f"  Camera {idx} timed out (skipping)")
            elif result[0] == 'error' and len(result) > 3:
                print(f"  Failed to open camera {idx}: {result[3]}")
        
        # If all fail, no camera available
        print("⚠ WARNING: No camera found or all cameras timed out.")
        print("   App will work but face/hand detection will be disabled.")
        print("   TUIO will still work if reacTIVision is running.")
        self.cap = None
    
    def retry_camera(self, cam_index=None):
        """Retry opening camera (useful if camera becomes available later)"""
        if self.cap:
            try:
                self.cap.release()
            except:
                pass
            self.cap = None
        
        if cam_index is not None:
            self.cam_index = cam_index
        
        self._try_open_camera()
        return self.cap is not None

    def read(self):
        if self.cap is None:
            return False, None
        if not self.cap.isOpened():
            # Camera was closed, try to reopen
            self._try_open_camera()
            if self.cap is None or not self.cap.isOpened():
                return False, None
        
        # Clear buffer to get the latest frame (prevents lag from stale frames)
        # Read and discard old frames to get the most recent one
        for _ in range(2):  # Skip up to 2 stale frames
            ret, _ = self.cap.read()
            if not ret:
                break
        
        # Now read the current frame
        ret, frame = self.cap.read()
        if not ret or frame is None:
            # Read failed, try to reopen
            try:
                self.cap.release()
            except:
                pass
            self.cap = None
            self._try_open_camera()
            if self.cap is None or not self.cap.isOpened():
                return False, None
            ret, frame = self.cap.read()
        return ret, frame

    # ---------- FACE ----------
    def face_template(self, lm):
        idx = [33, 263, 1, 61, 291, 199, 10]
        pts = np.array([[lm[i].x, lm[i].y] for i in idx], dtype=np.float32)
        pts -= pts.mean(axis=0)
        pts /= (np.linalg.norm(pts) + 1e-6)
        return pts.flatten()

    def emotion(self, lm):
        """Enhanced emotion detection using multiple facial features"""
        # Mouth width and openness
        mouth_w = abs(lm[61].x - lm[291].x)
        mouth_o = abs(lm[14].y - lm[13].y)
        
        # Eyebrow positions (for sadness/anger)
        left_eyebrow = lm[107].y
        right_eyebrow = lm[336].y
        eye_center = (lm[33].y + lm[263].y) / 2
        
        # Eye openness
        left_eye_h = abs(lm[159].y - lm[145].y)
        right_eye_h = abs(lm[386].y - lm[374].y)
        avg_eye_h = (left_eye_h + right_eye_h) / 2
        
        # Classification
        if mouth_w > 0.09 and mouth_o > 0.02:
            return "Happy"
        elif (left_eyebrow > eye_center + 0.01 or right_eyebrow > eye_center + 0.01) and avg_eye_h < 0.02:
            return "Sad"
        elif mouth_w < 0.06 and mouth_o < 0.01:
            return "Angry"
        elif avg_eye_h < 0.015:
            return "Tired"
        else:
            return "Neutral"

    # ---------- GAZE (EYE-BASED) ----------
    def get_eye_center(self, lm, eye_landmarks):
        """Calculate the center of an eye from its landmarks"""
        x_coords = [lm[i].x for i in eye_landmarks]
        y_coords = [lm[i].y for i in eye_landmarks]
        return np.mean(x_coords), np.mean(y_coords)
    
    def get_iris_center(self, lm, eye_landmarks):
        """Calculate iris/pupil center (inner eye landmarks)"""
        # Use inner eye landmarks for more accurate iris detection
        inner_eye = eye_landmarks[:8]  # Use first 8 landmarks (inner eye)
        x_coords = [lm[i].x for i in inner_eye]
        y_coords = [lm[i].y for i in inner_eye]
        return np.mean(x_coords), np.mean(y_coords)
    
    def cursor(self, lm):
        """Calculate gaze position based on eye tracking (not nose)"""
        if lm is None or len(lm) < 468:
            # Return center if face mesh not available (don't use nose)
            return (0.5, 0.5)
        
        # MediaPipe Face Mesh eye landmarks
        # Left eye landmarks (16 points)
        left_eye_landmarks = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        # Right eye landmarks (16 points)
        right_eye_landmarks = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        
        # Calculate eye centers
        left_eye_center = self.get_eye_center(lm, left_eye_landmarks)
        right_eye_center = self.get_eye_center(lm, right_eye_landmarks)
        
        # Calculate iris centers (more accurate for gaze)
        left_iris = self.get_iris_center(lm, left_eye_landmarks)
        right_iris = self.get_iris_center(lm, right_eye_landmarks)
        
        # Average of both eyes for stable gaze point
        eye_center_x = (left_eye_center[0] + right_eye_center[0]) / 2
        eye_center_y = (left_eye_center[1] + right_eye_center[1]) / 2
        
        # Iris center (where user is actually looking)
        iris_center_x = (left_iris[0] + right_iris[0]) / 2
        iris_center_y = (left_iris[1] + right_iris[1]) / 2
        
        # Calculate gaze offset (iris relative to eye center)
        # This gives us the direction the eyes are looking
        gaze_offset_x = iris_center_x - eye_center_x
        gaze_offset_y = iris_center_y - eye_center_y
        
        # Scale the offset to map to screen coordinates
        # Larger offset = looking further away from center
        scale_factor = 2.0  # Adjust this to control gaze sensitivity
        
        # Calculate final gaze position
        # Start from eye center, add offset scaled by factor
        gaze_x = eye_center_x + (gaze_offset_x * scale_factor)
        gaze_y = eye_center_y + (gaze_offset_y * scale_factor)
        
        # Clamp to valid range
        return clamp01(gaze_x), clamp01(gaze_y)

    # ---------- THUMBS UP ----------
    def thumbs_up(self, hand):
        tip = hand.landmark[4]
        ip  = hand.landmark[3]
        folded = all(
            hand.landmark[i].y > hand.landmark[i-2].y
            for i in [8, 12, 16, 20]
        )
        return tip.y < ip.y and folded
    
    # ---------- THUMBS DOWN ----------
    def thumbs_down(self, hand):
        """Detect thumbs down gesture (thumb extended downward, other fingers folded)"""
        tip = hand.landmark[4]
        ip  = hand.landmark[3]
        folded = all(
            hand.landmark[i].y > hand.landmark[i-2].y
            for i in [8, 12, 16, 20]
        )
        return tip.y > ip.y and folded  # Thumb pointing down
    
    # ---------- HAND OPEN (PALM OPEN) ----------
    def hand_open(self, hand):
        """Detect if hand is open (all fingers extended)"""
        # Check if all fingertips are above their corresponding PIP joints
        # Thumb: tip (4) above IP (3)
        # Other fingers: tip above PIP (tip index - 2)
        thumb_open = hand.landmark[4].y < hand.landmark[3].y
        
        # Index, Middle, Ring, Pinky
        fingers_open = all(
            hand.landmark[i].y < hand.landmark[i-2].y
            for i in [8, 12, 16, 20]  # Tips of index, middle, ring, pinky
        )
        
        return thumb_open and fingers_open
    
    def pointing(self, hand):
        """Detect pointing gesture (index finger extended, others folded)"""
        # Index finger extended: tip (8) above PIP (6)
        index_extended = hand.landmark[8].y < hand.landmark[6].y
        
        # Other fingers folded: tips below PIPs
        middle_folded = hand.landmark[12].y > hand.landmark[10].y
        ring_folded = hand.landmark[16].y > hand.landmark[14].y
        pinky_folded = hand.landmark[20].y > hand.landmark[18].y
        thumb_folded = hand.landmark[4].y > hand.landmark[3].y
        
        return index_extended and middle_folded and ring_folded and pinky_folded and thumb_folded
    
    def get_index_tip_position(self, hand):
        """Get the position of the index finger tip (for pointing)"""
        if hand:
            return (hand.landmark[8].x, hand.landmark[8].y)
        return None
    
    def count_fingers(self, hand):
        """Count how many fingers are raised on a hand (0-5) - EXCLUDING thumb for accuracy"""
        if not hand:
            return 0
        
        # Thumb detection is unreliable, so we EXCLUDE it from count
        # Only count the 4 fingers (index, middle, ring, pinky)
        # This prevents the +1 error (thumb being counted when it shouldn't)
        
        # Other fingers: tip above PIP joint means extended
        index_up = hand.landmark[8].y < hand.landmark[6].y
        middle_up = hand.landmark[12].y < hand.landmark[10].y
        ring_up = hand.landmark[16].y < hand.landmark[14].y
        pinky_up = hand.landmark[20].y < hand.landmark[18].y
        
        # Count only the 4 fingers (not thumb) - this gives 0-4 per hand
        count = sum([index_up, middle_up, ring_up, pinky_up])
        return count

    # ---------- PROCESS ----------
    def process(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        out = {
            "frame": frame,
            "face_vec": None,
            "emotion": "Unknown",
            "cursor": (0.5, 0.5),
            "thumbs_confirmed": False,
            "gaze_point": None,  # (x, y) normalized 0-1 screen coordinates
            "gaze_horizontal_ratio": None,  # 0.0 (right) to 1.0 (left)
            "gaze_vertical_ratio": None,  # 0.0 (top) to 1.0 (bottom)
            "pupils_located": False
        }

        fr = self.face.process(rgb)
        # Debug: Print face detection status occasionally
        if not hasattr(self, '_last_face_debug'):
            self._last_face_debug = 0
        if time.time() - self._last_face_debug > 3.0:  # Print every 3 seconds
            if fr.multi_face_landmarks:
                print(f"DEBUG Face Detection: Face detected! ({len(fr.multi_face_landmarks)} face(s))")
            else:
                print("DEBUG Face Detection: No face detected - check lighting and face visibility")
            self._last_face_debug = time.time()
        
        if fr.multi_face_landmarks:
            lm = fr.multi_face_landmarks[0].landmark
            out["face_vec"] = self.face_template(lm)
            out["emotion"] = self.emotion(lm)
            # NOTE: cursor is NOT used for gaze tracking - only pupil_tracker is used
            # out["cursor"] = self.cursor(lm)  # Disabled - we use pupil_tracker instead
            out["cursor"] = (0.5, 0.5)  # Placeholder, not used
            
            # Also store eye landmarks for visualization
            left_eye_landmarks = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
            right_eye_landmarks = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
            
            # Calculate eye centers for visualization
            left_eye_center = self.get_eye_center(lm, left_eye_landmarks)
            right_eye_center = self.get_eye_center(lm, right_eye_landmarks)
            out["left_eye_center"] = left_eye_center
            out["right_eye_center"] = right_eye_center
            
            # Calculate iris centers
            left_iris = self.get_iris_center(lm, left_eye_landmarks)
            right_iris = self.get_iris_center(lm, right_eye_landmarks)
            out["left_iris"] = left_iris
            out["right_iris"] = right_iris
        else:
            # No face detected in this frame - ensure face_vec is cleared
            out["face_vec"] = None

        # Primary method: Use edge detection (works for any object)
        # MediaPipe Objectron is optional and only used if available
        objects_detected = []
        
        # Try MediaPipe Objectron first (if available and working)
        if self.object_detector_available and self.object_detector:
            try:
                or_result = self.object_detector.process(rgb)
                if or_result and hasattr(or_result, 'detected_objects'):
                    if or_result.detected_objects:
                        for obj in or_result.detected_objects:
                            # Get bounding box from 3D landmarks projected to 2D
                            if hasattr(obj, 'landmarks_2d') and obj.landmarks_2d:
                                # Calculate bounding box from landmarks
                                x_coords = [lm.x for lm in obj.landmarks_2d.landmark]
                                y_coords = [lm.y for lm in obj.landmarks_2d.landmark]
                                if x_coords and y_coords:
                                    min_x, max_x = min(x_coords), max(x_coords)
                                    min_y, max_y = min(y_coords), max(y_coords)
                                    confidence = getattr(obj, 'score', 0.5) if hasattr(obj, 'score') else 0.5
                                    objects_detected.append({
                                        'bbox': (min_x, min_y, max_x, max_y),
                                        'confidence': confidence
                                    })
                                    print(f"MediaPipe Objectron: Detected object with confidence {confidence:.2f}")
            except Exception:
                # Objectron error - silently fall back to edge detection (this is expected)
                pass
        
        # Primary method: Use improved edge detection (works for any object)
        # This is more reliable than Objectron for arbitrary objects
        # Always check edges (don't skip if Objectron found something, as edge detection is more reliable)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Use adaptive thresholding for better edge detection
        # Blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 30, 100)  # Lower thresholds for more edges
        
        edge_count = cv2.countNonZero(edges)
        h, w = gray.shape
        total_pixels = h * w
        
        # Very low threshold: 0.3% of pixels should be edges (very sensitive)
        # For 640x360 = 230,400 pixels, threshold is ~691 edges
        min_edges = total_pixels * 0.003
        
        if edge_count > min_edges:
            # Object likely present based on edges
            # Calculate confidence based on edge density
            edge_density = edge_count / total_pixels
            confidence = min(edge_density * 50, 1.0)  # Scale to 0-1
            
            # Always use edge detection result (more reliable than Objectron for arbitrary objects)
            objects_detected = [{
                'bbox': (0.2, 0.2, 0.8, 0.8),  # Approximate center region
                'confidence': confidence
            }]
            print(f"Edge detection: Detected object (edges: {edge_count}/{total_pixels}, density: {edge_density:.4f}, confidence: {confidence:.2f})")
        else:
            # No object detected - clear the list
            objects_detected = []
        
        out["objects_detected"] = objects_detected
        # Debug: print what we're returning
        if objects_detected:
            print(f"Vision: Returning objects_detected with {len(objects_detected)} object(s)")

        # Pupil-based gaze tracking using MediaPipe FaceMesh iris detection
        # This tracks actual eye movement (pupils), not head movement
        if self.pupil_tracker is not None and fr.multi_face_landmarks:
            try:
                lm = fr.multi_face_landmarks[0].landmark
                h, w = frame.shape[:2]
                gaze_point, pupils_located = self.pupil_tracker.process(lm, w, h)
                
                # Debug: Print status occasionally
                if not hasattr(self, '_last_pupil_status'):
                    self._last_pupil_status = 0
                if time.time() - self._last_pupil_status > 2.0:  # Print every 2 seconds
                    print(f"DEBUG Vision: pupils_located={pupils_located}, gaze_point={gaze_point}, "
                          f"calibrated={self.pupil_tracker.left_sphere_locked and self.pupil_tracker.right_sphere_locked}, "
                          f"calibration_frames={self.pupil_tracker.calibration_frames}")
                    self._last_pupil_status = time.time()
                
                if pupils_located and gaze_point:
                    out["pupils_located"] = True
                    out["gaze_point"] = gaze_point  # Already normalized 0-1
                else:
                    out["pupils_located"] = False
                    out["gaze_point"] = None
            except Exception as e:
                # Pupil tracking failed for this frame - silently continue
                out["pupils_located"] = False
                out["gaze_point"] = None
                # Debug: Print error occasionally
                if not hasattr(self, '_last_pupil_error'):
                    self._last_pupil_error = 0
                if time.time() - self._last_pupil_error > 2.0:  # Print every 2 seconds
                    print(f"DEBUG PupilTracker error: {e}")
                    import traceback
                    traceback.print_exc()
                    self._last_pupil_error = time.time()
                pass
        else:
            # Debug: Print why pupil tracker isn't running
            if not hasattr(self, '_last_pupil_skip'):
                self._last_pupil_skip = 0
            if time.time() - self._last_pupil_skip > 3.0:  # Print every 3 seconds
                if self.pupil_tracker is None:
                    print("DEBUG Vision: pupil_tracker is None - not initialized")
                elif not fr.multi_face_landmarks:
                    print("DEBUG Vision: No face detected - cannot track pupils")
                self._last_pupil_skip = time.time()

        hr = self.hands.process(rgb)
        hand_pos = None
        hand_landmarks = None
        hand_open_detected = False
        pointing_detected = False
        index_tip_pos = None
        finger_count = 0  # Total fingers raised across both hands
        all_hand_landmarks = []  # Store landmarks for both hands
        
        if hr.multi_hand_landmarks:
            # Process all detected hands (up to 2)
            for hand in hr.multi_hand_landmarks:
                # Get wrist position (landmark 0) for trajectory tracking (use first hand)
                if hand_pos is None:
                    hand_pos = (hand.landmark[0].x, hand.landmark[0].y)
                    hand_landmarks = hand.landmark
                
                all_hand_landmarks.append(hand.landmark)
                
                # Count fingers on this hand
                finger_count += self.count_fingers(hand)
                
                # Check gestures on first hand only (for compatibility)
                if len(hr.multi_hand_landmarks) == 1 or hand == hr.multi_hand_landmarks[0]:
                    if self.thumbs_up(hand):
                        self.thumbs_frames += 1
                    else:
                        self.thumbs_frames = 0
                    
                    # Check for open hand
                    hand_open_detected = self.hand_open(hand)
                    
                    # Check for pointing gesture
                    pointing_detected = self.pointing(hand)
                    if pointing_detected:
                        index_tip_pos = self.get_index_tip_position(hand)
        
        # Detect thumbs down and hand closed (for cart controls)
        thumbs_down_detected = False
        hand_closed_detected = False
        if hr.multi_hand_landmarks:
            first_hand = hr.multi_hand_landmarks[0]
            thumbs_down_detected = self.thumbs_down(first_hand)
            # Hand closed = not open (all fingers folded)
            hand_closed_detected = not hand_open_detected and not pointing_detected

        out["thumbs_confirmed"] = self.thumbs_frames >= 6
        out["hand_pos"] = hand_pos  # For skeleton trajectory tracking
        out["hand_landmarks"] = hand_landmarks  # For skeleton visualization (first hand)
        out["all_hand_landmarks"] = all_hand_landmarks  # All hands for visualization
        out["hand_open"] = hand_open_detected  # For stopping menu spin
        out["pointing"] = pointing_detected  # For CRUD selection
        out["index_tip_pos"] = index_tip_pos  # Position of index finger tip when pointing
        out["thumbs_down"] = thumbs_down_detected  # For cart deletion
        out["hand_closed"] = hand_closed_detected  # For cart update
        
        # For open hand gesture, use palm center (wrist) when hand is open
        hand_center_pos = None
        if hand_open_detected and hand_pos:
            # Use palm center (wrist position) when hand is open - this is easier!
            hand_center_pos = hand_pos
        elif hr.multi_hand_landmarks and len(hr.multi_hand_landmarks) > 0:
            # Fallback: use middle finger tip if hand not fully open
            middle_tip = hr.multi_hand_landmarks[0].landmark[12]  # Middle finger tip
            hand_center_pos = (middle_tip.x, middle_tip.y)
        out["hand_center_pos"] = hand_center_pos  # Position for open hand gesture
        out["finger_count"] = finger_count  # Total fingers raised (0-10 for both hands)
        return out

    def release(self):
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
