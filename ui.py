import os, time, math
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import numpy as np
import cv2

from app.config import (
    ASSETS_DIR,
    DATA_DIR,
    FPS_TARGET,
    MENU_ROTATE_DEG_PER_SEC,
    CART_HIT_COOLDOWN_MS,
    THUMBS_COOLDOWN_MS,
    TUIO_LISTEN_IP,
    TUIO_LISTEN_PORT,
    FACE_MATCH_THRESHOLD,
    CAMERA_INDEX,
)
from app.db import DB
from app.tuio_client import TuioState, TuioClient
from app.vision import VisionEngine
from app.reports import log_gaze, heatmap, most_liked_item, write_evaluation_results
from app.trajectory import TrajectoryClassifier
from app.context_awareness import ContextAwarenessService
from app.admin_gui import AdminGUI
from app.gaze_keyboard import GazeKeyboard
from app.hand_pointer import HandPointer


def vec_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


class SupermarketApp:
    def __init__(self):
        # DO NOT configure styles here - root window doesn't exist yet!
        # This was causing the "tk" popup because ttk.Style() creates a default root window
        # Styles will be configured after root window is created
        
        # -------- DB / products --------
        self.db = DB()
        self.products = self.db.products()
        self.fid_to_product = {p["fiducial_id"]: p for p in self.products}
        self.sku_to_product = {p["sku"]: p for p in self.products}

        # -------- TUIO --------
        self.tuio_state = TuioState()
        self.tuio = TuioClient(TUIO_LISTEN_IP, TUIO_LISTEN_PORT, self.tuio_state, debug=False)
        try:
            self.tuio.start()
            print(f"TUIO client started on {TUIO_LISTEN_IP}:{TUIO_LISTEN_PORT}")
            print("Waiting for TUIO messages from reacTIVision...")
        except Exception as e:
            print(f"Warning: TUIO client failed to start: {e}")
            print("The application will continue but TUIO features may not work.")

        # -------- Vision (MediaPipe) --------
        # IMPORTANT: Use a DIFFERENT camera than reacTIVision!
        # Set CAMERA_INDEX in config.py to match your camera setup
        # Run 'python test_cameras.py' to find available cameras
        print("Creating VisionEngine...")
        try:
            self.vision = VisionEngine(cam_index=CAMERA_INDEX)
            self.camera_available = self.vision.cap is not None
            print("VisionEngine created successfully")
        except Exception as e:
            print(f"ERROR: VisionEngine initialization failed: {e}")
            import traceback
            traceback.print_exc()
            # Create a minimal vision engine that won't crash
            self.vision = None
            self.camera_available = False
        
        if   self.camera_available:
            print(f"✓ Application camera: Index {self.vision.cam_index}")
            print("  Make sure reacTIVision uses a DIFFERENT camera!")
        else:
            print("⚠ No camera found for application!")
            print("  Run 'python test_cameras.py' to check available cameras")
            print("  See CAMERA_SETUP_GUIDE.md for solutions")

        # -------- Trajectory Classification --------
        self.trajectory_classifier = TrajectoryClassifier()

        # -------- Context Awareness --------
        self.context_service = ContextAwarenessService(self.db)

        # -------- Session --------
        self.username = None
        self.authenticated = False
        self.live_face_vec = None
        
        # -------- Gaze Smoothing --------
        from collections import deque
        self.gaze_history = deque(maxlen=8)  # Smooth gaze position for red dot
        
        # -------- Hand Pointer System --------
        # Visual cursor drawn directly on main shopping canvas
        self.hand_pointer_id = None  # Canvas object id for red cursor
        self.hand_pointer = None  # Legacy field (no longer used for drawing)
        self.last_face_detection_time = None  # Track face detection for auto-logout
        self.face_not_detected_timeout = 5.0  # Logout after 5 seconds without face

        # -------- Interaction state --------
        self.menu_angle = 0.0
        self.selected_sku = None
        self.last_cart_hit_ms = {}      # session_id -> ms
        self.last_thumbs_ms = 0.0
        self.current_emotion = "Unknown"
        
        # Item bonding state
        self.bonded_item = None  # {"sku": str, "hand_x": float, "hand_y": float, "source": "tuio" or "camera"}
        self.show_menu = True
        self.last_drop_time = 0  # Prevent multiple drop triggers
        self.checkout_triggered = False  # Prevent checkout loop
        self.last_checkout_time = 0
        
        # Product detection by camera (template matching)
        self.product_templates = {}  # Cache product images for template matching
        self.last_product_detection_time = 0
        self.detected_product_sku = None  # Currently detected product from camera
        
        # Menu / indicator control
        self.menu_spinning = False  # no longer spins the items, kept for compatibility
        self.tuio_object_detected = False  # Track if TUIO object is present
        self.indicator_angle = 0.0  # angle (radians) of the green circle on the wheel
        self.indicator_sku = None  # SKU currently under the green circle
        self.checkout_window_open = False  # Track if checkout popup is open
        
        # Cart gesture control state
        self.cart_mode_active = False  # True when in cart mode (activated by 2-second thumbs up)
        self.cart_mode_hold_start = None  # Time when thumbs up started for cart mode activation
        self.cart_selection_mode = False  # True when thumbs up detected (selection mode)
        self.selected_cart_item_index = None  # Index (1-5) of selected cart item
        self.cart_update_mode = False  # True when closed hand detected (update mode)
        self.last_cart_gesture_time = 0  # Cooldown for cart gestures
        self.cart_quantity_detection_active = False  # True when waiting for quantity input
        self.cart_quantity_window = None  # Quantity update window
        self.cart_quantity_label = None  # Quantity label in window
        self.cart_quantity_progress_label = None  # Progress label in window
        self.cart_quantity_cart_id = None  # Cart ID being updated
        self.cart_quantity_detected = 0  # Detected quantity
        self.cart_quantity_hold_start = None  # Hold start time
        self.cart_selection_window = None  # Popup window for item selection
        
        # Sign-in user selection state
        self.signin_user_selection_mode = False  # True when multiple users match
        self.signin_matched_users = []  # List of users with matching faces
        self.signin_selection_window = None  # User selection panel
        self.signin_selection_hold_start = None  # Time when finger count started being held
        self.signin_selection_detected_finger = None  # Currently detected finger count
        self.cart_selection_hold_start = None  # Time when finger count started being held
        self.cart_selection_detected_finger = None  # Currently detected finger count
        self.cart_action_mode = False  # True after item selected, waiting for action (delete/edit)
        self.cart_action_hold_start = None  # Time when action gesture started being held
        self.cart_action_window = None  # Popup window for action selection (delete/edit)

        # -------- UI --------
        self.root = tk.Tk()
        self.root.title("TUIO Smart Supermarket")
        # Set window to maximized/fullscreen
        self.root.state('zoomed')  # Windows maximized
        # For Linux/Mac, use: self.root.attributes('-zoomed', True)
        # For true fullscreen: self.root.attributes('-fullscreen', True)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        # NOW configure Admin styles AFTER root window exists (prevents "tk" popup)
        try:
            style = ttk.Style()
            # Configure Admin styles globally to prevent "Layout not found" errors
            style.configure("Admin.TFrame", background="#F5F5F5")
            style.configure("Admin.TLabelFrame", background="#F5F5F5", foreground="#333")
            style.configure("Admin.TLabel", background="#F5F5F5", foreground="#333")
            style.configure("Admin.TNotebook", background="#F5F5F5")
            style.configure("Admin.TNotebook.Tab", background="#E0E0E0", padding=[40, 15], foreground="#333", font=("Arial", 12, "bold"))
            style.map("Admin.TNotebook.Tab", background=[("selected", "#F5F5F5")])
            style.configure("Admin.TButton", background="#4CAF50", foreground="white")
        except Exception as e:
            print(f"Warning: Could not configure Admin styles: {e}")

        # Create hand mouse system (hand acts as mouse cursor with click simulation)
        from app.hand_mouse import HandMouse
        self.hand_mouse = HandMouse(self.root)
        self.hand_mouse.create_overlay()
        
        self._load_images()
        self._build_login()

    # =========================
    # Assets
    # =========================
    def _load_images(self):
        self.img_cache = {}
        self.product_templates = {}  # For camera-based product detection
        for p in self.products:
            path = os.path.join(ASSETS_DIR, p["image"])
            # Load for display
            img = Image.open(path).convert("RGBA").resize((90, 90))
            self.img_cache[p["sku"]] = ImageTk.PhotoImage(image=img, master=self.root)
            
            # Load template for product detection (grayscale, smaller)
            template = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if   template is not None:
                # Resize template to reasonable size for matching
                h, w = template.shape
                max_dim = 200
                if   h > max_dim or w > max_dim:
                    scale = max_dim / max(h, w)
                    new_h, new_w = int(h * scale), int(w * scale)
                    template = cv2.resize(template, (new_w, new_h))
                self.product_templates[p["sku"]] = template

    # =========================
    # Screen helpers
    # =========================
    def _clear_root(self):
        # Stop all loops by setting flags that loops check
        if hasattr(self, 'signin_user_type'):
            self.signin_user_type = None
        if hasattr(self, 'login_loop_active'):
            self.login_loop_active = False
        # NOTE: authenticated flag should be set BEFORE calling _clear_root for admin
        # Don't reset it here if it's already True (admin login)
        if hasattr(self, 'authenticated') and not self.authenticated:
            self.authenticated = False  # Only reset if not already authenticated
        # Clear TUIO detection flags to prevent green circle from showing
        if hasattr(self, 'tuio_object_detected'):
            self.tuio_object_detected = False
        if hasattr(self, 'camera_indicator_sku'):
            self.camera_indicator_sku = None
        if hasattr(self, 'indicator_sku'):
            self.indicator_sku = None
        
        # Destroy all widgets
        for w in self.root.winfo_children():
            w.destroy()

    # =========================
    # LOGIN SCREEN (Main Menu)
    # =========================
    def _build_login(self):
        self._clear_root()

        # Initialize camera when building login screen (after logout or first run)
        print("Initializing camera for login screen...")
        if self.vision.cap is None or not self.vision.cap.isOpened():
            success = self.vision.retry_camera()
            if success:
                self.camera_available = True
                print(f"✓ Camera opened on index {self.vision.cam_index}")
            else:
                self.camera_available = False
                print("⚠ Camera not available")
        else:
            # Camera already open, verify it works
            test_ok, test_frame = self.vision.read()
            if test_ok and test_frame is not None:
                self.camera_available = True
            else:
                self.camera_available = False

        # Modern vintage background - warm cream
        self.root.configure(bg="#F5F1E8")
        
        # Main frame
        main_frame = tk.Frame(self.root, bg="#F5F1E8")
        main_frame.pack(fill="both", expand=True)
        
        # Header - vintage teal
        header_frame = tk.Frame(main_frame, bg="#4A7C7E", height=100)
        header_frame.pack(fill="x")
        header_frame.pack_propagate(False)
        
        tk.Label(header_frame, text="🛒 Smart Supermarket", 
                font=("Arial", 28, "bold"), bg="#4A7C7E", fg="#FFFFFF").pack(pady=25)
        
        # Content frame
        frm = tk.Frame(main_frame, bg="#F5F1E8", padx=40, pady=40)
        frm.pack(fill="both", expand=True)
        
        # Welcome text - dark brown for clarity
        tk.Label(frm, text="Welcome!", font=("Arial", 20, "bold"), 
                bg="#F5F1E8", fg="#3D2F1F").pack(pady=(0, 10))
        tk.Label(frm, text="Choose an option to continue", font=("Arial", 12), 
                bg="#F5F1E8", fg="#5C4A3A").pack(pady=(0, 30))

        btn_frame = tk.Frame(frm, bg="#F5F1E8")
        btn_frame.pack(pady=20)

        if   self.camera_available:
            signup_btn = tk.Button(btn_frame, text="📝 Sign Up", command=self._build_signup, 
                                 width=25, height=2, font=("Arial", 11, "bold"),
                                 bg="#6B8E6B", fg="#FFFFFF", activebackground="#5A7A5A",
                                 relief="raised", cursor="hand2", bd=4)
            signup_btn.pack(pady=10)
            
            signin_admin_btn = tk.Button(btn_frame, text="👤 Sign In as Admin", 
                                        command=lambda: self._build_signin("admin"), 
                                        width=25, height=2, font=("Arial", 11, "bold"),
                                        bg="#8B6F47", fg="#FFFFFF", activebackground="#7A5F37",
                                        relief="raised", cursor="hand2", bd=4)
            signin_admin_btn.pack(pady=10)
            
            signin_btn = tk.Button(btn_frame, text="🔐 Sign In", 
                                 command=lambda: self._build_signin("customer"), 
                                 width=25, height=2, font=("Arial", 11, "bold"),
                                 bg="#4A7C7E", fg="#FFFFFF", activebackground="#3A6C6E",
                                 relief="raised", cursor="hand2", bd=4)
            signin_btn.pack(pady=10)
            
            # Register buttons with hand pointer system
            if self.hand_pointer:
                self.hand_pointer.register_widget(signup_btn)
                self.hand_pointer.register_widget(signin_admin_btn)
                self.hand_pointer.register_widget(signin_btn)
        else:
            # Camera not available - show retry button
            retry_btn = tk.Button(btn_frame, text="🔄 Retry Camera", command=self.retry_camera_detection,
                                width=25, height=2, font=("Arial", 11, "bold"),
                                bg="#8B5A5A", fg="#FFFFFF", activebackground="#7A4A4A",
                                relief="raised", cursor="hand2", bd=4)
            retry_btn.pack(pady=10)
            test_btn = tk.Button(btn_frame, text="⚙️ Continue Without Camera (Test Mode)", 
                               command=lambda: self._build_signin("customer"),
                               width=35, height=2, font=("Arial", 11, "bold"),
                               bg="#6B6B6B", fg="#FFFFFF", activebackground="#5A5A5A",
                               relief="raised", cursor="hand2", bd=4)
            test_btn.pack(pady=10)
            
            # Register buttons with hand pointer system
            if self.hand_pointer:
                self.hand_pointer.register_widget(retry_btn)
                self.hand_pointer.register_widget(test_btn)
        
        # Footer with status - dark text for clarity
        tk.Label(frm, text="Camera status: " + ("✓ Ready" if self.camera_available else "⚠ Not available"),
                foreground="#5C4A3A", font=("Arial", 9, "bold"), bg="#F5F1E8").pack(pady=8)
        
        # Create canvas for pointer drawing AFTER all widgets are packed
        # Draw directly on root window using a canvas (like customer UI draws on main canvas)
        # Create canvas as child of root, place it behind everything
        self.login_canvas = tk.Canvas(self.root, bg="#F5F1E8", highlightthickness=0)
        self.login_canvas.place(x=0, y=0, relwidth=1, relheight=1)
        # Make canvas non-interactive so clicks pass through to buttons
        self.login_canvas.bind("<Button-1>", lambda e: None)
        self.login_canvas.bind("<Button-2>", lambda e: None)
        self.login_canvas.bind("<Button-3>", lambda e: None)
        # Try to lower canvas widget (use root's lower method)
        try:
            # In Tkinter, we can't directly lower a widget, but we can ensure main_frame is on top
            main_frame.lift()
        except:
            pass
        
        # Start login loop for pointer drawing
        self.login_loop_active = True
        self.root.after(200, self._login_loop)  # Start after canvas is created
    
    def _login_loop(self):
        """Login screen loop for pointer drawing"""
        if not self.login_loop_active:
            return
        
        # Check if we're still on login screen (not authenticated, no signin_user_type)
        if hasattr(self, 'authenticated') and self.authenticated:
            self.login_loop_active = False
            return
        if hasattr(self, 'signin_user_type') and self.signin_user_type is not None:
            self.login_loop_active = False
            return
        
        # Draw pointer directly on root window (same approach as customer UI)
        # Check if we can draw on root
        try:
            if not hasattr(self, 'root') or not self.root.winfo_exists():
                self.login_loop_active = False
                return
        except:
            self.login_loop_active = False
            return
        
        # Read camera and draw pointer
        if self.camera_available and self.vision.cap is not None:
            ok, frame = self.vision.read()
            if ok and frame is not None:
                try:
                    v = self.vision.process(frame)
                    # Use hand mouse system (hand acts as mouse cursor with click simulation)
                    if v.get("hand_landmarks") and len(v.get("hand_landmarks")) >= 9:
                        index_tip = v["hand_landmarks"][8]
                        if hasattr(self, 'hand_mouse') and self.hand_mouse:
                            self.hand_mouse.update_hand_position(index_tip.x, index_tip.y)
                    else:
                        # No hand detected - clear pointer
                        if hasattr(self, 'hand_mouse') and self.hand_mouse:
                            self.hand_mouse.clear_pointer()
                except Exception as e:
                    print(f"Error in login loop pointer drawing: {e}")
        
        # Schedule next update
        self.root.after(80, self._login_loop)
    
    # =========================
    # SIGN UP SCREEN
    # =========================
    def _build_signup(self):
        # Ensure root window exists before proceeding
        try:
            if not hasattr(self, 'root') or not self.root.winfo_exists():
                print("ERROR: Root window does not exist, cannot build signup")
                return
        except Exception as e:
            print(f"ERROR: Cannot access root window: {e}")
            return
        
        self._clear_root()
        
        # Ensure root window still exists after clearing
        try:
            if not self.root.winfo_exists():
                print("ERROR: Root window destroyed after clear, cannot build signup")
                return
        except Exception as e:
            print(f"ERROR: Root window invalid after clear: {e}")
            return
        
        # Force camera initialization when entering signup
        print("Initializing camera for signup...")
        if   self.vision.cap is None or not self.vision.cap.isOpened():
            success = self.vision.retry_camera()
            if   success:
                self.camera_available = True
                print(f"✓ Camera opened on index {self.vision.cam_index}")
            else:
                self.camera_available = False
                print("⚠ Camera not available")
        
        self.signup_gender = None
        self.signup_username = ""
        self.signup_is_admin = False

        # Modern vintage background - warm cream
        self.root.configure(bg="#F5F1E8")
        
        # Main frame
        main_frame = tk.Frame(self.root, bg="#F5F1E8")
        main_frame.pack(fill="both", expand=True)
        
        # Header - vintage green
        header_frame = tk.Frame(main_frame, bg="#6B8E6B", height=80)
        header_frame.pack(fill="x")
        header_frame.pack_propagate(False)
        
        tk.Label(header_frame, text="📝 Sign Up", font=("Arial", 28, "bold"), 
                bg="#6B8E6B", fg="#FFFFFF").pack(pady=20)
        
        # Content frame with scrollbar
        # Create canvas and scrollbar for scrolling
        canvas_frame = tk.Frame(main_frame, bg="#F5F1E8")
        canvas_frame.pack(fill="both", expand=True, padx=40, pady=30)
        
        canvas = tk.Canvas(canvas_frame, bg="#FAF8F3", highlightthickness=0)
        # Store reference to signup canvas for pointer drawing (like customer UI self.canvas)
        self.signup_canvas = canvas
        scrollbar = tk.Scrollbar(canvas_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg="#FAF8F3", padx=30, pady=30)
        
        def configure_scroll_region(event):
            canvas.configure(scrollregion=canvas.bbox("all"))
        
        scrollable_frame.bind("<Configure>", configure_scroll_region)
        
        canvas_window = canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        
        def configure_canvas_window(event):
            canvas_width = event.width
            canvas.itemconfig(canvas_window, width=canvas_width)
        
        canvas.bind("<Configure>", configure_canvas_window)
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Create full-screen canvas for pointer drawing (like customer UI self.canvas)
        # This will be behind all widgets but pointer will be visible
        self.signup_pointer_canvas = tk.Canvas(self.root, bg="#F5F1E8", highlightthickness=0)
        self.signup_pointer_canvas.place(x=0, y=0, relwidth=1, relheight=1)
        self.signup_pointer_canvas.bind("<Button-1>", lambda e: None)
        self.signup_pointer_canvas.bind("<Button-2>", lambda e: None)
        self.signup_pointer_canvas.bind("<Button-3>", lambda e: None)
        # Ensure main_frame is on top
        try:
            main_frame.lift()
        except:
            pass
        
        # Bind mousewheel to canvas
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        # Use scrollable_frame as frm
        frm = scrollable_frame

        # Username input with hand gesture keyboard
        username_frame = tk.Frame(frm, bg="#FAF8F3")
        username_frame.pack(pady=10)
        
        tk.Label(username_frame, text="Username (use gaze tracking):", font=("Arial", 12, "bold"), 
                bg="#FAF8F3", fg="#3D2F1F").pack(anchor="w")
        
        # Input field - clickable to open keyboard
        input_frame = tk.Frame(username_frame, bg="#FAF8F3")
        input_frame.pack(fill="x", pady=5)
        
        # Create StringVar with root as master to prevent "no default root window" error
        self.user_var = tk.StringVar(self.root)
        self.username_entry = tk.Entry(input_frame, textvariable=self.user_var, width=30, 
                                      font=("Arial", 12), bd=2, relief="sunken", bg="#FFFFFF", fg="#2C2C2C")
        self.username_entry.pack(side="left", padx=(0, 10))
        
        # Gaze keyboard button - vintage teal
        hand_kb_btn = tk.Button(input_frame, text="👁️ Gaze Keyboard", 
                               command=self._open_hand_keyboard_signup,
                               bg="#4A7C7E", fg="#FFFFFF", font=("Arial", 10, "bold"),
                               activebackground="#3A6C6E", relief="raised", cursor="hand2", bd=3)
        hand_kb_btn.pack(side="left")
        
        # Make entry clickable to open keyboard
        self.username_entry.bind("<Button-1>", lambda e: self._open_hand_keyboard_signup())
        self.username_entry.bind("<FocusIn>", lambda e: self._open_hand_keyboard_signup())
        
        # Instructions - dark text for clarity
        inst_label = tk.Label(username_frame, 
                             text="Click on the input field or button to open gaze keyboard. Look at a letter with your eyes and hold your gaze for 2 seconds to type it. Thumbs up when done.",
                             font=("Arial", 9), bg="#FAF8F3", fg="#5C4A3A", 
                             wraplength=450, justify="left")
        inst_label.pack(anchor="w", pady=(8, 0))
        
        # State for hand keyboard
        self.hand_keyboard_active = False
        self.hand_keyboard = None

        # Role selection (Admin/Customer) - vintage style
        role_frame = tk.LabelFrame(frm, text="Select Role", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 11, "bold"))
        role_frame.pack(pady=15, fill="x", padx=20)
        
        self.role_var = tk.StringVar(self.root, value="customer")
        admin_exists = self.db.has_admin()
        
        if   admin_exists:
            tk.Label(role_frame, text="Admin already exists. Only customer registration available.", 
                     fg="#8B6F47", font=("Arial", 9, "bold"), bg="#FAF8F3").pack(anchor="w", pady=5, padx=10)
            self.role_var.set("customer")
            ttk.Radiobutton(role_frame, text="Customer", variable=self.role_var, value="customer",
                           command=lambda: setattr(self, 'signup_is_admin', False)).pack(anchor="w", pady=5, padx=10)
        else:
            ttk.Radiobutton(role_frame, text="Admin", variable=self.role_var, value="admin",
                           command=lambda: setattr(self, 'signup_is_admin', True)).pack(anchor="w", pady=5, padx=10)
            ttk.Radiobutton(role_frame, text="Customer", variable=self.role_var, value="customer",
                           command=lambda: setattr(self, 'signup_is_admin', False)).pack(anchor="w", pady=5, padx=10)

        # Gender selection - vintage style
        gender_frame = tk.LabelFrame(frm, text="Select Gender", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 11, "bold"))
        gender_frame.pack(pady=15, fill="x", padx=20)
        
        self.gender_var = tk.StringVar(self.root)
        ttk.Radiobutton(gender_frame, text="Male", variable=self.gender_var, value="male",
                       command=lambda: setattr(self, 'signup_gender', 'male')).pack(anchor="w", pady=5, padx=10)
        ttk.Radiobutton(gender_frame, text="Female", variable=self.gender_var, value="female",
                       command=lambda: setattr(self, 'signup_gender', 'female')).pack(anchor="w", pady=5, padx=10)

        if   self.camera_available:
            self.face_status = tk.Label(frm, text="Look at the camera (face password)", 
                                       foreground="#5C4A3A", bg="#FAF8F3", font=("Arial", 10, "bold"))
        else:
            self.face_status = tk.Label(frm, text="⚠️ Camera not available", 
                                       foreground="#8B5A5A", bg="#FAF8F3", font=("Arial", 10, "bold"))
        self.face_status.pack(anchor="w", pady=12)

        btn_frame = tk.Frame(frm, bg="#FAF8F3")
        btn_frame.pack(pady=25)
        
        create_btn = tk.Button(btn_frame, text="✅ Create Account", command=self.signup,
                               width=20, height=2, font=("Arial", 11, "bold"),
                               bg="#6B8E6B", fg="#FFFFFF", activebackground="#5A7A5A",
                               relief="raised", cursor="hand2", bd=4)
        create_btn.pack(side="left", padx=12)
        
        back_btn = tk.Button(btn_frame, text="⬅️ Back", command=self._build_login,
                           width=20, height=2, font=("Arial", 11, "bold"),
                           bg="#6B6B6B", fg="#FFFFFF", activebackground="#5A5A5A",
                           relief="raised", cursor="hand2", bd=4)
        back_btn.pack(side="left", padx=12)
        
        # Retry camera button (if camera not available) - vintage burgundy
        if   not self.camera_available:
            retry_btn = tk.Button(btn_frame, text="🔄 Retry Camera", command=self.retry_camera_detection,
                                width=18, height=2, font=("Arial", 11, "bold"),
                                bg="#4A7C7E", fg="#FFFFFF", activebackground="#3A6C6E",
                                relief="raised", cursor="hand2", bd=4)
            retry_btn.pack(side="left", padx=10)

        # Camera preview - use Canvas like the old UI (more reliable, no popup windows)
        preview_canvas_frame = tk.Frame(frm, bg="#FAF8F3")
        preview_canvas_frame.pack(pady=10)
        
        self.preview = tk.Canvas(preview_canvas_frame, width=640, height=360, bg="#E8E0D8", highlightthickness=0)
        self.preview.pack()
        
        # Initialize with placeholder text
        try:
            self.preview.create_text(320, 180, text="Initializing camera...", fill="#666", font=("Arial", 14), anchor="center")
        except Exception as e:
            print(f"Error creating placeholder: {e}")

        self.root.after(80, self._signup_loop)
    
    def _signup_loop(self):
        """Signup screen loop - OPTIMIZED for performance"""
        if   not hasattr(self, 'face_status') or not self.face_status.winfo_exists():
            return
        if   not hasattr(self, 'preview') or not self.preview.winfo_exists():
            return
        
        # Quick camera check - only retry every 2 seconds to reduce lag
        if   self.vision.cap is None or not self.vision.cap.isOpened():
            self.camera_available = False
            if   not hasattr(self, '_last_camera_retry') or time.time() - self._last_camera_retry > 2.0:
                print("Retrying camera for signup...")
                success = self.vision.retry_camera()
                if   success:
                    self.camera_available = True
                    print(f"✓ Camera opened on index {self.vision.cam_index}")
                    try:
                        if   hasattr(self, 'face_status') and self.face_status.winfo_exists():
                            self.face_status.config(text="Look at the camera (face password)", foreground="#555")
                    except:
                        pass
                self._last_camera_retry = time.time()
        else:
            # Camera exists, verify it works
            self.camera_available = True
            
        if  self.camera_available and self.vision.cap is not None:
            ok, frame = self.vision.read()
            if  ok and frame is not None:
                try:
                    v = self.vision.process(frame)
                    # Ensure frame is always in the output
                    if "frame" not in v or v["frame"] is None:
                        v["frame"] = frame
                except Exception as e:
                    print(f"Error processing frame in signup: {e}")
                    v = {"frame": frame, "face_vec": None, "hand_landmarks": None, "gaze_point": None, "pupils_located": False}
                
                self.live_face_vec = v.get("face_vec")

                try:
                    if  hasattr(self, 'face_status') and self.face_status.winfo_exists():
                        self.face_status.config(
                            text="Face detected ✅" if self.live_face_vec is not None else "No face detected ❌ (look at camera)",
                            foreground="#666"
                        )

                    if   hasattr(self, 'preview') and self.preview.winfo_exists():
                        # Draw skeleton on frame - ensure frame exists
                        if "frame" in v and v["frame"] is not None:
                            frame_with_skeleton = v["frame"].copy()
                        else:
                            frame_with_skeleton = frame.copy()
                        
                        h, w = frame_with_skeleton.shape[:2]  # Get dimensions first, before any conditional blocks
                        
                        if   v.get("hand_landmarks"):
                            landmarks = v["hand_landmarks"]
                            
                            # Draw pointer using global overlay (works on ALL screens)
                            if len(landmarks) >= 9:
                                index_tip = landmarks[8]
                                if hasattr(self, 'hand_mouse') and self.hand_mouse:
                                    self.hand_mouse.update_hand_position(index_tip.x, index_tip.y)
                            else:
                                # No hand detected - clear pointer
                                if hasattr(self, 'hand_mouse') and self.hand_mouse:
                                    self.hand_mouse.clear_pointer()
                            
                            # Draw hand landmarks (green dots)
                            for i, lm in enumerate(landmarks):
                                lx = int(lm.x * w)
                                ly = int(lm.y * h)
                                cv2.circle(frame_with_skeleton, (lx, ly), 3, (0, 255, 0), -1)
                                cv2.circle(frame_with_skeleton, (lx, ly), 4, (0, 170, 0), 1)
                            
                            # Draw connections between landmarks
                            connections = [
                                (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
                                (0, 5), (5, 6), (6, 7), (7, 8),  # Index
                                (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
                                (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
                                (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
                            ]
                            for start_idx, end_idx in connections:
                                if   start_idx < len(landmarks) and end_idx < len(landmarks):
                                    sx = int(landmarks[start_idx].x * w)
                                    sy = int(landmarks[start_idx].y * h)
                                    ex = int(landmarks[end_idx].x * w)
                                    ey = int(landmarks[end_idx].y * h)
                                    cv2.line(frame_with_skeleton, (sx, sy), (ex, ey), (0, 255, 0), 2)
                            
                            # Highlight hand center when open hand is detected
                            if   v.get("hand_open") and v.get("hand_center_pos"):
                                center_x, center_y = v["hand_center_pos"]
                                center_px = int(center_x * w)
                                center_py = int(center_y * h)
                                cv2.circle(frame_with_skeleton, (center_px, center_py), 15, (0, 255, 255), 3)
                                cv2.putText(frame_with_skeleton, "OPEN HAND", (center_px + 20, center_py), 
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                        
                        # Draw eye tracker indicator using GazeTracking (pupil tracking)
                        # ONLY use GazeTracking - do NOT fall back to MediaPipe (tracks head, not eyes)
                        gaze_point = v.get("gaze_point")
                        if gaze_point and v.get("pupils_located"):
                            # Use GazeTracking library results (pupil-based, tracks eye movement not head)
                            gx, gy = gaze_point
                        else:
                            # No valid gaze tracking - don't show indicator
                            gx, gy = None, None
                        
                        # NOTE: Gaze indicator is shown on MAIN CANVAS (red dot), not on camera feed
                        # Camera feed shows raw video only
                        
                        # Ensure root window and preview canvas exist before creating images
                        if hasattr(self, 'root') and hasattr(self, 'preview'):
                            try:
                                if self.root.winfo_exists() and self.preview.winfo_exists():
                                    # Ensure frame is valid before displaying on canvas
                                    if frame_with_skeleton is not None and frame_with_skeleton.size > 0:
                                        try:
                                            rgb = cv2.cvtColor(frame_with_skeleton, cv2.COLOR_BGR2RGB)
                                            img = Image.fromarray(rgb).resize((640, 360))  # Better aspect ratio, matches common camera resolutions
                                            # Create PhotoImage with explicit master to ensure root window is set
                                            imgtk = ImageTk.PhotoImage(image=img, master=self.root)
                                            # Keep reference on instance to prevent garbage collection
                                            if not hasattr(self, '_preview_images'):
                                                self._preview_images = []
                                            self._preview_images.append(imgtk)  # Keep reference
                                            # Only keep last 2 images to prevent memory buildup
                                            if len(self._preview_images) > 2:
                                                self._preview_images.pop(0)
                                            # Clear canvas and draw new image
                                            self.preview.delete("all")
                                            self.preview.create_image(320, 180, image=imgtk, anchor="center")
                                        except Exception as img_error:
                                            # If image creation fails, show error message
                                            try:
                                                if self.preview.winfo_exists():
                                                    self.preview.delete("all")
                                                    self.preview.create_text(320, 180, text="Camera feed unavailable", fill='#FF0000', font=("Arial", 14, "bold"), anchor="center")
                                            except:
                                                pass
                                    else:
                                        # Frame is invalid - show error
                                        try:
                                            if self.preview.winfo_exists():
                                                self.preview.delete("all")
                                                self.preview.create_text(320, 180, text="Camera frame error", fill='#FF0000', font=("Arial", 14, "bold"), anchor="center")
                                        except:
                                            pass
                            except Exception as e:
                                # Root or preview doesn't exist - skip this iteration
                                pass
                except Exception as e:
                    print(f"Error displaying camera in signup loop: {e}")
                    # Continue loop even on error
            else:
                # Camera read failed - show error as image
                self.camera_available = False
                try:
                    if   hasattr(self, 'preview') and self.preview.winfo_exists():
                        error_img = Image.new('RGB', (640, 360), color='#FFE0E0')
                        from PIL import ImageDraw, ImageFont
                        draw = ImageDraw.Draw(error_img)
                        try:
                            font = ImageFont.truetype("arial.ttf", 20)
                        except:
                            font = ImageFont.load_default()
                        draw.text((260, 120), "Camera read failed", fill='#FF0000', anchor="mm", font=font)
                        draw.text((260, 150), "Click 'Retry Camera' button", fill='#666', anchor="mm", font=font)
                        # Show error on canvas
                        self.preview.delete("all")
                        self.preview.create_text(320, 150, text="Camera read failed", fill='#FF0000', font=("Arial", 16, "bold"), anchor="center")
                        self.preview.create_text(320, 180, text="Retrying...", fill='#666', font=("Arial", 12), anchor="center")
                except Exception as e:
                    print(f"Error showing camera error: {e}")
        else:
            # No camera available - show message as image
            try:
                if   hasattr(self, 'preview') and self.preview.winfo_exists():
                    no_cam_img = Image.new('RGB', (640, 360), color='#FFF4E0')
                    from PIL import ImageDraw, ImageFont
                    draw = ImageDraw.Draw(no_cam_img)
                    try:
                        font = ImageFont.truetype("arial.ttf", 18)
                    except:
                        font = ImageFont.load_default()
                    draw.text((260, 100), "Camera not available", fill='#FF6600', anchor="mm", font=font)
                    draw.text((260, 130), "Click 'Retry Camera' button", fill='#666', anchor="mm", font=font)
                    # Show no camera message on canvas
                    self.preview.delete("all")
                    self.preview.create_text(320, 150, text="Camera not available", fill='#FF6600', font=("Arial", 16, "bold"), anchor="center")
                    self.preview.create_text(320, 180, text="Click 'Retry Camera' button", fill='#666', font=("Arial", 12), anchor="center")
            except Exception as e:
                print(f"Error showing no camera message: {e}")

        # Always continue the loop - use longer delay to reduce lag
        self.root.after(120, self._signup_loop)
    
    def _open_hand_keyboard_signup(self):
        """Open gaze-based keyboard for signup (pupil tracking)"""
        if   not self.camera_available:
            messagebox.showinfo("Gaze Keyboard", "Camera required for gaze-based keyboard")
            return
        
        # Don't open if already open
        if   self.hand_keyboard_active and hasattr(self, 'hand_keyboard') and self.hand_keyboard.win.winfo_exists():
            return
        
        def on_confirm(text):
            self.user_var.set(text)
            self.signup_username = text
            self.hand_keyboard_active = False
        
        # Create keyboard window (non-modal so camera preview stays visible)
        self.hand_keyboard = GazeKeyboard(self.root, on_confirm, self.user_var.get())
        self.hand_keyboard.win.grab_release()  # Don't grab focus, so camera preview stays visible
        self.hand_keyboard_active = True
        self._gaze_keyboard_loop()
    
    def _gaze_keyboard_loop(self):
        """Update keyboard with PUPIL GAZE tracking (not hand) for signup"""
        if   hasattr(self, 'hand_keyboard') and self.hand_keyboard.win.winfo_exists() and self.hand_keyboard_active:
            ok, frame = self.vision.read()
            if   ok and frame is not None:
                v = self.vision.process(frame)
                
                # Check for thumbs up to confirm (complete the name)
                if   v.get("thumbs_confirmed"):
                    self.hand_keyboard.confirm()
                    self.hand_keyboard_active = False
                    return
                
                # Use PUPIL GAZE for keyboard interaction (not hand) - for signup only
                gaze_point = v.get("gaze_point")
                pupils_located = v.get("pupils_located", False)
                
                # Initialize gaze history for smoothing
                if not hasattr(self, '_gaze_kb_history'):
                    self._gaze_kb_history = []
                
                if gaze_point and pupils_located:
                    gx, gy = gaze_point
                    
                    # Clamp to valid range (0-1)
                    gx = max(0.0, min(1.0, gx))
                    gy = max(0.0, min(1.0, gy))
                    
                    # Reverse horizontal coordinate (camera is mirrored)
                    gx_reversed = 1.0 - gx
                    
                    # Add to gaze history for smoothing
                    self._gaze_kb_history.append((gx_reversed, gy))
                    # Keep only last 10 frames for smoothing
                    if len(self._gaze_kb_history) > 10:
                        self._gaze_kb_history.pop(0)
                    
                    # Apply exponential weighted moving average for smoothing
                    import numpy as np
                    if len(self._gaze_kb_history) >= 3:
                        weights = np.exp(np.linspace(-1, 0, len(self._gaze_kb_history)))
                        weights = weights / weights.sum()
                        
                        smoothed_x = np.sum([p[0] * w for p, w in zip(self._gaze_kb_history, weights)])
                        smoothed_y = np.sum([p[1] * w for p, w in zip(self._gaze_kb_history, weights)])
                        smoothed_gaze = (smoothed_x, smoothed_y)
                    elif len(self._gaze_kb_history) > 0:
                        smoothed_gaze = (
                            np.mean([p[0] for p in self._gaze_kb_history]),
                            np.mean([p[1] for p in self._gaze_kb_history])
                        )
                    else:
                        smoothed_gaze = (gx_reversed, gy)
                    
                    # Get keyboard window position and size
                    try:
                        self.hand_keyboard.win.update_idletasks()
                        
                        # For fullscreen/maximized windows, use root coordinates
                        kb_x = self.hand_keyboard.win.winfo_rootx()
                        kb_y = self.hand_keyboard.win.winfo_rooty()
                        kb_w = self.hand_keyboard.win.winfo_width()
                        kb_h = self.hand_keyboard.win.winfo_height()
                        
                        # If window is maximized, dimensions might be incorrect - use screen size
                        if kb_w <= 1 or kb_h <= 1:
                            kb_w = self.hand_keyboard.win.winfo_screenwidth()
                            kb_h = self.hand_keyboard.win.winfo_screenheight()
                            kb_x = 0
                            kb_y = 0
                        
                        if kb_w > 1 and kb_h > 1:
                            # Get screen dimensions
                            screen_width = self.root.winfo_screenwidth()
                            screen_height = self.root.winfo_screenheight()
                            
                            # Convert normalized gaze position (0-1) to absolute screen coordinates
                            screen_gaze_x = smoothed_gaze[0] * screen_width
                            screen_gaze_y = smoothed_gaze[1] * screen_height
                            
                            # Convert to keyboard window-relative coordinates
                            kb_rel_x = screen_gaze_x - kb_x
                            kb_rel_y = screen_gaze_y - kb_y
                            
                            # Clamp to keyboard window bounds
                            kb_rel_x = max(0, min(kb_w, kb_rel_x))
                            kb_rel_y = max(0, min(kb_h, kb_rel_y))
                            
                            # Update keyboard with gaze position (window-relative coordinates)
                            self.hand_keyboard.update_pointing(kb_rel_x, kb_rel_y)
                    except Exception as e:
                        print(f"Gaze keyboard error: {e}")
                        import traceback
                        traceback.print_exc()
                else:
                    # No gaze detected - clear circle and reset history
                    if hasattr(self, '_gaze_kb_history'):
                        self._gaze_kb_history.clear()
                    if hasattr(self, 'hand_keyboard') and self.hand_keyboard.win.winfo_exists():
                        self.hand_keyboard.update_pointing(-1, -1)  # Clear selection
                    # Not pointing - clear any hover
                    if hasattr(self, 'hand_keyboard') and hasattr(self.hand_keyboard, 'hovered_key'):
                        self.hand_keyboard.hovered_key = None
                    if hasattr(self, 'hand_keyboard') and hasattr(self.hand_keyboard, 'circle_id') and self.hand_keyboard.circle_id:
                        try:
                            self.hand_keyboard.canvas.delete(self.hand_keyboard.circle_id)
                            self.hand_keyboard.circle_id = None
                        except:
                            pass
            
            # Update rate: 80ms for better stability (slightly slower than before)
            self.root.after(80, self._gaze_keyboard_loop)
        else:
            self.hand_keyboard_active = False
    
    # =========================
    # SIGN IN SCREEN
    # =========================
    def _build_signin(self, user_type="customer"):
        self._clear_root()
        
        # Reset signin selection state - CRITICAL for consistent behavior
        self.signin_user_selection_mode = False
        self.signin_matched_users = []
        self.signin_selection_window = None
        self.signin_selection_hold_start = None
        self.signin_selection_detected_finger = None
        self._signin_selection_finger_label = None
        self._signin_selection_progress_label = None
        
        # Set user type immediately - CRITICAL: This starts the signin loop
        self.signin_user_type = user_type
        
        # Reset face detection state to ensure fresh detection
        self.live_face_vec = None
        if hasattr(self, '_last_face_check'):
            self._last_face_check = None
        
        # Force camera initialization when entering signin - ALWAYS OPEN
        # Always reinitialize camera to ensure it works after logout
        print(f"Initializing camera for signin ({user_type})...")
        # Close existing camera if open (to ensure clean state)
        if self.vision.cap is not None:
            try:
                self.vision.cap.release()
            except:
                pass
            self.vision.cap = None
        
        # Now retry to open camera fresh
        success = self.vision.retry_camera()
        if   success:
            self.camera_available = True
            print(f"✓ Camera opened on index {self.vision.cam_index}")
        else:
            self.camera_available = False
            print("⚠ Camera not available")
        
        # Modern vintage background - different for admin vs customer
        if   user_type == "admin":
            bg_color = "#F5F1E8"  # Warm cream
            header_color = "#8B6F47"  # Vintage brown
            accent_color = "#8B6F47"
        else:
            bg_color = "#F5F1E8"  # Warm cream
            header_color = "#4A7C7E"  # Vintage teal
            accent_color = "#4A7C7E"
        
        self.root.configure(bg=bg_color)
        
        # Main frame
        main_frame = tk.Frame(self.root, bg=bg_color)
        main_frame.pack(fill="both", expand=True)
        
        # Header
        header_frame = tk.Frame(main_frame, bg=header_color, height=80)
        header_frame.pack(fill="x")
        header_frame.pack_propagate(False)
        
        header_text = "👤 Sign In as Admin" if user_type == "admin" else "🔐 Sign In"
        tk.Label(header_frame, text=header_text, font=("Arial", 28, "bold"), 
                bg=header_color, fg="#FFFFFF").pack(pady=20)
        
        # Content frame with scrollbar
        content_bg = "#FAF8F3"  # Light cream for both
        canvas_frame = tk.Frame(main_frame, bg=bg_color)
        canvas_frame.pack(fill="both", expand=True, padx=40, pady=30)
        
        canvas = tk.Canvas(canvas_frame, bg=content_bg, highlightthickness=0)
        # Store reference to signin canvas for pointer drawing (like customer UI self.canvas)
        self.signin_canvas = canvas
        scrollbar = tk.Scrollbar(canvas_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg=content_bg, padx=30, pady=30)
        
        def configure_scroll_region(event):
            canvas.configure(scrollregion=canvas.bbox("all"))
        
        scrollable_frame.bind("<Configure>", configure_scroll_region)
        
        canvas_window = canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        
        def configure_canvas_window(event):
            canvas_width = event.width
            canvas.itemconfig(canvas_window, width=canvas_width)
        
        canvas.bind("<Configure>", configure_canvas_window)
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Create full-screen canvas for pointer drawing (like customer UI self.canvas)
        # This will be behind all widgets but pointer will be visible
        self.signin_pointer_canvas = tk.Canvas(self.root, bg="#F5F1E8", highlightthickness=0)
        self.signin_pointer_canvas.place(x=0, y=0, relwidth=1, relheight=1)
        self.signin_pointer_canvas.bind("<Button-1>", lambda e: None)
        self.signin_pointer_canvas.bind("<Button-2>", lambda e: None)
        self.signin_pointer_canvas.bind("<Button-3>", lambda e: None)
        # Ensure main_frame is on top
        try:
            main_frame.lift()
        except:
            pass
        
        # Bind mousewheel to canvas
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        # Use scrollable_frame as frm
        frm = scrollable_frame
        
        # Show face detection screen
        user_type_label = "Admin" if user_type == "admin" else "Customer"
        tk.Label(frm, text=f"Sign in as {user_type_label}", font=("Arial", 16, "bold"), 
                bg=content_bg, fg="#333").pack(pady=10)
        tk.Label(frm, text="Look at the camera to sign in", font=("Arial", 12), 
                bg=content_bg, fg="#666").pack(pady=5)

        # Camera status - always show ready if camera is available
        if   self.camera_available:
            self.face_status = tk.Label(frm, text="Camera ready ✓ - Detecting face...", 
                                       foreground="#2196F3", bg=content_bg, font=("Arial", 11, "bold"))
        else:
            self.face_status = tk.Label(frm, text="⚠️ Camera not available - Click 'Retry Camera'", 
                                       foreground="#FF9800", bg=content_bg, font=("Arial", 10))
        self.face_status.pack(anchor="w", pady=8)

        btn_frame = tk.Frame(frm, bg=content_bg)
        btn_frame.pack(pady=20)
        
        # Retry camera button
        retry_cam_btn = tk.Button(btn_frame, text="🔄 Retry Camera", command=self.retry_camera_detection,
                                width=18, height=2, font=("Arial", 11, "bold"),
                                bg="#FF6B6B", fg="white", activebackground="#FF5252",
                                relief="flat", cursor="hand2", bd=0)
        retry_cam_btn.pack(side="left", padx=10)
        
        back_btn = tk.Button(btn_frame, text="⬅️ Back", command=self._build_login,
                            width=18, height=2, font=("Arial", 11, "bold"),
                            bg="#9E9E9E", fg="white", activebackground="#7d7d7d",
                            relief="raised", cursor="hand2", bd=3)
        back_btn.pack(side="left", padx=10)

        # Camera preview - use Canvas like the old UI (more reliable)
        preview_canvas_frame = tk.Frame(frm, bg=content_bg)
        preview_canvas_frame.pack(pady=10)
        
        self.preview = tk.Canvas(preview_canvas_frame, width=640, height=360, bg="#E0E0E0", highlightthickness=0)
        self.preview.pack()
        
        # Initialize with placeholder text
        try:
            self.preview.create_text(320, 180, text="Initializing camera...", fill="#666", font=("Arial", 14))
        except Exception as e:
            print(f"Error creating placeholder: {e}")

        # Start the loop immediately - optimized delay for better performance (100ms = ~10fps)
        self.root.after(100, self._signin_loop)
    
    def _signin_loop(self):
        """Signin screen loop with automatic face matching - OPTIMIZED for performance"""
        # CRITICAL: Check if signin_user_type is None - if so, stop the loop immediately
        # This prevents the loop from continuing after logout
        if   not hasattr(self, 'signin_user_type') or self.signin_user_type is None:
            return  # Stop loop immediately
        
        # Double check: if we're not authenticated and signin_user_type is set, continue
        # But if we're authenticated, we shouldn't be in signin loop anymore
        if   hasattr(self, 'authenticated') and self.authenticated:
            return  # Stop loop if already authenticated
        
        # CRITICAL: Check if admin GUI is active - if so, stop signin loop immediately
        if   hasattr(self, 'admin_gui') and self.admin_gui is not None:
            # Check if admin GUI widgets still exist (admin is active)
            try:
                if self.admin_gui.root.winfo_exists():
                    return  # Admin is active, stop signin loop
            except:
                pass  # Admin GUI might be destroyed, continue check
        
        if   not hasattr(self, 'face_status') or not self.face_status.winfo_exists():
            return
        if   not hasattr(self, 'preview') or not self.preview.winfo_exists():
            return
        
        # Quick camera check - only retry every 2 seconds to reduce lag
        if   self.vision.cap is None or not self.vision.cap.isOpened():
            self.camera_available = False
            if   not hasattr(self, '_last_camera_retry_signin') or time.time() - self._last_camera_retry_signin > 2.0:
                print("Retrying camera for signin...")
                success = self.vision.retry_camera()
                if   success:
                    self.camera_available = True
                    print(f"✓ Camera opened on index {self.vision.cam_index}")
                    try:
                        if   hasattr(self, 'face_status') and self.face_status.winfo_exists():
                            self.face_status.config(text="Camera ready ✓ - Detecting face...", foreground="#4CAF50")
                    except:
                        pass
                self._last_camera_retry_signin = time.time()
        else:
            self.camera_available = True
            
        if   self.camera_available and self.vision.cap is not None:
            ok, frame = self.vision.read()
            if   ok and frame is not None:
                # Process frame (this is the expensive operation)
                try:
                    v = self.vision.process(frame)
                    # Ensure frame is always in the output
                    if "frame" not in v or v["frame"] is None:
                        v["frame"] = frame
                except Exception as e:
                    print(f"Error processing frame in signin: {e}")
                    v = {"frame": frame, "face_vec": None, "hand_landmarks": None, "gaze_point": None, "pupils_located": False}
                
                self.live_face_vec = v.get("face_vec")

                try:
                    # ALWAYS show camera feed first (even if no face detected) - critical for hand gesture detection
                    if   hasattr(self, 'preview') and self.preview.winfo_exists():
                        # Ensure preview widget is visible and not hidden by selection panel
                        try:
                            # Force widget to stay visible - critical for hand detection
                            if   not self.preview.winfo_viewable():
                                # Widget might be hidden - ensure it's packed
                                pass  # Don't re-pack here, just ensure it updates
                            self.preview.update_idletasks()
                            # Bring camera to front when selection panel is open (like cart quantity)
                            if   self.signin_user_selection_mode:
                                self.preview.lift()
                        except:
                            pass
                        
                        # Ensure frame exists before copying
                        if "frame" in v and v["frame"] is not None:
                            frame_with_skeleton = v["frame"].copy()
                        else:
                            frame_with_skeleton = frame.copy()
                        
                        h, w = frame_with_skeleton.shape[:2]
                        
                        # Draw hand landmarks if available - simplified for better performance
                        if   v.get("hand_landmarks"):
                            landmarks = v["hand_landmarks"]
                            
                            # Draw pointer using global overlay (works on ALL screens)
                            if len(landmarks) >= 9:
                                index_tip = landmarks[8]
                                if hasattr(self, 'hand_mouse') and self.hand_mouse:
                                    self.hand_mouse.update_hand_position(index_tip.x, index_tip.y)
                            else:
                                # No hand detected - clear pointer
                                if hasattr(self, 'hand_mouse') and self.hand_mouse:
                                    self.hand_mouse.clear_pointer()
                            
                            # Draw hand landmarks (green dots) - simplified drawing
                            for i, lm in enumerate(landmarks):
                                lx = int(lm.x * w)
                                ly = int(lm.y * h)
                                cv2.circle(frame_with_skeleton, (lx, ly), 3, (0, 255, 0), -1)
                            
                            # Draw only key connections (reduced for performance)
                            key_connections = [
                                (0, 5), (5, 8),  # Index finger
                                (0, 9), (9, 12),  # Middle finger
                                (0, 13), (13, 16),  # Ring finger
                                (0, 17), (17, 20),  # Pinky
                            ]
                            for start_idx, end_idx in key_connections:
                                if   start_idx < len(landmarks) and end_idx < len(landmarks):
                                    sx = int(landmarks[start_idx].x * w)
                                    sy = int(landmarks[start_idx].y * h)
                                    ex = int(landmarks[end_idx].x * w)
                                    ey = int(landmarks[end_idx].y * h)
                                    cv2.line(frame_with_skeleton, (sx, sy), (ex, ey), (0, 255, 0), 2)
                            
                            # Show finger count on hand when in selection mode
                            if   self.signin_user_selection_mode:
                                finger_count = v.get("finger_count", 0)
                                if   finger_count > 0:
                                    cv2.putText(frame_with_skeleton, f"Fingers: {finger_count}", 
                                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
                        # Draw eye tracker indicator using GazeTracking (pupil tracking)
                        # ONLY use GazeTracking - do NOT fall back to MediaPipe (tracks head, not eyes)
                        gaze_point = v.get("gaze_point")
                        if gaze_point and v.get("pupils_located"):
                            # Use GazeTracking library results (pupil-based, tracks eye movement not head)
                            gx, gy = gaze_point
                        else:
                            # No valid gaze tracking - don't show indicator
                            gx, gy = None, None
                        
                        # NOTE: Gaze indicator is shown on MAIN CANVAS (red dot), not on camera feed
                        # Camera feed shows raw video only
                        
                        # Show finger count on camera feed when in user selection mode
                        if   self.signin_user_selection_mode:
                            finger_count = v.get("finger_count", 0)
                            if   1 <= finger_count <= len(self.signin_matched_users):
                                # Draw large finger count on camera feed
                                cv2.putText(frame_with_skeleton, f"FINGER COUNT: {finger_count}", 
                                           (w // 2 - 150, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                                selected_user = self.signin_matched_users[finger_count - 1]
                                cv2.putText(frame_with_skeleton, f"User: {selected_user['username']}", 
                                           (w // 2 - 120, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                                if   self.signin_selection_hold_start:
                                    hold_duration = time.time() - self.signin_selection_hold_start
                                    progress = min(hold_duration / 2.0, 1.0) * 100
                                    cv2.putText(frame_with_skeleton, f"HOLD: {progress:.0f}%", 
                                               (w // 2 - 80, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                            else:
                                cv2.putText(frame_with_skeleton, "Show finger count (1-{})".format(len(self.signin_matched_users)), 
                                           (w // 2 - 180, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)
                        
                        # Ensure root window and preview canvas exist before creating images
                        if hasattr(self, 'root') and hasattr(self, 'preview'):
                            try:
                                if self.root.winfo_exists() and self.preview.winfo_exists():
                                    # Always show camera feed - ensure it's visible even when selection panel is open
                                    if frame_with_skeleton is not None and frame_with_skeleton.size > 0:
                                        try:
                                            rgb = cv2.cvtColor(frame_with_skeleton, cv2.COLOR_BGR2RGB)
                                            img = Image.fromarray(rgb).resize((640, 360))  # Better aspect ratio, matches common camera resolutions
                                            # Create PhotoImage with explicit master to ensure root window is set
                                            imgtk = ImageTk.PhotoImage(image=img, master=self.root)
                                            # Keep reference on instance to prevent garbage collection
                                            if not hasattr(self, '_preview_images'):
                                                self._preview_images = []
                                            self._preview_images.append(imgtk)  # Keep reference
                                            # Only keep last 2 images to prevent memory buildup
                                            if len(self._preview_images) > 2:
                                                self._preview_images.pop(0)
                                            # Clear canvas and draw new image
                                            self.preview.delete("all")
                                            self.preview.create_image(320, 180, image=imgtk, anchor="center")
                                            # Force update to ensure camera preview stays visible
                                        except Exception as img_error:
                                            # If image creation fails, show error message
                                            try:
                                                if self.preview.winfo_exists():
                                                    self.preview.delete("all")
                                                    self.preview.create_text(320, 180, text="Camera feed unavailable", fill='#FF0000', font=("Arial", 14, "bold"), anchor="center")
                                            except:
                                                pass
                                    else:
                                        # Frame is invalid - show error
                                        try:
                                            if self.preview.winfo_exists():
                                                self.preview.delete("all")
                                                self.preview.create_text(320, 180, text="Camera frame error", fill='#FF0000', font=("Arial", 14, "bold"), anchor="center")
                                        except:
                                            pass
                            except Exception as e:
                                # Root or preview doesn't exist - skip this iteration
                                pass
                        else:
                            # Show error if frame is invalid
                            error_img = Image.new('RGB', (640, 360), color='#FFE0E0')
                            from PIL import ImageDraw, ImageFont
                            draw = ImageDraw.Draw(error_img)
                            try:
                                font = ImageFont.truetype("arial.ttf", 20)
                            except:
                                font = ImageFont.load_default()
                            draw.text((320, 180), "Camera frame error", fill='#FF0000', anchor="mm", font=font)
                            # Show error on canvas
                            self.preview.delete("all")
                            self.preview.create_text(320, 180, text="Camera frame error", fill='#FF0000', font=("Arial", 14, "bold"), anchor="center")
                        try:
                            self.preview.update_idletasks()
                            # Bring preview to front if selection panel is open
                            if   self.signin_user_selection_mode:
                                self.preview.lift()
                        except:
                            pass
                    
                    # Handle user selection if in selection mode - EXACT SAME PATTERN AS CART QUANTITY
                    # This MUST be outside face detection block to update every loop iteration
                    if self.signin_user_selection_mode:
                        finger_count = v.get("finger_count", 0)
                        
                        # Ensure labels exist and window is still open (like cart quantity check)
                        label_exists = (hasattr(self, '_signin_selection_finger_label') and 
                                       self._signin_selection_finger_label and 
                                       self._signin_selection_finger_label.winfo_exists())
                        progress_exists = (hasattr(self, '_signin_selection_progress_label') and 
                                          self._signin_selection_progress_label and 
                                          self._signin_selection_progress_label.winfo_exists())
                        
                        # Update labels directly in main loop (EXACT SAME AS cart_quantity_label)
                        if 1 <= finger_count <= len(self.signin_matched_users):
                            selected_user = self.signin_matched_users[finger_count - 1]
                            user_type = "Admin" if self.db.is_admin(selected_user["username"]) else "Customer"
                            
                            # Update finger count label (EXACT SAME AS cart_quantity_label.config)
                            if label_exists:
                                try:
                                    self._signin_selection_finger_label.config(text=f"Finger Count: {finger_count}\n({selected_user['username']} - {user_type})", fg="#2196F3")
                                    self._signin_selection_finger_label.update_idletasks()
                                except Exception as e:
                                    print(f"Error updating finger label: {e}")
                            
                            # Check for 2-second hold (EXACT SAME AS cart quantity)
                            now = time.time()
                            if self.signin_selection_hold_start is None:
                                self.signin_selection_hold_start = now
                            else:
                                hold_duration = now - self.signin_selection_hold_start
                                if progress_exists:
                                    try:
                                        progress = min(hold_duration / 2.0, 1.0) * 100
                                        self._signin_selection_progress_label.config(text=f"Hold for 2 seconds... ({progress:.0f}%)", fg="#FF6B00")
                                        self._signin_selection_progress_label.update_idletasks()
                                    except Exception as e:
                                        print(f"Error updating progress label: {e}")
                                
                                # Confirm after 2 seconds
                                if hold_duration >= 2.0:
                                    self.username = selected_user["username"]
                                    self.authenticated = True
                                    
                                    # Close selection panel
                                    if self.signin_selection_window and self.signin_selection_window.winfo_exists():
                                        self.signin_selection_window.destroy()
                                    self.signin_selection_window = None
                                    
                                    # Reset selection state
                                    self.signin_user_selection_mode = False
                                    self.signin_matched_users = []
                                    self.signin_selection_hold_start = None
                                    self.signin_selection_detected_finger = None
                                    self._signin_selection_finger_label = None
                                    self._signin_selection_progress_label = None
                                    
                                    # Show welcome message (auto-dismiss after 1 second)
                                    self._show_auto_dismiss_welcome(f"Welcome {self.username}!")
                                    
                                    # Route to appropriate GUI
                                    if self.db.is_admin(self.username):
                                        self._build_admin()
                                    else:
                                        self._build_main()
                                    return
                        else:
                            # Reset hold timer if finger count changes (EXACT SAME AS cart quantity)
                            self.signin_selection_hold_start = None
                            if label_exists:
                                try:
                                    if finger_count == 0:
                                        self._signin_selection_finger_label.config(text="Finger Count: -", fg="#FF6B00")
                                    else:
                                        self._signin_selection_finger_label.config(text=f"Finger Count: {finger_count}\n(Invalid)", fg="#FF0000")
                                    self._signin_selection_finger_label.update_idletasks()
                                except Exception as e:
                                    print(f"Error updating finger label (invalid): {e}")
                            if progress_exists:
                                try:
                                    self._signin_selection_progress_label.config(text="Waiting for finger count...", fg="#666666")
                                    self._signin_selection_progress_label.update_idletasks()
                                except Exception as e:
                                    print(f"Error updating progress label (waiting): {e}")
                    
                    # Now handle face detection and matching
                    if self.live_face_vec is not None:
                        # Try to match face automatically - only check every 0.8 seconds to reduce lag (increased from 0.5)
                        if not hasattr(self, '_last_face_check') or time.time() - self._last_face_check > 0.8:
                            is_admin = (self.signin_user_type == "admin")
                            users = self.db.get_all_users_with_faces(is_admin=is_admin)
                            
                            # Find ALL matching users (not just the best one)
                            matching_users = []
                            
                            for user in users:
                                stored_vec = user["face_vec"]
                                d = vec_dist(stored_vec, self.live_face_vec)
                                if d < FACE_MATCH_THRESHOLD:
                                    matching_users.append((user, d))
                            
                            # Sort by distance (best match first)
                            matching_users.sort(key=lambda x: x[1])
                            
                            if len(matching_users) == 1:
                                # Single match - sign in automatically
                                best_match = matching_users[0][0]
                                self.username = best_match["username"]
                                self.authenticated = True
                                
                                # Show welcome message (auto-dismiss after 1 second)
                                self._show_auto_dismiss_welcome(f"Welcome {self.username}!")
                                
                                # Route to appropriate GUI
                                if self.db.is_admin(self.username):
                                    self._build_admin()
                                else:
                                    self._build_main()
                                return
                            elif len(matching_users) > 1:
                                # Multiple matches - show selection panel
                                if not self.signin_user_selection_mode:
                                    self.signin_user_selection_mode = True
                                    self.signin_matched_users = [user for user, _ in matching_users]
                                    self._show_signin_user_selection_panel()
                                    print(f"Found {len(matching_users)} matching users - showing selection panel")
                            
                            self._last_face_check = time.time()
                        
                        # Show status if not in selection mode
                        if not self.signin_user_selection_mode:
                            if not hasattr(self, '_last_face_check') or time.time() - self._last_face_check > 0.5:
                                self.face_status.config(
                                    text="Face detected ✅ - No matching user found",
                                    foreground="#ff6600"
                                )
                    else:
                        self.face_status.config(
                            text="No face detected ❌ (look at camera)",
                            foreground="#666"
                        )
                except Exception as e:
                    print(f"Error displaying camera in signin loop: {e}")
                    # Continue loop even on error
            else:
                # Camera read failed - show error as image
                self.camera_available = False
                try:
                    if   hasattr(self, 'preview') and self.preview.winfo_exists():
                        error_img = Image.new('RGB', (640, 360), color='#FFE0E0')
                        from PIL import ImageDraw, ImageFont
                        draw = ImageDraw.Draw(error_img)
                        try:
                            font = ImageFont.truetype("arial.ttf", 20)
                        except:
                            font = ImageFont.load_default()
                        draw.text((260, 120), "Camera read failed", fill='#FF0000', anchor="mm", font=font)
                        draw.text((260, 150), "Retrying...", fill='#666', anchor="mm", font=font)
                        # Show error on canvas
                        self.preview.delete("all")
                        self.preview.create_text(320, 150, text="Camera read failed", fill='#FF0000', font=("Arial", 16, "bold"), anchor="center")
                        self.preview.create_text(320, 180, text="Retrying...", fill='#666', font=("Arial", 12), anchor="center")
                except Exception as e:
                    print(f"Error showing camera error: {e}")
        else:
            # No camera available - show message as image
            try:
                if   hasattr(self, 'preview') and self.preview.winfo_exists():
                    no_cam_img = Image.new('RGB', (640, 360), color='#FFF4E0')
                    from PIL import ImageDraw, ImageFont
                    draw = ImageDraw.Draw(no_cam_img)
                    try:
                        font = ImageFont.truetype("arial.ttf", 18)
                    except:
                        font = ImageFont.load_default()
                    draw.text((260, 100), "Camera not available", fill='#FF6600', anchor="mm", font=font)
                    draw.text((260, 130), "Click 'Retry Camera' button", fill='#666', anchor="mm", font=font)
                    draw.text((260, 160), "or check camera connection", fill='#666', anchor="mm", font=font)
                    # Show no camera message on canvas
                    self.preview.delete("all")
                    self.preview.create_text(320, 150, text="Camera not available", fill='#FF6600', font=("Arial", 16, "bold"), anchor="center")
                    self.preview.create_text(320, 180, text="Click 'Retry Camera' button", fill='#666', font=("Arial", 12), anchor="center")
            except Exception as e:
                print(f"Error showing no camera message: {e}")

        # Always continue the loop - use longer delay to reduce lag
        self.root.after(100, self._signin_loop)  # Faster loop for less lag
    
    
    def retry_camera_detection(self):
        """Retry detecting and opening camera"""
        print("Retrying camera detection...")
        success = self.vision.retry_camera()
        if   success:
            self.camera_available = True
            # Update status label if it exists (signup screen)
            if   hasattr(self, 'face_status') and self.face_status.winfo_exists():
                self.face_status.config(text="Look at the camera (face password)", foreground="#555")
            messagebox.showinfo("Camera", f"Camera found on index {self.vision.cam_index}!")
        else:
            messagebox.showwarning("Camera", "No camera found. Make sure:\n• Camera is connected\n• Not used by reacTIVision\n• Not used by another app\n\nYou can still use Test Mode.")

    def signup(self):
        username = self.user_var.get().strip()
        if   not username:
            messagebox.showinfo("Sign Up", "Enter a username using the gaze keyboard.")
            return
        
        if   not self.camera_available:
            messagebox(self.root, "Sign Up", "Camera not available. Use 'Continue Without Camera' for test mode.", "warning")
            return
            
        if   self.live_face_vec is None:
            messagebox(self.root, "Sign Up", "No face detected. Look at the camera.", "warning")
            return
        
        is_admin = self.role_var.get() == "admin"
        
        # Gender required only for customers
        if   not is_admin and not self.signup_gender:
            messagebox(self.root, "Sign Up", "Please select your gender.", "warning")
            return
            
        if   self.db.username_exists(username):
            messagebox(self.root, "Sign Up", "Username already exists. Use Sign In.", "info")
            return

        try:
            self.db.signup(username, self.live_face_vec, gender=self.signup_gender if not is_admin else None, is_admin=is_admin)
            self.username = username
            self.authenticated = True
            
            # Route to appropriate GUI
            if  self.db.is_admin(username):
                self._build_admin()
            else:
                self._build_main()
        except ValueError as e:
            messagebox(self.root, "Sign Up Error", str(e), "error")

    def test_mode_login(self):
        """Login without camera for testing (TUIO will still work)"""
        username = self.user_var.get().strip()
        if   not username:
            username = "test_user"  # Default username for test mode
        
        # Create a dummy face vector for test mode (all zeros)
        import numpy as np
        dummy_face_vec = np.zeros(14, dtype=np.float32)
        
        # Check if user exists, if not create with dummy face
        if   not self.db.username_exists(username):
            self.db.signup(username, dummy_face_vec)
            messagebox(self.root, "Test Mode", f"Created test user: {username}\n(No face recognition - TUIO will work)", "info")

        self.username = username
        self.authenticated = True
        self._build_main()

    def signin(self):
        """Legacy signin method - now handled by _signin_loop with automatic face matching"""
        # This method is kept for compatibility but signin now happens automatically in _signin_loop
        pass

    # =========================
    # MAIN SCREEN (FULL UI)
    # =========================
    def _show_auto_dismiss_welcome(self, message):
        """Show welcome popup that auto-dismisses after 2 seconds"""
        self._show_auto_dismiss_popup("Welcome!", message)
    
    def _show_auto_dismiss_popup(self, title, message):
        """Show popup that auto-dismisses after 2 seconds"""
        popup_win = tk.Toplevel(self.root)
        popup_win.title(title)
        popup_win.geometry("400x150")
        popup_win.configure(bg="#FAF8F3")
        popup_win.transient(self.root)
        popup_win.grab_set()
        
        # Center the window
        popup_win.update_idletasks()
        x = (popup_win.winfo_screenwidth() // 2) - (popup_win.winfo_width() // 2)
        y = (popup_win.winfo_screenheight() // 2) - (popup_win.winfo_height() // 2)
        popup_win.geometry(f"+{x}+{y}")
        
        tk.Label(popup_win, text=message, font=("Arial", 14, "bold"), 
                bg="#FAF8F3", fg="#3D2F1F", wraplength=350).pack(pady=30)
        
        # Auto-dismiss after 2 seconds
        def auto_dismiss():
            try:
                popup_win.destroy()
            except:
                pass
        
        popup_win.after(2000, auto_dismiss)
    
    def _build_admin(self):
        """Build admin GUI"""
        # CRITICAL: Stop signin loop FIRST by setting authenticated flag
        # This must happen BEFORE _clear_root to prevent signin loop from continuing
        self.authenticated = True
        
        # Now clear root and stop all loops
        self._clear_root()
        
        # Ensure root window is properly configured
        if not hasattr(self, 'root') or not self.root:
            print("ERROR: Root window not available for admin panel")
            return
        
        # Create admin GUI
        admin = AdminGUI(self.root, self.db, self.vision, self.username, app_instance=self, tuio_state=self.tuio_state)
        # AdminGUI handles its own loop
        self.admin_gui = admin  # Store reference
        
        # Force update to ensure admin UI is displayed
        self.root.update_idletasks()
        self.root.update()
    
    def _build_main(self):
        self._clear_root()
        
        # Load gender-specific products
        user_gender = self.db.get_user_gender(self.username)
        if   user_gender:
            self.products = self.db.products(gender=user_gender)
        else:
            self.products = self.db.products()
        
        # Update product mappings
        self.fid_to_product = {p["fiducial_id"]: p for p in self.products}
        self.sku_to_product = {p["sku"]: p for p in self.products}
        
        # Reload images for filtered products
        self._load_images()
        
        # Capture and save UI screenshot for this user (after UI is built)
        # ONLY capture for customer accounts, not admin
        if not self.db.is_admin(self.username):
            self.root.after(1000, self._capture_and_save_ui_screenshot)  # Delay to ensure UI is fully rendered

        self.root.columnconfigure(0, weight=3)
        self.root.columnconfigure(1, weight=2)
        self.root.rowconfigure(0, weight=1)

        # Modern vintage theme colors - warm, readable
        user_gender = self.db.get_user_gender(self.username)
        if   user_gender == "male":
            bg_color = "#F5F1E8"  # Warm cream
            accent = "#4A7C7E"  # Vintage teal
            shape_color = "#E8E0D8"  # Light beige
            text_color = "#3D2F1F"  # Dark brown
        elif user_gender == "female":
            bg_color = "#F5F1E8"  # Warm cream
            accent = "#8B5A5A"  # Vintage burgundy
            shape_color = "#E8E0D8"  # Light beige
            text_color = "#3D2F1F"  # Dark brown
        else:
            bg_color = "#F5F1E8"  # Warm cream
            accent = "#6B8E6B"  # Vintage green
            shape_color = "#E8E0D8"  # Light beige
            text_color = "#3D2F1F"  # Dark brown
        
        # Store text_color as instance variable for use in _draw_base
        self.text_color = text_color
        
        # Set root background
        self.root.configure(bg=bg_color)

        self.left = tk.Frame(self.root, bg=bg_color, padx=10, pady=10)
        
        # Right side with scrollbar
        right_container = tk.Frame(self.root, bg=bg_color)
        right_scrollbar = ttk.Scrollbar(right_container, orient="vertical")
        right_canvas = tk.Canvas(right_container, bg=bg_color, highlightthickness=0, 
                                yscrollcommand=right_scrollbar.set)
        right_scrollbar.config(command=right_canvas.yview)
        
        self.right = ttk.Frame(right_canvas, padding=10)
        right_canvas_window = right_canvas.create_window((0, 0), window=self.right, anchor="nw")
        
        def configure_right_scroll(event):
            right_canvas.configure(scrollregion=right_canvas.bbox("all"))
            # Keep canvas width same as frame
            canvas_width = event.width
            right_canvas.itemconfig(right_canvas_window, width=canvas_width)
        
        self.right.bind("<Configure>", configure_right_scroll)
        right_canvas.bind("<Configure>", lambda e: right_canvas.itemconfig(right_canvas_window, width=e.width))
        
        # Mousewheel scrolling for right panel
        def _on_right_mousewheel(event):
            right_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        right_canvas.bind_all("<MouseWheel>", _on_right_mousewheel)
        
        self.left.grid(row=0, column=0, sticky="nsew")
        right_container.grid(row=0, column=1, sticky="nsew")
        right_canvas.pack(side="left", fill="both", expand=True)
        right_scrollbar.pack(side="right", fill="y")
        
        # Style frames with theme colors
        try:
            style = ttk.Style()
            style.configure("Theme.TFrame", background=bg_color)
            style.configure("Theme.TLabel", background=bg_color, foreground=accent)
            style.configure("Theme.TLabelFrame", background=bg_color, foreground=accent)
            style.configure("Theme.TButton", background=accent, foreground="white")
            self.left.configure(style="Theme.TFrame")
            self.right.configure(style="Theme.TFrame")
        except:
            pass

        # LEFT: Canvas + status with colorful styling
        self.left.rowconfigure(0, weight=1)
        self.left.rowconfigure(1, weight=0)
        self.left.columnconfigure(0, weight=1)

        # Set canvas background with original colors
        if   user_gender == "male":
            canvas_bg = "#FFFFFF"  # White
            border_color = "#2196F3"
        elif user_gender == "female":
            canvas_bg = "#FFFFFF"  # White
            border_color = "#E91E63"
        else:
            canvas_bg = "#FFFFFF"  # White
            border_color = "#9E9E9E"
        
        # Create a frame with border for the canvas
        canvas_frame = tk.Frame(self.left, bg=border_color, bd=3, relief="raised")
        canvas_frame.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        canvas_frame.rowconfigure(0, weight=1)
        canvas_frame.columnconfigure(0, weight=1)
        
        self.canvas = tk.Canvas(canvas_frame, bg=canvas_bg, highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")

        # Status bar with colorful styling
        status_frame = tk.Frame(self.left, bg=accent, height=30)
        status_frame.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        status_frame.grid_propagate(False)
        
        self.status = tk.Label(status_frame, text="Ready", anchor="w", 
                              bg=accent, fg="white", font=("Arial", 10, "bold"), padx=10)
        self.status.pack(fill="both", expand=True)

        # RIGHT: Camera preview + cart CRUD + buttons
        # Camera always visible at row 0, cart at row 1
        self.right.rowconfigure(0, weight=0)  # Camera - fixed size, no expansion
        self.right.rowconfigure(1, weight=1)  # Cart - can expand
        self.right.rowconfigure(2, weight=0)  # Bottom buttons - fixed size
        self.right.rowconfigure(3, weight=0)
        self.right.rowconfigure(4, weight=0)
        self.right.columnconfigure(0, weight=1)

        # Camera preview with colorful border - ALWAYS VISIBLE
        preview_frame = tk.Frame(self.right, bg=accent, bd=2, relief="raised")
        preview_frame.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        preview_frame.pack_propagate(False)  # Prevent frame from shrinking
        preview_frame.configure(height=300)  # Fixed height for camera preview
        
        preview_label = tk.Label(preview_frame, text="📷 Camera Feed", 
                                bg=accent, fg="white", font=("Arial", 11, "bold"), pady=8)
        preview_label.pack(fill="x")
        
        # Camera preview - use Canvas like the old UI (more reliable, no popup windows)
        self.preview2 = tk.Canvas(preview_frame, width=460, height=260, bg="#E0E0E0", highlightthickness=0)
        self.preview2.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        
        # Initialize with placeholder text
        try:
            self.preview2.create_text(230, 130, text="Initializing camera...", fill='#666', font=("Arial", 12), anchor="center")
            print("Camera preview canvas initialized and visible")
        except Exception as e:
            print(f"Error creating camera placeholder: {e}")

        # Cart - only visible when holding TUIO object
        self.cart_frame_outer = tk.Frame(self.right, bg=accent, bd=2, relief="raised")
        self.cart_frame_outer.grid(row=1, column=0, sticky="nsew", pady=(0, 12))
        self.cart_frame_outer.rowconfigure(0, weight=1)
        self.cart_frame_outer.columnconfigure(0, weight=1)
        self.cart_frame_outer.grid_remove()  # Hidden by default, shown when TUIO object detected
        
        cart_header = tk.Label(self.cart_frame_outer, text="🛒 Shopping Cart", 
                              bg=accent, fg="white", font=("Arial", 12, "bold"), pady=8)
        cart_header.pack(fill="x")
        
        cart = tk.Frame(self.cart_frame_outer, bg="#FFFFFF")
        cart.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        cart.rowconfigure(0, weight=1)  # Make cart bigger
        cart.columnconfigure(0, weight=1)
        
        self.cart_frame = cart  # Keep reference for compatibility

        # Use Text widget with fixed-width font for table display (LARGER when visible)
        self.cart_list = tk.Text(cart, wrap=tk.NONE, font=("Courier", 10), height=18, 
                                bg="#FFFFFF", fg="#3D2F1F", insertbackground="#3D2F1F")
        scrollbar_cart = tk.Scrollbar(cart, orient="vertical", command=self.cart_list.yview)
        self.cart_list.configure(yscrollcommand=scrollbar_cart.set)
        self.cart_list.grid(row=0, column=0, sticky="nsew", padx=8, pady=4)
        scrollbar_cart.grid(row=0, column=1, sticky="ns", pady=4)

        # Gesture controls info label (no buttons - all gesture-based) - dark text for clarity
        self.cart_gesture_label = tk.Label(cart, text="👆 Thumbs Up: Select | 👇 Thumbs Down: Delete | ✊ Closed Hand: Update | 👍 Again: Checkout", 
                                           bg="#FAF8F3", fg="#5C4A3A", font=("Arial", 9, "bold"), wraplength=400)
        self.cart_gesture_label.grid(row=1, column=0, columnspan=2, padx=8, pady=4, sticky="ew")

        bottom = tk.Frame(self.right, bg=shape_color, bd=2, relief="raised")
        bottom.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        
        logout_btn = tk.Button(bottom, text="🚪 Logout", command=self.logout,
                              bg="#8B5A5A", fg="#FFFFFF", font=("Arial", 10, "bold"),
                              activebackground="#7A4A4A", activeforeground="#FFFFFF",
                              relief="raised", cursor="hand2", bd=4, padx=10, pady=5)
        logout_btn.pack(side="right", padx=5)
        
        # Context awareness display - dark text for clarity
        self.context_label = tk.Label(self.right, text="", bg=bg_color, fg="#5C4A3A", font=("Arial", 9, "italic"), wraplength=300)
        self.context_label.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        
        # Recommendations display
        rec_frame = tk.LabelFrame(self.right, text="Recommendations (Context-Aware)", bg=bg_color, fg=text_color, font=("Arial", 10, "bold"))
        rec_frame.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        self.recommendations_label = tk.Label(rec_frame, text="No recommendations yet", bg=bg_color, fg="#5C4A3A", font=("Arial", 9))
        self.recommendations_label.pack(padx=8, pady=8)
        
        # Past Orders display with colorful styling
        orders_frame_outer = tk.Frame(self.right, bg=shape_color, bd=2, relief="raised")
        orders_frame_outer.grid(row=5, column=0, sticky="ew", pady=(8, 0))
        orders_frame_outer.columnconfigure(0, weight=1)
        
        orders_header = tk.Label(orders_frame_outer, text="📋 Past Orders", 
                                bg=shape_color, fg="white", font=("Arial", 11, "bold"), pady=5)
        orders_header.grid(row=0, column=0, sticky="ew")
        
        orders_frame = tk.LabelFrame(orders_frame_outer, text="", bg=bg_color)
        orders_frame.grid(row=1, column=0, sticky="ew", padx=3, pady=(0, 3))
        self.orders_list = tk.Listbox(orders_frame, height=4, font=("Arial", 9), bg="#FFFFFF", fg="#3D2F1F")
        orders_scrollbar = tk.Scrollbar(orders_frame, orient="vertical", command=self.orders_list.yview)
        self.orders_list.configure(yscrollcommand=orders_scrollbar.set)
        self.orders_list.pack(side="left", fill="both", expand=True, padx=8, pady=8)
        orders_scrollbar.pack(side="right", fill="y", pady=8)
        tk.Button(orders_frame, text="Order Again", command=self.order_again,
                 bg="#4A7C7E", fg="#FFFFFF", font=("Arial", 10, "bold"),
                 relief="raised", cursor="hand2", bd=3).pack(pady=5)

        # Ensure camera is open immediately when main interface is built
        if   self.vision.cap is None or not self.vision.cap.isOpened():
            print("Camera not open, retrying...")
            success = self.vision.retry_camera()
            if   success:
                self.camera_available = True
                print(f"✓ Camera opened on index {self.vision.cam_index}")
            else:
                self.camera_available = False
                print("⚠ Camera not available")

        self.canvas.bind("<Configure>", lambda e: self._draw_base())
        self._draw_base()
        self.refresh_cart()
        self._refresh_past_orders()

        # Start main loop immediately
        self.root.after(100, self._main_loop)  # Start faster (100ms instead of waiting for FPS)
    
    def _update_camera_preview(self, frame_with_skeleton):
        """Update camera preview canvas with frame or error message"""
        if not hasattr(self, 'preview2'):
            return
        try:
            if not self.preview2.winfo_exists():
                return
        except:
            return
        
        try:
            # Ensure root window exists before creating images
            try:
                if not hasattr(self, 'root') or not self.root.winfo_exists():
                    return
            except:
                return
            
            # Ensure we have a valid frame to display
            if frame_with_skeleton is not None and hasattr(frame_with_skeleton, 'size') and frame_with_skeleton.size > 0:
                try:
                    rgb = cv2.cvtColor(frame_with_skeleton, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(rgb).resize((460, 260))
                    # Create PhotoImage with explicit master to ensure root window is set
                    imgtk = ImageTk.PhotoImage(image=img, master=self.root)
                    # Keep reference on instance to prevent garbage collection
                    if not hasattr(self, '_preview2_images'):
                        self._preview2_images = []
                    self._preview2_images.append(imgtk)  # Keep reference
                    # Only keep last 2 images to prevent memory buildup
                    if len(self._preview2_images) > 2:
                        self._preview2_images.pop(0)
                    # Clear canvas and draw new image
                    self.preview2.delete("all")
                    self.preview2.create_image(230, 130, image=imgtk, anchor="center")
                    self.preview2.update_idletasks()  # Force update
                except Exception as e:
                    print(f"Error converting frame to image: {e}")
                    try:
                        if self.preview2.winfo_exists():
                            self.preview2.delete("all")
                            self.preview2.create_text(230, 130, text="Camera feed error", fill='#FF0000', font=("Arial", 12, "bold"), anchor="center")
                    except:
                        pass
            else:
                # Show error message if frame is invalid or None
                self.preview2.delete("all")
                if frame_with_skeleton is None:
                    # Camera not available
                    self.preview2.create_text(230, 100, text="Camera not available", fill='#666', font=("Arial", 12), anchor="center")
                    self.preview2.create_text(230, 130, text="(reacTIVision using it)", fill='#666', font=("Arial", 10), anchor="center")
                    self.preview2.create_text(230, 160, text="TUIO still works!", fill='#666', font=("Arial", 10), anchor="center")
                else:
                    # Frame invalid
                    self.preview2.create_text(230, 130, text="Camera feed unavailable", fill='#FF0000', font=("Arial", 12, "bold"), anchor="center")
                self.preview2.update_idletasks()  # Force update
        except tk.TclError:
            # Widget might have been destroyed
            pass
        except Exception as e:
            print(f"Error updating camera preview: {e}")
            try:
                if self.preview2.winfo_exists():
                    self.preview2.delete("all")
                    error_msg = str(e)[:50] if len(str(e)) > 50 else str(e)
                    self.preview2.create_text(230, 120, text="Camera error:", fill='#FF0000', font=("Arial", 12, "bold"), anchor="center")
                    self.preview2.create_text(230, 140, text=error_msg, fill='#FF0000', font=("Arial", 10), anchor="center")
            except:
                pass  # If even this fails, just continue
    
    def _detect_product_in_frame(self, frame):
        """Detect products in camera frame using template matching"""
        if   not hasattr(self, 'product_templates') or not self.product_templates or frame is None:
            return None
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        best_match_sku = None
        best_match_score = 0.5  # Minimum threshold for matching
        
        # Try matching each product template (only products in database - 15 items)
        for sku, template in self.product_templates.items():
            # Verify this SKU exists in database (double check - only 15 items in assets)
            if   sku not in self.sku_to_product:
                continue  # Skip if not in database
            
            # Template matching - check if template is smaller than frame
            if   template.shape[0] > gray.shape[0] or template.shape[1] > gray.shape[1]:
                continue  # Skip if template is larger than frame
            
            result = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)
            
            # If this match is better than previous best
            if   max_val > best_match_score:
                best_match_score = max_val
                best_match_sku = sku
                # Debug: print best match so far
                if   max_val > 0.5:  # Print if above 50% match
                    print(f"  Product match: {sku} = {max_val:.3f} (location: {max_loc})")
        
        # Only return if match is confident enough AND product exists in database
        # Lowered threshold to 0.70 for better detection (was 0.75, too strict for photos)
        # Added debug output to help diagnose detection issues
        if   best_match_sku:
            print(f"Best match: {best_match_sku} with score {best_match_score:.3f} (threshold: 0.70)")
        
        if   best_match_score > 0.70 and best_match_sku and best_match_sku in self.sku_to_product:
            print(f"✓ Product detected: {best_match_sku} (confidence: {best_match_score:.3f})")
            return best_match_sku
        elif best_match_score > 0.5:
            print(f"⚠ Product match too low: {best_match_sku} (score: {best_match_score:.3f}, need >0.70)")
        
        return None

    def _draw_pointer_on_all_popups(self, hand_x, hand_y):
        """Draw pointer on all open popup windows (Toplevel windows) - NO transparent layers"""
        from app.universal_pointer import UniversalPointer
        if not hasattr(self, 'pointer_ids'):
            self.pointer_ids = {}
        
        # Draw on cart selection window
        if hasattr(self, 'cart_selection_window') and self.cart_selection_window:
            try:
                if self.cart_selection_window.winfo_exists():
                    # Find or create canvas
                    canvas = None
                    for widget in self.cart_selection_window.winfo_children():
                        if isinstance(widget, tk.Canvas):
                            canvas = widget
                            break
                    if canvas:
                        pointer_key = f'cart_selection_{id(canvas)}'
                        self.pointer_ids[pointer_key] = UniversalPointer.draw_pointer_on_canvas(
                            canvas, hand_x, hand_y, self.pointer_ids.get(pointer_key)
                        )
            except:
                pass
        
        # Draw on cart action window
        if hasattr(self, 'cart_action_window') and self.cart_action_window:
            try:
                if self.cart_action_window.winfo_exists():
                    canvas = None
                    for widget in self.cart_action_window.winfo_children():
                        if isinstance(widget, tk.Canvas):
                            canvas = widget
                            break
                    if canvas:
                        pointer_key = f'cart_action_{id(canvas)}'
                        self.pointer_ids[pointer_key] = UniversalPointer.draw_pointer_on_canvas(
                            canvas, hand_x, hand_y, self.pointer_ids.get(pointer_key)
                        )
            except:
                pass
        
        # Draw on cart quantity window
        if hasattr(self, 'cart_quantity_window') and self.cart_quantity_window:
            try:
                if self.cart_quantity_window.winfo_exists():
                    canvas = None
                    for widget in self.cart_quantity_window.winfo_children():
                        if isinstance(widget, tk.Canvas):
                            canvas = widget
                            break
                    if canvas:
                        pointer_key = f'cart_quantity_{id(canvas)}'
                        self.pointer_ids[pointer_key] = UniversalPointer.draw_pointer_on_canvas(
                            canvas, hand_x, hand_y, self.pointer_ids.get(pointer_key)
                        )
            except:
                pass
        
        # Draw on checkout window
        if hasattr(self, 'checkout_window_open') and self.checkout_window_open:
            try:
                # Find checkout window
                for child in self.root.winfo_children():
                    if isinstance(child, tk.Toplevel):
                        try:
                            if child.title() == "Checkout Receipt":
                                # Find canvas in checkout window
                                for widget in child.winfo_children():
                                    if isinstance(widget, tk.Canvas):
                                        pointer_key = f'checkout_{id(widget)}'
                                        self.pointer_ids[pointer_key] = UniversalPointer.draw_pointer_on_canvas(
                                            widget, hand_x, hand_y, self.pointer_ids.get(pointer_key)
                                        )
                                        break
                        except:
                            pass
            except:
                pass
        
        # Draw on ALL other Toplevel windows (generic - covers all popups)
        for child in self.root.winfo_children():
            if isinstance(child, tk.Toplevel):
                try:
                    if child.winfo_exists():
                        # Skip known windows we already handled
                        if (hasattr(self, 'cart_selection_window') and child == self.cart_selection_window) or \
                           (hasattr(self, 'cart_action_window') and child == self.cart_action_window) or \
                           (hasattr(self, 'cart_quantity_window') and child == self.cart_quantity_window):
                            continue
                        
                        # Find canvas in this window
                        for widget in child.winfo_children():
                            if isinstance(widget, tk.Canvas):
                                pointer_key = f'popup_{id(widget)}'
                                self.pointer_ids[pointer_key] = UniversalPointer.draw_pointer_on_canvas(
                                    widget, hand_x, hand_y, self.pointer_ids.get(pointer_key)
                                )
                                break
                except:
                    pass
    
    # =========================
    # Drawing (menu + cart)
    # =========================
    def _draw_base(self):
        self.canvas.delete("all")
        # Note: eye_tracker tag will be added in _main_loop after _draw_base()
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()

        # Menu centre - centered on canvas
        self.cx = w // 2  # Centered horizontally
        self.cy = h // 2  # Centered vertically
        self.R = min(w, h) * 0.35  # Slightly smaller radius for better fit

        # Cart rectangle removed - cart is now only in the right panel
        # No cart rectangle on canvas anymore
        self.cart_rect = (0, 0, 0, 0)  # Dummy rect for compatibility

        # Circular menu ring - show/hide based on show_menu flag
        # Menu disappears when holding item, reappears after adding to cart
        if  self.show_menu:
            # Outer ring with visible color
            ring_outline = "#4A4A5C"  # Lighter outline for visibility on dark background
            self.canvas.create_oval(
                self.cx - self.R, self.cy - self.R,
                self.cx + self.R, self.cy + self.R,
                outline=ring_outline, width=3
            )

            # Menu items around the ring (static, no spinning)
            self.item_positions = []
            n = len(self.products)
            step = 360.0 / n

            for i, p in enumerate(self.products):
                ang = math.radians(self.menu_angle + i * step)
                x = self.cx + math.cos(ang) * (self.R * 0.78)
                y = self.cy - math.sin(ang) * (self.R * 0.78)

                self.item_positions.append((p["sku"], x, y))

                self.canvas.create_image(x, y, image=self.img_cache[p["sku"]])
                # Use text_color for product names to ensure visibility
                canvas_text_color = getattr(self, 'text_color', "#333")
                self.canvas.create_text(x, y + 60, text=p["name"], font=("Arial", 11, "bold"), fill=canvas_text_color)

            # Green circle indicator - ONLY show when TUIO OR camera detects a product
            # TUIO: moves around ring according to TUIO angle
            # Camera: appears around detected product
            self.indicator_sku = None
            # Only show green circle if TUIO object is actually detected AND we have a valid indicator angle/SKU
            # Only show green circle if TUIO object is actually detected AND we have valid angle (not 0)
            if  self.tuio_object_detected and self.indicator_angle is not None and self.indicator_angle != 0.0:
                # TUIO mode: green circle follows TUIO angle (restore original TUIO behavior)
                ix = self.cx + math.cos(self.indicator_angle) * (self.R * 0.78)
                iy = self.cy - math.sin(self.indicator_angle) * (self.R * 0.78)
                self.canvas.create_oval(
                    ix - 60, iy - 60, ix + 60, iy + 60,
                    outline="#00ff00", width=3
                )
                # Figure out which menu item is closest to the indicator
                self.indicator_sku = self._nearest_menu_sku(ix, iy)
            elif hasattr(self, 'camera_indicator_sku') and self.camera_indicator_sku and not self.tuio_object_detected:
                # Camera detection mode: green circle appears around detected product
                # Only show if product is in database
                if  self.camera_indicator_sku in self.sku_to_product:
                    # Find the product's position in the menu
                    for i, p in enumerate(self.products):
                        if  p["sku"] == self.camera_indicator_sku:
                            # Calculate position of this product in the menu
                            n = len(self.products)
                            step = 360.0 / n
                            ang = math.radians(self.menu_angle + i * step)
                            ix = self.cx + math.cos(ang) * (self.R * 0.78)
                            iy = self.cy - math.sin(ang) * (self.R * 0.78)
                            # Draw green circle around detected product
                            self.canvas.create_oval(
                                ix - 60, iy - 60, ix + 60, iy + 60,
                                outline="#00ff00", width=3
                            )
                            self.indicator_sku = self.camera_indicator_sku
                            break
        else:
            # Menu hidden - no item positions
            self.item_positions = []
            self.indicator_sku = None

    def _nearest_menu_sku(self, px, py):
        # px,py are canvas pixels
        best_sku, best_d = None, 1e18
        for sku, x, y in self.item_positions:
            d = (px - x) ** 2 + (py - y) ** 2
            if   d < best_d:
                best_d = d
                best_sku = sku
        return best_sku

    # =========================
    # Cart CRUD
    # =========================
    def refresh_cart(self):
        self.cart_list.delete("1.0", tk.END)
        items = self.db.cart_items(self.username)
        
        if  items:
            # Header row with numbering
            header = f'{"#":<4} {"ID":<6} {"Item Name":<20} {"Qty":<6} {"Price":<10} {"Subtotal":<10}\n'
            self.cart_list.insert("1.0", header)
            self.cart_list.insert(tk.END, "-" * 75 + "\n")
            
            total = 0.0
            for idx, it in enumerate(items[:5], start=1):  # Only show first 5 items with numbers
                subtotal = it["qty"] * it["price"]
                total += subtotal
                # Highlight selected item
                prefix = ">>> " if self.selected_cart_item_index == idx else "    "
                row = f'{prefix}{idx:<4} {it["id"]:<6} {it["name"]:<20} {it["qty"]:<6} £{it["price"]:<9.2f} £{subtotal:<9.2f}\n'
                self.cart_list.insert(tk.END, row)
            
            # Show remaining items without numbers if more than 5
            if   len(items) > 5:
                self.cart_list.insert(tk.END, f"\n... and {len(items) - 5} more items (gesture controls work for first 5)\n")
            
            self.cart_list.insert(tk.END, "-" * 75 + "\n")
            self.cart_list.insert(tk.END, f'{"TOTAL":<6} {"":<20} {"":<6} {"":<10} £{total:.2f}\n')
        else:
            self.cart_list.insert("1.0", "Cart is empty")

        # Order again (client preference)
        sku, c = self.db.top_repeat(self.username)
        if   sku:
            name = self.sku_to_product[sku]["name"]
            self.status.config(text=f"User: {self.username} | Order again: {name} (x{c})")
    
    def _handle_cart_gestures(self, v, now_ms):
        """Handle gesture-based cart controls - Only works when cart_mode_active is True"""
        import time
        CART_GESTURE_COOLDOWN = 1000  # 1 second cooldown between gestures
        
        # FIRST: Check if we need to activate cart mode (hold thumbs up for 2 seconds)
        if not self.cart_mode_active:
            # Check for thumbs up gesture - need to detect it from hand landmarks
            thumbs_up_detected = False
            if v.get("hand_landmarks"):
                # Check if thumbs up using MediaPipe hand detection
                hand_landmarks = v.get("hand_landmarks")
                if len(hand_landmarks) >= 5:
                    # Thumb tip (4) should be above thumb IP (3), and other fingers folded
                    thumb_tip = hand_landmarks[4]
                    thumb_ip = hand_landmarks[3]
                    # Check if other fingers are folded
                    fingers_folded = all(
                        hand_landmarks[i].y > hand_landmarks[i-2].y
                        for i in [8, 12, 16, 20] if i < len(hand_landmarks)
                    )
                    thumbs_up_detected = thumb_tip.y < thumb_ip.y and fingers_folded
            
            if thumbs_up_detected:  # Thumbs up detected
                if self.cart_mode_hold_start is None:
                    self.cart_mode_hold_start = time.time()
                else:
                    hold_duration = time.time() - self.cart_mode_hold_start
                    # Show progress
                    if hasattr(self, 'cart_gesture_label'):
                        progress = min(hold_duration / 2.0, 1.0) * 100
                        self.cart_gesture_label.config(
                            text=f"Hold thumbs up for 2 seconds to enter cart mode... ({progress:.0f}%)", 
                            fg="#FF6B00"
                        )
                    # Activate cart mode after 2 seconds
                    if hold_duration >= 2.0:
                        self.cart_mode_active = True
                        self.cart_mode_hold_start = None
                        print("✓ Cart mode activated! You can now use cart gestures.")
                        if hasattr(self, 'cart_gesture_label'):
                            self.cart_gesture_label.config(
                                text="✓ Cart mode active! 👆 Thumbs Up: Select | 👇 Thumbs Down: Delete | ✊ Closed Hand: Update", 
                                fg="#4CAF50"
                            )
            else:
                # Thumbs not up - reset hold timer
                self.cart_mode_hold_start = None
                if hasattr(self, 'cart_gesture_label') and not self.cart_mode_active:
                    self.cart_gesture_label.config(
                        text="👆 Hold thumbs up for 2 seconds to enter cart mode", 
                        fg="#666"
                    )
            return  # Don't process cart gestures until cart mode is active
        
        # Cooldown check
        if   now_ms - self.last_cart_gesture_time < CART_GESTURE_COOLDOWN:
            return
        
        # Thumbs up: Ask for item number to select (only if not in action/edit mode)
        if   v.get("thumbs_confirmed", False):
            if   not self.cart_selection_mode and not self.cart_action_mode and not self.cart_update_mode:
                # Enter selection mode - immediately ask for item number
                self.cart_selection_mode = True
                self.last_cart_gesture_time = now_ms
                print("✓ Thumbs up detected - please show finger count (1-5) to select item number")
                if   hasattr(self, 'cart_gesture_label'):
                    self.cart_gesture_label.config(text="👆 Please show finger count (1-5) to select item number", fg="#FF6B00")
                # Show visible selection panel
                self._show_cart_selection_panel()
                self.refresh_cart()
        
        # Finger count (1-5): Select item in selection mode (after thumbs up) - with 2 second hold
        if   self.cart_selection_mode and not self.cart_update_mode:
            import time
            finger_count = v.get("finger_count", 0)
            if   1 <= finger_count <= 5:
                items = self.db.cart_items(self.username)
                if   finger_count <= len(items):
                    # Check if same finger count is being held
                    if   self.cart_selection_detected_finger == finger_count:
                        # Same finger count - check hold time
                        if   self.cart_selection_hold_start is None:
                            self.cart_selection_hold_start = time.time()
                        else:
                            hold_duration = time.time() - self.cart_selection_hold_start
                            # Update selection panel with progress
                            if   self.cart_selection_window and self.cart_selection_window.winfo_exists():
                                progress = min(hold_duration / 2.0, 1.0) * 100
                                try:
                                    if   hasattr(self, '_cart_selection_progress_label'):
                                        self._cart_selection_progress_label.config(text=f"Hold for 2 seconds... ({progress:.0f}%)")
                                except:
                                    pass
                            
                            # Confirm after 2 seconds
                            if   hold_duration >= 2.0:
                                self.selected_cart_item_index = finger_count
                                self.cart_selection_mode = False  # Exit selection mode after selecting
                                self.cart_selection_hold_start = None
                                self.cart_selection_detected_finger = None
                                self.last_cart_gesture_time = now_ms
                                print(f"✓ Selected cart item #{finger_count} (confirmed after 2s hold)")
                                # Close selection panel
                                if   self.cart_selection_window and self.cart_selection_window.winfo_exists():
                                    self.cart_selection_window.destroy()
                                self.cart_selection_window = None
                                # Enter action mode - ask what to do (delete or edit)
                                self.cart_action_mode = True
                                self._show_cart_action_panel()
                                if   hasattr(self, 'cart_gesture_label'):
                                    self.cart_gesture_label.config(text=f"✓ Item #{finger_count} selected | 👇 Delete (2s) | ✊ Edit (2s)", fg="#2196F3")
                                self.refresh_cart()
                    else:
                        # Different finger count - reset hold timer
                        self.cart_selection_detected_finger = finger_count
                        self.cart_selection_hold_start = time.time()
                        # Update selection panel
                        if   self.cart_selection_window and self.cart_selection_window.winfo_exists():
                            self._update_cart_selection_panel(finger_count)
            else:
                # Finger count changed or invalid - reset
                if   self.cart_selection_detected_finger is not None:
                    self.cart_selection_detected_finger = None
                    self.cart_selection_hold_start = None
                    if   self.cart_selection_window and self.cart_selection_window.winfo_exists():
                        self._update_cart_selection_panel(0)
        
        # Action mode: After item selected, wait for delete (thumbs down) or edit (closed hand) with 2s hold
        if   self.cart_action_mode and self.selected_cart_item_index is not None:
            import time
            
            # Thumbs down: Delete selected item (with 2s hold)
            if   v.get("thumbs_down", False):
                if   self.cart_action_hold_start is None:
                    self.cart_action_hold_start = time.time()
                    if   self.cart_action_window and self.cart_action_window.winfo_exists():
                        self._update_cart_action_panel("delete", 0)
                else:
                    hold_duration = time.time() - self.cart_action_hold_start
                    if   self.cart_action_window and self.cart_action_window.winfo_exists():
                        progress = min(hold_duration / 2.0, 1.0) * 100
                        self._update_cart_action_panel("delete", progress)
                    
                    # Confirm delete after 2 seconds
                    if   hold_duration >= 2.0:
                        items = self.db.cart_items(self.username)
                        if   1 <= self.selected_cart_item_index <= len(items):
                            item = items[self.selected_cart_item_index - 1]
                            cart_id = item["id"]
                            self.db.cart_delete(cart_id)
                            self.last_cart_gesture_time = now_ms
                            print(f"✓ Deleted cart item #{self.selected_cart_item_index} (confirmed after 2s hold)")
                            # Reset everything
                            self.selected_cart_item_index = None
                            self.cart_selection_mode = False
                            self.cart_action_mode = False
                            self.cart_action_hold_start = None
                            self.cart_selection_hold_start = None
                            self.cart_selection_detected_finger = None
                            # Close action panel
                            if   self.cart_action_window and self.cart_action_window.winfo_exists():
                                self.cart_action_window.destroy()
                            self.cart_action_window = None
                            self.refresh_cart()
                            if   hasattr(self, 'cart_gesture_label'):
                                self.cart_gesture_label.config(text="👆 Thumbs Up: Select | 👇 Thumbs Down: Delete | ✊ Closed Hand: Update | 👍 Again: Checkout")
            
            # Closed hand: Enter edit mode (with 2s hold)
            elif v.get("hand_closed", False) and not self.cart_update_mode:
                if   self.cart_action_hold_start is None:
                    self.cart_action_hold_start = time.time()
                    if   self.cart_action_window and self.cart_action_window.winfo_exists():
                        self._update_cart_action_panel("edit", 0)
                else:
                    hold_duration = time.time() - self.cart_action_hold_start
                    if   self.cart_action_window and self.cart_action_window.winfo_exists():
                        progress = min(hold_duration / 2.0, 1.0) * 100
                        self._update_cart_action_panel("edit", progress)
                    
                    # Confirm edit after 2 seconds
                    if   hold_duration >= 2.0:
                        self.cart_action_mode = False
                        self.cart_update_mode = True
                        self.cart_action_hold_start = None
                        self.last_cart_gesture_time = now_ms
                        print(f"✓ Edit mode activated for item #{self.selected_cart_item_index} - show finger count for quantity")
                        # Close action panel
                        if   self.cart_action_window and self.cart_action_window.winfo_exists():
                            self.cart_action_window.destroy()
                        self.cart_action_window = None
                        if   hasattr(self, 'cart_gesture_label'):
                            self.cart_gesture_label.config(text=f"✊ Edit Mode: Show finger count for quantity, hold 2s to update")
                        # Start quantity detection
                        self._ask_cart_quantity_update()
            else:
                # Reset hold timer if gesture changed
                if   self.cart_action_hold_start is not None:
                    self.cart_action_hold_start = None
                    if   self.cart_action_window and self.cart_action_window.winfo_exists():
                        self._update_cart_action_panel("waiting", 0)
        
        # Quantity update detection (when in edit mode) - uses main loop vision data
        if   self.cart_update_mode and self.cart_quantity_detection_active:
            import time
            finger_count = v.get("finger_count", 0)
            if   1 <= finger_count <= 8:
                self.cart_quantity_detected = finger_count
                if   self.cart_quantity_label:
                    self.cart_quantity_label.config(text=f"Quantity: {finger_count}")
                
                # Check for 2-second hold
                now = time.time()
                if   self.cart_quantity_hold_start is None:
                    self.cart_quantity_hold_start = now
                else:
                    hold_duration = now - self.cart_quantity_hold_start
                    if   self.cart_quantity_progress_label:
                        progress = min(hold_duration / 2.0, 1.0) * 100
                        self.cart_quantity_progress_label.config(text=f"Hold for 2 seconds... ({progress:.0f}%)", fg="#FF6B00")
                    
                    if   hold_duration >= 2.0:  # 2 second hold
                        # Quantity confirmed
                        qty = self.cart_quantity_detected
                        self.db.cart_update_qty(self.cart_quantity_cart_id, qty)
                        self.cart_quantity_detection_active = False
                        self.cart_update_mode = False
                        self.selected_cart_item_index = None
                        self.cart_selection_mode = False
                        self.cart_action_mode = False
                        self.cart_quantity_hold_start = None
                        self.cart_quantity_detected = 0
                        self.refresh_cart()
                        self._show_auto_dismiss_popup("Success", f"Updated quantity to {qty}!")
                        if   hasattr(self, 'cart_gesture_label'):
                            self.cart_gesture_label.config(text="👆 Thumbs Up: Select | 👇 Thumbs Down: Delete | ✊ Closed Hand: Update | 👍 Again: Checkout")
                        if   self.cart_quantity_window and self.cart_quantity_window.winfo_exists():
                            self.cart_quantity_window.destroy()
                        self.cart_quantity_window = None
                        self.cart_quantity_label = None
                        self.cart_quantity_progress_label = None
                        self.cart_quantity_cart_id = None
            else:
                # Reset hold timer if finger count changes
                self.cart_quantity_hold_start = None
                if   self.cart_quantity_progress_label:
                    self.cart_quantity_progress_label.config(text="Waiting for finger count...", fg="#666666")
        
        # Thumbs up hold for 2 seconds: Checkout (when cart mode is active)
        if self.cart_mode_active and not self.cart_action_mode and not self.cart_update_mode:
            thumbs_up_detected = False
            if v.get("hand_landmarks"):
                hand_landmarks = v.get("hand_landmarks")
                if len(hand_landmarks) >= 5:
                    thumb_tip = hand_landmarks[4]
                    thumb_ip = hand_landmarks[3]
                    fingers_folded = all(
                        hand_landmarks[i].y > hand_landmarks[i-2].y
                        for i in [8, 12, 16, 20] if i < len(hand_landmarks)
                    )
                    thumbs_up_detected = thumb_tip.y < thumb_ip.y and fingers_folded
            
            if thumbs_up_detected:
                if not hasattr(self, 'checkout_hold_start') or self.checkout_hold_start is None:
                    self.checkout_hold_start = time.time()
                else:
                    hold_duration = time.time() - self.checkout_hold_start
                    # Show progress
                    if hasattr(self, 'cart_gesture_label'):
                        progress = min(hold_duration / 2.0, 1.0) * 100
                        self.cart_gesture_label.config(
                            text=f"Hold thumbs up for 2 seconds to checkout... ({progress:.0f}%)", 
                            fg="#FF6B00"
                        )
                    # Checkout after 2 seconds
                    if hold_duration >= 2.0:
                        items = self.db.cart_items(self.username)
                        if items:  # Only checkout if cart has items
                            self.checkout_hold_start = None
                            print(f"✓ Checkout triggered (thumbs up held for 2 seconds)")
                            self._checkout_popup()
                            # Reset selection mode
                            self.cart_selection_mode = False
                            self.selected_cart_item_index = None
                            if hasattr(self, 'cart_gesture_label'):
                                self.cart_gesture_label.config(text="👆 Thumbs Up: Select | 👇 Thumbs Down: Delete | ✊ Closed Hand: Update | 👍 Again: Checkout")
                        else:
                            self.checkout_hold_start = None
                            if hasattr(self, 'cart_gesture_label'):
                                self.cart_gesture_label.config(text="Cart is empty! Add items first.", fg="#FF0000")
            else:
                # Thumbs not up - reset hold timer
                self.checkout_hold_start = None
        
        # Legacy: Thumbs up again: Checkout (only if item is selected and not in action/edit mode)
        if   v.get("thumbs_confirmed", False) and self.selected_cart_item_index is not None and not self.cart_action_mode and not self.cart_update_mode:
            self.last_cart_gesture_time = now_ms
            print(f"✓ Checkout triggered (item {self.selected_cart_item_index} was selected)")
            self._checkout_popup()
            # Reset selection mode
            self.cart_selection_mode = False
            self.selected_cart_item_index = None
            if   hasattr(self, 'cart_gesture_label'):
                self.cart_gesture_label.config(text="👆 Thumbs Up: Select | 👇 Thumbs Down: Delete | ✊ Closed Hand: Update | 👍 Again: Checkout")
    
    def _show_cart_selection_panel(self):
        """Show visible panel for selecting cart item by number"""
        if   self.cart_selection_window and self.cart_selection_window.winfo_exists():
            return  # Already open
        
        win = tk.Toplevel(self.root)
        win.title("Select Cart Item")
        win.geometry("400x300")
        win.configure(bg="#E8F5E9")
        win.transient(self.root)
        win.grab_set()  # Make it modal
        
        # Center the window
        win.update_idletasks()
        x = (win.winfo_screenwidth() // 2) - (400 // 2)
        y = (win.winfo_screenheight() // 2) - (300 // 2)
        win.geometry(f"400x300+{x}+{y}")
        
        # Create canvas for pointer drawing
        pointer_canvas = tk.Canvas(win, bg="#E8F5E9", highlightthickness=0)
        pointer_canvas.place(x=0, y=0, relwidth=1, relheight=1)
        
        self.cart_selection_window = win
        
        header = tk.Label(win, text="Select Item Number", 
                         bg="#E8F5E9", fg="#2196F3", font=("Arial", 16, "bold"))
        header.pack(pady=20)
        
        instruction = tk.Label(win, text="Show finger count (1-5) and hold for 2 seconds", 
                            bg="#E8F5E9", fg="#2196F3", font=("Arial", 12))
        instruction.pack(pady=10)
        
        # Display detected finger count
        self._cart_selection_finger_label = tk.Label(win, text="Finger Count: -", 
                                                    bg="#E8F5E9", fg="#FF6B6B", 
                                                    font=("Arial", 24, "bold"))
        self._cart_selection_finger_label.pack(pady=20)
        
        # Progress label
        self._cart_selection_progress_label = tk.Label(win, text="Waiting for finger count...", 
                                                       bg="#E8F5E9", fg="#666", 
                                                       font=("Arial", 11))
        self._cart_selection_progress_label.pack(pady=10)
        
        # Show cart items
        items_frame = tk.Frame(win, bg="#E8F5E9")
        items_frame.pack(pady=10, padx=20, fill="both", expand=True)
        
        items = self.db.cart_items(self.username)
        items_text = "Cart Items:\n"
        for idx, it in enumerate(items[:5], start=1):
            items_text += f"{idx}. {it['name']} (Qty: {it['qty']})\n"
        
        items_label = tk.Label(items_frame, text=items_text, 
                              bg="#E8F5E9", fg="#2196F3", 
                              font=("Arial", 10), justify="left")
        items_label.pack()
    
    def _update_cart_selection_panel(self, finger_count):
        """Update the selection panel with current finger count"""
        if   not self.cart_selection_window or not self.cart_selection_window.winfo_exists():
            return
        
        if   finger_count == 0:
            self._cart_selection_finger_label.config(text="Finger Count: -", fg="#FF6B00")
            self._cart_selection_progress_label.config(text="Waiting for finger count...", fg="#666666")
        else:
            items = self.db.cart_items(self.username)
            if   1 <= finger_count <= len(items):
                item_name = items[finger_count - 1]["name"]
                self._cart_selection_finger_label.config(text=f"Finger Count: {finger_count}\n({item_name})", fg="#2196F3")
                if   self.cart_selection_hold_start:
                    import time
                    hold_duration = time.time() - self.cart_selection_hold_start
                    progress = min(hold_duration / 2.0, 1.0) * 100
                    self._cart_selection_progress_label.config(text=f"Hold for 2 seconds... ({progress:.0f}%)", fg="#FF6B00")
                else:
                    self._cart_selection_progress_label.config(text="Hold your finger count...", fg="#FF6B00")
            else:
                self._cart_selection_finger_label.config(text=f"Finger Count: {finger_count}\n(Invalid)", fg="#FF0000")
                self._cart_selection_progress_label.config(text="Please show 1-5 fingers", fg="#FF0000")
    
    def _show_cart_action_panel(self):
        """Show visible panel for selecting action (delete or edit) after item selection"""
        if   self.cart_action_window and self.cart_action_window.winfo_exists():
            return  # Already open
        
        win = tk.Toplevel(self.root)
        win.title("What to do?")
        win.geometry("400x300")
        win.configure(bg="#E8F5E9")
        win.transient(self.root)
        # Don't use grab_set() - it blocks camera updates
        
        # Center the window
        win.update_idletasks()
        x = (win.winfo_screenwidth() // 2) - (400 // 2)
        y = (win.winfo_screenheight() // 2) - (250 // 2)
        win.geometry(f"400x250+{x}+{y}")
        
        # Create canvas for pointer drawing
        pointer_canvas = tk.Canvas(win, bg="#E8F5E9", highlightthickness=0)
        pointer_canvas.place(x=0, y=0, relwidth=1, relheight=1)
        
        self.cart_action_window = win
        
        items = self.db.cart_items(self.username)
        if   1 <= self.selected_cart_item_index <= len(items):
            item = items[self.selected_cart_item_index - 1]
            header = tk.Label(win, text=f"Item #{self.selected_cart_item_index}: {item['name']}", 
                             bg="#E8F5E9", fg="#2E7D32", font=("Arial", 14, "bold"))
            header.pack(pady=20)
        
        instruction = tk.Label(win, text="What would you like to do?", 
                            bg="#E8F5E9", fg="#1B5E20", font=("Arial", 14, "bold"))
        instruction.pack(pady=15)
        
        # Show both options clearly
        options_frame = tk.Frame(win, bg="#E8F5E9")
        options_frame.pack(pady=10)
        
        delete_option = tk.Label(options_frame, text="👇 DELETE", 
                                bg="#FFE5E5", fg="#CC0000", font=("Arial", 16, "bold"),
                                relief="raised", bd=2, padx=20, pady=10)
        delete_option.pack(pady=5, padx=10, fill="x")
        
        delete_instruction = tk.Label(options_frame, text="Thumbs Down - Hold for 2 seconds", 
                                      bg="#E8F5E9", fg="#666666", font=("Arial", 10))
        delete_instruction.pack(pady=2)
        
        edit_option = tk.Label(options_frame, text="✊ EDIT", 
                              bg="#FFF4E5", fg="#FF6B00", font=("Arial", 16, "bold"),
                              relief="raised", bd=2, padx=20, pady=10)
        edit_option.pack(pady=5, padx=10, fill="x")
        
        edit_instruction = tk.Label(options_frame, text="Closed Hand - Hold for 2 seconds", 
                                    bg="#E8F5E9", fg="#666666", font=("Arial", 10))
        edit_instruction.pack(pady=2)
        
        # Action display (updates based on gesture)
        self._cart_action_label = tk.Label(win, text="Choose an option above", 
                                          bg="#E8F5E9", fg="#2196F3", 
                                          font=("Arial", 12, "bold"), justify="center")
        self._cart_action_label.pack(pady=15)
        
        # Progress label
        self._cart_action_progress_label = tk.Label(win, text="Waiting for action...", 
                                                     bg="#E8F5E9", fg="#666666", 
                                                     font=("Arial", 11))
        self._cart_action_progress_label.pack(pady=5)
    
    def _update_cart_action_panel(self, action, progress):
        """Update the action panel with current gesture and progress"""
        if   not self.cart_action_window or not self.cart_action_window.winfo_exists():
            return
        
        if   action == "waiting":
            self._cart_action_label.config(text="Choose an option above", fg="#2E7D32", font=("Arial", 12, "bold"), bg="#E8F5E9")
            self._cart_action_progress_label.config(text="Waiting for action...", fg="#666666")
        elif action == "delete":
            self._cart_action_label.config(text="👇 DELETE SELECTED\n(Hold Thumbs Down for 2 seconds)", 
                                          fg="#CC0000", font=("Arial", 16, "bold"), bg="#FFE5E5")
            self._cart_action_progress_label.config(text=f"Hold for 2 seconds... ({progress:.0f}%)", fg="#CC0000", font=("Arial", 12, "bold"))
        elif action == "edit":
            self._cart_action_label.config(text="✊ EDIT SELECTED\n(Hold Closed Hand for 2 seconds)", 
                                          fg="#FF6B00", font=("Arial", 16, "bold"), bg="#FFF4E5")
            self._cart_action_progress_label.config(text=f"Hold for 2 seconds... ({progress:.0f}%)", fg="#FF6B00", font=("Arial", 12, "bold"))
    
    def _show_signin_user_selection_panel(self):
        """Show visible panel for selecting user when multiple face matches found - camera stays open like cart quantity"""
        if self.signin_selection_window and self.signin_selection_window.winfo_exists():
            return  # Already open
        
        # Calculate window size based on number of users (minimum 500x300, add 30px per user)
        num_users = len(self.signin_matched_users)
        base_height = 300
        user_height = 30
        window_height = max(base_height, 200 + (num_users * user_height))
        window_width = 500
        
        win = tk.Toplevel(self.root)
        win.title("Select User")
        win.configure(bg="#E8F5E9")
        win.transient(self.root)
        win.resizable(True, True)  # Make window resizable
        # Don't use grab_set() - it blocks camera updates (same as cart quantity window)
        
        # Position window to the right side so camera preview on left remains visible
        win.update_idletasks()
        screen_width = win.winfo_screenwidth()
        screen_height = win.winfo_screenheight()
        # Position on right side, centered vertically
        x = screen_width - (window_width + 50)  # Right side with some margin
        y = (screen_height // 2) - (window_height // 2)
        win.geometry(f"{window_width}x{window_height}+{x}+{y}")
        
        # Create canvas for pointer drawing
        pointer_canvas = tk.Canvas(win, bg="#E8F5E9", highlightthickness=0)
        pointer_canvas.place(x=0, y=0, relwidth=1, relheight=1)
        
        # Ensure camera preview stays visible - don't block it
        # Make sure the preview widget is brought to front
        try:
            if hasattr(self, 'preview') and self.preview.winfo_exists():
                self.preview.lift()
                self.preview.update_idletasks()
        except:
            pass
        
        self.signin_selection_window = win
        
        # Main container with scrollbar
        main_container = tk.Frame(win, bg="#E8F5E9")
        main_container.pack(fill="both", expand=True, padx=10, pady=10)
        
        header = tk.Label(main_container, text="Multiple Users Found", 
                         bg="#E8F5E9", fg="#2196F3", font=("Arial", 16, "bold"))
        header.pack(pady=10)
        
        instruction = tk.Label(main_container, text="Show finger count (1-{}) and hold for 2 seconds".format(num_users), 
                            bg="#E8F5E9", fg="#2196F3", font=("Arial", 12))
        instruction.pack(pady=5)
        
        # Display detected finger count
        self._signin_selection_finger_label = tk.Label(main_container, text="Finger Count: -", 
                                                      bg="#E8F5E9", fg="#FF6B6B", 
                                                      font=("Arial", 24, "bold"))
        self._signin_selection_finger_label.pack(pady=10)
        
        # Progress label
        self._signin_selection_progress_label = tk.Label(main_container, text="Waiting for finger count...", 
                                                         bg="#E8F5E9", fg="#666", 
                                                         font=("Arial", 11))
        self._signin_selection_progress_label.pack(pady=5)
        
        # Show matched users in a scrollable frame
        users_frame_container = tk.Frame(main_container, bg="#E8F5E9")
        users_frame_container.pack(pady=10, padx=20, fill="both", expand=True)
        
        # Create scrollable text widget for users list
        scroll_frame = tk.Frame(users_frame_container, bg="#E8F5E9")
        scroll_frame.pack(fill="both", expand=True)
        
        scrollbar = tk.Scrollbar(scroll_frame)
        scrollbar.pack(side="right", fill="y")
        
        users_text_widget = tk.Text(scroll_frame, wrap=tk.WORD, 
                                   bg="#E8F5E9", fg="#2196F3", 
                                   font=("Arial", 11, "bold"),
                                   yscrollcommand=scrollbar.set,
                                   height=min(10, max(3, num_users + 1)))  # Adjust height based on users
        users_text_widget.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=users_text_widget.yview)
        
        # Build users text - ensure ALL users are shown
        users_text = "Matching Users:\n" + "=" * 30 + "\n"
        print(f"DEBUG: Displaying {len(self.signin_matched_users)} matched users:")
        for idx, user in enumerate(self.signin_matched_users, start=1):
            user_type = "Admin" if self.db.is_admin(user["username"]) else "Customer"
            user_line = f"{idx}. {user['username']} ({user_type})\n"
            users_text += user_line
            print(f"  {user_line.strip()}")
        
        users_text_widget.insert("1.0", users_text)
        users_text_widget.config(state="disabled")  # Make read-only
        users_text_widget.see("1.0")  # Scroll to top to ensure first user is visible
        
        # Force initial update to show current finger count if any
        # This ensures the panel shows the finger count immediately
        try:
            if hasattr(self, 'vision'):
                # Get current finger count from vision if available
                # We'll update it in the loop, but this ensures it's visible immediately
                pass
        except:
            pass
    
    def _update_signin_user_selection_panel(self, finger_count):
        """Update the user selection panel with current finger count"""
        try:
            if not self.signin_selection_window or not self.signin_selection_window.winfo_exists():
                return
            
            if not hasattr(self, '_signin_selection_finger_label'):
                print("ERROR: _signin_selection_finger_label not found")
                return
            
            if not self._signin_selection_finger_label.winfo_exists():
                print("ERROR: _signin_selection_finger_label widget doesn't exist")
                return
            
            # Update finger count label - FORCE UPDATE
            print(f"DEBUG _update_signin_user_selection_panel: finger_count={finger_count}, matched_users={len(self.signin_matched_users)}")
            
            if finger_count == 0:
                new_text = "Finger Count: -"
                self._signin_selection_finger_label.config(text=new_text, fg="#FF6B00")
                print(f"DEBUG: Updated label to '{new_text}'")
                if hasattr(self, '_signin_selection_progress_label') and self._signin_selection_progress_label.winfo_exists():
                    self._signin_selection_progress_label.config(text="Waiting for finger count...", fg="#666666")
            else:
                if 1 <= finger_count <= len(self.signin_matched_users):
                    selected_user = self.signin_matched_users[finger_count - 1]
                    user_type = "Admin" if self.db.is_admin(selected_user["username"]) else "Customer"
                    new_text = f"Finger Count: {finger_count}\n({selected_user['username']} - {user_type})"
                    self._signin_selection_finger_label.config(text=new_text, fg="#2196F3")
                    print(f"DEBUG: Updated label to '{new_text}'")
                    if hasattr(self, '_signin_selection_progress_label') and self._signin_selection_progress_label.winfo_exists():
                        if self.signin_selection_hold_start:
                            import time
                            hold_duration = time.time() - self.signin_selection_hold_start
                            progress = min(hold_duration / 2.0, 1.0) * 100
                            self._signin_selection_progress_label.config(text=f"Hold for 2 seconds... ({progress:.0f}%)", fg="#FF6B00")
                        else:
                            self._signin_selection_progress_label.config(text="Hold your finger count...", fg="#FF6B00")
                else:
                    new_text = f"Finger Count: {finger_count}\n(Invalid)"
                    self._signin_selection_finger_label.config(text=new_text, fg="#FF0000")
                    print(f"DEBUG: Updated label to '{new_text}' (invalid)")
                    if hasattr(self, '_signin_selection_progress_label') and self._signin_selection_progress_label.winfo_exists():
                        self._signin_selection_progress_label.config(text=f"Please show 1-{len(self.signin_matched_users)} fingers", fg="#FF0000")
            
            # Force widget update
            self._signin_selection_finger_label.update_idletasks()
            if hasattr(self, '_signin_selection_progress_label') and self._signin_selection_progress_label.winfo_exists():
                self._signin_selection_progress_label.update_idletasks()
        except Exception as e:
            print(f"ERROR updating signin selection panel: {e}")
            import traceback
            traceback.print_exc()
    
    def _ask_cart_quantity_update(self):
        """Ask for quantity update using finger count (same mechanism as adding to cart)"""
        import time
        if   self.selected_cart_item_index is None:
            return
        
        items = self.db.cart_items(self.username)
        if   not (1 <= self.selected_cart_item_index <= len(items)):
            return
        
        item = items[self.selected_cart_item_index - 1]
        cart_id = item["id"]
        
        win = tk.Toplevel(self.root)
        win.title("Update Quantity - Use Hand Gestures")
        win.geometry("500x300")
        win.configure(bg="#E8F5E9")
        win.transient(self.root)
        # Don't use grab_set() - it blocks camera updates
        
        # Create canvas for pointer drawing
        pointer_canvas = tk.Canvas(win, bg="#E8F5E9", highlightthickness=0)
        pointer_canvas.place(x=0, y=0, relwidth=1, relheight=1)
        
        info_label = tk.Label(win, text=f"Update quantity for: {item['name']}\n\nShow finger count (1-8) and hold for 2 seconds", 
                             bg="#E8F5E9", fg="#2E7D32", font=("Arial", 12, "bold"), justify="center")
        info_label.pack(pady=20)
        
        qty_label = tk.Label(win, text="Quantity: 0", bg="#E8F5E9", fg="#1B5E20", font=("Arial", 16, "bold"))
        qty_label.pack(pady=10)
        
        progress_label = tk.Label(win, text="Waiting for finger count...", bg="#E8F5E9", fg="#666666", font=("Arial", 11))
        progress_label.pack(pady=10)
        
        self.cart_quantity_detection_active = True
        self.cart_quantity_window = win  # Store window reference
        self.cart_quantity_label = qty_label  # Store label reference
        self.cart_quantity_progress_label = progress_label  # Store progress label
        self.cart_quantity_cart_id = cart_id  # Store cart ID
        self.cart_quantity_detected = 0  # Detected quantity
        self.cart_quantity_hold_start = None  # Hold start time
    
    def _ask_quantity_and_add(self, sku):
        """Ask user for quantity using hand gesture (finger counting) and add item to cart"""
        win = tk.Toplevel(self.root)
        win.title("Add to Cart - Use Hand Gestures")
        win.geometry("500x300")
        win.transient(self.root)
        win.grab_set()
        
        # Create canvas for pointer drawing
        pointer_canvas = tk.Canvas(win, highlightthickness=0)
        pointer_canvas.place(x=0, y=0, relwidth=1, relheight=1)
        
        product = self.sku_to_product[sku]
        
        # Colorful header
        header_frame = tk.Frame(win, bg="#4682B4", height=50)
        header_frame.pack(fill="x")
        tk.Label(header_frame, text=f"Add {product['name']} to cart", 
                font=("Arial", 14, "bold"), bg="#4682B4", fg="white").pack(pady=10)
        
        # Instructions - vintage style
        inst_frame = tk.Frame(win, bg="#FAF8F3", padx=20, pady=20)
        inst_frame.pack(fill="both", expand=True)
        
        tk.Label(inst_frame, text="Show quantity with your fingers:", 
                font=("Arial", 12, "bold"), bg="#FAF8F3", fg="#3D2F1F").pack(pady=10)
        tk.Label(inst_frame, text="• Raise fingers on one or both hands", 
                font=("Arial", 10), bg="#FAF8F3", fg="#5C4A3A").pack(anchor="w", padx=20)
        tk.Label(inst_frame, text="• Total fingers = quantity (1-10)", 
                font=("Arial", 10), bg="#FAF8F3", fg="#5C4A3A").pack(anchor="w", padx=20)
        tk.Label(inst_frame, text="• Hold for 2 seconds to confirm", 
                font=("Arial", 10), bg="#FAF8F3", fg="#5C4A3A").pack(anchor="w", padx=20)
        
        # Quantity display - vintage teal
        qty_frame = tk.Frame(inst_frame, bg="#E8E0D8", bd=2, relief="raised")
        qty_frame.pack(pady=20)
        
        self.quantity_display_var = tk.StringVar(value="Quantity: 0 (Show your fingers)")
        qty_label = tk.Label(qty_frame, textvariable=self.quantity_display_var, 
                            font=("Arial", 16, "bold"), bg="#E8E0D8", fg="#3D2F1F", pady=15, padx=30)
        qty_label.pack()
        
        # Status - dark text for clarity
        self.quantity_status_var = tk.StringVar(value="Waiting for hand gesture...")
        status_label = tk.Label(inst_frame, textvariable=self.quantity_status_var, 
                               font=("Arial", 10, "bold"), bg="#FAF8F3", fg="#5C4A3A")
        status_label.pack(pady=10)
        
        # Buttons - vintage style
        btn_frame = tk.Frame(inst_frame, bg="#FAF8F3")
        btn_frame.pack(pady=10)
        tk.Button(btn_frame, text="Cancel", command=win.destroy,
                 bg="#6B6B6B", fg="#FFFFFF", font=("Arial", 10, "bold"),
                 relief="raised", cursor="hand2", bd=3).pack(side="left", padx=5)
        
        # State for quantity detection
        self.quantity_detection_active = True
        self.detected_quantity = 0
        self.quantity_confirmed = False
        
        self.quantity_hold_start = None  # Track when quantity was first detected
        
        def check_quantity():
            if   not self.quantity_detection_active:
                return
            
            ok, frame = self.vision.read()
            if   ok and frame is not None:
                v = self.vision.process(frame)
                finger_count = v.get("finger_count", 0)
                
                if   finger_count > 0:
                    self.detected_quantity = finger_count
                    self.quantity_display_var.set(f"Quantity: {finger_count} ✋")
                    
                    # Track hold time (2 seconds for confirmation)
                    now = time.time()
                    if   self.quantity_hold_start is None:
                        self.quantity_hold_start = now
                    
                    elapsed = now - self.quantity_hold_start
                    remaining = max(0, 2.0 - elapsed)
                    
                    if   remaining > 0:
                        self.quantity_status_var.set(f"Hold for {remaining:.1f} more seconds to confirm...")
                    else:
                        # 2 seconds elapsed - confirm
                        add_item_with_quantity(self.detected_quantity)
                else:
                    self.detected_quantity = 0
                    self.quantity_hold_start = None
                    self.quantity_display_var.set("Quantity: 0 (Show your fingers)")
                    self.quantity_status_var.set("Waiting for hand gesture...")
            
            if   self.quantity_detection_active:
                win.after(100, check_quantity)
        
        def add_item_with_quantity(qty):
            qty = max(1, min(10, qty))  # Clamp between 1 and 10
            
            # Check product quantity
            product = self.db.product_by_sku(sku)
            if   not product:
                messagebox.showerror("Error", "Product not found!")
                win.destroy()
                return
            
            # Get current cart quantity for this item
            cart_items = self.db.cart_items(self.username)
            current_cart_qty = sum(item["qty"] for item in cart_items if item["sku"] == sku)
            
            # Check if adding this quantity would exceed available stock
            if   current_cart_qty + qty > product.get("quantity", 0):
                available = product.get("quantity", 0) - current_cart_qty
                if   available <= 0:
                    messagebox.showerror("Out of Stock", f"Sorry, {product['name']} is out of stock!")
                else:
                    messagebox.showerror("Limited Stock", f"Only {available} {product['name']} available in stock!")
                # Return to menu - as if nothing was chosen
                self.quantity_detection_active = False
                win.destroy()
                # Ensure menu is visible and reset state
                self.show_menu = True
                self.bonded_item = None
                if   hasattr(self, 'camera_indicator_sku'):
                    self.camera_indicator_sku = None
                self.selected_sku = None
                return
            
            # Add to cart
            for _ in range(qty):
                self.db.cart_add_or_inc(self.username, sku)
            
            self.quantity_detection_active = False
            self.refresh_cart()
            self._show_auto_dismiss_popup("Success", f"Added {qty} {product['name']} to cart!")
            win.destroy()
        
        # Start detection loop
        check_quantity()

    def cart_update(self):
        # Get selected line from text widget
        try:
            sel_start = self.cart_list.index("sel.first")
            sel_end = self.cart_list.index("sel.last")
            line = self.cart_list.get(sel_start, sel_end)
        except:
            return
        
        if   not line or line.strip().startswith("-") or "ID" in line or "TOTAL" in line:
            return
        
        # Parse ID from first column
        parts = line.split()
        if   parts:
            try:
                cart_id = int(parts[0])
                self.db.cart_update_qty(cart_id, self.qty_var.get())
                self.refresh_cart()
            except ValueError:
                pass

    def cart_delete(self):
        # Get selected line from text widget
        try:
            sel_start = self.cart_list.index("sel.first")
            sel_end = self.cart_list.index("sel.last")
            line = self.cart_list.get(sel_start, sel_end)
        except:
            return
        
        if   not line or line.strip().startswith("-") or "ID" in line or "TOTAL" in line:
            return
        
        # Parse ID from first column
        parts = line.split()
        if   parts:
            try:
                cart_id = int(parts[0])
                self.db.cart_delete(cart_id)
                self.refresh_cart()
            except ValueError:
                pass

    # =========================
    # Heatmap / preference
    # =========================
    def make_heatmap(self):
        ok = heatmap("data/heatmap.png")
        sku, c = most_liked_item(self.username)
        if   sku:
            name = self.sku_to_product[sku]["name"]
            messagebox.showinfo("Heatmap", f"Saved data/heatmap.png\nMost liked: {name} (gaze hits: {c})")
        else:
            messagebox.showinfo("Heatmap", "Not enough gaze points yet.")
    
    def show_evaluation(self):
        """Show evaluation experiment results"""
        results = self.db.get_experiment_results(self.username)
        feedback_stats = self.db.get_feedback_stats()
        
        win = tk.Toplevel(self.root)
        win.title("Evaluation Results")
        win.geometry("600x500")
        
        # Create canvas for pointer drawing
        pointer_canvas = tk.Canvas(win, bg="#FAF8F3", highlightthickness=0)
        pointer_canvas.place(x=0, y=0, relwidth=1, relheight=1)
        
        win.configure(bg="#FAF8F3")
        tk.Label(win, text="Experiment Results", font=("Arial", 16, "bold"), 
                bg="#FAF8F3", fg="#3D2F1F").pack(pady=10)
        
        text = tk.Text(win, wrap=tk.WORD, width=70, height=20, bg="#FFFFFF", fg="#3D2F1F", 
                      insertbackground="#3D2F1F", font=("Arial", 10))
        scrollbar = tk.Scrollbar(win, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scrollbar.set)
        
        text.pack(side="left", fill="both", expand=True, padx=10, pady=10)
        scrollbar.pack(side="right", fill="y", pady=10)
        
        content = f"Results for user: {self.username}\n\n"
        content += "Experiment Actions:\n"
        content += "-" * 50 + "\n"
        
        if   results:
            for r in results:
                content += f"Action: {r['action']}\n"
                content += f"  Count: {r['count']}\n"
                content += f"  First: {r['first_ts']}\n"
                content += f"  Last: {r['last_ts']}\n\n"
        else:
            content += "No experiment data yet.\n\n"
        
        content += "\nFeedback Statistics:\n"
        content += "-" * 50 + "\n"
        if   feedback_stats and feedback_stats.get('total', 0) > 0:
            content += f"Total feedback: {feedback_stats['total']}\n"
            content += f"Average rating: {feedback_stats['avg_rating']:.2f}/5.0\n"
            content += f"Rating range: {feedback_stats['min_rating']} - {feedback_stats['max_rating']}\n"
        else:
            content += "No feedback data yet.\n"
        
        text.insert("1.0", content)
        text.config(state=tk.DISABLED)
        
        btn_frame = tk.Frame(win, bg="#FAF8F3")
        btn_frame.pack(pady=10)
        
        def export_results():
            write_evaluation_results(self.db, self.username)
            messagebox.showinfo("Export", "Results exported to data/evaluation_results.txt")
        
        tk.Button(btn_frame, text="Export to File", command=export_results,
                 bg="#4A7C7E", fg="#FFFFFF", font=("Arial", 10, "bold"),
                 relief="raised", cursor="hand2", bd=3).pack(side="left", padx=5)
        tk.Button(btn_frame, text="Close", command=win.destroy,
                 bg="#6B6B6B", fg="#FFFFFF", font=("Arial", 10, "bold"),
                 relief="raised", cursor="hand2", bd=3).pack(side="left", padx=5)
    
    def show_feedback(self):
        """Show feedback collection dialog"""
        win = tk.Toplevel(self.root)
        win.title("User Feedback")
        win.geometry("400x300")
        
        # Create canvas for pointer drawing
        pointer_canvas = tk.Canvas(win, bg="#FAF8F3", highlightthickness=0)
        pointer_canvas.place(x=0, y=0, relwidth=1, relheight=1)
        
        win.configure(bg="#FAF8F3")
        tk.Label(win, text="Please provide feedback", font=("Arial", 14, "bold"),
                bg="#FAF8F3", fg="#3D2F1F").pack(pady=10)
        
        tk.Label(win, text="Rating (1-5):", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 10, "bold")).pack(anchor="w", padx=20, pady=5)
        rating_var = tk.IntVar(value=5)
        rating_frame = tk.Frame(win, bg="#FAF8F3")
        rating_frame.pack(padx=20, pady=5)
        for i in range(1, 6):
            ttk.Radiobutton(rating_frame, text=str(i), variable=rating_var, value=i).pack(side="left", padx=5)
        
        tk.Label(win, text="Comments:", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 10, "bold")).pack(anchor="w", padx=20, pady=5)
        comments_text = tk.Text(win, width=40, height=8, bg="#FFFFFF", fg="#3D2F1F", insertbackground="#3D2F1F")
        comments_text.pack(padx=20, pady=5, fill="both", expand=True)
        
        def submit_feedback():
            rating = rating_var.get()
            comments = comments_text.get("1.0", tk.END).strip()
            self.db.add_feedback(self.username, rating, comments)
            messagebox.showinfo("Feedback", "Thank you for your feedback!")
            win.destroy()
        
        tk.Button(win, text="Submit", command=submit_feedback,
                 bg="#6B8E6B", fg="#FFFFFF", font=("Arial", 11, "bold"),
                 relief="raised", cursor="hand2", bd=4).pack(pady=10)
    
    def _refresh_past_orders(self):
        """Refresh the past orders list"""
        self.orders_list.delete(0, tk.END)
        orders = self.db.get_past_orders(self.username, limit=5)
        if   orders:
            for order in orders:
                # Format: "Order #ID - £total - Date"
                from datetime import datetime
                try:
                    dt = datetime.fromisoformat(order["ts"].replace('Z', '+00:00'))
                    date_str = dt.strftime("%Y-%m-%d %H:%M")
                except:
                    date_str = order["ts"][:16]
                item_count = len(order["items"])
                self.orders_list.insert(tk.END, f"Order #{order['id']} - {item_count} items - £{order['total']:.2f} - {date_str}")
        else:
            self.orders_list.insert(0, "No past orders")
    
    def order_again(self):
        """Add selected past order items back to cart"""
        selection = self.orders_list.curselection()
        if   not selection:
            self._show_auto_dismiss_popup("Order Again", "Please select an order from the list.")
            return
        
        order_text = self.orders_list.get(selection[0])
        if   "No past orders" in order_text:
            return
        
        # Extract order ID
        try:
            order_id = int(order_text.split("#")[1].split(" -")[0])
        except:
            messagebox.showerror("Error", "Could not parse order ID.")
            return
        
        # Get order details
        orders = self.db.get_past_orders(self.username, limit=100)
        selected_order = None
        for order in orders:
            if   order["id"] == order_id:
                selected_order = order
                break
        
        if   not selected_order:
            messagebox.showerror("Error", "Order not found.")
            return
        
        # Add items to cart with quantity checks
        added_count = 0
        skipped_items = []
        
        for item in selected_order["items"]:
            sku = item.get("sku")
            qty = item.get("qty", 1)
            if   sku:
                # Check product quantity
                product = self.db.product_by_sku(sku)
                if   not product:
                    skipped_items.append(f"{item.get('name', sku)} (not found)")
                    continue
                
                # Get current cart quantity for this item
                cart_items = self.db.cart_items(self.username)
                current_cart_qty = sum(cart_item["qty"] for cart_item in cart_items if cart_item["sku"] == sku)
                
                # Check available quantity
                available = product.get("quantity", 0) - current_cart_qty
                if   available <= 0:
                    skipped_items.append(f"{product['name']} (out of stock)")
                    continue
                
                # Add available quantity (up to requested qty)
                add_qty = min(qty, available)
                for _ in range(add_qty):
                    self.db.cart_add_or_inc(self.username, sku)
                    added_count += 1
        
        self.refresh_cart()
        
        if   skipped_items:
            msg = f"Added {added_count} items to cart.\n\nSkipped items:\n" + "\n".join(skipped_items)
            messagebox.showwarning("Order Again", msg)
        else:
            self._show_auto_dismiss_popup("Order Again", f"Added {added_count} items to cart!")

    # =========================
    # Checkout (thumbs-up)
    # =========================
    def _checkout_popup(self):
        items = self.db.cart_items(self.username)
        if   not items:
            # Don't show popup, just reset checkout trigger
            self.checkout_triggered = False
            return

        total = sum(it["qty"] * it["price"] for it in items)

        win = tk.Toplevel(self.root)
        win.title("Checkout Receipt")
        win.geometry("600x500")
        win.transient(self.root)
        win.grab_set()
        
        # Center the window
        win.update_idletasks()
        x = (win.winfo_screenwidth() // 2) - (600 // 2)
        y = (win.winfo_screenheight() // 2) - (500 // 2)
        win.geometry(f"600x500+{x}+{y}")
        
        # Create canvas for pointer drawing
        checkout_pointer_canvas = tk.Canvas(win, bg="#FAF8F3", highlightthickness=0)
        checkout_pointer_canvas.place(x=0, y=0, relwidth=1, relheight=1)
        
        # Mark checkout window as open
        self.checkout_window_open = True
        
        def on_close():
            self.checkout_window_open = False
            self.checkout_triggered = False
            win.destroy()
        
        win.protocol("WM_DELETE_WINDOW", on_close)

        # Simple receipt header - vintage teal
        header_frame = tk.Frame(win, bg="#4A7C7E", pady=15)
        header_frame.pack(fill="x")
        tk.Label(header_frame, text="🛒 RECEIPT", font=("Arial", 20, "bold"), 
                bg="#4A7C7E", fg="#FFFFFF").pack()
        tk.Label(header_frame, text="Smart Supermarket", font=("Arial", 12), 
                bg="#4A7C7E", fg="#FFFFFF").pack()
        
        # Receipt content with scrollbar - cream background
        receipt_frame = tk.Frame(win, bg="#FAF8F3")
        receipt_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        # Create canvas and scrollbar for receipt
        receipt_canvas = tk.Canvas(receipt_frame, bg="#FAF8F3", highlightthickness=0)
        receipt_scrollbar = tk.Scrollbar(receipt_frame, orient="vertical", command=receipt_canvas.yview)
        receipt_content = tk.Frame(receipt_canvas, bg="#FAF8F3")
        
        def configure_receipt_scroll(event):
            receipt_canvas.configure(scrollregion=receipt_canvas.bbox("all"))
        
        receipt_content.bind("<Configure>", configure_receipt_scroll)
        
        receipt_canvas_window = receipt_canvas.create_window((0, 0), window=receipt_content, anchor="nw")
        
        def configure_receipt_canvas(event):
            canvas_width = event.width
            receipt_canvas.itemconfig(receipt_canvas_window, width=canvas_width)
        
        receipt_canvas.bind("<Configure>", configure_receipt_canvas)
        receipt_canvas.configure(yscrollcommand=receipt_scrollbar.set)
        
        receipt_canvas.pack(side="left", fill="both", expand=True)
        receipt_scrollbar.pack(side="right", fill="y")
        
        # Receipt items - dark text for clarity
        tk.Label(receipt_content, text="Items:", font=("Arial", 12, "bold"), 
                bg="#FAF8F3", fg="#3D2F1F", anchor="w").pack(fill="x", pady=(10, 5))
        
        # Separator line - vintage brown
        tk.Frame(receipt_content, height=2, bg="#8B6F47").pack(fill="x", pady=5)
        
        # Items list
        for idx, it in enumerate(items):
            item_frame = tk.Frame(receipt_content, bg="#FAF8F3")
            item_frame.pack(fill="x", pady=3)
            
            # Item name and quantity - dark text
            tk.Label(item_frame, text=f"{it['name']} x{it['qty']}", 
                    font=("Arial", 11), bg="#FAF8F3", fg="#3D2F1F", anchor="w").pack(side="left", fill="x", expand=True)
            
            # Subtotal
            subtotal = it["qty"] * it["price"]
            tk.Label(item_frame, text=f"£{subtotal:.2f}", 
                    font=("Arial", 11), bg="#FAF8F3", fg="#3D2F1F", anchor="e").pack(side="right")
        
        # Separator line
        tk.Frame(receipt_content, height=2, bg="#8B6F47").pack(fill="x", pady=10)
        
        # Total - bold dark text
        total_frame = tk.Frame(receipt_content, bg="#FAF8F3")
        total_frame.pack(fill="x", pady=5)
        tk.Label(total_frame, text="TOTAL:", font=("Arial", 14, "bold"), 
                bg="#FAF8F3", fg="#3D2F1F", anchor="w").pack(side="left", fill="x", expand=True)
        tk.Label(total_frame, text=f"£{total:.2f}", font=("Arial", 14, "bold"), 
                bg="#FAF8F3", fg="#3D2F1F", anchor="e").pack(side="right")
        
        # Thank you message - vintage style
        tk.Label(receipt_content, text="Thank you for your purchase!", 
                font=("Arial", 10, "italic"), bg="#FAF8F3", fg="#5C4A3A").pack(pady=10)
        
        # Button frame (keep for confirm/cancel buttons) - vintage style
        table_frame = tk.Frame(win, bg="#FAF8F3")
        table_frame.pack(fill="x", padx=10, pady=10)

        def confirm():
            # Save complete order to orders table and get order ID
            order_items = [{"sku": it["sku"], "name": it["name"], "qty": it["qty"], "price": it["price"]} for it in items]
            order_id = self.db.save_order(self.username, order_items, total)
            
            # Also record individual purchases for statistics
            for it in items:
                self.db.record_purchase(self.username, it["sku"], it["qty"])
            
            self.db.cart_clear(self.username)
            self.refresh_cart()
            # Reset bonded item and show menu again
            self.bonded_item = None
            self.show_menu = True
            self.selected_sku = None
            self.checkout_triggered = False  # Reset checkout trigger
            self.checkout_window_open = False  # Mark window as closed
            win.destroy()
            self._show_auto_dismiss_popup("Order Confirmed", 
                              f"Order #{order_id} confirmed!\nTotal: £{total:.2f}\n\nOrder ID: {order_id}\n\nMenu reappeared.")
            # Refresh past orders display
            self._refresh_past_orders()
        
        def cancel():
            self.checkout_triggered = False  # Reset checkout trigger
            self.checkout_window_open = False  # Mark window as closed
            win.destroy()
        
        # Store confirm function reference for thumbs up
        self._checkout_confirm_func = confirm

        btn_frame = tk.Frame(win, bg="#FAF8F3")
        btn_frame.pack(pady=10)
        tk.Button(btn_frame, text="Confirm Checkout", command=confirm, 
                 bg="#6B8E6B", fg="#FFFFFF", font=("Arial", 11, "bold"),
                 relief="raised", cursor="hand2", bd=4, width=15).pack(side="left", padx=5)
        tk.Button(btn_frame, text="Cancel", command=cancel,
                 bg="#6B6B6B", fg="#FFFFFF", font=("Arial", 11, "bold"),
                 relief="raised", cursor="hand2", bd=4, width=15).pack(side="left", padx=5)

    # =========================
    # MAIN LOOP
    # =========================
    def _main_loop(self):
        # Check if canvas still exists (might be destroyed if user logged out or switched views)
        try:
            if not hasattr(self, 'canvas') or not self.canvas.winfo_exists():
                # Canvas was destroyed, stop the loop
                return
        except:
            # Canvas doesn't exist or was destroyed
            return
        
        # Get canvas dimensions (needed for both camera and no-camera modes)
        try:
            gw = self.canvas.winfo_width()
            gh = self.canvas.winfo_height()
        except:
            # Canvas was destroyed during the check, stop the loop
            return
        
        # Try to read camera frame
        ok, frame = self.vision.read()
        
        # If camera read fails, try to reopen it
        if   not ok or frame is None:
            if   self.vision.cap is None or not self.vision.cap.isOpened():
                print("Camera not open in main loop, attempting to reopen...")
                self.vision.retry_camera()
                self.camera_available = self.vision.cap is not None and self.vision.cap.isOpened()
                # Try reading again after retry
                if   self.camera_available:
                    ok, frame = self.vision.read()
            # Update camera availability flag
            if not ok or frame is None:
                self.camera_available = False
        
        # Process camera frame if available
        v = None
        if   ok and frame is not None:
            try:
                v = self.vision.process(frame)
                # Ensure frame is always in the output
                if "frame" not in v or v["frame"] is None:
                    v["frame"] = frame
            except Exception as e:
                print(f"Error processing frame: {e}")
                import traceback
                traceback.print_exc()
                # Create a minimal output dict with just the frame so camera feed still works
                v = {"frame": frame, "hand_open": False, "emotion": "Unknown", "gaze_point": None, "pupils_located": False, "hand_landmarks": None, "cursor": (0.5, 0.5)}
            
            # Ensure v is not None before proceeding
            if v is None:
                # Fallback: create minimal output
                v = {"frame": frame, "hand_open": False, "emotion": "Unknown", "gaze_point": None, "pupils_located": False, "hand_landmarks": None, "cursor": (0.5, 0.5)}
            

            hand_open = v.get("hand_open", False)
            
            # Monitor face detection for auto-logout
            face_detected = v.get("face_vec") is not None
            current_time = time.time()
            if face_detected:
                self.last_face_detection_time = current_time
            elif self.last_face_detection_time is not None:
                # Face not detected - check timeout
                time_since_face = current_time - self.last_face_detection_time
                if time_since_face >= self.face_not_detected_timeout:
                    # Auto-logout
                    print(f"⚠ Face not detected for {time_since_face:.1f} seconds - auto-logging out...")
                    self.logout()
                    return
            else:
                # Initialize timer on first frame
                if self.last_face_detection_time is None:
                    self.last_face_detection_time = current_time

            # Handle TUIO object detection FIRST (before drawing)
            # Get TUIO snapshot (this is fast, just reading from dict)
            objs = self.tuio_state.snapshot()
            now_ms = time.time() * 1000.0
            
            # Check if TUIO object is detected (optimized - only check once per frame)
            detected_sku = None
            detected_obj = None
            has_tuio_object = False
            
            # Only process if there are objects (avoid unnecessary iteration)
            if   objs:
                for session_id, obj in objs.items():
                    prod = self.fid_to_product.get(obj.fiducial_id)
                    if   prod:
                        has_tuio_object = True
                        detected_sku = prod["sku"]
                        detected_obj = obj
                        # Use the object's angle (in radians) to position the green circle
                        self.indicator_angle = getattr(obj, "angle", 0.0)
                        break
            
            # Update TUIO presence flag - MUST be False if no TUIO object detected
            # This ensures green circle only appears when TUIO is actually present
            # CRITICAL: Only set to True if we have a valid TUIO object with a valid product SKU
            self.tuio_object_detected = has_tuio_object and detected_sku is not None
            if   not self.tuio_object_detected:
                # Reset indicator when no TUIO object - ensure green circle doesn't appear
                self.indicator_sku = None
                self.indicator_angle = 0.0  # Reset angle too
                detected_sku = None  # Clear detected SKU
            
            # Product detection by showing to camera (template matching)
            # TUIO takes priority - only use camera if no TUIO detected
            camera_detected_sku = None
            if   not has_tuio_object and self.camera_available and v.get("frame") is not None and self.product_templates:
                now = time.time()
                # Check for product detection every 0.3 seconds (faster detection)
                if   now - self.last_product_detection_time > 0.3:
                    camera_detected_sku = self._detect_product_in_frame(v["frame"])
                    self.last_product_detection_time = now
                    if   camera_detected_sku:
                        self.detected_product_sku = camera_detected_sku
                    else:
                        self.detected_product_sku = None
                else:
                    camera_detected_sku = self.detected_product_sku
            
            # If camera detected a product (and no TUIO), set indicator to that product
            # Only if product exists in database (15 items in assets)
            if   camera_detected_sku and not has_tuio_object:
                # Verify product is in database before setting indicator
                if   camera_detected_sku in self.sku_to_product:
                    self.camera_indicator_sku = camera_detected_sku
                else:
                    self.camera_indicator_sku = None
            else:
                self.camera_indicator_sku = None

            # No wheel spinning any more – items stay fixed.
            # We only move the green indicator circle using the TUIO angle.
            # Draw base AFTER TUIO/camera detection to set indicator_sku correctly
            self._draw_base()
            
            # Draw pointer using global overlay (works on ALL screens and popups)
            if v.get("hand_landmarks") and len(v.get("hand_landmarks")) >= 9:
                index_tip = v["hand_landmarks"][8]
                if hasattr(self, 'hand_mouse') and self.hand_mouse:
                    self.hand_mouse.update_hand_position(index_tip.x, index_tip.y)
            else:
                # No hand detected - clear pointer
                if hasattr(self, 'hand_mouse') and self.hand_mouse:
                    self.hand_mouse.clear_pointer()

            # REMOVED: Duplicate hand pointer drawing - using hand_mouse system instead
            # The hand_mouse system already draws the pointer globally

            # Eye-based gaze tracking - ONLY use GazeTracking (pupil-based, independent of head movement)
            # Do NOT fall back to MediaPipe cursor as it tracks head movement, not eye movement
            gaze_point = v.get("gaze_point")
            pupils_located = v.get("pupils_located", False)
            
            # Debug: Print status occasionally to diagnose why indicator might not show
            if not hasattr(self, '_last_pupil_debug'):
                self._last_pupil_debug = 0
            if time.time() - self._last_pupil_debug > 2.0:  # Print every 2 seconds
                print(f"DEBUG UI Main Loop: gaze_point={gaze_point}, pupils_located={pupils_located}, "
                      f"pupil_tracker={self.vision.pupil_tracker is not None}")
                if self.vision.pupil_tracker is None:
                    print("  ⚠ PupilTracker not initialized - check if scipy is installed")
                elif not pupils_located:
                    if self.vision.pupil_tracker:
                        calibrated = (self.vision.pupil_tracker.left_sphere_locked and 
                                     self.vision.pupil_tracker.right_sphere_locked)
                        print(f"  ⚠ Pupils not located - calibrated={calibrated}, "
                              f"calibration_frames={self.vision.pupil_tracker.calibration_frames}/"
                              f"{self.vision.pupil_tracker.calibration_frames_needed}")
                elif gaze_point:
                    print(f"  ✓ Gaze detected: ({gaze_point[0]:.3f}, {gaze_point[1]:.3f})")
                self._last_pupil_debug = time.time()
            
            if gaze_point and pupils_located:
                # Use improved PupilTracker (same as gazetest.py - pure pupil tracking, no head movement)
                gx, gy = gaze_point  # Normalized coordinates (0-1)
            else:
                # No valid gaze tracking - don't show indicator
                gx, gy = None, None
            
            # Clear previous eye tracker indicator
            self.canvas.delete("eye_tracker")
            
            # REMOVED: Eye tracker indicator - using hand mouse pointer instead
            # The hand mouse system provides the pointer, so we don't need a separate eye tracker dot
            
            # Only calculate gaze_nearest if gaze is valid
            gaze_nearest = None
            if gx is not None and gy is not None:
                # Use reversed x coordinate for menu detection (camera is mirrored)
                gx_reversed = 1.0 - gx
                gaze_nearest = self._nearest_menu_sku(gx_reversed * gw, gy * gh)
                # Log eye-based gaze for heatmap generation (only when valid)
                # Use original gx (not reversed) for logging - will be reversed in display
                log_gaze(self.username, gx, gy, gaze_nearest or "none")
            
            # Log customer emotion
            emotion = v.get("emotion", "Unknown")
            if   emotion != "Unknown":
                self.db.log_emotion(self.username, emotion)

            # Draw skeleton indicators on camera frame (not canvas)
            # Ensure frame exists in output (fallback to original frame if not)
            if "frame" not in v or v["frame"] is None:
                if frame is not None:
                    frame_with_skeleton = frame.copy()
                else:
                    # Create a black frame if camera isn't working
                    frame_with_skeleton = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(frame_with_skeleton, "Camera not available", (50, 240), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            else:
                frame_with_skeleton = v["frame"].copy()
            
            # Ensure frame has valid dimensions
            if frame_with_skeleton is None or frame_with_skeleton.size == 0:
                frame_with_skeleton = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(frame_with_skeleton, "Camera error", (50, 240), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            h, w = frame_with_skeleton.shape[:2]
            
            if   v.get("hand_landmarks"):
                landmarks = v["hand_landmarks"]
                for i, lm in enumerate(landmarks):
                    lx = int(lm.x * w)
                    ly = int(lm.y * h)
                    cv2.circle(frame_with_skeleton, (lx, ly), 3, (0, 255, 0), -1)
                    cv2.circle(frame_with_skeleton, (lx, ly), 4, (0, 170, 0), 1)
                
                # Draw connections
                connections = [
                    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
                    (0, 5), (5, 6), (6, 7), (7, 8),  # Index
                    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
                    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
                    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
                ]
                for start_idx, end_idx in connections:
                    if   start_idx < len(landmarks) and end_idx < len(landmarks):
                        sx = int(landmarks[start_idx].x * w)
                        sy = int(landmarks[start_idx].y * h)
                        ex = int(landmarks[end_idx].x * w)
                        ey = int(landmarks[end_idx].y * h)
                        cv2.line(frame_with_skeleton, (sx, sy), (ex, ey), (0, 255, 0), 2)
            
            # Draw eye tracker indicator using GazeTracking (pupil tracking)
            # ONLY use GazeTracking - do NOT fall back to MediaPipe (tracks head, not eyes)
            gaze_point = v.get("gaze_point")
            if gaze_point and v.get("pupils_located"):
                # Use GazeTracking library results (pupil-based, tracks eye movement not head)
                gx, gy = gaze_point
            else:
                # No valid gaze tracking - don't show indicator
                gx, gy = None, None
            
            # NOTE: Gaze indicator is shown on MAIN CANVAS (red dot), not on camera feed
            # Camera feed shows raw video only
            
            # show camera preview with skeleton - ALWAYS UPDATE
            # This must happen regardless of any errors above
            self._update_camera_preview(frame_with_skeleton)

            # Product detection by showing to camera (template matching)
            camera_detected_sku = None
            if   self.camera_available and v.get("frame") is not None and self.product_templates:
                now = time.time()
                # Check for product detection every 0.3 seconds (faster detection)
                if   now - self.last_product_detection_time > 0.3:
                    camera_detected_sku = self._detect_product_in_frame(v["frame"])
                    self.last_product_detection_time = now
                    if   camera_detected_sku:
                        self.detected_product_sku = camera_detected_sku
                    else:
                        self.detected_product_sku = None
                else:
                    camera_detected_sku = self.detected_product_sku
            
            # Show/hide cart - visible when holding item OR when cart has items
            # Cart appears in right panel when item is bonded to hand
            if   hasattr(self, 'cart_frame'):
                cart_items = self.db.cart_items(self.username)
                has_cart_items = len(cart_items) > 0
                
                if   self.bonded_item is not None or has_cart_items:
                    # Show cart when holding item OR when cart has items
                    if hasattr(self, 'cart_frame_outer'):
                        self.cart_frame_outer.grid()
                        self.cart_frame_outer.update_idletasks()
                else:
                    # Hide cart only when not holding anything AND cart is empty
                    if hasattr(self, 'cart_frame_outer'):
                        self.cart_frame_outer.grid_remove()
            
            # Bond to hand - Works for BOTH TUIO and Camera Object Detection (SAME SEQUENCE)
            # - Object detected (TUIO or Camera)
            # - Green circle (indicator) is aligned with the detected product
            # - Hand is open
            # Same sequence for both: detect → green circle → align → open hand → bond
            if   (
                not self.bonded_item
                and v.get("hand_pos")
                and v.get("hand_open", False)
                and self.indicator_sku is not None
            ):
                # Check TUIO first (priority)
                if   has_tuio_object and detected_obj and detected_sku is not None:
                    if   self.indicator_sku == detected_sku:  # Green circle aligned with TUIO product
                        prod = self.fid_to_product.get(detected_obj.fiducial_id)
                        if   prod:
                            # Check stock before bonding
                            product = self.db.product_by_sku(prod["sku"])
                            if   product and product.get("quantity", 0) <= 0:
                                # Out of stock - return to menu
                                print(f"⚠ Item {prod['sku']} is out of stock - not bonding")
                                messagebox.showwarning("Out of Stock", f"Sorry, {product['name']} is out of stock!")
                                self.show_menu = True
                                self.bonded_item = None
                                self.selected_sku = None
                            else:
                                # Item identified via TUIO - bond to hand (SAME SEQUENCE)
                                self.bonded_item = {
                                    "sku": prod["sku"],
                                    "session_id": list(objs.keys())[0] if objs else None,
                                    "fiducial_id": detected_obj.fiducial_id,
                                    "source": "tuio"
                                }
                                # Hide menu when item is bonded
                                self.show_menu = False
                                self.menu_spinning = False
                                self.db.add_experiment_log(self.username, "item_bonded", f"sku:{prod['sku']},source:tuio")
                                print(f"✓ Item {prod['sku']} bonded to hand (TUIO - green circle aligned)")
                
                # Check camera object detection (only if no TUIO) - SAME SEQUENCE
                elif hasattr(self, 'camera_indicator_sku') and self.camera_indicator_sku and self.indicator_sku == self.camera_indicator_sku:
                    prod = self.sku_to_product.get(self.camera_indicator_sku)
                    if   prod:
                        # Check stock before bonding
                        product = self.db.product_by_sku(prod["sku"])
                        if   product and product.get("quantity", 0) <= 0:
                            # Out of stock - return to menu
                            print(f"⚠ Item {prod['sku']} is out of stock - not bonding")
                            messagebox.showwarning("Out of Stock", f"Sorry, {product['name']} is out of stock!")
                            self.show_menu = True
                            self.bonded_item = None
                            self.selected_sku = None
                            if   hasattr(self, 'camera_indicator_sku'):
                                self.camera_indicator_sku = None
                        else:
                            # Item identified via camera - bond to hand (SAME SEQUENCE AS TUIO)
                            self.bonded_item = {
                                "sku": prod["sku"],
                                "source": "camera"
                            }
                            # Hide menu when item is bonded
                            self.show_menu = False
                            self.menu_spinning = False
                            self.db.add_experiment_log(self.username, "item_bonded", f"sku:{prod['sku']},source:camera")
                            print(f"✓ Item {prod['sku']} bonded to hand (Camera - green circle aligned)")
            
            # If item is bonded, make it follow hand
            if   self.bonded_item:
                # Draw visible drop zone indicator on the right side of canvas
                # This shows where to drop the item (right panel cart area)
                drop_zone_x = gw - 150  # Right side of canvas
                drop_zone_y = gh // 2   # Center vertically
                drop_zone_width = 120
                drop_zone_height = 100
                
                # Draw drop zone rectangle with animated border
                pulse = int(time.time() * 2) % 2  # Blinking effect
                border_color = "#00ff00" if pulse else "#00cc00"
                
                self.canvas.create_rectangle(
                    drop_zone_x - drop_zone_width // 2,
                    drop_zone_y - drop_zone_height // 2,
                    drop_zone_x + drop_zone_width // 2,
                    drop_zone_y + drop_zone_height // 2,
                    outline=border_color, width=4, fill="#E8F5E9", stipple="gray25"
                )
                
                # Draw drop zone text
                self.canvas.create_text(
                    drop_zone_x, drop_zone_y - 30,
                    text="DROP HERE", font=("Arial", 14, "bold"), fill="#00aa00"
                )
                self.canvas.create_text(
                    drop_zone_x, drop_zone_y + 10,
                    text="→ Cart", font=("Arial", 11), fill="#666"
                )
                
                # Draw arrow pointing to right panel
                arrow_start_x = drop_zone_x + drop_zone_width // 2
                arrow_start_y = drop_zone_y
                arrow_end_x = gw - 10
                arrow_end_y = drop_zone_y
                
                # Arrow line
                self.canvas.create_line(
                    arrow_start_x, arrow_start_y,
                    arrow_end_x, arrow_end_y,
                    fill="#00ff00", width=3, arrow=tk.LAST, arrowshape=(15, 20, 5)
                )
                
                if   v.get("hand_pos"):
                    hx, hy = v["hand_pos"]
                    # Convert hand position to canvas coordinates
                    item_x = hx * gw
                    item_y = hy * gh
                    
                    # Draw bonded item at hand position
                    sku = self.bonded_item["sku"]
                    self.canvas.create_image(item_x, item_y, image=self.img_cache[sku])
                    self.canvas.create_text(item_x, item_y + 50, text="Bonded to hand", 
                                          font=("Arial", 10, "bold"), fill="#ff0000")
                    
                    # Check if hand (with item) is in drop zone (canvas) OR cart area (right panel)
                    # First check canvas drop zone
                    drop_zone_left = drop_zone_x - drop_zone_width // 2
                    drop_zone_right = drop_zone_x + drop_zone_width // 2
                    drop_zone_top = drop_zone_y - drop_zone_height // 2
                    drop_zone_bottom = drop_zone_y + drop_zone_height // 2
                    
                    in_drop_zone = (drop_zone_left <= item_x <= drop_zone_right and 
                                   drop_zone_top <= item_y <= drop_zone_bottom)
                    
                    # Also check right panel cart area
                    screen_width = self.root.winfo_width()
                    screen_height = self.root.winfo_height()
                    screen_x = hx * screen_width
                    screen_y = hy * screen_height
                    
                    in_cart_panel = False
                    try:
                        if   hasattr(self, 'cart_frame') and self.cart_frame.winfo_exists():
                            self.cart_frame.update_idletasks()
                            cart_x = self.cart_frame.winfo_x()
                            cart_y = self.cart_frame.winfo_y()
                            cart_w = self.cart_frame.winfo_width()
                            cart_h = self.cart_frame.winfo_height()
                            
                            # Check if hand is over the cart area in right panel
                            in_cart_panel = (cart_x <= screen_x <= cart_x + cart_w and 
                                           cart_y <= screen_y <= cart_y + cart_h)
                    except Exception as e:
                        print(f"Error checking cart panel area: {e}")
                    
                    # Item can be dropped in either drop zone or cart panel
                    in_cart = in_drop_zone or in_cart_panel
                    
                    if   in_drop_zone:
                        # Highlight drop zone when item is over it
                        self.canvas.create_rectangle(
                            drop_zone_left, drop_zone_top,
                            drop_zone_right, drop_zone_bottom,
                            outline="#00ff00", width=6, fill="#90EE90", stipple="gray12"
                        )
                        self.canvas.create_text(
                            drop_zone_x, drop_zone_y,
                            text="RELEASE!", font=("Arial", 16, "bold"), fill="#00aa00"
                        )
                    
                    if   in_cart:
                        # Item reached cart - unbond and add to cart (with cooldown to prevent multiple triggers)
                        now_drop = time.time() * 1000.0
                        if   self.bonded_item and (now_drop - self.last_drop_time) > 500:  # 500ms cooldown
                            self.last_drop_time = now_drop
                            sku = self.bonded_item["sku"]
                            # Unbond item immediately to prevent multiple triggers and loop errors
                            self.bonded_item = None
                            # Clear camera indicator to prevent re-bonding
                            if   hasattr(self, 'camera_indicator_sku'):
                                self.camera_indicator_sku = None
                            # Show menu again
                            self.show_menu = True
                            self.selected_sku = None
                            # Ask for quantity
                            self._ask_quantity_and_add(sku)
                            # Return early to prevent further processing of bonded item
                            # Only continue loop if canvas still exists
                            try:
                                if hasattr(self, 'canvas') and self.canvas.winfo_exists():
                                    self.root.after(int(1000 / FPS_TARGET), self._main_loop)
                            except:
                                pass  # Canvas destroyed, stop loop
                            return
                else:
                    # Hand not detected, show item at center with message
                    item_x = gw // 2
                    item_y = gh // 2
                    sku = self.bonded_item["sku"]
                    self.canvas.create_image(item_x, item_y, image=self.img_cache[sku])
                    self.canvas.create_text(item_x, item_y + 50, text="Show your hand to move item", 
                                          font=("Arial", 10, "bold"), fill="#ffaa00")
            
            # Don't draw TUIO objects on canvas - only show green circle in menu when detected
            # TUIO objects are only used to trigger menu spinning and item detection

            # Cart gesture controls (only when cart has items and not in checkout)
            cart_items = self.db.cart_items(self.username)
            if   cart_items and not self.checkout_window_open:
                self._handle_cart_gestures(v, now_ms)

            # thumbs-up only confirms checkout when checkout window is open
            if   v.get("thumbs_confirmed", False):
                if   hasattr(self, 'checkout_window_open') and self.checkout_window_open:
                    # Only confirm checkout if window is open and enough time passed
                    if (now_ms - self.last_thumbs_ms) > THUMBS_COOLDOWN_MS and not self.checkout_triggered:
                        self.checkout_triggered = True
                        self.last_thumbs_ms = now_ms
                        # Call confirm function directly
                        if hasattr(self, '_checkout_confirm_func'):
                            self._checkout_confirm_func()
            else:
                # Reset trigger when thumbs down
                if   hasattr(self, 'checkout_triggered') and self.checkout_triggered and (now_ms - self.last_thumbs_ms) > THUMBS_COOLDOWN_MS:
                    self.checkout_triggered = False

            # Update emotion
            self.current_emotion = v['emotion']
            
            # Trajectory classification for gaze (laser) - USE PUPIL-BASED GAZE ONLY
            # Only use pupil-based gaze tracking (GazeTracking), NOT MediaPipe cursor (head-based)
            gaze_point = v.get("gaze_point")
            if gaze_point and v.get("pupils_located"):
                # Use GazeTracking library results (pupil-based, tracks eye movement not head)
                gx, gy = gaze_point
                # Eye-based gaze for trajectory classification
                self.trajectory_classifier.add_point(f"gaze_{self.username}", gx, gy, "laser")
                gaze_class = self.trajectory_classifier.classify(f"gaze_{self.username}")
            else:
                # No valid pupil-based gaze - don't classify
                gaze_class = None
            
            # Trajectory classification for hand (skeleton)
            if   v.get("hand_pos"):
                hx, hy = v["hand_pos"]
                self.trajectory_classifier.add_point(f"hand_{self.username}", hx, hy, "skeleton")
                hand_class = self.trajectory_classifier.classify(f"hand_{self.username}")
            else:
                hand_class = None
            
            # Trajectory classification for TUIO objects
            for session_id, obj in objs.items():
                self.trajectory_classifier.add_point(f"tuio_{session_id}", obj.x, obj.y, "object")
                obj_class = self.trajectory_classifier.classify(f"tuio_{session_id}")
                # Log trajectory classification
                if   obj_class:
                    self.db.log_trajectory(
                        self.username, f"tuio_{session_id}", obj_class,
                        obj.x, obj.y, obj.x, obj.y, 0, 1
                    )
            
            # Context awareness - update recommendations
            recommendations = self.context_service.get_recommendations(self.username, v['emotion'])
            context_msg = self.context_service.get_contextual_message(self.username, v['emotion'])
            self.context_label.config(text=context_msg)
            
            # Update recommendations display
            if   recommendations:
                rec_text = "Recommended: " + ", ".join([self.sku_to_product.get(sku, {}).get("name", sku) for sku in recommendations if sku in self.sku_to_product])
                self.recommendations_label.config(text=rec_text)
            else:
                self.recommendations_label.config(text="No recommendations available")
            
            # Log experiment actions
            if   self.selected_sku:
                self.db.add_experiment_log(self.username, "product_selected", f"sku:{self.selected_sku}")
            
            # status line with trajectory info
            traj_parts = []
            if   gaze_class:
                traj_parts.append(f"Gaze:{gaze_class}")
            if   hand_class:
                traj_parts.append(f"Hand:{hand_class}")
            if   objs:
                obj_classes = [self.trajectory_classifier.classify(f"tuio_{sid}") for sid in objs.keys()]
                obj_classes = [c for c in obj_classes if c]
                if   obj_classes:
                    traj_parts.append(f"Objects:{','.join(set(obj_classes))}")
            traj_info = " | ".join(traj_parts) if traj_parts else "No trajectories"
            
            self.status.config(
                text=f"User: {self.username} | Emotion: {v['emotion']} | Selected: {self.selected_sku} | {traj_info}"
            )
        else:
            # No camera available - show status without camera features
            objs = self.tuio_state.snapshot()
            if   objs:
                obj_count = len(objs)
                self.status.config(
                    text=f"User: {self.username} | Camera: Not available | TUIO Objects: {obj_count} | (TUIO working!)"
                )
            else:
                self.status.config(
                    text=f"User: {self.username} | Camera: Not available | Waiting for TUIO objects..."
                )
            
            # Show placeholder image in preview (not text, so it's always visible)
            # Update camera preview with None to show "no camera" message
            self._update_camera_preview(None)
            
            # Always draw menu (for both male and female UIs)
            # Menu is always visible regardless of camera or product detection
            self._draw_base()
            
            # Handle TUIO objects even without camera
            objs = self.tuio_state.snapshot()
            for session_id, obj in objs.items():
                prod = self.fid_to_product.get(obj.fiducial_id)
                if   prod:
                    sku = prod["sku"]
                    px = obj.x * gw
                    py = obj.y * gh
                    self.canvas.create_image(px, py, image=self.img_cache[sku])
                    self.canvas.create_text(px, py + 56, text=f"fid:{obj.fiducial_id}", font=("Arial", 10))
                    # No auto-add to cart - must use hand to move item to cart (right panel)

        self.root.after(int(1000 / FPS_TARGET), self._main_loop)
    
    def _detect_product_in_frame(self, frame):
        """Detect products in camera frame using template matching"""
        if   not hasattr(self, 'product_templates') or not self.product_templates or frame is None:
            return None
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        best_match_sku = None
        best_match_score = 0.5  # Minimum threshold for matching
        
        # Try matching each product template (only products in database - 15 items)
        for sku, template in self.product_templates.items():
            # Verify this SKU exists in database (double check - only 15 items in assets)
            if   sku not in self.sku_to_product:
                continue  # Skip if not in database
            
            # Template matching - check if template is smaller than frame
            if   template.shape[0] > gray.shape[0] or template.shape[1] > gray.shape[1]:
                continue  # Skip if template is larger than frame
            
            result = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)
            
            # If this match is better than previous best
            if   max_val > best_match_score:
                best_match_score = max_val
                best_match_sku = sku
                # Debug: print best match so far
                if   max_val > 0.5:  # Print if above 50% match
                    print(f"  Product match: {sku} = {max_val:.3f} (location: {max_loc})")
        
        # Only return if match is confident enough AND product exists in database
        # Lowered threshold to 0.70 for better detection (was 0.75, too strict for photos)
        # Added debug output to help diagnose detection issues
        if   best_match_sku:
            print(f"Best match: {best_match_sku} with score {best_match_score:.3f} (threshold: 0.70)")
        
        if   best_match_score > 0.70 and best_match_sku and best_match_sku in self.sku_to_product:
            print(f"✓ Product detected: {best_match_sku} (confidence: {best_match_score:.3f})")
            return best_match_sku
        elif best_match_score > 0.5:
            print(f"⚠ Product match too low: {best_match_sku} (score: {best_match_score:.3f}, need >0.70)")
        
        return None

    # =========================
    # Logout / run / close
    # =========================
    def _reset_all_state(self):
        """Reset ALL state variables to initial values - makes signin act like fresh startup
        This allows switching between admin and customer login in the same session"""
        # Session state - CRITICAL: Reset all authentication state
        self.username = None
        self.authenticated = False
        self.live_face_vec = None
        self.signin_user_type = None  # Allow choosing admin or customer again
        
        # Clear admin GUI reference if it exists
        if hasattr(self, 'admin_gui'):
            self.admin_gui = None
        
        # Reset camera state - force reinitialization on next signin
        self.camera_available = False
        # Don't close the camera here, let _build_signin handle it
        
        # Interaction state
        self.menu_angle = 0.0
        self.selected_sku = None
        self.last_cart_hit_ms = {}
        self.last_thumbs_ms = 0.0
        self.current_emotion = "Unknown"
        
        # Item bonding state
        self.bonded_item = None
        self.show_menu = True
        self.last_drop_time = 0
        self.checkout_triggered = False
        self.last_checkout_time = 0
        
        # Product detection state
        self.last_product_detection_time = 0
        self.detected_product_sku = None
        
        # Menu / indicator control
        self.menu_spinning = False
        self.tuio_object_detected = False
        self.indicator_angle = 0.0
        self.indicator_sku = None
        self.checkout_window_open = False
        
        # Cart gesture control state
        self.cart_selection_mode = False
        self.selected_cart_item_index = None
        self.cart_update_mode = False
        self.last_cart_gesture_time = 0
        self.cart_quantity_detection_active = False
        self.cart_quantity_window = None
        self.cart_quantity_label = None
        self.cart_quantity_progress_label = None
        self.cart_quantity_cart_id = None
        self.cart_quantity_detected = 0
        self.cart_quantity_hold_start = None
        self.cart_selection_window = None
        self.cart_selection_hold_start = None
        self.cart_selection_detected_finger = None
        self.cart_action_mode = False
        self.cart_action_hold_start = None
        self.cart_action_window = None
        
        # Sign-in user selection state - CRITICAL: Reset all signin state
        self.signin_user_selection_mode = False
        self.signin_matched_users = []
        self.signin_selection_window = None
        self.signin_selection_hold_start = None
        self.signin_selection_detected_finger = None
        self._signin_selection_finger_label = None
        self._signin_selection_progress_label = None
        self.signin_user_type = None  # CRITICAL: Reset to None so signin loop stops
        
        # Reset timers
        if hasattr(self, '_last_face_check'):
            self._last_face_check = None
        if hasattr(self, '_last_camera_retry'):
            self._last_camera_retry = None
        if hasattr(self, '_last_camera_retry_signin'):
            self._last_camera_retry_signin = None
        if hasattr(self, '_last_camera_retry_signup'):
            self._last_camera_retry_signup = None
        
        # Close any open windows
        try:
            if hasattr(self, 'signin_selection_window') and self.signin_selection_window and self.signin_selection_window.winfo_exists():
                self.signin_selection_window.destroy()
        except:
            pass
        try:
            if hasattr(self, 'cart_selection_window') and self.cart_selection_window and self.cart_selection_window.winfo_exists():
                self.cart_selection_window.destroy()
        except:
            pass
        try:
            if hasattr(self, 'cart_action_window') and self.cart_action_window and self.cart_action_window.winfo_exists():
                self.cart_action_window.destroy()
        except:
            pass
        try:
            if hasattr(self, 'cart_quantity_window') and self.cart_quantity_window and self.cart_quantity_window.winfo_exists():
                self.cart_quantity_window.destroy()
        except:
            pass
        try:
            if hasattr(self, 'checkout_window_open') and self.checkout_window_open:
                # Close checkout window if open
                pass
        except:
            pass
    
    def logout(self):
        """Logout and reset ALL state - makes next signin act like fresh startup"""
        # Stop any running loops by resetting signin_user_type first
        # This ensures _signin_loop stops immediately
        self.signin_user_type = None
        
        # Cancel any pending after() calls that might restart the signin loop
        # This is critical to prevent the loop from continuing after logout
        try:
            # Cancel all pending after() calls by storing and clearing them
            # Note: Tkinter doesn't have a direct way to cancel all, but setting signin_user_type to None
            # will make the loop return early, which is the best we can do
            pass
        except:
            pass
        
        # Reset all state to initial values
        self._reset_all_state()
        
        # Ensure signin_user_type is None (double check)
        self.signin_user_type = None
        
        # Clear any face detection state
        self.live_face_vec = None
        if hasattr(self, '_last_face_check'):
            self._last_face_check = None
        
        # Build login screen
        self._build_login()

    def run(self):
        self.root.mainloop()

    def close(self):
        try:
            self.tuio.stop()
        except Exception:
            pass
        try:
            self.vision.release()
        except Exception:
            pass
        try:
            self.db.close()
        except Exception:
            pass
        self.root.destroy()
    
    def _capture_and_save_ui_screenshot(self):
        """Capture UI screenshot and save it for this user (CUSTOMER ONLY, not admin)"""
        if not self.username or not self.authenticated:
            return
        
        # Only capture for customer accounts, never for admin
        if self.db.is_admin(self.username):
            print(f"⚠ Skipping screenshot capture for admin account: {self.username}")
            return
        
        try:
            from PIL import ImageGrab
            import os
            import platform
            
            # Ensure UI is fully rendered
            self.root.update_idletasks()
            self.root.update()
            time.sleep(0.5)  # Longer delay to ensure full rendering
            
            # Get window geometry - use root coordinates for accurate screen position
            # winfo_rootx/y give screen coordinates (includes window decorations)
            x = self.root.winfo_rootx()
            y = self.root.winfo_rooty()
            
            # Get actual window dimensions (including decorations)
            width = self.root.winfo_width()
            height = self.root.winfo_height()
            
            # For Windows, when maximized, winfo_width/height might not include decorations
            # Use geometry string to get accurate dimensions
            try:
                geometry = self.root.geometry()  # Format: "WxH+X+Y"
                # Parse geometry: "widthxheight+x+y"
                parts = geometry.split('+')
                if len(parts) >= 2:
                    size_part = parts[0]
                    if 'x' in size_part:
                        w, h = map(int, size_part.split('x'))
                        # Use geometry dimensions if they're larger (includes decorations)
                        if w > width:
                            width = w
                        if h > height:
                            height = h
            except:
                pass
            
            # Ensure we have valid dimensions
            if width <= 1 or height <= 1:
                # Fallback: use screen dimensions if window dimensions are invalid
                screen_width = self.root.winfo_screenwidth()
                screen_height = self.root.winfo_screenheight()
                width = screen_width
                height = screen_height
                x = 0
                y = 0
                print(f"⚠ Window dimensions invalid, using full screen: {width}x{height}")
            
            # Capture the entire window including decorations
            bbox = (x, y, x + width, y + height)
            print(f"📸 Capturing screenshot: bbox={bbox}, window_size={width}x{height}")
            
            img = ImageGrab.grab(bbox=bbox)
            
            # Verify captured image dimensions match expected window size
            if img.size[0] != width or img.size[1] != height:
                print(f"⚠ Screenshot size mismatch: captured={img.size}, expected={width}x{height}")
                # Resize to match expected dimensions if needed
                if img.size[0] > 0 and img.size[1] > 0:
                    img = img.resize((width, height), Image.Resampling.LANCZOS)
            
            # Save to user-specific file
            screenshot_dir = os.path.join(DATA_DIR, "ui_screenshots")
            os.makedirs(screenshot_dir, exist_ok=True)
            screenshot_path = os.path.join(screenshot_dir, f"{self.username}_ui.png")
            img.save(screenshot_path, "PNG")
            
            # Save path to database
            self.db.save_ui_screenshot(self.username, screenshot_path)
            print(f"✓ Captured and saved UI screenshot for customer {self.username}: {screenshot_path} ({img.size[0]}x{img.size[1]})")
        except Exception as e:
            print(f"Error capturing UI screenshot: {e}")
            import traceback
            traceback.print_exc()
