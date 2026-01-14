"""
Hand Gesture-based Virtual Keyboard
Uses pointing gesture to select keys and type text
"""
import tkinter as tk
from tkinter import ttk
import time
import math

class GazeKeyboard:
    def __init__(self, parent, on_confirm, initial_text=""):
        self.on_confirm = on_confirm
        self.text = initial_text
        self.selected_key = None
        self.last_key_time = {}
        self.dwell_time = 1.5  # Default 1.5 seconds, can be changed for name input (2 seconds)
        self.parent = parent
        self.hovered_key = None
        self.circle_id = None  # Canvas circle ID for visual feedback
        self.hover_history = []  # Track hover history for stability
        self.hover_threshold = 0.5  # Need 50% of recent frames on same key to switch (reduced for faster response)
        
        # Dead zone to prevent jitter - ignore small movements
        # Will be scaled up after window is created
        self.dead_zone_radius = 15  # Reduced dead zone for better accuracy (was 20)
        self.last_stable_position = None  # Last stable gaze position
        
        # Blinking detection state
        self.blinking_frames = 0
        self.blinking_threshold = 5  # Frames of blinking needed to select key
        self.is_blinking = False
        self.last_blink_time = 0
        
        # Progress tracking for visual feedback
        self.progress_bar_id = None
        self.progress_start_time = None
        self.pointer_id = None  # For drawing pointer on keyboard canvas
        
        self.win = tk.Toplevel(parent)
        self.win.title("Hand Keyboard")  # Always set title to prevent "tk" popup
        
        # Make fullscreen for better accuracy - larger keys are easier to target
        self.win.state('zoomed')  # Maximized on Windows
        # Alternative for cross-platform: self.win.attributes('-fullscreen', True)
        
        # Set very light background color matching signup interface (#FAF8F3 - light cream)
        light_bg = "#FAF8F3"
        self.win.configure(bg=light_bg)
        
        self.win.transient(parent)
        # Ensure window is properly configured
        self.win.resizable(True, True)
        # Don't grab focus - allow camera preview to stay visible
        # self.win.grab_set()  # Commented out so camera preview doesn't disappear
        
        # Get screen dimensions for scaling
        self.win.update_idletasks()
        screen_width = self.win.winfo_screenwidth()
        screen_height = self.win.winfo_screenheight()
        
        # Calculate scale factor for fullscreen
        scale_factor = min(screen_width / 1920, screen_height / 1080, 1.5)
        scale_factor = max(scale_factor, 1.2)  # Minimum 1.2x scale for better accuracy
        
        # Text display - larger for fullscreen
        # Use very light background matching signup interface (#FAF8F3 - light cream)
        light_bg = "#FAF8F3"
        
        text_frame = tk.Frame(self.win, bg=light_bg, padx=int(15 * scale_factor), pady=int(10 * scale_factor))
        text_frame.pack(fill="x")
        
        label_font_size = max(16, int(14 * scale_factor))
        tk.Label(text_frame, text="Type your name using gaze tracking (look at letters with your eyes):", 
                 font=("Arial", label_font_size), bg=light_bg, fg="#3D2F1F").pack(anchor="w")
        
        self.text_var = tk.StringVar(self.win, value=self.text)
        display_font_size = max(24, int(20 * scale_factor))
        self.text_display = tk.Label(text_frame, textvariable=self.text_var, 
                                      font=("Arial", display_font_size, "bold"), 
                                      background="#FFFFFF", relief="sunken", 
                                      padx=int(15 * scale_factor), pady=int(10 * scale_factor))
        self.text_display.pack(fill="x", pady=int(10 * scale_factor))
        
        # Progress bar frame - use light background matching signup interface
        progress_frame = tk.Frame(self.win, bg=light_bg, height=30)
        progress_frame.pack(fill="x", padx=10, pady=(0, 5))
        
        self.progress_canvas = tk.Canvas(progress_frame, bg=light_bg, height=20, highlightthickness=0)
        self.progress_canvas.pack(fill="x", padx=5, pady=5)
        
        # Keyboard container - use frame with canvas overlay
        keyboard_container = tk.Frame(self.win, bg=light_bg)
        keyboard_container.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Canvas for drawing circle overlay - store reference for coordinate calculations
        self.canvas = tk.Canvas(keyboard_container, bg=light_bg, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        
        # QWERTY layout
        self.keys = [
            ['Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P'],
            ['A', 'S', 'D', 'F', 'G', 'H', 'J', 'K', 'L'],
            ['Z', 'X', 'C', 'V', 'B', 'N', 'M'],
            ['SPACE', 'BACKSPACE', 'CLEAR', 'CONFIRM']
        ]
        
        self.key_buttons = {}
        self.key_positions = {}  # Store button positions for pointing detection
        
        # Create buttons on canvas (visible buttons) - SCALED UP for fullscreen
        # Scale keys based on screen size for better accuracy
        scale_factor = min(screen_width / 1920, screen_height / 1080, 1.5)  # Scale up to 1.5x max
        scale_factor = max(scale_factor, 1.2)  # Minimum 1.2x scale for better accuracy
        
        # Calculate key dimensions based on screen size
        base_key_width = 120  # Larger base size
        base_key_height = 100
        base_row_height = 120
        base_spacing = 15
        
        key_width = int(base_key_width * scale_factor)
        key_height = int(base_key_height * scale_factor)
        row_height = int(base_row_height * scale_factor)
        key_spacing = int(base_spacing * scale_factor)
        
        # Scale dead zone for larger keys (reduced for better accuracy)
        self.dead_zone_radius = int(20 * scale_factor)  # Reduced from 30 for better accuracy
        
        # Calculate font size based on key size
        font_size = max(16, int(14 * scale_factor))
        font_bold = ("Arial", font_size, "bold")
        
        start_y = int(50 * scale_factor)
        
        for row_idx, row in enumerate(self.keys):
            row_width = len(row) * (key_width + key_spacing)
            # Center the row based on actual window width
            win_width = screen_width
            start_x = (win_width - row_width) // 2
            
            for col_idx, key in enumerate(row):
                x = start_x + col_idx * (key_width + key_spacing)
                y = start_y + row_idx * row_height
                
                # Create button - larger for fullscreen
                btn_text = key
                if key in ['SPACE', 'BACKSPACE', 'CLEAR', 'CONFIRM']:
                    # Special keys - use larger width
                    btn_width = int(key_width * 1.5)
                else:
                    btn_width = key_width
                
                btn = tk.Button(self.canvas, text=btn_text, 
                               width=len(btn_text) + 2,  # Dynamic width based on text
                               height=2, font=font_bold,
                               relief="raised", bg="#e0e0e0", bd=3, 
                               activebackground="#d0d0d0")
                
                # Place button on canvas - MUST specify width/height for visibility
                btn_window = self.canvas.create_window(x, y, window=btn, anchor="nw", 
                                                       width=key_width, height=key_height)
                self.key_buttons[key] = btn
                
                # Store button position for pointing detection (center of button)
                self.key_positions[key] = {
                    'x': x + key_width // 2,
                    'y': y + key_height // 2,
                    'width': key_width,
                    'height': key_height,
                    'btn': btn,
                    'window_id': btn_window
                }
        
        # Progress bar frame - use light background matching signup interface
        light_bg = "#FAF8F3"
        progress_frame = tk.Frame(self.win, bg=light_bg, height=30)
        progress_frame.pack(fill="x", padx=10, pady=(0, 5))
        
        self.progress_canvas = tk.Canvas(progress_frame, bg=light_bg, height=20, highlightthickness=0)
        self.progress_canvas.pack(fill="x", padx=5, pady=5)
        
        # Instructions - larger font for fullscreen
        inst_font_size = max(14, int(12 * scale_factor))
        inst_label = tk.Label(self.win, text="Point at a letter with your hand and hold for 1.5 seconds to type it. Thumbs up to confirm.", 
                             font=("Arial", inst_font_size, "bold"), fg="#2E7D32")
        inst_label.pack(pady=10)
        
        # Force window and canvas to update and render buttons
        self.win.update_idletasks()
        self.canvas.update_idletasks()
        
        self.win.protocol("WM_DELETE_WINDOW", self.cancel)
    
    def update_pointing(self, point_x, point_y):
        """Update keyboard based on pointing gesture position (index finger)"""
        if not self.win.winfo_exists():
            return
        
        # If coordinates are -1, clear selection
        if point_x == -1 or point_y == -1:
            if self.circle_id:
                try:
                    self.canvas.delete(self.circle_id)
                except:
                    pass
                self.circle_id = None
            # Reset all buttons
            for key, pos_info in self.key_positions.items():
                pos_info['btn'].config(bg="#e0e0e0", relief="raised")
                if key in self.last_key_time:
                    self.last_key_time.pop(key, None)
            return
        
        try:
            # Get window position and size
            self.win.update_idletasks()
            
            # For fullscreen windows, use root coordinates and actual window size
            win_x = self.win.winfo_rootx()
            win_y = self.win.winfo_rooty()
            win_width = self.win.winfo_width()
            win_height = self.win.winfo_height()
            
            # If window is maximized, dimensions might be incorrect
            if win_width <= 1 or win_height <= 1:
                win_width = self.win.winfo_screenwidth()
                win_height = self.win.winfo_screenheight()
                win_x = 0
                win_y = 0
            
            # Get actual canvas dimensions (might differ from window)
            canvas_width = self.canvas.winfo_width()
            canvas_height = self.canvas.winfo_height()
            
            # If canvas not yet sized, use window dimensions
            if canvas_width <= 1:
                canvas_width = win_width
            if canvas_height <= 1:
                canvas_height = win_height
            
            # Convert to window-relative coordinates
            if isinstance(point_x, (int, float)) and isinstance(point_y, (int, float)):
                # If coordinates are very large, they're likely absolute screen coordinates
                if point_x > 1000 or point_y > 1000:
                    # Absolute screen coordinates - convert to window-relative
                    abs_x = point_x - win_x
                    abs_y = point_y - win_y
                elif 0 <= point_x <= 1 and 0 <= point_y <= 1:
                    # Normalized coordinates (0-1) - convert to window coordinates
                    abs_x = int(point_x * win_width)
                    abs_y = int(point_y * win_height)
                else:
                    # Assume already window-relative
                    abs_x = int(point_x)
                    abs_y = int(point_y)
            else:
                return
            
            # IMPORTANT: Account for canvas position within window (text frame, progress bar, instructions, etc.)
            # Get canvas position relative to window - need to account for all widgets above canvas
            self.canvas.update_idletasks()
            try:
                # Get the keyboard container (parent of canvas) position
                keyboard_container = self.canvas.master
                container_x = keyboard_container.winfo_x()
                container_y = keyboard_container.winfo_y()
                
                # Canvas is inside container, get its position relative to container
                canvas_x = self.canvas.winfo_x()
                canvas_y = self.canvas.winfo_y()
                
                # Total offset from window top-left to canvas top-left
                total_x_offset = container_x + canvas_x
                total_y_offset = container_y + canvas_y
                
                # Adjust coordinates to be relative to canvas, not window
                abs_x = abs_x - total_x_offset
                abs_y = abs_y - total_y_offset
                
                # Debug offset calculation
                if not hasattr(self, '_last_offset_debug'):
                    self._last_offset_debug = 0
                if time.time() - self._last_offset_debug > 3.0:
                    print(f"  Canvas offset: container=({container_x},{container_y}), canvas=({canvas_x},{canvas_y}), total=({total_x_offset},{total_y_offset})")
                    self._last_offset_debug = time.time()
            except Exception as e:
                # If we can't get canvas position, try alternative method
                print(f"  Warning: Could not get canvas position: {e}")
                # Estimate offset: text frame (~100px) + progress bar (~30px) + instructions (~30px) + padding
                estimated_y_offset = 200  # Approximate offset for UI elements above canvas
                abs_y = abs_y - estimated_y_offset
            
            # Clamp to canvas bounds
            abs_x = max(0, min(canvas_width, abs_x))
            abs_y = max(0, min(canvas_height, abs_y))
            
            # Debug: Print coordinates and detected key occasionally
            if not hasattr(self, '_last_key_debug_time'):
                self._last_key_debug_time = 0
            if time.time() - self._last_key_debug_time > 2.0:
                print(f"  Keyboard update_pointing: raw=({point_x:.0f},{point_y:.0f}), abs=({abs_x:.0f},{abs_y:.0f}), win_size=({win_width},{win_height}), canvas_size=({canvas_width},{canvas_height})")
                self._last_key_debug_time = time.time()
        except Exception as e:
            print(f"Error in update_pointing coordinate conversion: {e}")
            return
        
        # Remove old circle
        if self.circle_id:
            try:
                self.canvas.delete(self.circle_id)
            except:
                pass
            self.circle_id = None
        
        # Find which key is under pointing (index finger)
        # IMPORTANT: Check keys in order and find the CLOSEST one, not just any within tolerance
        hovered_key = None
        min_dist = float('inf')
        candidate_keys = []  # Store all keys within tolerance
        
        # Debug: Print all key positions and gaze point occasionally
        if not hasattr(self, '_last_key_debug_time'):
            self._last_key_debug_time = 0
        debug_keys = time.time() - self._last_key_debug_time > 3.0
        
        for key, pos_info in self.key_positions.items():
            try:
                key_x = pos_info['x']
                key_y = pos_info['y']
                key_w = pos_info['width']
                key_h = pos_info['height']
                
                # Calculate distance from gaze point to key center
                center_x = key_x
                center_y = key_y
                dist = math.sqrt((abs_x - center_x)**2 + (abs_y - center_y)**2)
                
                # Use larger tolerance zone (100% of key diagonal) for easier selection with fullscreen
                key_diagonal = math.sqrt(key_w**2 + key_h**2)
                tolerance_radius = key_diagonal * 1.0  # 100% of diagonal for fullscreen (more forgiving)
                
                # Debug: Print key positions
                if debug_keys and key in ['Q', 'A', 'Z', 'P', 'L', 'M']:  # Sample keys from each row
                    print(f"    Key {key}: center=({center_x:.0f},{center_y:.0f}), dist={dist:.1f}, tolerance={tolerance_radius:.1f}")
                
                # Store all keys within tolerance
                if dist < tolerance_radius:
                    candidate_keys.append((key, dist, center_x, center_y, key_y))  # Include key_y for sorting
            except Exception as e:
                continue
        
        # Find the CLOSEST key among candidates (not just any key)
        if candidate_keys:
            # Sort by distance and pick the closest
            candidate_keys.sort(key=lambda x: x[1])  # Sort by distance
            hovered_key = candidate_keys[0][0]  # Get the closest key
            min_dist = candidate_keys[0][1]
            
            # Debug: Print detected key with all candidates
            if debug_keys:
                print(f"  Gaze point: ({abs_x:.0f},{abs_y:.0f})")
                print(f"  Detected key: {hovered_key} at distance {min_dist:.1f}px")
                if len(candidate_keys) > 1:
                    print(f"  Other candidates: {[(k[0], f'{k[1]:.1f}px') for k in candidate_keys[1:4]]}")
                self._last_key_debug_time = time.time()
        
        # Apply dead zone to prevent jitter from small movements
        if self.last_stable_position is not None:
            dx = abs_x - self.last_stable_position[0]
            dy = abs_y - self.last_stable_position[1]
            distance = math.sqrt(dx*dx + dy*dy)
            
            # If movement is smaller than dead zone, keep previous position
            if distance < self.dead_zone_radius and hovered_key == self.hovered_key:
                # Use previous hovered key if movement is small
                if self.hovered_key:
                    hovered_key = self.hovered_key
            else:
                # Movement is significant - update stable position
                self.last_stable_position = (abs_x, abs_y)
        else:
            # First frame - initialize stable position
            self.last_stable_position = (abs_x, abs_y)
        
        # Update hover history for stability (prevent flickering)
        self.hover_history.append(hovered_key)
        if len(self.hover_history) > 8:  # Keep last 8 frames (reduced from 15 for faster response)
            self.hover_history.pop(0)
        
        # Use most common hovered key in recent history (stability)
        if self.hover_history:
            from collections import Counter
            most_common = Counter(self.hover_history).most_common(1)
            if most_common and most_common[0][0] is not None:
                stable_hovered_key = most_common[0][0]
                # Only switch if it appears in majority of recent frames (reduced threshold for faster response)
                count = self.hover_history.count(stable_hovered_key)
                if count >= len(self.hover_history) * self.hover_threshold:
                    hovered_key = stable_hovered_key
                elif self.hovered_key and self.hover_history.count(self.hovered_key) >= len(self.hover_history) * 0.4:
                    # Keep current key if it still appears in 40% of frames (reduced from 60% for faster response)
                    hovered_key = self.hovered_key
        
        # Track previous hovered key to detect changes
        previous_hovered_key = self.hovered_key
        
        # Draw circle around hovered key when pointing
        if hovered_key and hovered_key in self.key_positions:
            pos_info = self.key_positions[hovered_key]
            key_x = pos_info['x']
            key_y = pos_info['y']
            radius = max(pos_info['width'], pos_info['height']) // 2 + 15  # Larger, more visible circle
            
            # Remove old circle first
            if self.circle_id:
                try:
                    self.canvas.delete(self.circle_id)
                except:
                    pass
            
            # Draw green circle around the letter (visible circle) - bring to front
            self.circle_id = self.canvas.create_oval(
                key_x - radius, key_y - radius,
                key_x + radius, key_y + radius,
                outline="#4CAF50", width=5, fill="#E8F5E9", stipple="gray25", tags="circle"
            )
            # Bring circle to front
            self.canvas.tag_raise("circle")
            
            # Update button appearance - highlight the key
            pos_info['btn'].config(bg="#FFEB3B", relief="sunken", fg="#000000")  # Yellow highlight
            self.selected_key = hovered_key
            
            # Reset progress if switching to a different key OR if no key was hovered before
            if previous_hovered_key != hovered_key:
                # Clear progress for previous key
                if previous_hovered_key and previous_hovered_key in self.last_key_time:
                    self.last_key_time.pop(previous_hovered_key, None)
                # Reset progress bar immediately when leaving a key
                self.progress_start_time = None
                self._update_progress_bar(0)
            
            # Update progress bar
            now = time.time()
            if hovered_key not in self.last_key_time:
                self.last_key_time[hovered_key] = now
                self.progress_start_time = now
            else:
                elapsed = now - self.last_key_time[hovered_key]
                progress = min(elapsed / self.dwell_time, 1.0)
                self._update_progress_bar(progress)
                
                if elapsed >= self.dwell_time:
                    # Key selected after 2 seconds - perform action
                    self._handle_key(hovered_key)
                    # Reset timer for this key
                    self.last_key_time[hovered_key] = now
                    self.progress_start_time = None
                    self._update_progress_bar(0)
        else:
            # Reset all buttons when not pointing
            for key, pos_info in self.key_positions.items():
                pos_info['btn'].config(bg="#e0e0e0", relief="raised", fg="#000000")
                if key in self.last_key_time:
                    # Reset timer if not hovering
                    self.last_key_time.pop(key, None)
            # Reset progress when leaving any key
            if previous_hovered_key:
                self.progress_start_time = None
                self._update_progress_bar(0)
            self.last_stable_position = None  # Reset stable position when no gaze
        
        self.hovered_key = hovered_key
        
        # Force canvas update to show circle
        self.canvas.update_idletasks()
        self.win.update_idletasks()
    
    def update_blinking(self, is_blinking_now):
        """Update keyboard based on blinking detection - blink to select key"""
        if not self.win.winfo_exists():
            return
        
        if is_blinking_now:
            self.blinking_frames += 1
            self.is_blinking = True
        else:
            # Check if we just finished blinking
            if self.is_blinking and self.blinking_frames >= self.blinking_threshold:
                # Blink detected - select the currently hovered key
                if self.hovered_key:
                    self._handle_key(self.hovered_key)
            self.blinking_frames = 0
            self.is_blinking = False
    
    def _update_progress_bar(self, progress):
        """Update the progress bar showing selection progress"""
        if not hasattr(self, 'progress_canvas'):
            return
        
        try:
            self.progress_canvas.delete("all")
            width = self.progress_canvas.winfo_width()
            if width <= 1:
                return
            
            # Draw progress bar
            bar_width = int(width * progress)
            if bar_width > 0:
                self.progress_canvas.create_rectangle(0, 0, bar_width, 20, 
                                                     fill="#4CAF50", outline="#2E7D32", width=2)
            
            # Draw percentage text
            if progress > 0:
                self.progress_canvas.create_text(width // 2, 10, 
                                                text=f"{int(progress * 100)}%", 
                                                font=("Arial", 10, "bold"), 
                                                fill="#2E7D32")
        except:
            pass
    
    def _handle_key(self, key):
        """Handle key press"""
        if key == 'SPACE':
            self.text += " "
        elif key == 'BACKSPACE':
            self.text = self.text[:-1] if self.text else ""
        elif key == 'CLEAR':
            self.text = ""
        elif key == 'CONFIRM':
            self.confirm()
        else:
            self.text += key
        
        self.text_var.set(self.text)
    
    def confirm(self):
        """Confirm and close"""
        if self.on_confirm:
            self.on_confirm(self.text)
        self.win.destroy()
    
    def cancel(self):
        """Cancel without confirming"""
        self.win.destroy()
