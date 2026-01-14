"""
Global Pointer Overlay System
Creates a transparent overlay window that's always on top for pointer drawing
Works on ALL screens and popups without modification
"""
import tkinter as tk
import time

class GlobalPointer:
    """Global pointer overlay that works on all screens"""
    
    def __init__(self, root):
        self.root = root
        self.overlay_window = None
        self.overlay_canvas = None
        self.pointer_id = None
        self.active = False
        
    def create_overlay(self):
        """Create transparent overlay window"""
        try:
            if self.overlay_window is None or not self.overlay_window.winfo_exists():
                self.overlay_window = tk.Toplevel(self.root)
                self.overlay_window.overrideredirect(True)  # No title bar
                self.overlay_window.attributes('-topmost', True)  # Always on top
                
                # Use alpha transparency instead of transparentcolor (more reliable on Windows)
                try:
                    # Set very low alpha so background is almost invisible but pointer is visible
                    self.overlay_window.attributes('-alpha', 0.01)  # Almost fully transparent
                    self.overlay_window.configure(bg='#000000')  # Black background
                except:
                    # Fallback: solid white (will be visible but we'll make pointer very bright)
                    self.overlay_window.configure(bg='#FFFFFF')
                
                # Make window non-interactive but allow drawing
                self.overlay_window.attributes('-disabled', False)
                
                # Make it cover entire screen - wait for root to be ready
                self.root.update_idletasks()
                try:
                    # First try to match root window exactly
                    root_w = self.root.winfo_width()
                    root_h = self.root.winfo_height()
                    root_x = self.root.winfo_x()
                    root_y = self.root.winfo_y()
                    if root_w > 1 and root_h > 1:
                        self.overlay_window.geometry(f"{root_w}x{root_h}+{root_x}+{root_y}")
                        print(f"Global pointer overlay positioned: {root_w}x{root_h} at ({root_x}, {root_y})")
                    else:
                        # Fallback to screen size
                        screen_w = self.root.winfo_screenwidth()
                        screen_h = self.root.winfo_screenheight()
                        self.overlay_window.geometry(f"{screen_w}x{screen_h}+0+0")
                        print(f"Global pointer overlay using screen size: {screen_w}x{screen_h}")
                except Exception as e:
                    print(f"Error setting global pointer geometry: {e}")
                    # Last resort: use a default size
                    self.overlay_window.geometry("1920x1080+0+0")
                
                # Create canvas on overlay - use same background as window
                try:
                    canvas_bg = self.overlay_window.cget('bg')
                except:
                    canvas_bg = '#000000'  # Black fallback
                self.overlay_canvas = tk.Canvas(self.overlay_window, bg=canvas_bg, highlightthickness=0)
                self.overlay_canvas.pack(fill="both", expand=True)
                
                # Make overlay non-interactive
                self.overlay_canvas.bind("<Button-1>", lambda e: None)
                self.overlay_canvas.bind("<Button-2>", lambda e: None)
                self.overlay_canvas.bind("<Button-3>", lambda e: None)
                self.overlay_canvas.bind("<Motion>", lambda e: None)
                
                self.active = True
                print("Global pointer overlay created and active")
                
                # Update position when root moves/resizes
                self._update_position()
        except Exception as e:
            print(f"Error creating global pointer overlay: {e}")
            import traceback
            traceback.print_exc()
    
    def _update_position(self):
        """Update overlay position to match root window"""
        if self.overlay_window and self.overlay_window.winfo_exists():
            try:
                # Match root window size and position
                self.root.update_idletasks()
                root_x = self.root.winfo_x()
                root_y = self.root.winfo_y()
                root_w = self.root.winfo_width()
                root_h = self.root.winfo_height()
                
                if root_w > 1 and root_h > 1:
                    self.overlay_window.geometry(f"{root_w}x{root_h}+{root_x}+{root_y}")
                    # Ensure it stays on top
                    self.overlay_window.attributes('-topmost', True)
            except Exception as e:
                print(f"Error updating global pointer position: {e}")
            
            # Schedule next update
            self.root.after(100, self._update_position)
    
    def draw_pointer(self, hand_x, hand_y):
        """Draw pointer at normalized coordinates (0-1)"""
        if not self.active:
            self.create_overlay()
        
        if not self.overlay_window or not self.overlay_window.winfo_exists():
            # Recreate if destroyed
            self.create_overlay()
        
        if not self.overlay_canvas or not self.overlay_canvas.winfo_exists():
            return
        
        try:
            # Get canvas dimensions
            self.overlay_canvas.update_idletasks()
            canvas_width = self.overlay_canvas.winfo_width()
            canvas_height = self.overlay_canvas.winfo_height()
            
            if canvas_width <= 1 or canvas_height <= 1:
                # Canvas not ready yet
                return
            
            # Convert normalized coordinates to canvas coordinates
            px = int(hand_x * canvas_width)
            py = int(hand_y * canvas_height)
            
            # Remove old pointer
            if self.pointer_id:
                try:
                    if isinstance(self.pointer_id, list):
                        for pid in self.pointer_id:
                            self.overlay_canvas.delete(pid)
                    else:
                        self.overlay_canvas.delete(self.pointer_id)
                    self.overlay_canvas.delete("pointer")
                except:
                    pass
            
            # Draw new pointer (red circle with crosshair) - VERY VISIBLE
            pointer_size = 25  # Even larger for visibility
            line_length = 30   # Longer crosshair
            
            # Draw circle - bright red with thick white outline
            circle_id = self.overlay_canvas.create_oval(
                px - pointer_size, py - pointer_size,
                px + pointer_size, py + pointer_size,
                fill="#FF0000", outline="#FFFFFF", width=4, tags="pointer"
            )
            
            # Draw crosshair - thick white lines
            h_line = self.overlay_canvas.create_line(
                px - line_length, py, px + line_length, py,
                fill="#FFFFFF", width=4, tags="pointer"
            )
            v_line = self.overlay_canvas.create_line(
                px, py - line_length, px, py + line_length,
                fill="#FFFFFF", width=4, tags="pointer"
            )
            
            # Bring pointer to front
            self.overlay_canvas.tag_raise("pointer")
            
            # Store IDs for deletion
            self.pointer_id = [circle_id, h_line, v_line]
            
            # Force update to make sure it's visible
            self.overlay_canvas.update_idletasks()
            
        except Exception as e:
            print(f"Error drawing global pointer: {e}")
            import traceback
            traceback.print_exc()
    
    def clear_pointer(self):
        """Clear the pointer"""
        if self.overlay_canvas and self.overlay_canvas.winfo_exists():
            try:
                if self.pointer_id:
                    if isinstance(self.pointer_id, list):
                        for pid in self.pointer_id:
                            self.overlay_canvas.delete(pid)
                    else:
                        self.overlay_canvas.delete(self.pointer_id)
                    self.overlay_canvas.delete("pointer")
                self.pointer_id = None
            except:
                pass
    
    def destroy(self):
        """Destroy overlay"""
        try:
            if self.overlay_window and self.overlay_window.winfo_exists():
                self.overlay_window.destroy()
        except:
            pass
        self.overlay_window = None
        self.overlay_canvas = None
        self.active = False
