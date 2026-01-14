"""
Global Hand-Following Pointer System
Creates a visual pointer that follows hand movement and handles hover-to-click interactions
"""
import tkinter as tk
import time
import math

class HandPointer:
    """Global pointer system that follows hand movement and handles hover-to-click"""
    
    def __init__(self, root):
        self.root = root
        self.pointer_canvas = None
        self.pointer_id = None
        self.current_x = 0.5  # Normalized 0-1
        self.current_y = 0.5
        self.screen_width = root.winfo_screenwidth()
        self.screen_height = root.winfo_screenheight()
        
        # Hover tracking
        self.hovered_widget = None
        self.hover_start_time = None
        self.hover_dwell_time = 1.0  # 1 second to click
        self.registered_widgets = {}  # widget -> {"rect": (x, y, w, h), "callback": func}
        
        # Smoothing
        self.position_history = []
        self.history_size = 5
        
        # Create overlay canvas for pointer (always on top)
        self._create_pointer_canvas()
    
    def _create_pointer_canvas(self):
        """Create a transparent overlay canvas for the pointer"""
        # Create a top-level window that's always on top and transparent
        self.pointer_window = tk.Toplevel(self.root)
        self.pointer_window.overrideredirect(True)  # Remove window decorations
        self.pointer_window.attributes('-topmost', True)  # Always on top
        self.pointer_window.attributes('-alpha', 0.9)  # Slightly transparent
        self.pointer_window.configure(bg='black')
        self.pointer_window.attributes('-transparentcolor', 'black')  # Make black transparent
        
        # Make it cover the entire screen
        self.pointer_window.geometry(f"{self.screen_width}x{self.screen_height}+0+0")
        self.pointer_window.wm_attributes('-disabled', True)  # Don't capture mouse events
        
        # Create canvas
        self.pointer_canvas = tk.Canvas(
            self.pointer_window,
            width=self.screen_width,
            height=self.screen_height,
            bg='black',
            highlightthickness=0
        )
        self.pointer_canvas.pack(fill="both", expand=True)
        
        # Initial pointer position (center)
        self._draw_pointer(self.screen_width // 2, self.screen_height // 2)
    
    def _draw_pointer(self, x, y):
        """Draw the pointer at screen coordinates"""
        if not self.pointer_canvas:
            return
        
        # Remove old pointer
        if self.pointer_id:
            try:
                self.pointer_canvas.delete(self.pointer_id)
            except:
                pass
        
        # Draw pointer (circle with crosshair)
        pointer_size = 15
        self.pointer_id = self.pointer_canvas.create_oval(
            x - pointer_size, y - pointer_size,
            x + pointer_size, y + pointer_size,
            fill="#FF0000", outline="#FFFFFF", width=2
        )
        
        # Draw crosshair lines
        line_length = 20
        self.pointer_canvas.create_line(
            x - line_length, y, x + line_length, y,
            fill="#FFFFFF", width=2
        )
        self.pointer_canvas.create_line(
            x, y - line_length, x, y + line_length,
            fill="#FFFFFF", width=2
        )
    
    def update_position(self, hand_x, hand_y):
        """
        Update pointer position from hand coordinates (normalized 0-1)
        hand_x, hand_y: normalized coordinates from vision engine
        """
        # Add to history for smoothing
        self.position_history.append((hand_x, hand_y))
        if len(self.position_history) > self.history_size:
            self.position_history.pop(0)
        
        # Smooth position using average
        if self.position_history:
            avg_x = sum(p[0] for p in self.position_history) / len(self.position_history)
            avg_y = sum(p[1] for p in self.position_history) / len(self.position_history)
        else:
            avg_x, avg_y = hand_x, hand_y
        
        self.current_x = avg_x
        self.current_y = avg_y
        
        # Convert to screen coordinates
        screen_x = int(avg_x * self.screen_width)
        screen_y = int(avg_y * self.screen_height)
        
        # Draw pointer
        self._draw_pointer(screen_x, screen_y)
        
        # Check for widget hover
        self._check_hover(screen_x, screen_y)
    
    def register_widget(self, widget, callback=None):
        """
        Register a widget for hover-to-click detection
        callback: function to call when clicked (default: widget.invoke() for buttons)
        """
        def get_widget_rect():
            """Get widget's screen coordinates"""
            widget.update_idletasks()
            x = widget.winfo_rootx()
            y = widget.winfo_rooty()
            w = widget.winfo_width()
            h = widget.winfo_height()
            return (x, y, w, h)
        
        if callback is None:
            # Default: invoke button or call command
            if isinstance(widget, tk.Button):
                callback = widget.invoke
            elif hasattr(widget, 'command'):
                callback = widget.command
            else:
                callback = lambda: None
        
        self.registered_widgets[widget] = {
            "rect": get_widget_rect,
            "callback": callback
        }
    
    def unregister_widget(self, widget):
        """Unregister a widget"""
        if widget in self.registered_widgets:
            del self.registered_widgets[widget]
    
    def _check_hover(self, screen_x, screen_y):
        """Check if pointer is hovering over any registered widget"""
        current_time = time.time()
        hovered = None
        
        # Check all registered widgets
        for widget, info in self.registered_widgets.items():
            try:
                if not widget.winfo_exists():
                    continue
                
                rect = info["rect"]()
                x, y, w, h = rect
                
                # Check if pointer is within widget bounds
                if x <= screen_x <= x + w and y <= screen_y <= y + h:
                    hovered = widget
                    break
            except:
                continue
        
        # Handle hover state
        if hovered != self.hovered_widget:
            # Hover changed - reset timer
            self.hover_start_time = current_time if hovered else None
            self.hovered_widget = hovered
        
        # Check if dwell time reached
        if hovered and self.hover_start_time:
            elapsed = current_time - self.hover_start_time
            if elapsed >= self.hover_dwell_time:
                # Click!
                try:
                    info = self.registered_widgets[hovered]
                    info["callback"]()
                    # Reset hover to prevent repeated clicks
                    self.hover_start_time = None
                    self.hovered_widget = None
                except Exception as e:
                    print(f"Error executing widget callback: {e}")
    
    def hide(self):
        """Hide the pointer"""
        if self.pointer_window:
            self.pointer_window.withdraw()
    
    def show(self):
        """Show the pointer"""
        if self.pointer_window:
            self.pointer_window.deiconify()
    
    def destroy(self):
        """Clean up"""
        if self.pointer_window:
            try:
                self.pointer_window.destroy()
            except:
                pass


