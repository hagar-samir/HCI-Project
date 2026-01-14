"""
Hand Mouse System - Converts hand tracking to mouse cursor with click simulation
Works across all screens and popups
"""
import tkinter as tk
from tkinter import ttk
import time

class HandMouse:
    """Hand-based mouse cursor system"""
    
    def __init__(self, root):
        self.root = root
        self.overlay_window = None
        self.overlay_canvas = None
        self.pointer_id = None
        self.active = False
        
        # Hover detection for click simulation
        self.hover_start_time = None
        self.hover_widget = None
        self.hover_position = None
        self.hover_threshold = 0.5  # 0.5 seconds to trigger click
        self.last_hand_pos = None
        self.click_in_progress = False  # Prevent recursion
        self.last_click_time = 0  # Prevent rapid clicks
        
        # Cursor stability - smooth hand position
        self.position_history = []  # Store recent positions for smoothing
        self.history_size = 5  # Number of positions to average
        
        # Cursor stability - smooth hand position
        self.position_history = []  # Store recent positions for smoothing
        self.history_size = 5  # Number of positions to average
        
    def create_overlay(self):
        """Create overlay window for pointer"""
        try:
            if self.overlay_window is None or not self.overlay_window.winfo_exists():
                self.overlay_window = tk.Toplevel(self.root)
                self.overlay_window.overrideredirect(True)
                self.overlay_window.attributes('-topmost', True)
                
                # Use transparent color approach - make background transparent but pointer visible
                # On Windows, we can use transparentcolor to make specific color transparent
                try:
                    # Use a specific color for transparency
                    transparent_color = '#000001'  # Very dark, almost black
                    self.overlay_window.attributes('-transparentcolor', transparent_color)
                    self.overlay_window.configure(bg=transparent_color)
                    print("Using transparentcolor for overlay (pointer will be visible)")
                except:
                    # Fallback: use low alpha but pointer should still be visible
                    try:
                        self.overlay_window.attributes('-alpha', 0.3)  # Less transparent so pointer is visible
                        self.overlay_window.configure(bg='#000000')
                        print("Using alpha transparency for overlay")
                    except:
                        # Last resort: solid background (pointer will be very visible)
                        self.overlay_window.configure(bg='#000000')
                        try:
                            self.overlay_window.attributes('-alpha', 0.5)
                        except:
                            pass
                        print("Using solid background for overlay")
                
                # Update geometry
                self.root.update_idletasks()
                try:
                    root_w = self.root.winfo_width()
                    root_h = self.root.winfo_height()
                    root_x = self.root.winfo_x()
                    root_y = self.root.winfo_y()
                    if root_w > 1 and root_h > 1:
                        self.overlay_window.geometry(f"{root_w}x{root_h}+{root_x}+{root_y}")
                    else:
                        screen_w = self.root.winfo_screenwidth()
                        screen_h = self.root.winfo_screenheight()
                        self.overlay_window.geometry(f"{screen_w}x{screen_h}+0+0")
                except:
                    self.overlay_window.geometry("1920x1080+0+0")
                
                # Create canvas
                try:
                    canvas_bg = self.overlay_window.cget('bg')
                except:
                    canvas_bg = '#000000'
                self.overlay_canvas = tk.Canvas(self.overlay_window, bg=canvas_bg, highlightthickness=0, cursor="none")
                self.overlay_canvas.pack(fill="both", expand=True)
                
                # Make overlay pass-through for mouse events (allow normal mouse to work)
                # On Windows, we can't make a true click-through window, but we can:
                # 1. Make it very transparent (alpha 0.01)
                # 2. Forward mouse clicks to widgets below using event generation
                # 3. The hand mouse system will also simulate clicks when hovering
                
                def forward_click(event):
                    """Forward mouse clicks to the widget below"""
                    # Prevent recursion and rapid clicks
                    if self.click_in_progress:
                        return "break"
                    current_time = time.time()
                    if current_time - self.last_click_time < 0.1:  # 100ms cooldown
                        return "break"
                    
                    try:
                        self.click_in_progress = True
                        self.last_click_time = current_time
                        
                        # Get screen coordinates
                        screen_x = self.overlay_window.winfo_rootx() + event.x
                        screen_y = self.overlay_window.winfo_rooty() + event.y
                        # Find widget at that position
                        widget, widget_x, widget_y = self._find_widget_at_position(screen_x, screen_y)
                        if widget and widget != self.overlay_canvas and widget != self.overlay_window:
                            # Forward the click to the widget (but not to our overlay)
                            widget.event_generate("<Button-1>", x=widget_x, y=widget_y)
                            self.root.update_idletasks()
                            widget.event_generate("<ButtonRelease-1>", x=widget_x, y=widget_y)
                    except Exception as e:
                        print(f"Error forwarding click: {e}")
                    finally:
                        self.click_in_progress = False
                    return "break"  # Stop event propagation
                
                # Bind mouse events to forward clicks
                self.overlay_canvas.bind("<Button-1>", forward_click)
                self.overlay_canvas.bind("<ButtonRelease-1>", lambda e: None)
                # Ignore other events
                for event in ['<Button-2>', '<Button-3>', '<Motion>', '<Enter>', '<Leave>']:
                    self.overlay_canvas.bind(event, lambda e: None)
                
                self.active = True
                print("Hand mouse overlay created")
                self._update_position()
        except Exception as e:
            print(f"Error creating hand mouse overlay: {e}")
            import traceback
            traceback.print_exc()
    
    def _update_position(self):
        """Update overlay position"""
        if self.overlay_window and self.overlay_window.winfo_exists():
            try:
                self.root.update_idletasks()
                root_x = self.root.winfo_x()
                root_y = self.root.winfo_y()
                root_w = self.root.winfo_width()
                root_h = self.root.winfo_height()
                if root_w > 1 and root_h > 1:
                    self.overlay_window.geometry(f"{root_w}x{root_h}+{root_x}+{root_y}")
                    self.overlay_window.attributes('-topmost', True)
            except:
                pass
            self.root.after(100, self._update_position)
    
    def _find_widget_at_position(self, x, y):
        """Find the widget at the given screen coordinates"""
        try:
            # Check all Toplevel windows first (they're on top)
            # BUT skip our overlay window
            for child in self.root.winfo_children():
                if isinstance(child, tk.Toplevel) and child.winfo_exists():
                    # Skip our overlay window
                    if child == self.overlay_window:
                        continue
                    try:
                        child_x = child.winfo_rootx()
                        child_y = child.winfo_rooty()
                        child_w = child.winfo_width()
                        child_h = child.winfo_height()
                        child_rel_x = x - child_x
                        child_rel_y = y - child_y
                        if 0 <= child_rel_x < child_w and 0 <= child_rel_y < child_h:
                            widget = child.winfo_containing(child_rel_x, child_rel_y)
                            if widget and widget != child and widget != self.overlay_canvas:
                                # Get widget-relative coordinates
                                try:
                                    widget_root_x = widget.winfo_rootx()
                                    widget_root_y = widget.winfo_rooty()
                                    widget_x = x - widget_root_x
                                    widget_y = y - widget_root_y
                                except:
                                    widget_x = child_rel_x
                                    widget_y = child_rel_y
                                
                                # Check if widget is a child of TNotebook (tab labels, etc.)
                                # If so, find the parent TNotebook and return it instead
                                widget_type = widget.__class__.__name__
                                if widget_type not in ['TNotebook']:
                                    # Walk up the widget tree to find TNotebook parent
                                    try:
                                        current = widget
                                        for _ in range(10):  # Max 10 levels up
                                            parent = current.winfo_parent()
                                            if not parent:
                                                break
                                            parent_widget = current._nametowidget(parent)
                                            if parent_widget.__class__.__name__ == 'TNotebook':
                                                # Return the notebook with coordinates relative to it
                                                nb_root_x = parent_widget.winfo_rootx()
                                                nb_root_y = parent_widget.winfo_rooty()
                                                nb_x = x - nb_root_x
                                                nb_y = y - nb_root_y
                                                return parent_widget, nb_x, nb_y
                                            current = parent_widget
                                    except:
                                        pass
                                
                                # Return any widget - ensures ALL clickable widgets are detected
                                return widget, widget_x, widget_y
                    except:
                        continue
            
            # Check root window
            root_x = self.root.winfo_rootx()
            root_y = self.root.winfo_rooty()
            root_w = self.root.winfo_width()
            root_h = self.root.winfo_height()
            rel_x = x - root_x
            rel_y = y - root_y
            
            if 0 <= rel_x < root_w and 0 <= rel_y < root_h:
                widget = self.root.winfo_containing(rel_x, rel_y)
                if widget and widget != self.root and widget != self.overlay_canvas:
                    # Get widget-relative coordinates
                    try:
                        widget_root_x = widget.winfo_rootx()
                        widget_root_y = widget.winfo_rooty()
                        widget_x = x - widget_root_x
                        widget_y = y - widget_root_y
                    except:
                        widget_x = rel_x
                        widget_y = rel_y
                    
                    # Check if widget is a child of TNotebook (tab labels, etc.)
                    # If so, find the parent TNotebook
                    widget_type = widget.__class__.__name__
                    if widget_type not in ['TNotebook']:
                        # Walk up the widget tree to find TNotebook parent
                        try:
                            current = widget
                            for _ in range(10):  # Max 10 levels up
                                parent = current.winfo_parent()
                                if not parent:
                                    break
                                parent_widget = current._nametowidget(parent)
                                if parent_widget.__class__.__name__ == 'TNotebook':
                                    # Return the notebook with coordinates relative to it
                                    nb_root_x = parent_widget.winfo_rootx()
                                    nb_root_y = parent_widget.winfo_rooty()
                                    nb_x = x - nb_root_x
                                    nb_y = y - nb_root_y
                                    return parent_widget, nb_x, nb_y
                                current = parent_widget
                        except:
                            pass
                    
                    # Return any widget (including ttk buttons, labels with commands, etc.)
                    # This ensures ALL clickable widgets are detected
                    return widget, widget_x, widget_y
        except Exception as e:
            print(f"Error finding widget at position: {e}")
        return None, None, None
    
    def _simulate_click(self, widget, widget_x, widget_y):
        """Simulate a left mouse click on the widget at widget-relative coordinates"""
        # Prevent recursion and rapid clicks
        if self.click_in_progress:
            return
        current_time = time.time()
        if current_time - self.last_click_time < 0.3:  # 300ms cooldown between simulated clicks
            return
        
        try:
            if widget and widget.winfo_exists():
                # Don't click on our overlay
                if widget == self.overlay_canvas or widget == self.overlay_window:
                    return
                
                self.click_in_progress = True
                self.last_click_time = current_time
                
                # Ensure coordinates are within widget bounds
                try:
                    widget_w = widget.winfo_width()
                    widget_h = widget.winfo_height()
                    widget_x = max(0, min(widget_x, widget_w - 1))
                    widget_y = max(0, min(widget_y, widget_h - 1))
                except:
                    pass
                
                # Generate BOTH press and release events IMMEDIATELY
                # This ensures the click completes properly
                try:
                    # For buttons, we can also try invoking directly if it has a command
                    widget_type = widget.__class__.__name__
                    
                    # Try direct invocation first (works for tk.Button, ttk.Button, and any widget with invoke)
                    if hasattr(widget, 'invoke'):
                        try:
                            widget.invoke()  # Directly invoke the button's command
                            print(f"✓ Clicked {widget_type} via invoke()")
                        except Exception as invoke_error:
                            # Fallback to event generation if invoke fails
                            widget.event_generate("<Button-1>", x=widget_x, y=widget_y)
                            self.root.update_idletasks()
                            widget.event_generate("<ButtonRelease-1>", x=widget_x, y=widget_y)
                            self.root.update_idletasks()
                            print(f"✓ Clicked {widget_type} via events (invoke failed)")
                    # For TNotebook (navbar tabs), select the tab at the clicked position
                    elif widget_type == 'TNotebook':
                        try:
                            # TNotebook.index() returns the tab index at coordinates
                            # Coordinates must be relative to the notebook widget
                            tab_id = widget.index(f"@{widget_x},{widget_y}")
                            if tab_id is not None and tab_id >= 0:
                                widget.select(tab_id)  # Select the tab
                                print(f"✓ Clicked TNotebook tab {tab_id}")
                            else:
                                # Try event generation as fallback
                                widget.event_generate("<Button-1>", x=widget_x, y=widget_y)
                                self.root.update_idletasks()
                                widget.event_generate("<ButtonRelease-1>", x=widget_x, y=widget_y)
                                self.root.update_idletasks()
                                print(f"✓ Clicked {widget_type} via events (invalid tab)")
                        except Exception as tab_error:
                            # Fallback to event generation - this should trigger tab selection
                            widget.event_generate("<Button-1>", x=widget_x, y=widget_y)
                            self.root.update_idletasks()
                            widget.event_generate("<ButtonRelease-1>", x=widget_x, y=widget_y)
                            self.root.update_idletasks()
                            print(f"✓ Clicked {widget_type} via events (tab select error: {tab_error})")
                    # For Canvas-based buttons (like ModernButton), trigger the click event on canvas
                    elif widget_type == 'Canvas':
                        # Canvas buttons usually have click bindings
                        widget.event_generate("<Button-1>", x=widget_x, y=widget_y)
                        self.root.update_idletasks()
                        widget.event_generate("<ButtonRelease-1>", x=widget_x, y=widget_y)
                        self.root.update_idletasks()
                        print(f"✓ Clicked {widget_type} (Canvas) at ({widget_x}, {widget_y})")
                    # For Treeview (product lists), trigger selection
                    elif widget_type == 'Treeview':
                        widget.event_generate("<Button-1>", x=widget_x, y=widget_y)
                        self.root.update_idletasks()
                        widget.event_generate("<ButtonRelease-1>", x=widget_x, y=widget_y)
                        self.root.update_idletasks()
                        print(f"✓ Clicked {widget_type} at ({widget_x}, {widget_y})")
                    # For Labels or other widgets that might have click bindings
                    else:
                        # Use event generation for all other widgets
                        widget.event_generate("<Button-1>", x=widget_x, y=widget_y)
                        self.root.update_idletasks()
                        widget.event_generate("<ButtonRelease-1>", x=widget_x, y=widget_y)
                        self.root.update_idletasks()
                        print(f"✓ Clicked {widget_type} at ({widget_x}, {widget_y})")
                except Exception as e:
                    print(f"Error generating click events: {e}")
                    import traceback
                    traceback.print_exc()
        except Exception as e:
            print(f"Error simulating click: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # Reset quickly to allow next click
            self.click_in_progress = False
    
    def update_hand_position(self, hand_x, hand_y):
        """Update hand position and handle hover/click logic"""
        if not self.active:
            self.create_overlay()
        
        if not self.overlay_window or not self.overlay_window.winfo_exists():
            self.create_overlay()
        
        if not self.overlay_canvas or not self.overlay_canvas.winfo_exists():
            return
        
        try:
            # Get canvas dimensions
            self.overlay_canvas.update_idletasks()
            canvas_width = self.overlay_canvas.winfo_width()
            canvas_height = self.overlay_canvas.winfo_height()
            
            if canvas_width <= 1 or canvas_height <= 1:
                return
            
            # Convert normalized to canvas coordinates with smoothing for stability
            raw_px = hand_x * canvas_width
            raw_py = hand_y * canvas_height
            
            # Add to position history for smoothing
            self.position_history.append((raw_px, raw_py))
            if len(self.position_history) > self.history_size:
                self.position_history.pop(0)
            
            # Calculate smoothed position (average of recent positions)
            if len(self.position_history) >= 3:
                avg_x = sum(p[0] for p in self.position_history) / len(self.position_history)
                avg_y = sum(p[1] for p in self.position_history) / len(self.position_history)
                px = int(avg_x)
                py = int(avg_y)
            else:
                px = int(raw_px)
                py = int(raw_py)
            
            # Convert to screen coordinates
            overlay_x = self.overlay_window.winfo_rootx()
            overlay_y = self.overlay_window.winfo_rooty()
            screen_x = overlay_x + px
            screen_y = overlay_y + py
            
            # Check if hand position changed significantly (using smoothed position)
            hand_moved = True
            if self.last_hand_pos:
                dx = abs(px - self.last_hand_pos[0])
                dy = abs(py - self.last_hand_pos[1])
                if dx < 8 and dy < 8:  # Hand is relatively still (within 8 pixels for stability)
                    hand_moved = False
            
            self.last_hand_pos = (px, py)
            
            # Find widget at current position
            widget, widget_x, widget_y = self._find_widget_at_position(screen_x, screen_y)
            
            # Handle hover detection
            current_time = time.time()
            
            if widget and not hand_moved:
                # Hand is hovering over a widget
                # Skip our overlay widgets
                if widget == self.overlay_canvas or widget == self.overlay_window:
                    self.hover_start_time = None
                    self.hover_widget = None
                elif self.hover_widget == widget and self.hover_start_time:
                    # Still hovering over same widget
                    hover_duration = current_time - self.hover_start_time
                    if hover_duration >= self.hover_threshold:
                        # Trigger click IMMEDIATELY after 1 second!
                        self._simulate_click(widget, widget_x, widget_y)
                        # Reset hover to prevent multiple clicks
                        self.hover_start_time = None
                        self.hover_widget = None
                else:
                    # Started hovering over new widget
                    self.hover_start_time = current_time
                    self.hover_widget = widget
                    self.hover_position = (widget_x, widget_y)
            else:
                # Not hovering or hand moved
                self.hover_start_time = None
                self.hover_widget = None
            
            # Draw pointer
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
            
            # Draw pointer - Small and realistic like a mouse cursor
            # Just a red circle (no white dots)
            pointer_size = 8   # Small circle
            
            # Draw outer circle - red with thin white outline (no white dot)
            circle_id = self.overlay_canvas.create_oval(
                px - pointer_size, py - pointer_size,
                px + pointer_size, py + pointer_size,
                fill="#FF0000", outline="#FFFFFF", width=1, tags="pointer"
            )
            
            self.overlay_canvas.tag_raise("pointer")
            # Store pointer element IDs
            self.pointer_id = [circle_id]
            self.overlay_canvas.update_idletasks()
            
        except Exception as e:
            print(f"Error updating hand mouse: {e}")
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
        self.hover_start_time = None
        self.hover_widget = None
    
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

