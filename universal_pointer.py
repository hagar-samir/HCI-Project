"""
Universal Pointer System - Draws pointer on any canvas/widget
Works across all screens (login, signup, signin, admin, popups)
"""
import tkinter as tk

class UniversalPointer:
    """Draws a pointer on any canvas or widget"""
    
    @staticmethod
    def draw_pointer_on_canvas(canvas, hand_x, hand_y, pointer_id=None):
        """
        Draw pointer on a canvas from normalized hand coordinates (0-1)
        Returns the pointer_id for deletion on next frame
        """
        if not canvas or not canvas.winfo_exists():
            return None
        
        try:
            # Get canvas dimensions
            canvas.update_idletasks()
            canvas_width = canvas.winfo_width()
            canvas_height = canvas.winfo_height()
            
            if canvas_width <= 1 or canvas_height <= 1:
                return pointer_id
            
            # Convert normalized coordinates to canvas coordinates
            px = int(hand_x * canvas_width)
            py = int(hand_y * canvas_height)
            
            # Remove old pointer (handle both single ID and list of IDs)
            if pointer_id:
                try:
                    if isinstance(pointer_id, list):
                        for pid in pointer_id:
                            canvas.delete(pid)
                    else:
                        canvas.delete(pointer_id)
                    # Also delete by tag
                    canvas.delete("pointer")
                except:
                    pass
            
            # Draw new pointer (red circle with crosshair) - MAKE IT VERY VISIBLE
            pointer_size = 20  # Larger for visibility
            line_length = 25   # Longer crosshair
            
            # Draw circle - bright red with thick white outline
            circle_id = canvas.create_oval(
                px - pointer_size, py - pointer_size,
                px + pointer_size, py + pointer_size,
                fill="#FF0000", outline="#FFFFFF", width=3, tags="pointer"
            )
            
            # Draw crosshair - thick white lines
            h_line = canvas.create_line(
                px - line_length, py, px + line_length, py,
                fill="#FFFFFF", width=3, tags="pointer"
            )
            v_line = canvas.create_line(
                px, py - line_length, px, py + line_length,
                fill="#FFFFFF", width=3, tags="pointer"
            )
            
            # Bring pointer to front - CRITICAL
            canvas.tag_raise("pointer")
            # Also try to raise canvas itself
            try:
                canvas.lift()
            except:
                pass
            
            # Return a list of IDs for deletion
            return [circle_id, h_line, v_line]
        except Exception as e:
            return pointer_id
    
    @staticmethod
    def draw_pointer_on_widget(widget, hand_x, hand_y, pointer_id=None):
        """
        Draw pointer on any widget by creating a canvas overlay
        Returns the pointer_id for deletion on next frame
        """
        if not widget or not widget.winfo_exists():
            return None
        
        try:
            widget.update_idletasks()
            widget_width = widget.winfo_width()
            widget_height = widget.winfo_height()
            
            if widget_width <= 1 or widget_height <= 1:
                return pointer_id
            
            # Convert normalized coordinates to widget coordinates
            px = int(hand_x * widget_width)
            py = int(hand_y * widget_height)
            
            # Remove old pointer if it exists
            if pointer_id and hasattr(widget, 'delete'):
                try:
                    widget.delete(pointer_id)
                except:
                    pass
            
            # For non-canvas widgets, we can't draw directly
            # Return None - caller should handle this differently
            return None
        except:
            return pointer_id

