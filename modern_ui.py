"""
Modern UI Components for Smart Supermarket
Provides styled buttons, popups, forms, and dialogs with modern design
"""
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageDraw, ImageTk
import math

class ModernButton:
    """Modern button with rounded corners and hover effects"""
    def __init__(self, parent, text, command=None, width=200, height=45, 
                 bg="#7B68EE", fg="white", font=("Segoe UI", 11, "bold"),
                 hover_bg=None, active_bg=None, corner_radius=8, padding=15):
        self.parent = parent
        self.text = text
        self.command = command
        self.width = width
        self.height = height
        self.bg = bg
        self.fg = fg
        self.font = font
        self.hover_bg = hover_bg or self._lighten_color(bg, 15)
        self.active_bg = active_bg or self._darken_color(bg, 10)
        self.corner_radius = corner_radius
        self.padding = padding
        
        # Ensure parent exists and has a root window
        try:
            if not hasattr(parent, 'winfo_exists') or not parent.winfo_exists():
                raise RuntimeError("Parent widget does not exist")
            # Get root window from parent
            root = parent.winfo_toplevel()
            if not root.winfo_exists():
                raise RuntimeError("Root window does not exist")
        except Exception as e:
            print(f"ERROR: Cannot create ModernButton - {e}")
            raise
        
        # Create canvas for rounded button
        self.canvas = tk.Canvas(parent, width=width, height=height, 
                               highlightthickness=0, bg=parent.cget("bg"))
        self.canvas.pack()
        
        # Bind events
        self.canvas.bind("<Enter>", self._on_enter)
        self.canvas.bind("<Leave>", self._on_leave)
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        
        self.current_bg = bg
        self._draw()
    
    def _lighten_color(self, color, percent):
        """Lighten a hex color"""
        if isinstance(color, str) and color.startswith("#"):
            r = int(color[1:3], 16)
            g = int(color[3:5], 16)
            b = int(color[5:7], 16)
            r = min(255, int(r + (255 - r) * percent / 100))
            g = min(255, int(g + (255 - g) * percent / 100))
            b = min(255, int(b + (255 - b) * percent / 100))
            return f"#{r:02x}{g:02x}{b:02x}"
        return color
    
    def _darken_color(self, color, percent):
        """Darken a hex color"""
        if isinstance(color, str) and color.startswith("#"):
            r = int(color[1:3], 16)
            g = int(color[3:5], 16)
            b = int(color[5:7], 16)
            r = max(0, int(r * (1 - percent / 100)))
            g = max(0, int(g * (1 - percent / 100)))
            b = max(0, int(b * (1 - percent / 100)))
            return f"#{r:02x}{g:02x}{b:02x}"
        return color
    
    def _draw_rounded_rect(self, canvas, x1, y1, x2, y2, radius, fill, outline=None, width=0):
        """Draw rounded rectangle on canvas using native canvas methods (more reliable)"""
        # Use canvas.create_rounded_rectangle if available, otherwise use polygon approximation
        # For simplicity and reliability, use a simple rounded rectangle approximation
        width = int(x2 - x1)
        height = int(y2 - y1)
        
        # Draw main rectangle with rounded corners using polygon
        points = []
        # Top-left corner
        points.extend([(x1 + radius, y1), (x2 - radius, y1)])
        # Top-right corner arc
        for i in range(radius + 1):
            angle = math.pi / 2 * (1 - i / radius)
            points.append((x2 - radius + radius * math.cos(angle), y1 + radius - radius * math.sin(angle)))
        # Right side
        points.extend([(x2, y1 + radius), (x2, y2 - radius)])
        # Bottom-right corner arc
        for i in range(radius + 1):
            angle = math.pi / 2 * (i / radius)
            points.append((x2 - radius + radius * math.cos(angle), y2 - radius + radius * math.sin(angle)))
        # Bottom side
        points.extend([(x2 - radius, y2), (x1 + radius, y2)])
        # Bottom-left corner arc
        for i in range(radius + 1):
            angle = math.pi / 2 * (1 + i / radius)
            points.append((x1 + radius - radius * math.cos(angle), y2 - radius + radius * math.sin(angle)))
        # Left side
        points.extend([(x1, y2 - radius), (x1, y1 + radius)])
        # Top-left corner arc
        for i in range(radius + 1):
            angle = math.pi / 2 * (2 + i / radius)
            points.append((x1 + radius - radius * math.cos(angle), y1 + radius - radius * math.sin(angle)))
        
        # Draw filled polygon
        canvas.create_polygon(points, fill=fill, outline=outline or fill, width=width, smooth=True)
    
    def _draw(self):
        """Draw the button"""
        self.canvas.delete("all")
        
        # Draw shadow (subtle)
        shadow_offset = 2
        self._draw_rounded_rect(self.canvas, 
                                shadow_offset, shadow_offset,
                                self.width + shadow_offset, self.height + shadow_offset,
                                self.corner_radius, "#000000", width=0)
        
        # Draw button
        self._draw_rounded_rect(self.canvas, 0, 0, self.width, self.height,
                               self.corner_radius, self.current_bg)
        
        # Draw text
        self.canvas.create_text(self.width // 2, self.height // 2,
                               text=self.text, fill=self.fg, font=self.font)
    
    def _on_enter(self, event):
        """Mouse enters button"""
        self.current_bg = self.hover_bg
        self._draw()
        self.canvas.config(cursor="hand2")
    
    def _on_leave(self, event):
        """Mouse leaves button"""
        self.current_bg = self.bg
        self._draw()
        self.canvas.config(cursor="")
    
    def _on_click(self, event):
        """Button clicked"""
        self.current_bg = self.active_bg
        self._draw()
    
    def _on_release(self, event):
        """Button released"""
        self.current_bg = self.hover_bg
        self._draw()
        if self.command:
            self.command()
    
    def pack(self, **kwargs):
        """Pack the canvas"""
        self.canvas.pack(**kwargs)
    
    def grid(self, **kwargs):
        """Grid the canvas"""
        self.canvas.grid(**kwargs)
    
    def place(self, **kwargs):
        """Place the canvas"""
        self.canvas.place(**kwargs)


class ModernDialog:
    """Modern dialog/popup with rounded corners and shadow"""
    def __init__(self, parent, title="", message="", buttons=None, width=400, height=200):
        # Ensure parent exists
        try:
            if not hasattr(parent, 'winfo_exists') or not parent.winfo_exists():
                raise RuntimeError("Parent widget does not exist")
        except Exception as e:
            print(f"ERROR: Cannot create ModernDialog - {e}")
            raise
        
        self.parent = parent
        self.result = None
        
        # Create window
        self.win = tk.Toplevel(parent)
        # Always set a title to prevent blank "tk" window
        self.win.title(title if title else "Dialog")
        self.win.geometry(f"{width}x{height}")
        self.win.transient(parent)
        self.win.grab_set()
        self.win.configure(bg="#2C2F3E")
        
        # Center window
        self.win.update_idletasks()
        x = (self.win.winfo_screenwidth() // 2) - (width // 2)
        y = (self.win.winfo_screenheight() // 2) - (height // 2)
        self.win.geometry(f"{width}x{height}+{x}+{y}")
        
        # Main container with padding
        main_frame = tk.Frame(self.win, bg="#2C2F3E")
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Title
        if title:
            title_label = tk.Label(main_frame, text=title, 
                                  font=("Segoe UI", 16, "bold"),
                                  bg="#2C2F3E", fg="#E8F4F8")
            title_label.pack(pady=(0, 15))
        
        # Message
        if message:
            msg_label = tk.Label(main_frame, text=message,
                               font=("Segoe UI", 11),
                               bg="#2C2F3E", fg="#B0B8C8",
                               wraplength=width - 60, justify="left")
            msg_label.pack(pady=(0, 20))
        
        # Buttons
        if buttons:
            btn_frame = tk.Frame(main_frame, bg="#2C2F3E")
            btn_frame.pack()
            
            for i, (btn_text, btn_command) in enumerate(buttons):
                if i > 0:
                    tk.Label(btn_frame, text="  ", bg="#2C2F3E").pack(side="left")
                
                btn = tk.Button(btn_frame, text=btn_text, command=btn_command,
                               font=("Segoe UI", 10, "bold"),
                               bg="#7B68EE", fg="white",
                               activebackground="#6A5ACD", activeforeground="white",
                               relief="flat", cursor="hand2",
                               padx=20, pady=8, bd=0)
                btn.pack(side="left")
    
    def show(self):
        """Show dialog and wait for result"""
        self.win.wait_window()
        return self.result


class ModernInput:
    """Modern styled input field"""
    def __init__(self, parent, width=30, font=("Segoe UI", 11), bg="#1A1F2E", fg="#E8F4F8"):
        self.parent = parent
        self.width = width
        self.font = font
        
        # Container frame
        self.frame = tk.Frame(parent, bg=parent.cget("bg"))
        
        # Entry with modern styling
        self.entry = tk.Entry(self.frame, width=width, font=font,
                             bg=bg, fg=fg, insertbackground=fg,
                             relief="flat", bd=0, highlightthickness=2,
                             highlightbackground="#4A4A5C", highlightcolor="#7B68EE")
        self.entry.pack(padx=12, pady=10)
        
        # Underline effect
        self.underline = tk.Frame(self.frame, height=2, bg="#4A4A5C")
        self.underline.pack(fill="x", padx=12)
        
        # Bind focus events
        self.entry.bind("<FocusIn>", self._on_focus_in)
        self.entry.bind("<FocusOut>", self._on_focus_out)
    
    def _on_focus_in(self, event):
        """Input focused"""
        self.underline.config(bg="#7B68EE")
        self.entry.config(highlightcolor="#7B68EE")
    
    def _on_focus_out(self, event):
        """Input unfocused"""
        self.underline.config(bg="#4A4A5C")
        self.entry.config(highlightcolor="#7B68EE")
    
    def pack(self, **kwargs):
        """Pack the frame"""
        self.frame.pack(**kwargs)
    
    def grid(self, **kwargs):
        """Grid the frame"""
        self.frame.grid(**kwargs)
    
    def get(self):
        """Get entry value"""
        return self.entry.get()
    
    def set(self, value):
        """Set entry value"""
        self.entry.delete(0, tk.END)
        self.entry.insert(0, value)


def create_card_frame(parent, bg="#2C2F3E", padding=20, corner_radius=12):
    """Create a modern card-like frame with rounded corners"""
    card = tk.Frame(parent, bg=bg, relief="flat", bd=0)
    
    # Add padding
    inner = tk.Frame(card, bg=bg)
    inner.pack(fill="both", expand=True, padx=padding, pady=padding)
    
    return card, inner


def show_modern_message(parent, title, message, msg_type="info"):
    """Show modern styled message dialog"""
    colors = {
        "info": ("#4A90E2", "#2C2F3E"),
        "success": ("#7B68EE", "#2C2F3E"),
        "warning": ("#FF6B6B", "#2C2F3E"),
        "error": ("#FF5252", "#2C2F3E")
    }
    
    bg_color, text_bg = colors.get(msg_type, colors["info"])
    
    dialog = ModernDialog(parent, title=title, message=message, 
                         buttons=[("OK", lambda: None)],
                         width=450, height=180)
    return dialog

