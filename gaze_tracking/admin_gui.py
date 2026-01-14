"""
Admin GUI for product management, analytics, and customer data
Uses hand tracking for CRUD operations
"""
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk, ImageDraw, ImageFilter
import cv2
import numpy as np
import os
import time
from app.config import ASSETS_DIR, DATA_DIR
from app.db import DB
from app.reports import heatmap
from app.vision import VisionEngine
import math
import io

class AdminGUI:
    def __init__(self, root, db, vision, username, app_instance=None, tuio_state=None):
        self.root = root
        self.db = db
        self.vision = vision
        self.username = username
        self.app_instance = app_instance  # Reference to SupermarketApp for logout
        self.tuio_state = tuio_state  # TUIO state for product selection
        
        # Hand tracking state for CRUD
        self.hand_mode = None  # 'create', 'update', 'delete', None
        self.selected_product_sku = None
        self.hand_gesture_start_time = 0
        self.gesture_hold_time = 1.5  # seconds
        self.pointing_product = None  # Product being pointed at
        self.last_point_time = {}  # Track pointing duration
        
        # CRUD tab state
        self.crud_mode = None  # 'delete', 'update', 'add', None
        self.crud_selected_product = None  # Product selected for delete/update
        self.crud_quantity_detection_active = False
        self.crud_quantity_hold_start = None
        self.crud_action_window = None
        self.crud_status_label = None
        self.crud_menu_label = None
        self.crud_cancel_btn = None
        self.crud_tuio_hold_start = None  # For TUIO product selection
        self.crud_tuio_detected_fid = None  # Detected TUIO fiducial ID
        # Menu selection state
        self.crud_menu_selection_active = False  # True when waiting for menu selection
        self.crud_menu_selection_hold_start = None  # Timer for menu selection hold
        self.crud_menu_selected_option = None  # 1=ADD, 2=DELETE, 3=UPDATE
        
        # ADD mode state
        self.crud_add_object_detected = False  # Object detected in camera
        self.crud_add_captured_frame = None  # Captured frame when object detected
        self.crud_add_confirmation_active = False  # Waiting for thumbs up confirmation
        self.crud_add_confirmation_hold_start = None  # Thumbs up hold timer
        self.crud_add_fid_detection_active = False  # Waiting for TUIO FID scan
        self.crud_add_fid_hold_start = None  # TUIO FID hold timer
        # Price/quantity dialog state
        self.crud_add_price_numpad_window = None
        self.crud_add_price_confirm_window = None
        self.crud_add_price_confirm_start = None
        self.crud_add_price_confirmed = False
        self.crud_add_quantity_window = None
        self.crud_add_final_confirm_window = None
        self.crud_add_final_confirm_start = None
        self.crud_add_final_confirmed = False
        self.crud_add_captured_fid = None  # Scanned FID from TUIO
        self.crud_add_product_templates = {}  # Product templates for detection
        self.crud_add_last_detection_time = 0  # Throttle detection
        self.crud_add_detected_object_name = "Detected Object"  # Name of detected object
        
        # Heatmap display state
        self.heatmap_canvas = None  # Canvas for heatmap display
        self.heatmap_user_combo = None  # User selection combobox
        
        # Load product templates for object detection
        self._load_product_templates()
        
        self._build_ui()
        self._update_loop()
    
    def _load_product_templates(self):
        """Load product images as templates for object detection"""
        self.crud_add_product_templates = {}
        products = self.db.products()
        for p in products:
            path = os.path.join(ASSETS_DIR, p["image"])
            if os.path.exists(path):
                template = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if template is not None:
                    # Resize template to reasonable size for matching
                    h, w = template.shape
                    max_dim = 200
                    if h > max_dim or w > max_dim:
                        scale = max_dim / max(h, w)
                        new_h, new_w = int(h * scale), int(w * scale)
                        template = cv2.resize(template, (new_w, new_h))
                    self.crud_add_product_templates[p["sku"]] = template
                    print(f"Loaded template for {p['sku']}: {template.shape}")

    def _build_ui(self):
        """Build the admin interface"""
        # Ensure root window exists
        if not hasattr(self, 'root') or not self.root:
            print("ERROR: Root window not set in AdminGUI")
            return
        
        self.root.title("Admin Panel - Smart Supermarket")
        
        # Modern vintage theme for admin
        admin_bg = "#F5F1E8"  # Warm cream background
        admin_accent = "#4A7C7E"  # Vintage teal
        admin_shape = "#E8E0D8"  # Light beige
        
        self.root.configure(bg=admin_bg)
        
        # Main container with scrollbar
        self.canvas = tk.Canvas(self.root, bg=admin_bg, highlightthickness=0)
        canvas = self.canvas  # Keep reference for compatibility
        scrollbar = tk.Scrollbar(self.root, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg=admin_bg, padx=10, pady=10)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas_window = canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        
        def configure_canvas_window(event):
            canvas_width = event.width
            canvas.itemconfig(canvas_window, width=canvas_width)
        
        canvas.bind("<Configure>", configure_canvas_window)
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Bind mousewheel to canvas
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        # Use scrollable_frame as main_frame
        main_frame = scrollable_frame
        
        # Top: Header with logout button - vintage teal
        header_frame = tk.Frame(main_frame, bg=admin_accent)
        header_frame.pack(fill="x", pady=(0, 10))
        
        # Title on left - white text for contrast
        title_label = tk.Label(header_frame, text="Admin Panel", font=("Arial", 16, "bold"),
                              bg=admin_accent, fg="#FFFFFF")
        title_label.pack(side="left", padx=10)
        
        # Logout button on right (prominent) - vintage burgundy
        logout_btn = tk.Button(header_frame, text="🚪 Logout", command=self.logout,
                               width=15, height=2, font=("Arial", 12, "bold"),
                               bg="#8B5A5A", fg="#FFFFFF", activebackground="#7A4A4A",
                               relief="raised", cursor="hand2", bd=4)
        logout_btn.pack(side="right", padx=10, pady=5)
        
        # Top: Camera preview and hand tracking status
        top_frame = tk.Frame(main_frame, bg=admin_bg)
        top_frame.pack(fill="x", pady=(0, 10))
        
        # Left: Camera preview
        camera_frame = tk.LabelFrame(top_frame, text="Camera Preview (Hand Tracking)", bg=admin_bg, fg="#3D2F1F", font=("Arial", 10, "bold"), padx=5, pady=5)
        camera_frame.pack(side="left", padx=(0, 10))
        
        self.camera_preview = tk.Label(camera_frame, bg="#E8E0D8")
        self.camera_preview.pack()
        
        # Right: Camera preview info
        status_frame = tk.LabelFrame(top_frame, text="Status", bg=admin_bg, fg="#3D2F1F", font=("Arial", 10, "bold"), padx=10, pady=10)
        status_frame.pack(side="left", fill="y")
        
        tk.Label(status_frame, text="Product Management:", font=("Arial", 10, "bold"),
                 bg=admin_bg, fg="#3D2F1F").pack(anchor="w", pady=(0, 5))
        
        # Instructions for keyboard/mouse CRUD - dark text for clarity
        instructions = """
CRUD Operations:
• Click on product in list to select
• Fill form and click Create/Update/Delete buttons
• Use keyboard for all text input
        """
        tk.Label(status_frame, text=instructions, font=("Arial", 9), 
                 bg=admin_bg, fg="#5C4A3A", justify="left").pack(anchor="w", pady=(10, 0))
        
        self.hand_status = tk.Label(status_frame, text="Camera preview active", bg=admin_bg, fg="#5C4A3A", font=("Arial", 9))
        self.hand_status.pack(pady=(10, 0))
        
        # Middle: Button bar for navigation (clickable buttons instead of notebook tabs)
        nav_frame = tk.Frame(main_frame, bg=admin_bg)
        nav_frame.pack(fill="x", padx=10, pady=5)
        
        # Create tab frames (hidden, will be shown based on button clicks)
        self.tab_container = tk.Frame(main_frame, bg=admin_bg)
        self.tab_container.pack(fill="both", expand=True)
        
        # Tab 1: Product Management
        products_tab = tk.Frame(self.tab_container, bg=admin_bg)
        self._build_products_tab(products_tab)
        
        # Tab 2: Analytics
        analytics_tab = tk.Frame(self.tab_container, bg=admin_bg)
        self._build_analytics_tab(analytics_tab)
        
        # Tab 3: Customer Data
        customers_tab = tk.Frame(self.tab_container, bg=admin_bg)
        self._build_customers_tab(customers_tab)
        
        # Tab 4: Heatmaps
        heatmap_tab = tk.Frame(self.tab_container, bg=admin_bg)
        self._build_heatmap_tab(heatmap_tab)
        
        # Tab 5: CRUD (Gesture-based)
        self.crud_tab = tk.Frame(self.tab_container, bg=admin_bg)
        self._build_crud_tab(self.crud_tab)
        
        # Store tabs
        self.tabs = {
            "Products": products_tab,
            "Analytics": analytics_tab,
            "Customers": customers_tab,
            "Heatmaps": heatmap_tab,
            "CRUD": self.crud_tab
        }
        
        # Create clickable buttons for navigation
        self.current_tab = "Products"
        tab_names = ["Products", "Analytics", "Customers", "Heatmaps", "CRUD"]
        self.nav_buttons = {}
        
        for i, tab_name in enumerate(tab_names):
            btn = tk.Button(nav_frame, text=tab_name, 
                          command=lambda name=tab_name: self._switch_tab(name),
                          bg="#E0E0E0", fg="#333", font=("Arial", 12, "bold"),
                          relief="raised", bd=2, padx=40, pady=15,
                          cursor="hand2", width=15)
            btn.pack(side="left", padx=5)
            self.nav_buttons[tab_name] = btn
        
        # Show initial tab
        self._switch_tab("Products")
        
        # Keep notebook reference for compatibility (but use button navigation)
        self.notebook = None  # No longer using ttk.Notebook
        
        # CRITICAL: Force update to ensure all widgets are displayed
        self.root.update_idletasks()
        self.root.update()
        
        # Ensure window is visible and on top
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()
        
        # Capture admin panel screenshot for heatmap (after UI is built)
        self.root.after(1500, self._capture_admin_screenshot)  # Delay to ensure UI is fully rendered
        
        print("Admin interface built successfully")
    
    def _build_products_tab(self, parent):
        """Build product management tab"""
        # Product list - vintage style
        list_frame = tk.LabelFrame(parent, text="Products", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 10, "bold"), padx=5, pady=5)
        list_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))
        
        # Treeview for products
        columns = ("SKU", "Name", "Price", "Gender", "FID", "Quantity")
        self.product_tree = ttk.Treeview(list_frame, columns=columns, show="headings", height=15)
        
        # Style treeview for vintage theme
        style = ttk.Style()
        style.configure("Treeview", background="#FFFFFF", foreground="#3D2F1F", fieldbackground="#FFFFFF")
        style.configure("Treeview.Heading", background="#E8E0D8", foreground="#3D2F1F")
        style.map("Treeview", background=[("selected", "#4A7C7E")])
        
        for col in columns:
            self.product_tree.heading(col, text=col)
            self.product_tree.column(col, width=100)
        
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=self.product_tree.yview)
        self.product_tree.configure(yscrollcommand=scrollbar.set)
        
        self.product_tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Product form - make it smaller and not take up extra space - vintage style
        form_frame = tk.LabelFrame(parent, text="Product Details", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 10, "bold"), padx=10, pady=10)
        form_frame.pack(side="right", fill="y", padx=(10, 0))
        
        tk.Label(form_frame, text="SKU:", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 10)).grid(row=0, column=0, sticky="w", pady=5)
        self.sku_var = tk.StringVar()
        tk.Entry(form_frame, textvariable=self.sku_var, width=20, bg="#FFFFFF", fg="#2C2C2C").grid(row=0, column=1, pady=5)
        
        tk.Label(form_frame, text="Name:", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 10)).grid(row=1, column=0, sticky="w", pady=5)
        self.name_var = tk.StringVar()
        tk.Entry(form_frame, textvariable=self.name_var, width=20, bg="#FFFFFF", fg="#2C2C2C").grid(row=1, column=1, pady=5)
        
        tk.Label(form_frame, text="Price:", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 10)).grid(row=2, column=0, sticky="w", pady=5)
        self.price_var = tk.StringVar()
        tk.Entry(form_frame, textvariable=self.price_var, width=20, bg="#FFFFFF", fg="#2C2C2C").grid(row=2, column=1, pady=5)
        
        tk.Label(form_frame, text="Gender:", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 10)).grid(row=3, column=0, sticky="w", pady=5)
        self.gender_var = tk.StringVar(value="unisex")
        ttk.Combobox(form_frame, textvariable=self.gender_var, 
                    values=["unisex", "male", "female"], width=17, state="readonly").grid(row=3, column=1, pady=5)
        
        tk.Label(form_frame, text="FID:", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 10)).grid(row=4, column=0, sticky="w", pady=5)
        self.fid_var = tk.StringVar()
        tk.Entry(form_frame, textvariable=self.fid_var, width=20, bg="#FFFFFF", fg="#2C2C2C").grid(row=4, column=1, pady=5)
        
        tk.Label(form_frame, text="Image:", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 10)).grid(row=5, column=0, sticky="w", pady=5)
        self.image_var = tk.StringVar()
        tk.Entry(form_frame, textvariable=self.image_var, width=20, bg="#FFFFFF", fg="#2C2C2C").grid(row=5, column=1, pady=5)
        
        tk.Label(form_frame, text="Quantity:", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 10)).grid(row=6, column=0, sticky="w", pady=5)
        self.quantity_var = tk.StringVar(value="10")
        tk.Entry(form_frame, textvariable=self.quantity_var, width=20, bg="#FFFFFF", fg="#2C2C2C").grid(row=6, column=1, pady=5)
        
        btn_frame = tk.Frame(form_frame, bg="#FAF8F3")
        btn_frame.grid(row=7, column=0, columnspan=2, pady=10)
        
        tk.Button(btn_frame, text="Create", command=self._create_product, bg="#4A7C7E", fg="#FFFFFF", width=10, relief="raised", bd=3).pack(side="left", padx=5)
        tk.Button(btn_frame, text="Update", command=self._update_product, bg="#4A7C7E", fg="#FFFFFF", width=10, relief="raised", bd=3).pack(side="left", padx=5)
        tk.Button(btn_frame, text="Delete", command=self._delete_product, bg="#8B5A5A", fg="#FFFFFF", width=10, relief="raised", bd=3).pack(side="left", padx=5)
        tk.Button(btn_frame, text="Clear", command=self._clear_form, bg="#6B6B6B", fg="#FFFFFF", width=10, relief="raised", bd=3).pack(side="left", padx=5)
        
        self.product_tree.bind("<<TreeviewSelect>>", self._on_product_select)
        self._refresh_products()
    
    def _build_crud_tab(self, parent):
        """Build CRUD tab with menu-based gesture operations"""
        # Instructions - vintage style
        instructions_frame = tk.LabelFrame(parent, text="Instructions", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 10, "bold"), padx=10, pady=10)
        instructions_frame.pack(fill="x", pady=(0, 10))
        
        instructions_text = """
CRUD Menu Selection:
• Show finger count to select: 1 = ADD, 2 = DELETE, 3 = UPDATE
• Hold for 2 seconds to confirm selection
• Use X button to cancel any operation
        """
        tk.Label(instructions_frame, text=instructions_text, font=("Arial", 10),
                 bg="#FAF8F3", fg="#5C4A3A", justify="left").pack(anchor="w")
        
        # Menu display frame
        menu_frame = tk.LabelFrame(parent, text="CRUD Menu", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 10, "bold"), padx=10, pady=10)
        menu_frame.pack(fill="x", pady=10)
        
        self.crud_menu_label = tk.Label(menu_frame, text="1. ADD\n2. DELETE\n3. UPDATE", 
                                         font=("Arial", 14, "bold"), bg="#FAF8F3", fg="#3D2F1F", justify="left")
        self.crud_menu_label.pack(anchor="w", padx=10)
        
        # Status label - dark text for clarity
        self.crud_status_label = tk.Label(parent, text="Show finger count (1-3) to select operation", 
                                           font=("Arial", 12, "bold"), bg="#F5F1E8", fg="#3D2F1F")
        self.crud_status_label.pack(pady=10)
        
        # Cancel button (hidden by default, shown when in mode) - vintage burgundy
        self.crud_cancel_btn = tk.Button(parent, text="✕ Cancel", command=self._reset_crud_mode,
                                        font=("Arial", 12, "bold"), bg="#8B5A5A", fg="#FFFFFF",
                                        activebackground="#7A4A4A", relief="raised", cursor="hand2",
                                        width=15, height=2, bd=4)
        self.crud_cancel_btn.pack(pady=10)
        self.crud_cancel_btn.pack_forget()  # Hide initially
        
        # Product list for selection (delete/update)
        list_frame = tk.LabelFrame(parent, text="Products (for Delete/Update)", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 10, "bold"), padx=5, pady=5)
        list_frame.pack(fill="both", expand=True)
        
        columns = ("SKU", "Name", "Price", "Gender", "FID", "Quantity")
        self.crud_product_tree = ttk.Treeview(list_frame, columns=columns, show="headings", height=10)
        
        for col in columns:
            self.crud_product_tree.heading(col, text=col)
            self.crud_product_tree.column(col, width=100)
        
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=self.crud_product_tree.yview)
        self.crud_product_tree.configure(yscrollcommand=scrollbar.set)
        
        self.crud_product_tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Refresh product list
        self._refresh_crud_products()
    
    def _refresh_crud_products(self):
        """Refresh product list in CRUD tab"""
        for item in self.crud_product_tree.get_children():
            self.crud_product_tree.delete(item)
        
        products = self.db.products()
        for p in products:
            self.crud_product_tree.insert("", "end", values=(
                p["sku"], p["name"], f"${p['price']:.2f}", 
                p.get("gender_category", "unisex"), p["fiducial_id"],
                p.get("quantity", 0)
            ))
    
    def _build_analytics_tab(self, parent):
        """Build analytics tab"""
        # Product statistics - vintage style
        stats_frame = tk.LabelFrame(parent, text="Product Statistics", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 10, "bold"), padx=10, pady=10)
        stats_frame.pack(fill="both", expand=True)
        
        columns = ("SKU", "Name", "Customers", "Total Qty", "Revenue")
        self.stats_tree = ttk.Treeview(stats_frame, columns=columns, show="headings", height=15)
        
        for col in columns:
            self.stats_tree.heading(col, text=col)
            self.stats_tree.column(col, width=120)
        
        scrollbar = ttk.Scrollbar(stats_frame, orient="vertical", command=self.stats_tree.yview)
        self.stats_tree.configure(yscrollcommand=scrollbar.set)
        
        self.stats_tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        self._refresh_analytics()
    
    def _build_customers_tab(self, parent):
        """Build customer data tab"""
        # Customer emotions - vintage style
        emotions_frame = tk.LabelFrame(parent, text="Customer Emotions", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 10, "bold"), padx=10, pady=10)
        emotions_frame.pack(fill="both", expand=True)
        
        columns = ("Username", "Emotion", "Count")
        self.emotions_tree = ttk.Treeview(emotions_frame, columns=columns, show="headings", height=15)
        
        for col in columns:
            self.emotions_tree.heading(col, text=col)
            self.emotions_tree.column(col, width=150)
        
        scrollbar = ttk.Scrollbar(emotions_frame, orient="vertical", command=self.emotions_tree.yview)
        self.emotions_tree.configure(yscrollcommand=scrollbar.set)
        
        self.emotions_tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        self._refresh_customers()
    
    def _build_heatmap_tab(self, parent):
        """Build heatmap tab with radio button user selection"""
        heatmap_frame = tk.LabelFrame(parent, text="Gaze Heatmap", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 10, "bold"), padx=10, pady=10)
        heatmap_frame.pack(fill="both", expand=True)
        
        # User selection with radio buttons (vertical layout)
        user_selection_frame = tk.LabelFrame(heatmap_frame, text="Select User", bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 10, "bold"), padx=10, pady=10)
        user_selection_frame.pack(fill="x", pady=(0, 10))
        
        # Get list of users from database (without "all")
        self.heatmap_users = []
        try:
            users = self.db.conn.execute("SELECT DISTINCT username FROM users").fetchall()
            self.heatmap_users = [u["username"] for u in users]
        except:
            pass
        
        # Radio button variable
        self.heatmap_user_var = tk.StringVar()
        self.heatmap_radio_buttons = {}
        
        # Create radio buttons vertically
        if self.heatmap_users:
            for username in self.heatmap_users:
                rb = tk.Radiobutton(user_selection_frame, text=username, variable=self.heatmap_user_var,
                                   value=username, bg="#FAF8F3", fg="#3D2F1F", font=("Arial", 11),
                                   command=lambda u=username: self._on_heatmap_user_select(u),
                                   anchor="w", padx=10, pady=5)
                rb.pack(fill="x", padx=5, pady=2)
                self.heatmap_radio_buttons[username] = rb
        else:
            tk.Label(user_selection_frame, text="No users found", bg="#FAF8F3", fg="#666", 
                    font=("Arial", 10)).pack(pady=10)
        
        # Canvas for displaying heatmap with user's UI background (hidden initially)
        self.heatmap_canvas = tk.Canvas(heatmap_frame, bg="#E8E0D8", highlightthickness=1, relief="sunken")
        self.heatmap_canvas.pack(fill="both", expand=True, pady=10)
        
        # Store fullscreen window reference
        self.heatmap_fullscreen_window = None
    
    def _show_auto_dismiss_popup(self, title, message, duration_ms=2000):
        """Show popup that auto-dismisses after specified duration"""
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
        
        # Auto-dismiss after specified duration
        popup_win.after(duration_ms, popup_win.destroy)
    
    def _set_mode(self, mode):
        """Set hand tracking mode"""
        self.hand_mode = mode
        self.selected_product_sku = None
    
    def _on_product_select(self, event):
        """Handle product selection from tree"""
        selection = self.product_tree.selection()
        if selection:
            item = self.product_tree.item(selection[0])
            values = item['values']
            if values:
                self.sku_var.set(values[0])
                self.name_var.set(values[1])
                self.price_var.set(values[2])
                self.gender_var.set(values[3])
                self.fid_var.set(values[4] if len(values) > 4 else "")
                self.quantity_var.set(str(values[5]) if len(values) > 5 else "10")
                # Try to get image from product
                prod = self.db.product_by_sku(values[0])
                if prod:
                    self.image_var.set(prod.get("image", ""))
    
    def _refresh_products(self):
        """Refresh product list"""
        for item in self.product_tree.get_children():
            self.product_tree.delete(item)
        
        products = self.db.products()
        for p in products:
            self.product_tree.insert("", "end", values=(
                p["sku"], p["name"], f"${p['price']:.2f}", 
                p.get("gender_category", "unisex"), p["fiducial_id"],
                p.get("quantity", 0)
            ))
    
    def _refresh_analytics(self):
        """Refresh analytics"""
        for item in self.stats_tree.get_children():
            self.stats_tree.delete(item)
        
        stats = self.db.get_product_stats()
        for s in stats:
            self.stats_tree.insert("", "end", values=(
                s["sku"], s["name"], s["customer_count"] or 0,
                s["total_qty"] or 0, f"${s['total_revenue'] or 0:.2f}"
            ))
    
    def _refresh_customers(self):
        """Refresh customer data"""
        for item in self.emotions_tree.get_children():
            self.emotions_tree.delete(item)
        
        emotions = self.db.get_customer_emotions()
        for e in emotions:
            self.emotions_tree.insert("", "end", values=(
                e["username"], e["emotion"], e["count"]
            ))
    
    def _create_product(self):
        """Create new product"""
        try:
            sku = self.sku_var.get().strip()
            name = self.name_var.get().strip()
            price = float(self.price_var.get())
            fid = int(self.fid_var.get())
            gender = self.gender_var.get()
            image = self.image_var.get().strip()
            quantity = int(self.quantity_var.get()) if self.quantity_var.get() else 10
            
            if not all([sku, name, image]):
                messagebox.showwarning("Error", "Please fill all required fields")
                return
            
            self.db.product_create(sku, name, price, image, fid, gender, quantity)
            self._show_auto_dismiss_popup("Success", f"Product {name} created!")
            self._clear_form()
            self._refresh_products()
        except ValueError:
            messagebox.showerror("Error", "Invalid price, FID, or quantity")
        except Exception as e:
            messagebox.showerror("Error", str(e))
    
    def _update_product(self):
        """Update product"""
        try:
            sku = self.sku_var.get().strip()
            if not sku:
                messagebox.showwarning("Error", "Select a product to update")
                return
            
            name = self.name_var.get().strip()
            price = float(self.price_var.get())
            fid = int(self.fid_var.get())
            gender = self.gender_var.get()
            image = self.image_var.get().strip()
            quantity = int(self.quantity_var.get()) if self.quantity_var.get() else 10
            
            if not all([name, image]):
                messagebox.showwarning("Error", "Please fill all required fields")
                return
            
            self.db.product_update(sku, name=name, price=price, image=image, gender_category=gender, quantity=quantity)
            self._show_auto_dismiss_popup("Success", f"Product {name} updated!")
            self._clear_form()
            self._refresh_products()
        except ValueError:
            messagebox.showerror("Error", "Invalid price, FID, or quantity")
        except Exception as e:
            messagebox.showerror("Error", str(e))
    
    def _delete_product(self):
        """Delete product"""
        try:
            sku = self.sku_var.get().strip()
            if not sku:
                messagebox.showwarning("Error", "Select a product to delete")
                return
            
            if messagebox.askyesno("Confirm", f"Delete product {sku}?"):
                self.db.product_delete(sku)
                self._show_auto_dismiss_popup("Success", f"Product {sku} deleted!")
                self._clear_form()
                self._refresh_products()
        except Exception as e:
            messagebox.showerror("Error", str(e))
    
    def _clear_form(self):
        """Clear product form"""
        self.sku_var.set("")
        self.name_var.set("")
        self.price_var.set("")
        self.gender_var.set("unisex")
        self.fid_var.set("")
        self.image_var.set("")
        self.quantity_var.set("10")
    
    def _generate_heatmap(self):
        """Generate heatmap"""
        try:
            heatmap()
            self._load_heatmap()
            messagebox.showinfo("Success", "Heatmap generated!")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to generate heatmap: {e}")
    
    def _on_heatmap_user_select(self, username):
        """Handle radio button selection - automatically open fullscreen"""
        if username:
            # Automatically open fullscreen view when username is selected
            self._view_heatmap_fullscreen(username)
    
    def _generate_and_display_heatmap(self):
        """Generate heatmap from CSV data and display it"""
        username = self.heatmap_user_var.get() if hasattr(self, 'heatmap_user_var') else None
        if not username:
            messagebox.showwarning("Warning", "Please select a user")
            return
        try:
            heatmap(username=username)
            self._display_user_heatmap(username)
            messagebox.showinfo("Success", f"Heatmap generated for {username}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to generate heatmap: {e}")
    
    def _view_heatmap_fullscreen(self, username=None):
        """Open heatmap in fullscreen window with scrollbars"""
        if username is None:
            username = self.heatmap_user_var.get() if hasattr(self, 'heatmap_user_var') else None
            if not username:
                messagebox.showwarning("Warning", "Please select a user")
                return
        
        # Close existing fullscreen window if open
        if hasattr(self, 'heatmap_fullscreen_window') and self.heatmap_fullscreen_window:
            try:
                if self.heatmap_fullscreen_window.winfo_exists():
                    self.heatmap_fullscreen_window.destroy()
            except:
                pass
        
        # Create fullscreen window
        fullscreen_win = tk.Toplevel(self.root)
        fullscreen_win.title(f"Heatmap - {username}")
        fullscreen_win.state('zoomed')  # Maximize on Windows
        fullscreen_win.configure(bg="#000000")
        
        # Store reference
        self.heatmap_fullscreen_window = fullscreen_win
        
        # Create frame for scrollable area
        scroll_frame = tk.Frame(fullscreen_win, bg="#000000")
        scroll_frame.pack(fill="both", expand=True, padx=0, pady=0)
        
        # Create canvas with scrollbars
        canvas = tk.Canvas(scroll_frame, bg="#000000", highlightthickness=0)
        
        # Vertical scrollbar
        v_scrollbar = tk.Scrollbar(scroll_frame, orient="vertical", command=canvas.yview,
                                   bg="#333333", troughcolor="#1a1a1a", activebackground="#555555")
        v_scrollbar.pack(side="right", fill="y")
        
        # Horizontal scrollbar
        h_scrollbar = tk.Scrollbar(scroll_frame, orient="horizontal", command=canvas.xview,
                                   bg="#333333", troughcolor="#1a1a1a", activebackground="#555555")
        h_scrollbar.pack(side="bottom", fill="x")
        
        # Configure canvas scrollbars
        canvas.configure(yscrollcommand=v_scrollbar.set, xscrollcommand=h_scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        
        # Close button (on top of canvas)
        close_btn = tk.Button(fullscreen_win, text="✕ Close", command=fullscreen_win.destroy,
                              bg="#8B5A5A", fg="#FFFFFF", font=("Arial", 12, "bold"),
                              relief="raised", cursor="hand2", bd=3)
        close_btn.place(x=10, y=10)
        
        # Display heatmap in fullscreen
        try:
            # Get screen dimensions
            fullscreen_win.update_idletasks()
            screen_width = fullscreen_win.winfo_width()
            screen_height = fullscreen_win.winfo_height()
            
            # If window not yet sized, use screen dimensions
            if screen_width <= 1:
                screen_width = fullscreen_win.winfo_screenwidth()
            if screen_height <= 1:
                screen_height = fullscreen_win.winfo_screenheight()
            
            # Capture UI screenshot
            ui_screenshot = self._capture_ui_screenshot(username)
            
            # Calculate reasonable display size (maintain aspect ratio, scale reasonably)
            img_width = ui_screenshot.width
            img_height = ui_screenshot.height
            img_ratio = img_width / img_height
            
            # Use reasonable scale - fit to screen but allow up to 1.5x if needed
            # This maintains aspect ratio while being viewable
            scale_factor = min(screen_width / img_width, screen_height / img_height, 1.5)
            scale_factor = max(scale_factor, 0.8)  # Don't scale down too much
            
            display_width = int(img_width * scale_factor)
            display_height = int(img_height * scale_factor)
            
            # Ensure minimum size for visibility
            min_display_size = 800
            if display_width < min_display_size:
                display_width = min_display_size
                display_height = int(display_width / img_ratio)
            if display_height < min_display_size:
                display_height = min_display_size
                display_width = int(display_height * img_ratio)
            
            print(f"📊 Heatmap display: original={img_width}x{img_height}, display={display_width}x{display_height}, scale={scale_factor:.2f}")
            
            ui_screenshot_resized = ui_screenshot.resize((display_width, display_height), Image.Resampling.LANCZOS)
            
            # Load gaze data
            from app.config import GAZE_CSV
            import csv
            
            gaze_points = []
            if os.path.exists(GAZE_CSV):
                with open(GAZE_CSV, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        if row.get("username") != username:
                            continue
                        try:
                            x = float(row["x"])
                            y = float(row["y"])
                            gaze_points.append((x, y))
                        except:
                            continue
            
            if len(gaze_points) < 1:
                # Show message
                canvas.create_text(
                    screen_width // 2, screen_height // 2,
                    text=f"Not enough gaze data for {username}\n(Need at least 1 point)\n\nUsing PupilTracker (pupil eye tracking)",
                    fill="#FFF", font=("Arial", 16), justify="center"
                )
                return
            
            # Create heatmap overlay
            bins_x, bins_y = 200, 150
            hist = np.zeros((bins_y, bins_x))
            
            for gx, gy in gaze_points:
                bin_x = int(gx * bins_x)
                bin_y = int(gy * bins_y)
                bin_x = max(0, min(bins_x - 1, bin_x))
                bin_y = max(0, min(bins_y - 1, bin_y))
                hist[bin_y, bin_x] += 1
            
            if hist.max() > 0:
                hist = hist / hist.max()
            
            # Apply Gaussian smoothing
            try:
                from scipy import ndimage
                hist = ndimage.gaussian_filter(hist, sigma=3.0)
                if hist.max() > 0:
                    hist = hist / hist.max()
            except:
                pass
            
            # Create overlay
            overlay = Image.new('RGBA', (display_width, display_height), (0, 0, 0, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            
            cell_width = display_width / bins_x
            cell_height = display_height / bins_y
            
            for y in range(bins_y):
                for x in range(bins_x):
                    intensity = hist[y, x]
                    if intensity > 0.001:
                        # Color mapping
                        if intensity < 0.33:
                            ratio = intensity / 0.33
                            r = int(255 * ratio)
                            g = 255
                            b = int(255 * (1 - ratio))
                        elif intensity < 0.66:
                            ratio = (intensity - 0.33) / 0.33
                            r = 255
                            g = int(255 * (1 - ratio))
                            b = 0
                        else:
                            r, g, b = 255, 0, 0
                        
                        alpha = int(180 * intensity)
                        center_x = int(x * cell_width + cell_width / 2)
                        center_y = int(y * cell_height + cell_height / 2)
                        radius = int(max(3, min(cell_width, cell_height) * 1.5 * intensity))
                        
                        overlay_draw.ellipse(
                            [center_x - radius, center_y - radius,
                             center_x + radius, center_y + radius],
                            fill=(r, g, b, alpha),
                            outline=None
                        )
            
            overlay = overlay.filter(ImageFilter.GaussianBlur(radius=2))
            
            # Composite
            final_image = ui_screenshot_resized.copy().convert('RGBA')
            final_image = Image.alpha_composite(final_image, overlay)
            final_image = final_image.convert('RGB')
            
            # Convert to PhotoImage
            bg_image = ImageTk.PhotoImage(image=final_image, master=fullscreen_win)
            canvas.bg_image = bg_image  # Keep reference
            
            # Set canvas scroll region to image size
            canvas.config(scrollregion=(0, 0, display_width, display_height))
            
            # Display image at top-left (will be scrollable)
            canvas.create_image(0, 0, image=bg_image, anchor="nw")
            
            # Info text (positioned relative to image, not screen)
            info_x = min(display_width - 20, screen_width - 20)
            canvas.create_text(
                info_x, 20,
                text=f"GazeTracking (Pupil Eye Tracking)\n{len(gaze_points)} gaze points\n{username}",
                fill="#FFF", font=("Arial", 12, "bold"), anchor="ne", tags="info"
            )
            
            # Center the image in viewport if it's smaller than screen
            if display_width < screen_width and display_height < screen_height:
                canvas.xview_moveto(0.5 - (display_width / screen_width) / 2)
                canvas.yview_moveto(0.5 - (display_height / screen_height) / 2)
            
            # Bind mousewheel for scrolling
            def _on_mousewheel(event):
                if event.delta:
                    canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
                else:
                    if event.num == 4:
                        canvas.yview_scroll(-1, "units")
                    elif event.num == 5:
                        canvas.yview_scroll(1, "units")
            
            canvas.bind_all("<MouseWheel>", _on_mousewheel)
            canvas.bind_all("<Button-4>", _on_mousewheel)
            canvas.bind_all("<Button-5>", _on_mousewheel)
            
            # Update canvas to show scrollbars if needed
            fullscreen_win.update_idletasks()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to display heatmap: {e}")
            import traceback
            traceback.print_exc()
    
    def _capture_admin_screenshot(self):
        """Capture admin panel screenshot for heatmap generation"""
        if not self.username:
            return
        
        try:
            from PIL import ImageGrab
            import platform
            
            # Ensure UI is fully rendered
            self.root.update_idletasks()
            self.root.update()
            time.sleep(0.5)  # Longer delay to ensure full rendering
            
            # Get window geometry - use root coordinates for accurate screen position
            x = self.root.winfo_rootx()
            y = self.root.winfo_rooty()
            
            # Get actual window dimensions
            width = self.root.winfo_width()
            height = self.root.winfo_height()
            
            # Parse geometry string to get accurate dimensions (includes decorations)
            try:
                geometry = self.root.geometry()
                parts = geometry.split('+')
                if len(parts) >= 2:
                    size_part = parts[0]
                    if 'x' in size_part:
                        w, h = map(int, size_part.split('x'))
                        if w > width:
                            width = w
                        if h > height:
                            height = h
            except:
                pass
            
            # Ensure we have valid dimensions
            if width <= 1 or height <= 1:
                screen_width = self.root.winfo_screenwidth()
                screen_height = self.root.winfo_screenheight()
                width = screen_width
                height = screen_height
                x = 0
                y = 0
                print(f"⚠ Admin window dimensions invalid, using full screen: {width}x{height}")
            
            # Capture the entire admin window
            bbox = (x, y, x + width, y + height)
            print(f"📸 Capturing admin screenshot: bbox={bbox}, window_size={width}x{height}")
            
            img = ImageGrab.grab(bbox=bbox)
            
            # Verify captured image dimensions
            if img.size[0] != width or img.size[1] != height:
                print(f"⚠ Admin screenshot size mismatch: captured={img.size}, expected={width}x{height}")
                if img.size[0] > 0 and img.size[1] > 0:
                    img = img.resize((width, height), Image.Resampling.LANCZOS)
            
            # Save admin screenshot
            screenshot_dir = os.path.join(DATA_DIR, "ui_screenshots")
            os.makedirs(screenshot_dir, exist_ok=True)
            screenshot_path = os.path.join(screenshot_dir, f"{self.username}_admin_ui.png")
            img.save(screenshot_path, "PNG")
            
            # Save path to database
            self.db.save_ui_screenshot(self.username, screenshot_path)
            print(f"✓ Captured and saved admin screenshot for {self.username}: {screenshot_path} ({img.size[0]}x{img.size[1]})")
        except Exception as e:
            print(f"Error capturing admin screenshot: {e}")
            import traceback
            traceback.print_exc()
    
    def _capture_ui_screenshot(self, username):
        """Load saved UI screenshot from database (supports both customer and admin)"""
        try:
            # No "all" option - always use specific username
            
            # First, try to load saved screenshot from database (customer or admin)
            screenshot_path = self.db.get_ui_screenshot_path(username)
            if screenshot_path and os.path.exists(screenshot_path):
                img = Image.open(screenshot_path)
                print(f"✓ Loaded saved UI screenshot for {username}: {screenshot_path}")
                return img
            
            # If no saved screenshot, use fallback
            print(f"⚠ No saved screenshot for {username}, using fallback")
            if self.db.is_admin(username):
                # Admin fallback
                return self._create_fallback_ui_image(None)
            else:
                # Customer fallback
                user_gender = self.db.get_user_gender(username)
                return self._create_fallback_ui_image(user_gender)
        except Exception as e:
            print(f"Error loading UI screenshot: {e}")
            import traceback
            traceback.print_exc()
            # Return fallback
            user_gender = self.db.get_user_gender(username) if not self.db.is_admin(username) else None
            return self._create_fallback_ui_image(user_gender)
    
    def _create_fallback_ui_image(self, user_gender):
        """Create a fallback UI image if screenshot not available"""
        from PIL import Image, ImageDraw, ImageFont
        
        canvas_width = 800
        canvas_height = 600
        
        # Create background image with user's theme
        if user_gender == "male":
            bg_color = (135, 206, 235)  # Sky blue RGB
            canvas_bg = (176, 224, 230)  # Powder blue
        elif user_gender == "female":
            bg_color = (255, 182, 193)  # Light pink RGB
            canvas_bg = (255, 228, 225)  # Misty rose
        else:
            bg_color = (245, 245, 245)  # Light grey RGB
            canvas_bg = (240, 240, 240)  # Light grey
        
        # Create image
        img = Image.new('RGB', (canvas_width, canvas_height), bg_color)
        draw = ImageDraw.Draw(img)
        
        # Draw canvas background
        draw.rectangle([10, 10, canvas_width - 10, canvas_height - 50], fill=canvas_bg, outline="#666", width=2)
        
        # Load products for this user
        if user_gender:
            products = self.db.products(gender=user_gender)
        else:
            products = self.db.products()
        
        # Draw products in a circular menu (similar to actual UI)
        center_x, center_y = canvas_width // 2, (canvas_height - 50) // 2
        radius = min(canvas_width, canvas_height) // 3
        
        num_products = min(len(products), 12)  # Limit to 12 products for display
        for i, p in enumerate(products[:num_products]):
            angle = (2 * np.pi * i) / num_products
            x = center_x + radius * np.cos(angle)
            y = center_y + radius * np.sin(angle)
            
            # Draw product circle
            draw.ellipse([x - 30, y - 30, x + 30, y + 30], fill="#FFF", outline="#333", width=2)
            
            # Draw product name
            try:
                font = ImageFont.truetype("arial.ttf", 10)
            except:
                font = ImageFont.load_default()
            text = p["name"][:15]  # Truncate long names
            bbox = draw.textbbox((0, 0), text, font=font)
            text_width = bbox[2] - bbox[0]
            draw.text((x - text_width // 2, y + 35), text, fill="#333", font=font)
        
        # Draw status bar at bottom
        draw.rectangle([10, canvas_height - 40, canvas_width - 10, canvas_height - 10], 
                      fill="#666", outline="#333", width=1)
        try:
            font = ImageFont.truetype("arial.ttf", 12)
        except:
            font = ImageFont.load_default()
        
        return img
    
    def _display_user_heatmap(self, username):
        """Display heatmap with user's UI screenshot as background"""
        if self.heatmap_canvas is None:
            return
        
        try:
            # Clear canvas
            self.heatmap_canvas.delete("all")
            
            # Get canvas dimensions
            canvas_width = self.heatmap_canvas.winfo_width()
            canvas_height = self.heatmap_canvas.winfo_height()
            
            if canvas_width <= 1 or canvas_height <= 1:
                # Canvas not yet sized, schedule update
                self.root.after(100, lambda: self._display_user_heatmap(username))
                return
            
            # Capture UI screenshot
            ui_screenshot = self._capture_ui_screenshot(username)
            
            # Resize screenshot to fit canvas (keep for later compositing)
            ui_screenshot_resized = ui_screenshot.resize((canvas_width, canvas_height), Image.Resampling.LANCZOS)
            
            # Load gaze data from CSV
            # IMPORTANT: This CSV should only contain pupil-based gaze data (logged when pupils_located=True)
            # If you see heatmaps based on head movement, the CSV may contain old data from before
            # pupil-only tracking was implemented. Clear data/gaze.csv to start fresh.
            from app.config import GAZE_CSV
            import csv
            
            gaze_points = []
            if os.path.exists(GAZE_CSV):
                with open(GAZE_CSV, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        if row.get("username") != username:
                            continue
                        try:
                            x = float(row["x"])
                            y = float(row["y"])
                            gaze_points.append((x, y))
                        except:
                            continue
            
            if len(gaze_points) < 1:
                # Not enough data, show message
                self.heatmap_canvas.create_text(
                    canvas_width // 2, canvas_height // 2,
                    text=f"Not enough gaze data for {username}\n(Need at least 1 point)\n\nUsing PupilTracker (pupil eye tracking)",
                    fill="#666", font=("Arial", 12), justify="center"
                )
                return
            
            # Create blended heatmap overlay (like Wikipedia example)
            # Use higher resolution for smooth blending
            bins_x, bins_y = 200, 150  # Higher resolution for smooth blended areas
            hist = np.zeros((bins_y, bins_x))
            
            # Map gaze points to histogram bins
            for gx, gy in gaze_points:
                bin_x = int(gx * bins_x)
                bin_y = int(gy * bins_y)
                bin_x = max(0, min(bins_x - 1, bin_x))
                bin_y = max(0, min(bins_y - 1, bin_y))
                hist[bin_y, bin_x] += 1
            
            # Normalize histogram
            if hist.max() > 0:
                hist = hist / hist.max()
            
            # Apply strong Gaussian smoothing for blended blob-like appearance (like Wikipedia)
            try:
                from scipy import ndimage
                hist = ndimage.gaussian_filter(hist, sigma=3.0)  # Strong smoothing for blended blobs
                if hist.max() > 0:
                    hist = hist / hist.max()
            except:
                pass
            
            # Create RGBA overlay image for blended heatmap
            overlay = Image.new('RGBA', (canvas_width, canvas_height), (0, 0, 0, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            
            # Draw blended heatmap areas
            cell_width = canvas_width / bins_x
            cell_height = canvas_height / bins_y
            
            for y in range(bins_y):
                for x in range(bins_x):
                    intensity = hist[y, x]
                    if intensity > 0.001:  # Very low threshold - even 1 second of looking should show
                        # Map intensity to color: green (low) -> yellow (medium) -> red (high)
                        if intensity < 0.33:
                            # Green to yellow transition
                            ratio = intensity / 0.33
                            r = int(255 * ratio)
                            g = 255
                            b = int(255 * (1 - ratio))
                        elif intensity < 0.66:
                            # Yellow to red transition
                            ratio = (intensity - 0.33) / 0.33
                            r = 255
                            g = int(255 * (1 - ratio))
                            b = 0
                        else:
                            # Red (high intensity)
                            r = 255
                            g = 0
                            b = 0
                        
                        # Alpha based on intensity (semi-transparent overlay)
                        alpha = int(180 * intensity)  # Max 180 alpha for semi-transparency
                        
                        # Draw blended circular area (larger radius for blending)
                        center_x = int(x * cell_width + cell_width / 2)
                        center_y = int(y * cell_height + cell_height / 2)
                        radius = int(max(3, min(cell_width, cell_height) * 1.5 * intensity))
                        
                        # Draw circle with alpha blending
                        overlay_draw.ellipse(
                            [center_x - radius, center_y - radius,
                             center_x + radius, center_y + radius],
                            fill=(r, g, b, alpha),
                            outline=None
                        )
            
            # Apply additional Gaussian blur to overlay for smoother blending
            overlay = overlay.filter(ImageFilter.GaussianBlur(radius=2))
            
            # Composite overlay onto UI screenshot
            final_image = ui_screenshot_resized.copy().convert('RGBA')
            final_image = Image.alpha_composite(final_image, overlay)
            final_image = final_image.convert('RGB')
            
            # Convert to PhotoImage and display
            bg_image = ImageTk.PhotoImage(image=final_image, master=self.root)
            self.heatmap_canvas.bg_image = bg_image  # Keep reference
            self.heatmap_canvas.delete("background")  # Remove old background
            self.heatmap_canvas.create_image(0, 0, anchor="nw", image=bg_image, tags="background")
            
            # Add info text
            self.heatmap_canvas.create_text(
                canvas_width - 10, 10,
                text=f"GazeTracking (Pupil Eye Tracking)\n{len(gaze_points)} gaze points",
                fill="#FFF", font=("Arial", 9, "bold"), anchor="ne",
                tags="heatmap"
            )
        except Exception as e:
            print(f"Error displaying heatmap: {e}")
            import traceback
            traceback.print_exc()
    
    def _load_heatmap(self):
        """Load static heatmap image (for backward compatibility)"""
        try:
            heatmap_path = os.path.join(DATA_DIR, "heatmap.png")
            if os.path.exists(heatmap_path):
                img = Image.open(heatmap_path)
                img = img.resize((600, 400), Image.Resampling.LANCZOS)
                imgtk = ImageTk.PhotoImage(image=img, master=self.root)
                # This is for static heatmap display if needed
        except Exception as e:
            print(f"Error loading heatmap: {e}")
    
    def _update_loop(self):
        """Update camera and hand tracking"""
        try:
            # Check if root window still exists
            if not self.root.winfo_exists():
                return
        except:
            return
        
        try:
            ok, frame = self.vision.read()
            if not ok or frame is None:
                self.root.after(80, self._update_loop)
                return
        except Exception as e:
            print(f"Vision read error: {e}")
            self.root.after(80, self._update_loop)
            return
        
        try:
            v = self.vision.process(frame)
            
            # Display camera with hand landmarks
            frame_with_skeleton = v["frame"].copy()
            h, w = frame_with_skeleton.shape[:2]
            
            if v.get("hand_landmarks"):
                landmarks = v["hand_landmarks"]
                
                # Draw pointer on admin canvas
                if len(landmarks) >= 9:
                    index_tip = landmarks[8]
                    from app.universal_pointer import UniversalPointer
                    # Draw on main admin canvas if it exists
                    if hasattr(self, 'canvas') and self.canvas and self.canvas.winfo_exists():
                        pointer_key = 'admin_canvas'
                        if not hasattr(self, 'pointer_ids'):
                            self.pointer_ids = {}
                        self.pointer_ids[pointer_key] = UniversalPointer.draw_pointer_on_canvas(
                            self.canvas, index_tip.x, index_tip.y, 
                            self.pointer_ids.get(pointer_key)
                        )
                
                # Draw hand landmarks
                for lm in landmarks:
                    lx = int(lm.x * w)
                    ly = int(lm.y * h)
                    cv2.circle(frame_with_skeleton, (lx, ly), 3, (0, 255, 0), -1)
                
                # Draw pointing indicator if pointing
                if v.get("pointing") and v.get("index_tip_pos"):
                    tip_x, tip_y = v["index_tip_pos"]
                    tip_px = int(tip_x * w)
                    tip_py = int(tip_y * h)
                    cv2.circle(frame_with_skeleton, (tip_px, tip_py), 8, (255, 0, 0), 2)
                    cv2.putText(frame_with_skeleton, "POINTING", (tip_px + 10, tip_py), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
            # Draw eye tracker indicator using GazeTracking (pupil tracking)
            # ONLY use GazeTracking - do NOT fall back to MediaPipe (tracks head, not eyes)
            gaze_point = v.get("gaze_point")
            pupils_located = v.get("pupils_located", False)
            
            # Log admin gaze data for heatmap generation
            if gaze_point and pupils_located:
                # Use GazeTracking library results (pupil-based, tracks eye movement not head)
                gx, gy = gaze_point
                # Log admin gaze data for heatmap
                from app.reports import log_gaze
                log_gaze(self.username, gx, gy, "admin_panel")
            else:
                # No valid gaze tracking - don't show indicator
                gx, gy = None, None
            
            # NOTE: Gaze indicator is shown on MAIN CANVAS (red dot), not on camera feed
            # Camera feed shows raw video only
            
            # Handle CRUD gestures if in CRUD tab (pass v to avoid reprocessing)
            try:
                self._handle_crud_gestures(v, frame)
            except Exception as e:
                print(f"CRUD: Error in _handle_crud_gestures: {e}")
                import traceback
                traceback.print_exc()
            
            # Handle name confirmation (thumbs up after name entry)
            if hasattr(self, 'crud_add_name_confirm_window') and self.crud_add_name_confirm_window:
                try:
                    if self.crud_add_name_confirm_window.winfo_exists() and not self.crud_add_name_confirmed:
                        self._handle_name_confirmation(v)
                except:
                    pass
            
            # Handle price numpad button hover detection (hold for 2 seconds to select)
            if hasattr(self, 'crud_add_price_numpad_window') and self.crud_add_price_numpad_window:
                try:
                    if self.crud_add_price_numpad_window.winfo_exists() and not self.crud_add_price_confirmed:
                        self._handle_price_numpad_hover(v)
                        self._handle_price_confirmation(v)
                except:
                    pass
            
            # Handle quantity detection
            if hasattr(self, 'crud_add_quantity_window') and self.crud_add_quantity_window:
                try:
                    if self.crud_add_quantity_window.winfo_exists():
                        self._handle_quantity_gestures(v)
                except:
                    pass
            
            # Quantity confirmation is now handled directly in _handle_quantity_gestures (no thumbs up needed)
            
            # Handle gender selection (finger counting 1-3)
            if hasattr(self, 'crud_add_gender_window') and self.crud_add_gender_window:
                try:
                    if self.crud_add_gender_window.winfo_exists() and not self.crud_add_gender_confirmed:
                        self._handle_gender_gestures(v)
                except:
                    pass
            
            # Update hand keyboard if it's open (for product name entry)
            if hasattr(self, 'crud_add_name_keyboard') and self.crud_add_name_keyboard:
                try:
                    if self.crud_add_name_keyboard.win.winfo_exists():
                        # Get hand position for keyboard
                        if v.get("hand_landmarks") and len(v.get("hand_landmarks")) >= 9:
                            index_tip = v["hand_landmarks"][8]
                            hand_x = index_tip.x
                            hand_y = index_tip.y
                            
                            # Get keyboard window position and size
                            kb_win = self.crud_add_name_keyboard.win
                            kb_win.update_idletasks()
                            kb_x = kb_win.winfo_rootx()
                            kb_y = kb_win.winfo_rooty()
                            kb_w = kb_win.winfo_width()
                            kb_h = kb_win.winfo_height()
                            
                            # Get screen dimensions
                            screen_width = self.root.winfo_screenwidth()
                            screen_height = self.root.winfo_screenheight()
                            
                            # Convert normalized hand position (0-1) to absolute screen coordinates
                            screen_hand_x = hand_x * screen_width
                            screen_hand_y = hand_y * screen_height
                            
                            # Convert to keyboard window-relative coordinates
                            kb_rel_x = screen_hand_x - kb_x
                            kb_rel_y = screen_hand_y - kb_y
                            
                            # Clamp to keyboard window bounds
                            kb_rel_x = max(0, min(kb_w, kb_rel_x))
                            kb_rel_y = max(0, min(kb_h, kb_rel_y))
                            
                            # Update keyboard with hand position
                            self.crud_add_name_keyboard.update_pointing(kb_rel_x, kb_rel_y)
                            
                            # Draw pointer on keyboard canvas
                            from app.universal_pointer import UniversalPointer
                            self.crud_add_name_keyboard.pointer_id = UniversalPointer.draw_pointer_on_canvas(
                                self.crud_add_name_keyboard.canvas, hand_x, hand_y,
                                self.crud_add_name_keyboard.pointer_id
                            )
                            
                            # Name confirmation is handled via on_name_confirm callback
                            # which shows a confirmation dialog and waits for thumbs up
                except Exception as e:
                    print(f"Error updating admin keyboard: {e}")
            
            # Draw pointer using global overlay (works on ALL screens and popups)
            if v.get("hand_landmarks") and len(v.get("hand_landmarks")) >= 9:
                index_tip = v["hand_landmarks"][8]
                # Use app instance's hand mouse if available
                if hasattr(self, 'app_instance') and self.app_instance:
                    if hasattr(self.app_instance, 'hand_mouse') and self.app_instance.hand_mouse:
                        self.app_instance.hand_mouse.update_hand_position(index_tip.x, index_tip.y)
            else:
                # No hand detected - clear pointer
                if hasattr(self, 'app_instance') and self.app_instance:
                    if hasattr(self.app_instance, 'hand_mouse') and self.app_instance.hand_mouse:
                        self.app_instance.hand_mouse.clear_pointer()
            
            # Update camera preview
            rgb = cv2.cvtColor(frame_with_skeleton, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb).resize((400, 300))
            # Create PhotoImage with explicit master to prevent "tk" popup
            imgtk = ImageTk.PhotoImage(image=img, master=self.root)
            self.camera_preview.imgtk = imgtk  # Keep reference
            self.camera_preview.config(image=imgtk)
            
            # Update hand status
            if v.get("hand_landmarks"):
                if v.get("thumbs_confirmed"):
                    self.hand_status.config(text="Thumbs up detected", foreground="#4CAF50")
                elif v.get("thumbs_down"):
                    self.hand_status.config(text="Thumbs down detected", foreground="#FF6B6B")
                elif v.get("hand_closed"):
                    self.hand_status.config(text="Hand closed detected", foreground="#FF9800")
                elif v.get("hand_open"):
                    self.hand_status.config(text="Hand open", foreground="#2196F3")
                else:
                    self.hand_status.config(text="Hand detected", foreground="#B0B8C8")
            else:
                self.hand_status.config(text="No hand detected", foreground="#B0B8C8")
            
            # Monitor face detection for auto-logout
            face_detected = v.get("face_vec") is not None
            current_time = time.time()
            if face_detected:
                if not hasattr(self, 'last_face_detection_time'):
                    self.last_face_detection_time = current_time
                else:
                    self.last_face_detection_time = current_time
            elif hasattr(self, 'last_face_detection_time') and self.last_face_detection_time is not None:
                # Face not detected - check timeout
                time_since_face = current_time - self.last_face_detection_time
                if time_since_face >= 5.0:  # 5 seconds timeout
                    # Auto-logout
                    print(f"⚠ Face not detected for {time_since_face:.1f} seconds - auto-logging out...")
                    self.logout()
                    return
            else:
                # Initialize timer on first frame
                self.last_face_detection_time = current_time
        except Exception as e:
            print(f"Update loop error: {e}")
        
        # Schedule next update
        self.root.after(80, self._update_loop)
    
    def _switch_tab(self, tab_name):
        """Switch to a different tab (button-based navigation)"""
        # Hide all tabs
        for tab in self.tabs.values():
            tab.pack_forget()
        
        # Update button styles
        if hasattr(self, 'nav_buttons'):
            for name, btn in self.nav_buttons.items():
                if name == tab_name:
                    btn.config(bg="#F5F5F5", relief="sunken", bd=2)
                else:
                    btn.config(bg="#E0E0E0", relief="raised", bd=2)
        
        # Show selected tab
        if tab_name in self.tabs:
            self.tabs[tab_name].pack(fill="both", expand=True)
            self.current_tab = tab_name
            
            # Reset CRUD mode when switching tabs
            if tab_name != "CRUD":
                self._reset_crud_mode()
    
    def _on_tab_changed(self, event=None):
        """Reset CRUD mode when switching tabs (legacy - now handled by _switch_tab)"""
        # Always reset when tab changes
        self._reset_crud_mode()
    
    def _reset_crud_mode(self):
        """Reset all CRUD mode state"""
        self.crud_mode = None
        self.crud_selected_product = None
        self.crud_quantity_detection_active = False
        self.crud_quantity_hold_start = None
        self.crud_tuio_hold_start = None
        # Reset ADD mode state
        self.crud_add_object_detected = False
        self.crud_add_captured_frame = None
        self.crud_add_confirmation_active = False
        self.crud_add_confirmation_hold_start = None
        self.crud_add_fid_detection_active = False
        self.crud_add_fid_hold_start = None
        self.crud_add_captured_fid = None
        self.crud_add_captured_name = None
        # Reset price/quantity dialog state
        if hasattr(self, 'crud_add_price_numpad_window') and self.crud_add_price_numpad_window:
            try:
                if self.crud_add_price_numpad_window.winfo_exists():
                    self.crud_add_price_numpad_window.destroy()
            except:
                pass
        if hasattr(self, 'crud_add_price_confirm_window') and self.crud_add_price_confirm_window:
            try:
                if self.crud_add_price_confirm_window.winfo_exists():
                    self.crud_add_price_confirm_window.destroy()
            except:
                pass
        if hasattr(self, 'crud_add_quantity_window') and self.crud_add_quantity_window:
            try:
                if self.crud_add_quantity_window.winfo_exists():
                    self.crud_add_quantity_window.destroy()
            except:
                pass
        if hasattr(self, 'crud_add_final_confirm_window') and self.crud_add_final_confirm_window:
            try:
                if self.crud_add_final_confirm_window.winfo_exists():
                    self.crud_add_final_confirm_window.destroy()
            except:
                pass
        self.crud_add_price_confirm_start = None
        self.crud_add_price_confirmed = False
        self.crud_add_price_buttons = {}
        self.crud_add_price_button_hold_start = {}
        self.crud_add_price_current_selection = None
        self.crud_add_quantity_gesture_start = None
        self.crud_add_last_finger_count = None
        self.crud_add_quantity_thumbs_start = None
        self.crud_add_quantity_confirmed = False
        self.crud_add_gender_gesture_start = None
        self.crud_add_last_gender_finger_count = None
        self.crud_add_gender_confirmed = False
        self.crud_add_captured_price = None
        self.crud_add_captured_quantity = None
        self.crud_add_captured_gender = None
        # Close gender window if open
        if hasattr(self, 'crud_add_gender_window') and self.crud_add_gender_window:
            try:
                if self.crud_add_gender_window.winfo_exists():
                    self.crud_add_gender_window.destroy()
            except:
                pass
        self.crud_add_last_detected_sku = None
        self.crud_add_detected_object_name = "Detected Object"
        # Reset menu selection state
        self.crud_menu_selection_active = False
        self.crud_menu_selection_hold_start = None
        self.crud_menu_selected_option = None
        # Update UI
        if hasattr(self, 'crud_status_label') and self.crud_status_label:
            try:
                self.crud_status_label.config(text="Show finger count (1-3) to select operation", foreground="#B0B8C8")
            except:
                pass
        if hasattr(self, 'crud_menu_label') and self.crud_menu_label:
            try:
                self.crud_menu_label.config(text="1. ADD\n2. DELETE\n3. UPDATE", foreground="#E8F4F8")
            except:
                pass
        if hasattr(self, 'crud_cancel_btn') and self.crud_cancel_btn:
            try:
                self.crud_cancel_btn.pack_forget()  # Hide cancel button
            except:
                pass
    
    def _handle_crud_gestures(self, v, frame):
        """Handle CRUD gestures in CRUD tab"""
        # Only handle CRUD gestures if we're in the CRUD tab
        if self.current_tab != "CRUD":
            # Not in CRUD tab, reset mode and don't handle gestures
            if self.crud_mode is not None:
                self._reset_crud_mode()
            return
        
        # Debug: print when function is called
        print(f"CRUD: _handle_crud_gestures called, crud_mode={self.crud_mode}, frame={'present' if frame is not None else 'None'}")
        
        # Check if we're in CRUD mode
        if self.crud_mode is None:
            # Menu selection mode - wait for finger count (1-3)
            finger_count = v.get("finger_count", 0)
            
            if 1 <= finger_count <= 3:
                now = time.time()
                if self.crud_menu_selected_option != finger_count:
                    # New selection - reset timer
                    self.crud_menu_selected_option = finger_count
                    self.crud_menu_selection_hold_start = now
                    self.crud_menu_selection_active = True
                    
                    options = {1: "ADD", 2: "DELETE", 3: "UPDATE"}
                    self.crud_status_label.config(
                        text=f"Selected: {options[finger_count]}\nHold for 2 seconds to confirm...",
                        foreground="#4CAF50" if finger_count == 1 else "#FF6B6B" if finger_count == 2 else "#FF9800"
                    )
                    # Highlight selected option in menu
                    menu_text = "1. ADD\n2. DELETE\n3. UPDATE"
                    lines = menu_text.split("\n")
                    lines[finger_count - 1] = f">>> {lines[finger_count - 1]} <<<"
                    self.crud_menu_label.config(text="\n".join(lines))
                else:
                    # Same selection - check hold duration
                    if self.crud_menu_selection_hold_start is not None:
                        hold_duration = now - self.crud_menu_selection_hold_start
                        progress = min(hold_duration / 2.0, 1.0) * 100
                        options = {1: "ADD", 2: "DELETE", 3: "UPDATE"}
                        self.crud_status_label.config(
                            text=f"Selected: {options[finger_count]}\nHold: {progress:.0f}% (2 seconds)",
                            foreground="#4CAF50" if finger_count == 1 else "#FF6B6B" if finger_count == 2 else "#FF9800"
                        )
                        
                        if hold_duration >= 2.0:
                            # Selection confirmed - enter mode
                            if finger_count == 1:
                                # ADD mode - detect object first
                                self.crud_mode = "add"  # Set mode to "add"
                                self.crud_menu_selection_active = False
                                self.crud_menu_selection_hold_start = None
                                self.crud_status_label.config(
                                    text="ADD MODE: Show object to camera",
                                    foreground="#4CAF50"
                                )
                                self.crud_cancel_btn.pack(pady=10)  # Show cancel button
                                self.crud_add_object_detected = False
                                print(f"CRUD: Entered ADD mode, crud_mode={self.crud_mode}")
                            elif finger_count == 2:
                                # DELETE mode
                                self.crud_mode = "delete"
                                self.crud_menu_selection_active = False
                                self.crud_menu_selection_hold_start = None
                                self.crud_status_label.config(
                                    text="DELETE MODE: Show product TUIO to camera and hold for 2 seconds",
                                    foreground="#FF6B6B"
                                )
                                self.crud_cancel_btn.pack(pady=10)  # Show cancel button
                                self._refresh_crud_products()
                            elif finger_count == 3:
                                # UPDATE mode
                                self.crud_mode = "update"
                                self.crud_menu_selection_active = False
                                self.crud_menu_selection_hold_start = None
                                self.crud_status_label.config(
                                    text="UPDATE MODE: Show product TUIO to camera and hold for 2 seconds",
                                    foreground="#FF9800"
                                )
                                self.crud_cancel_btn.pack(pady=10)  # Show cancel button
                                self._refresh_crud_products()
            else:
                # No valid selection - reset
                if self.crud_menu_selection_active:
                    self.crud_menu_selected_option = None
                    self.crud_menu_selection_hold_start = None
                    self.crud_menu_selection_active = False
                    self.crud_status_label.config(
                        text="Show finger count (1-3) to select operation",
                        foreground="#B0B8C8"
                    )
                    self.crud_menu_label.config(text="1. ADD\n2. DELETE\n3. UPDATE")
        else:
            # Handle mode-specific gestures (no exit with gestures - only X button)
            if self.crud_mode == "delete":
                self._handle_delete_mode(v)
            elif self.crud_mode == "update":
                self._handle_update_mode(v)
            elif self.crud_mode == "add":
                # ADD mode - wait for object to be shown, then confirm with thumbs up
                print(f"CRUD ADD: In ADD mode, crud_add_object_detected={self.crud_add_object_detected}")
                if not self.crud_add_object_detected:
                    # Use MediaPipe object detection (with edge detection fallback)
                    # Use v from _update_loop (already processed) instead of processing again
                    if frame is not None:
                        # Throttle detection to every 0.3 seconds for performance
                        now = time.time()
                        time_since_last = now - self.crud_add_last_detection_time
                        if time_since_last > 0.3:
                            self.crud_add_last_detection_time = now
                            # Get objects_detected from v (already processed in _update_loop)
                            objects_detected = v.get("objects_detected", [])
                            
                            # Debug output - show what we got
                            print(f"CRUD ADD: Detection check - v keys: {list(v.keys())}")
                            print(f"CRUD ADD: Detection check - objects_detected={len(objects_detected) if objects_detected else 0}, type={type(objects_detected)}, confirmation_active={self.crud_add_confirmation_active}")
                            if objects_detected:
                                print(f"CRUD ADD: objects_detected content: {objects_detected}")
                            
                            if objects_detected and len(objects_detected) > 0:
                                print(f"CRUD ADD: New object detected! Processing...")
                                # Object detected - use generic name (user will enter actual name in dialog)
                                detected_object_name = self._identify_object_name(frame)
                                
                                # Store detected name for later use
                                self.crud_add_detected_object_name = detected_object_name
                                
                                # Show confirmation prompt (always update to show current detection)
                                try:
                                    self.crud_status_label.config(
                                        text=f'ADD MODE: Do you want to add "{detected_object_name}" to the market?\nThumbs Up for 2 seconds to confirm',
                                        foreground="#4CAF50"
                                    )
                                    self.crud_add_confirmation_active = True
                                    # Capture frame when object is detected (update it each time)
                                    self.crud_add_captured_frame = frame.copy()
                                    print(f"CRUD ADD: Object detected and identified as '{detected_object_name}', waiting for confirmation")
                                    print(f"CRUD ADD: Status label updated, confirmation_active={self.crud_add_confirmation_active}")
                                    # Force UI update to ensure label is visible
                                    self.root.update_idletasks()
                                except Exception as e:
                                    print(f"CRUD ADD: ERROR updating status label: {e}")
                                    import traceback
                                    traceback.print_exc()
                            else:
                                # No object detected - show status
                                if not self.crud_add_confirmation_active:
                                    try:
                                        self.crud_status_label.config(
                                            text="ADD MODE: Show object to camera",
                                            foreground="#FF9800"
                                        )
                                    except Exception as e:
                                        print(f"CRUD ADD: Error updating status (no object): {e}")
                                # Don't reset confirmation if we're already in confirmation mode
                
                if self.crud_add_confirmation_active:
                    # Handle ADD confirmation (thumbs up for 2 seconds)
                    if v.get("thumbs_confirmed"):
                        now = time.time()
                        if self.crud_add_confirmation_hold_start is None:
                            self.crud_add_confirmation_hold_start = now
                        else:
                            hold_duration = now - self.crud_add_confirmation_hold_start
                            progress = min(hold_duration / 2.0, 1.0) * 100
                            detected_name = getattr(self, 'crud_add_detected_object_name', 'Detected Object')
                            self.crud_status_label.config(
                                text=f'ADD MODE: Adding "{detected_name}" to market...\nThumbs Up: {progress:.0f}% (Hold for 2 seconds)',
                                foreground="#4CAF50"
                            )
                            
                            if hold_duration >= 2.0:
                                # Confirmed - start ADD flow (TUIO scan, then data collection)
                                self.crud_add_confirmation_active = False
                                self.crud_add_confirmation_hold_start = None
                                self.crud_add_object_detected = True
                                self.crud_status_label.config(
                                    text="ADD MODE: Scan TUIO marker for FID (show TUIO to camera)",
                                    foreground="#4CAF50"
                                )
                                self.crud_add_fid_detection_active = True
                                print(f"CRUD: Confirmed adding '{detected_name}' to market, waiting for TUIO FID")
                    else:
                        # Thumbs up released - reset
                        if self.crud_add_confirmation_hold_start is not None:
                            self.crud_add_confirmation_hold_start = None
                            detected_name = getattr(self, 'crud_add_detected_object_name', 'Detected Object')
                            self.crud_status_label.config(
                                text=f'ADD MODE: Do you want to add "{detected_name}" to the market?\nThumbs Up for 2 seconds to confirm',
                                foreground="#4CAF50"
                            )
                else:
                    # FID detection or data collection phase
                    self._handle_add_mode(v)
    
    def _identify_object_name(self, frame):
        """Return a generic name for new objects (we don't match against existing products for ADD)"""
        # For ADD mode, we want to add NEW objects, not match existing ones
        # So we just return a generic name that the user will edit in the dialog
        print("CRUD: New object detected (not matching against existing products)")
        return "New Object"
    
    def _handle_add_mode(self, v):
        """Handle ADD mode - scan TUIO for FID, then collect product data"""
        # Step 1: Scan TUIO for FID
        if self.crud_add_fid_detection_active:
            if self.tuio_state:
                objs = self.tuio_state.snapshot()
                detected_fid = None
                if objs:
                    for session_id, obj in objs.items():
                        detected_fid = obj.fiducial_id
                        break
                
                if detected_fid is not None:
                    # TUIO detected - check hold duration
                    now = time.time()
                    if self.crud_add_fid_hold_start is None:
                        self.crud_add_fid_hold_start = now
                    else:
                        hold_duration = now - self.crud_add_fid_hold_start
                        progress = min(hold_duration / 2.0, 1.0) * 100
                        self.crud_status_label.config(
                            text=f"ADD MODE: TUIO detected (FID: {detected_fid})\nHold for 2 seconds: {progress:.0f}%",
                            foreground="#4CAF50"
                        )
                        
                        if hold_duration >= 2.0:
                            # FID captured - proceed to data collection
                            self.crud_add_captured_fid = detected_fid
                            self.crud_add_fid_detection_active = False
                            self.crud_add_fid_hold_start = None
                            print(f"CRUD: FID captured: {detected_fid}, starting data collection")
                            self._show_add_product_dialogs()
                else:
                    # No TUIO detected
                    if self.crud_add_fid_hold_start is not None:
                        self.crud_add_fid_hold_start = None
                    self.crud_status_label.config(
                        text="ADD MODE: Scan TUIO marker for FID\n(Show TUIO to camera and hold for 2 seconds)",
                        foreground="#FF6B00"
                    )
            else:
                self.crud_status_label.config(
                    text="ADD MODE: TUIO not available!",
                    foreground="#FF0000"
                )
    
    def _show_add_product_dialogs(self):
        """Show dialog boxes for product data input - using gaze keyboard for name"""
        # Use gaze keyboard for product name with empty placeholder
        def on_name_confirm(name):
            if not name or not name.strip():
                messagebox.showerror("Error", "Please enter a product name")
                return
            self.crud_add_captured_name = name.strip()
            # Close keyboard and wait for thumbs up for 2 seconds to confirm name and go to price
            if hasattr(self, 'crud_add_name_keyboard') and self.crud_add_name_keyboard:
                try:
                    if self.crud_add_name_keyboard.win.winfo_exists():
                        self.crud_add_name_keyboard.win.destroy()
                except:
                    pass
            self._wait_for_name_confirmation()
        
        def on_name_cancel():
            self._reset_crud_mode()
        
        # Open gaze keyboard for name entry with empty placeholder and 2 second dwell time
        from app.gaze_keyboard import GazeKeyboard as HandKeyboard
        self.crud_add_name_keyboard = HandKeyboard(self.root, on_name_confirm, initial_text="")
        self.crud_add_name_keyboard.dwell_time = 2.0  # 2 seconds for name input
    
    def _show_price_quantity_dialog(self):
        """Show numpad for price selection, then quantity, then thumbs up to confirm"""
        # First show numpad for price
        self._show_price_numpad()
    
    def _show_price_numpad(self):
        """Show numpad 1-20 for price selection with hold-to-select"""
        numpad_win = tk.Toplevel(self.root)
        numpad_win.title("Select Price")
        numpad_win.geometry("800x700")
        numpad_win.configure(bg="#FAF8F3")
        numpad_win.transient(self.root)
        
        # Center the window
        numpad_win.update_idletasks()
        x = (numpad_win.winfo_screenwidth() // 2) - (800 // 2)
        y = (numpad_win.winfo_screenheight() // 2) - (700 // 2)
        numpad_win.geometry(f"800x700+{x}+{y}")
        
        tk.Label(numpad_win, text="Select Price ($1-$10)", font=("Arial", 18, "bold"), 
                bg="#FAF8F3", fg="#3D2F1F").pack(pady=20)
        
        # Display selected price
        self.crud_add_price_var = tk.StringVar(value="$0.00")
        price_display = tk.Label(numpad_win, textvariable=self.crud_add_price_var,
                                font=("Arial", 32, "bold"), bg="#FFFFFF", fg="#2E7D32",
                                relief="sunken", padx=40, pady=20, width=15)
        price_display.pack(pady=20)
        
        # Instructions
        tk.Label(numpad_win, text="Hold on a number for 2 seconds to select it", 
                font=("Arial", 12), bg="#FAF8F3", fg="#666").pack(pady=5)
        tk.Label(numpad_win, text="Hold thumbs up for 2 seconds to confirm price", 
                font=("Arial", 12, "bold"), bg="#FAF8F3", fg="#4CAF50").pack(pady=5)
        
        # Create scrollable frame for buttons
        canvas = tk.Canvas(numpad_win, bg="#FAF8F3", highlightthickness=0)
        scrollbar = tk.Scrollbar(numpad_win, orient="vertical", command=canvas.yview)
        button_frame = tk.Frame(canvas, bg="#FAF8F3")
        
        button_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=button_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True, padx=20, pady=20)
        scrollbar.pack(side="right", fill="y", pady=20)
        
        # Create buttons in a grid (4 columns) - store button references for hover detection
        self.crud_add_price_buttons = {}
        self.crud_add_price_button_hold_start = {}
        
        for i in range(1, 11):
            row = (i - 1) // 4
            col = (i - 1) % 4
            btn = tk.Button(button_frame, text=str(i), 
                          bg="#4A7C7E", fg="#FFFFFF", width=15, height=3, 
                          font=("Arial", 16, "bold"), relief="raised", bd=3)
            btn.grid(row=row, column=col, padx=10, pady=10)
            self.crud_add_price_buttons[i] = btn
        
        # Add Clear button
        clear_btn = tk.Button(button_frame, text="Clear", 
                            bg="#FF6B6B", fg="#FFFFFF", width=15, height=3, 
                            font=("Arial", 16, "bold"), relief="raised", bd=3)
        clear_btn.grid(row=5, column=0, columnspan=2, padx=10, pady=10, sticky="ew")
        self.crud_add_price_buttons["clear"] = clear_btn
        
        # Store references
        self.crud_add_price_numpad_window = numpad_win
        self.crud_add_price = 0.0  # Start at $0
        self.crud_add_price_current_selection = None
    
    def _select_price_from_numpad(self, price):
        """Select price from numpad after 2 second hold"""
        if price == "clear":
            self.crud_add_price = 0.0
            self.crud_add_price_var.set("$0.00")
            self.crud_add_price_current_selection = None
        else:
            # Convert to float and store
            price_float = float(price)
            self.crud_add_price = price_float
            self.crud_add_price_var.set(f"${price_float:.2f}")
            self.crud_add_price_current_selection = price
            print(f"DEBUG: Price selected from numpad: ${price_float:.2f}")
        # Reset hold timers
        self.crud_add_price_button_hold_start = {}
    
    def _wait_for_name_confirmation(self):
        """Wait for thumbs up for 2 seconds to confirm name and go to price"""
        # Close name keyboard first
        if hasattr(self, 'crud_add_name_keyboard') and self.crud_add_name_keyboard:
            try:
                if self.crud_add_name_keyboard.win.winfo_exists():
                    self.crud_add_name_keyboard.win.destroy()
            except:
                pass
        
        confirm_win = tk.Toplevel(self.root)
        confirm_win.title("Confirm Name")
        confirm_win.geometry("400x200")
        confirm_win.configure(bg="#FAF8F3")
        confirm_win.transient(self.root)
        
        tk.Label(confirm_win, text=f"Name: {self.crud_add_captured_name}", 
                font=("Arial", 18, "bold"), bg="#FAF8F3", fg="#3D2F1F").pack(pady=30)
        tk.Label(confirm_win, text="Hold thumbs up for 2 seconds to go to price", 
                font=("Arial", 12, "bold"), bg="#FAF8F3", fg="#4CAF50").pack(pady=10)
        
        self.crud_add_name_confirm_window = confirm_win
        self.crud_add_name_confirm_start = None
        self.crud_add_name_confirmed = False
    
    def _show_quantity_dialog(self):
        """Show quantity prompt (finger counting)"""
        qty_win = tk.Toplevel(self.root)
        qty_win.title("Set Quantity")
        qty_win.geometry("400x300")
        qty_win.configure(bg="#FAF8F3")
        qty_win.transient(self.root)
        
        tk.Label(qty_win, text="Quantity (Show 1-8 fingers, hold for 2 seconds):", 
                font=("Arial", 14, "bold"), bg="#FAF8F3", fg="#3D2F1F").pack(pady=20)
        
        self.crud_add_quantity_var = tk.StringVar(value="0")
        qty_display = tk.Label(qty_win, textvariable=self.crud_add_quantity_var,
                              font=("Arial", 32, "bold"), bg="#FFFFFF", fg="#1976D2",
                              relief="sunken", padx=30, pady=20, width=10)
        qty_display.pack(pady=20)
        
        tk.Label(qty_win, text="Show 1-8 fingers (hold for 2 seconds to confirm)", 
                font=("Arial", 11), bg="#FAF8F3", fg="#666").pack()
        
        # Store references
        self.crud_add_quantity_window = qty_win
        self.crud_add_quantity_gesture_start = None
        self.crud_add_last_finger_count = None
        self.crud_add_quantity = 0
    
    def _wait_for_final_confirmation(self):
        """Wait for thumbs up to add product"""
        confirm_win = tk.Toplevel(self.root)
        confirm_win.title("Add Product")
        confirm_win.geometry("450x250")
        confirm_win.configure(bg="#FAF8F3")
        confirm_win.transient(self.root)
        
        tk.Label(confirm_win, text=f"Name: {self.crud_add_captured_name}", 
                font=("Arial", 14), bg="#FAF8F3", fg="#3D2F1F").pack(pady=5)
        tk.Label(confirm_win, text=f"Price: ${self.crud_add_captured_price:.2f}", 
                font=("Arial", 14), bg="#FAF8F3", fg="#3D2F1F").pack(pady=5)
        tk.Label(confirm_win, text=f"Quantity: {self.crud_add_captured_quantity}", 
                font=("Arial", 14), bg="#FAF8F3", fg="#3D2F1F").pack(pady=5)
        tk.Label(confirm_win, text="Hold thumbs up for 2 seconds to add product", 
                font=("Arial", 12, "bold"), bg="#FAF8F3", fg="#4CAF50").pack(pady=20)
        
        self.crud_add_final_confirm_window = confirm_win
        self.crud_add_final_confirm_start = None
        self.crud_add_final_confirmed = False
    
    def _show_gender_dialog(self):
        """Show dialog box for gender selection using finger counting (1=unisex, 2=male, 3=female)"""
        gender_win = tk.Toplevel(self.root)
        gender_win.title("Select Gender")
        gender_win.geometry("500x400")
        gender_win.configure(bg="#FAF8F3")
        gender_win.transient(self.root)
        
        tk.Label(gender_win, text="Select Gender (Show fingers, hold for 2 seconds):", 
                font=("Arial", 16, "bold"), bg="#FAF8F3", fg="#3D2F1F").pack(pady=20)
        
        # Instructions
        instructions = tk.Label(gender_win, 
                               text="1 finger = Unisex\n2 fingers = Male\n3 fingers = Female", 
                               font=("Arial", 14), bg="#FAF8F3", fg="#666", justify="left")
        instructions.pack(pady=10)
        
        # Display selected gender
        self.crud_add_gender_var = tk.StringVar(value="None")
        gender_display = tk.Label(gender_win, textvariable=self.crud_add_gender_var,
                                 font=("Arial", 32, "bold"), bg="#FFFFFF", fg="#9C27B0",
                                 relief="sunken", padx=30, pady=20, width=15)
        gender_display.pack(pady=30)
        
        tk.Label(gender_win, text="Hold finger count for 2 seconds to confirm", 
                font=("Arial", 11), bg="#FAF8F3", fg="#666").pack()
        
        # Store references
        self.crud_add_gender_window = gender_win
        self.crud_add_gender_gesture_start = None
        self.crud_add_last_gender_finger_count = None
        self.crud_add_gender_confirmed = False
        
        # Gender mapping
        self.gender_map = {1: "unisex", 2: "male", 3: "female"}
    
    def _create_product_from_add(self):
        """Create product from ADD mode data"""
        try:
            # Generate unique SKU
            import uuid
            sku = f"product_{uuid.uuid4().hex[:8]}"
            
            # Save captured frame as image (if available and valid)
            image_filename = None
            if hasattr(self, 'crud_add_captured_frame') and self.crud_add_captured_frame is not None:
                # Check if frame is valid (not empty)
                if self.crud_add_captured_frame.size > 0 and len(self.crud_add_captured_frame.shape) >= 2:
                    image_filename = f"{sku}.jpg"
                    image_path = os.path.join(ASSETS_DIR, image_filename)
                    success = cv2.imwrite(image_path, self.crud_add_captured_frame)
                    if success:
                        print(f"Saved product image: {image_path}")
                    else:
                        print(f"Warning: Failed to save image to {image_path}, using default")
                        image_filename = "default_product.jpg"
                else:
                    print("Warning: Captured frame is empty or invalid, using default image")
                    image_filename = "default_product.jpg"
            else:
                print("Warning: No captured frame available, using default image")
                image_filename = "default_product.jpg"
            
            # Ensure we have an image filename
            if not image_filename:
                image_filename = "default_product.jpg"
            
            # Create product in database
            self.db.product_create(
                sku,
                self.crud_add_captured_name,
                self.crud_add_captured_price,
                image_filename,
                self.crud_add_captured_fid,
                self.crud_add_captured_gender,
                self.crud_add_captured_quantity
            )
            
            self._show_auto_dismiss_popup("Success", f"Product {self.crud_add_captured_name} added to market!")
            
            # Reset state completely
            self._reset_crud_mode()
            
            # Refresh product lists
            self._refresh_crud_products()
            self._refresh_products()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to create product: {e}")
            print(f"Error creating product: {e}")
    
    def _draw_pointer_on_admin_popups(self, hand_x, hand_y):
        """Draw pointer on all admin popup windows"""
        from app.universal_pointer import UniversalPointer
        if not hasattr(self, 'pointer_ids'):
            self.pointer_ids = {}
        
        # Draw on price/quantity dialog
        if hasattr(self, 'crud_add_price_qty_dialog') and self.crud_add_price_qty_dialog:
            try:
                if self.crud_add_price_qty_dialog.winfo_exists():
                    for widget in self.crud_add_price_qty_dialog.winfo_children():
                        if isinstance(widget, tk.Canvas):
                            pointer_key = f'admin_price_qty_{id(widget)}'
                            self.pointer_ids[pointer_key] = UniversalPointer.draw_pointer_on_canvas(
                                widget, hand_x, hand_y, self.pointer_ids.get(pointer_key)
                            )
                            break
            except:
                pass
        
        # Draw on all other admin Toplevel windows
        for child in self.root.winfo_children():
            if isinstance(child, tk.Toplevel):
                try:
                    if child.winfo_exists():
                        # Skip known windows
                        if (hasattr(self, 'crud_add_price_qty_dialog') and child == self.crud_add_price_qty_dialog):
                            continue
                        
                        # Find canvas in this window
                        for widget in child.winfo_children():
                            if isinstance(widget, tk.Canvas):
                                pointer_key = f'admin_popup_{id(widget)}'
                                self.pointer_ids[pointer_key] = UniversalPointer.draw_pointer_on_canvas(
                                    widget, hand_x, hand_y, self.pointer_ids.get(pointer_key)
                                )
                                break
                except:
                    pass
    
    def _handle_name_confirmation(self, v):
        """Handle thumbs up for 2 seconds to confirm name and go to price"""
        thumbs_up = v.get("thumbs_up", False) or v.get("thumbs_confirmed", False)
        current_time = time.time()
        
        if thumbs_up:
            if self.crud_add_name_confirm_start is None:
                self.crud_add_name_confirm_start = current_time
            else:
                elapsed = current_time - self.crud_add_name_confirm_start
                if elapsed >= 2.0:  # 2 seconds
                    # Name confirmed - go to price
                    self.crud_add_name_confirmed = True
                    if hasattr(self, 'crud_add_name_confirm_window'):
                        self.crud_add_name_confirm_window.destroy()
                    # Move to price numpad
                    self._show_price_numpad()
        else:
            # Reset if thumbs up not detected
            self.crud_add_name_confirm_start = None
    
    def _handle_price_numpad_hover(self, v):
        """Handle hover detection on numpad buttons - hold for 2 seconds to select"""
        if not hasattr(self, 'crud_add_price_buttons') or not self.crud_add_price_buttons:
            return
        
        # Get hand position
        hand_landmarks = v.get("hand_landmarks")
        if not hand_landmarks or len(hand_landmarks) < 9:
            # No hand detected - reset all hold timers
            self.crud_add_price_button_hold_start = {}
            # Reset button styles
            for key, btn in self.crud_add_price_buttons.items():
                if key == "clear":
                    btn.config(bg="#FF6B6B", relief="raised")
                else:
                    btn.config(bg="#4A7C7E", relief="raised")
            return
        
        index_tip = hand_landmarks[8]
        hand_x = index_tip.x
        hand_y = index_tip.y
        
        # Convert to screen coordinates
        if hasattr(self, 'crud_add_price_numpad_window') and self.crud_add_price_numpad_window:
            try:
                win = self.crud_add_price_numpad_window
                if not win.winfo_exists():
                    return
                
                win.update_idletasks()
                win_x = win.winfo_rootx()
                win_y = win.winfo_rooty()
                win_w = win.winfo_width()
                win_h = win.winfo_height()
                
                screen_hand_x = int(hand_x * win_w) + win_x
                screen_hand_y = int(hand_y * win_h) + win_y
                
                # Check which button is being hovered
                current_time = time.time()
                hovered_button = None
                
                for btn_key, btn in self.crud_add_price_buttons.items():
                    try:
                        btn_x = btn.winfo_rootx()
                        btn_y = btn.winfo_rooty()
                        btn_w = btn.winfo_width()
                        btn_h = btn.winfo_height()
                        
                        if (btn_x <= screen_hand_x <= btn_x + btn_w and 
                            btn_y <= screen_hand_y <= btn_y + btn_h):
                            hovered_button = btn_key
                            break
                    except:
                        continue
                
                if hovered_button:
                    # Hand is hovering over a button
                    if hovered_button not in self.crud_add_price_button_hold_start:
                        self.crud_add_price_button_hold_start[hovered_button] = current_time
                        # Highlight button
                        if hovered_button == "clear":
                            self.crud_add_price_buttons[hovered_button].config(bg="#FF8E8E", relief="sunken")
                        else:
                            self.crud_add_price_buttons[hovered_button].config(bg="#6B9FA3", relief="sunken")
                    else:
                        hold_duration = current_time - self.crud_add_price_button_hold_start[hovered_button]
                        if hold_duration >= 2.0:  # 2 seconds
                            # Button selected
                            self._select_price_from_numpad(hovered_button)
                            # Reset all button styles
                            for key, btn in self.crud_add_price_buttons.items():
                                if key == "clear":
                                    btn.config(bg="#FF6B6B", relief="raised")
                                else:
                                    btn.config(bg="#4A7C7E", relief="raised")
                else:
                    # Not hovering over any button - reset all timers and styles
                    self.crud_add_price_button_hold_start = {}
                    for key, btn in self.crud_add_price_buttons.items():
                        if key == "clear":
                            btn.config(bg="#FF6B6B", relief="raised")
                        else:
                            btn.config(bg="#4A7C7E", relief="raised")
            except Exception as e:
                print(f"Error in price numpad hover: {e}")
    
    def _handle_price_confirmation(self, v):
        """Handle thumbs up for 2 seconds to confirm price selection"""
        thumbs_up = v.get("thumbs_up", False) or v.get("thumbs_confirmed", False)
        current_time = time.time()
        
        if thumbs_up:
            if self.crud_add_price_confirm_start is None:
                self.crud_add_price_confirm_start = current_time
            else:
                elapsed = current_time - self.crud_add_price_confirm_start
                if elapsed >= 2.0:  # 2 seconds
                    # Price confirmed - save it and proceed
                    # Ensure price is valid (not 0 unless explicitly cleared)
                    if self.crud_add_price <= 0:
                        print(f"WARNING: Price is {self.crud_add_price}, but should be > 0. Current selection: {getattr(self, 'crud_add_price_current_selection', None)}")
                        return  # Don't proceed if price is invalid
                    self.crud_add_captured_price = self.crud_add_price
                    print(f"DEBUG: Price confirmed and saved: ${self.crud_add_captured_price:.2f}")
                    self.crud_add_price_confirmed = True
                    # Close numpad window
                    if hasattr(self, 'crud_add_price_numpad_window') and self.crud_add_price_numpad_window:
                        try:
                            if self.crud_add_price_numpad_window.winfo_exists():
                                self.crud_add_price_numpad_window.destroy()
                        except:
                            pass
                    self.crud_add_price_numpad_window = None
                    self.crud_add_price_buttons = {}
                    self.crud_add_price_button_hold_start = {}
                    # Move to quantity dialog
                    self._show_quantity_dialog()
        else:
            # Reset if thumbs up not detected
            self.crud_add_price_confirm_start = None
    
    def _handle_quantity_gestures(self, v):
        """Handle finger counting for quantity - same as cart mode"""
        current_time = time.time()
        # Use the same finger_count from vision engine as cart mode
        finger_count = v.get("finger_count", 0)
        
        if 1 <= finger_count <= 8:  # Same range as cart mode
            # Update display immediately
            self.crud_add_quantity = finger_count
            self.crud_add_quantity_var.set(str(finger_count))
            
            if finger_count == self.crud_add_last_finger_count:
                # Same finger count - check if held for 2 seconds (like cart mode)
                if self.crud_add_quantity_gesture_start is None:
                    self.crud_add_quantity_gesture_start = current_time
                else:
                    hold_duration = current_time - self.crud_add_quantity_gesture_start
                    if hold_duration >= 2.0:  # 2 seconds like cart mode
                        # Quantity confirmed - go directly to gender selection
                        self.crud_add_captured_quantity = finger_count
                        self.crud_add_quantity_gesture_start = None
                        # Close quantity window and go to gender
                        if hasattr(self, 'crud_add_quantity_window') and self.crud_add_quantity_window:
                            try:
                                if self.crud_add_quantity_window.winfo_exists():
                                    self.crud_add_quantity_window.destroy()
                            except:
                                pass
                        self.crud_add_quantity_window = None
                        # Move directly to gender selection
                        self._show_gender_dialog()
            else:
                # Finger count changed - reset timer
                self.crud_add_last_finger_count = finger_count
                self.crud_add_quantity_gesture_start = current_time
        else:
            # No valid finger count - reset
            self.crud_add_last_finger_count = None
            self.crud_add_quantity_gesture_start = None
    
    def _handle_quantity_confirmation(self, v):
        """Handle thumbs up for 2 seconds to confirm quantity and go to gender"""
        thumbs_up = v.get("thumbs_up", False) or v.get("thumbs_confirmed", False)
        current_time = time.time()
        
        if thumbs_up:
            if not hasattr(self, 'crud_add_quantity_thumbs_start'):
                self.crud_add_quantity_thumbs_start = current_time
            else:
                elapsed = current_time - self.crud_add_quantity_thumbs_start
                if elapsed >= 2.0:  # 2 seconds
                    # Quantity confirmed - go to gender selection
                    self.crud_add_quantity_confirmed = True
                    if hasattr(self, 'crud_add_quantity_window'):
                        self.crud_add_quantity_window.destroy()
                    # Show gender dialog
                    self._show_gender_dialog()
        else:
            # Reset if thumbs up not detected
            if hasattr(self, 'crud_add_quantity_thumbs_start'):
                self.crud_add_quantity_thumbs_start = None
    
    def _handle_gender_gestures(self, v):
        """Handle finger counting for gender selection (1=unisex, 2=male, 3=female)"""
        current_time = time.time()
        finger_count = v.get("finger_count", 0)
        
        if 1 <= finger_count <= 3:
            # Update display immediately
            gender_name = self.gender_map.get(finger_count, "None")
            self.crud_add_gender_var.set(gender_name.capitalize())
            
            if finger_count == self.crud_add_last_gender_finger_count:
                # Same finger count - check if held for 2 seconds
                if self.crud_add_gender_gesture_start is None:
                    self.crud_add_gender_gesture_start = current_time
                else:
                    hold_duration = current_time - self.crud_add_gender_gesture_start
                    if hold_duration >= 2.0:  # 2 seconds
                        # Gender confirmed - add product
                        self.crud_add_captured_gender = gender_name
                        self.crud_add_gender_confirmed = True
                        if hasattr(self, 'crud_add_gender_window'):
                            self.crud_add_gender_window.destroy()
                        # Create product
                        self._create_product_from_add()
            else:
                # Finger count changed - reset timer
                self.crud_add_last_gender_finger_count = finger_count
                self.crud_add_gender_gesture_start = current_time
        else:
            # Invalid finger count - reset
            self.crud_add_last_gender_finger_count = None
            self.crud_add_gender_gesture_start = None
    
    def _handle_delete_mode(self, v):
        """Handle delete mode gestures - use TUIO to select product"""
        # First, detect TUIO object
        if self.tuio_state is None:
            self.crud_status_label.config(
                text="DELETE MODE: TUIO not available. Please use finger selection.",
                foreground="#FF0000"
            )
            return
        
        objs = self.tuio_state.snapshot()
        detected_fid = None
        detected_product = None
        
        # Find TUIO object and match to product
        if objs:
            for session_id, obj in objs.items():
                # Get product by fiducial_id
                products = self.db.products()
                for prod in products:
                    if prod["fiducial_id"] == obj.fiducial_id:
                        detected_fid = obj.fiducial_id
                        detected_product = prod
                        break
                if detected_product:
                    break
        
        if detected_product:
            # TUIO object detected - check if it's the same product
            if self.crud_selected_product is None or self.crud_selected_product["sku"] != detected_product["sku"]:
                # New product detected - start hold timer
                self.crud_selected_product = detected_product
                self.crud_tuio_hold_start = time.time()
                self.crud_status_label.config(
                    text=f"Detected: {detected_product['name']} (FID: {detected_fid})\nHold TUIO for 2 seconds to select...",
                    foreground="#FF6B6B"
                )
            else:
                # Same product - check hold duration
                now = time.time()
                if self.crud_tuio_hold_start is not None:
                    hold_duration = now - self.crud_tuio_hold_start
                    progress = min(hold_duration / 2.0, 1.0) * 100
                    self.crud_status_label.config(
                        text=f"Selected: {detected_product['name']} (FID: {detected_fid})\nHold for 2s: {progress:.0f}% | Then Thumbs Up to confirm",
                        foreground="#FF6B6B"
                    )
                    
                    if hold_duration >= 2.0:
                        # Product selected - now wait for thumbs up confirmation
                        self.crud_status_label.config(
                            text=f"Selected: {detected_product['name']} (FID: {detected_fid})\nThumbs Up to confirm deletion",
                            foreground="#FF6B6B"
                        )
                        
                        # Check for thumbs up confirmation
                        if v.get("thumbs_confirmed"):
                            # Confirm deletion
                            try:
                                self.db.product_delete(detected_product["sku"])
                                self._show_auto_dismiss_popup("Success", f"Product {detected_product['name']} deleted!")
                                self._reset_crud_mode()  # Reset completely after deletion
                                self._refresh_crud_products()
                                self._refresh_products()
                            except Exception as e:
                                messagebox.showerror("Error", f"Failed to delete: {e}")
        else:
            # No TUIO object detected
            if self.crud_selected_product is None:
                self.crud_status_label.config(
                    text="DELETE MODE: Show product TUIO to camera and hold for 2 seconds",
                    foreground="#FF6B6B"
                )
            else:
                # Lost TUIO - reset selection
                self.crud_selected_product = None
                self.crud_tuio_hold_start = None
                self.crud_status_label.config(
                    text="DELETE MODE: Show product TUIO to camera and hold for 2 seconds",
                    foreground="#FF6B6B"
                )
    
    def _handle_update_mode(self, v):
        """Handle update mode gestures - use TUIO to select product"""
        # First, detect TUIO object
        if self.tuio_state is None:
            self.crud_status_label.config(
                text="UPDATE MODE: TUIO not available. Please use finger selection.",
                foreground="#FF0000"
            )
            return
        
        objs = self.tuio_state.snapshot()
        detected_fid = None
        detected_product = None
        
        # Find TUIO object and match to product
        if objs:
            for session_id, obj in objs.items():
                # Get product by fiducial_id
                products = self.db.products()
                for prod in products:
                    if prod["fiducial_id"] == obj.fiducial_id:
                        detected_fid = obj.fiducial_id
                        detected_product = prod
                        break
                if detected_product:
                    break
        
        if detected_product:
            # TUIO object detected - check if it's the same product
            if self.crud_selected_product is None or self.crud_selected_product["sku"] != detected_product["sku"]:
                # New product detected - start hold timer
                self.crud_selected_product = detected_product
                self.crud_tuio_hold_start = time.time()
                self.crud_status_label.config(
                    text=f"Detected: {detected_product['name']} (FID: {detected_fid})\nHold TUIO for 2 seconds to select...",
                    foreground="#FF9800"
                )
            else:
                # Same product - check hold duration
                now = time.time()
                if self.crud_tuio_hold_start is not None:
                    hold_duration = now - self.crud_tuio_hold_start
                    progress = min(hold_duration / 2.0, 1.0) * 100
                    self.crud_status_label.config(
                        text=f"Selected: {detected_product['name']} (FID: {detected_fid})\nHold for 2s: {progress:.0f}%",
                        foreground="#FF9800"
                    )
                    
                    if hold_duration >= 2.0:
                        # Product selected - now prompt for quantity
                        self.crud_tuio_hold_start = None
                        self.crud_quantity_detection_active = True
                        self.crud_quantity_hold_start = None
                        self.crud_status_label.config(
                            text=f"Selected: {detected_product['name']}\nShow quantity with fingers (0-9)",
                            foreground="#FF9800"
                        )
        else:
            # No TUIO object detected
            if self.crud_selected_product is None:
                self.crud_status_label.config(
                    text="UPDATE MODE: Show product TUIO to camera and hold for 2 seconds",
                    foreground="#FF9800"
                )
            else:
                # Lost TUIO - reset selection
                self.crud_selected_product = None
                self.crud_tuio_hold_start = None
                self.crud_quantity_detection_active = False
                self.crud_status_label.config(
                    text="UPDATE MODE: Show product TUIO to camera and hold for 2 seconds",
                    foreground="#FF9800"
                )
        
        # If product is selected and quantity detection is active, handle quantity input
        if self.crud_quantity_detection_active and self.crud_selected_product:
            qty_fingers = v.get("finger_count", 0)
            if 0 <= qty_fingers <= 9:
                now = time.time()
                if self.crud_quantity_hold_start is None:
                    self.crud_quantity_hold_start = now
                else:
                    hold_duration = now - self.crud_quantity_hold_start
                    progress = min(hold_duration / 2.0, 1.0) * 100
                    self.crud_status_label.config(
                        text=f"Selected: {self.crud_selected_product['name']}\nQuantity: {qty_fingers} (Hold for 2s: {progress:.0f}%)",
                        foreground="#FF9800"
                    )
                    
                    if hold_duration >= 2.0:
                        # Update quantity
                        try:
                            self.db.product_update(
                                self.crud_selected_product["sku"],
                                quantity=qty_fingers
                            )
                            self._show_auto_dismiss_popup("Success", f"Updated {self.crud_selected_product['name']} quantity to {qty_fingers}!")
                            self._reset_crud_mode()  # Reset completely after update
                            self._refresh_crud_products()
                            self._refresh_products()
                        except Exception as e:
                            messagebox.showerror("Error", f"Failed to update: {e}")
            else:
                self.crud_quantity_hold_start = None
    
    def _handle_hand_gestures(self, v):
        """
        Handle hand gestures for CRUD operations using skeleton detection:
        
        HOW IT WORKS:
        1. Pointing Gesture (Index finger extended, others folded):
           - Detects when user points at a product in the list
           - Uses index finger tip position to determine which product is being pointed at
           - After 1.5 seconds of pointing, selects that product
        2. Thumbs Up Gesture:
           - Confirms the selected action (create/update/delete)
        3. Open Hand Gesture:
           - Cancels current operation
        
        GESTURE MAPPING:
        - Pointing at product → Select product
        - Thumbs up → Confirm action
        - Open hand → Cancel
        """
        # This method is kept for compatibility but CRUD is now handled in _handle_crud_gestures
        pass

    def logout(self):
        """Logout and return to login - reset ALL state to allow switching between admin/customer"""
        if self.app_instance:
            # Stop admin update loop first
            try:
                if hasattr(self, 'root') and self.root.winfo_exists():
                    # Cancel any pending after() calls by resetting flags
                    pass
            except:
                pass
            
            # Use the app instance's reset function to reset ALL state
            # This ensures signin acts like fresh startup and allows switching between admin/customer
            if hasattr(self.app_instance, '_reset_all_state'):
                self.app_instance._reset_all_state()
            else:
                # Fallback: manual reset if method doesn't exist
                self.app_instance.username = None
                self.app_instance.authenticated = False
                self.app_instance.signin_user_type = None
                self.app_instance.live_face_vec = None
            
            # Clear admin GUI reference
            self.app_instance.admin_gui = None
            
            # Build login screen (allows choosing admin or customer)
            self.app_instance._build_login()
        else:
            # Fallback: just quit
            self.root.quit()
