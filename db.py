import os
import sqlite3
import numpy as np
from datetime import datetime
from app.config import DB_PATH, DATA_DIR

def now_iso():
    return datetime.utcnow().isoformat()

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  username TEXT PRIMARY KEY,
  face_vec BLOB NOT NULL,
  gender TEXT,
  is_admin INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS products(
  sku TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  price REAL NOT NULL,
  image TEXT NOT NULL,
  fiducial_id INTEGER NOT NULL UNIQUE,
  gender_category TEXT,
  quantity INTEGER NOT NULL DEFAULT 10
);

CREATE TABLE IF NOT EXISTS customer_emotions(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT NOT NULL,
  emotion TEXT NOT NULL,
  ts TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cart(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT NOT NULL,
  sku TEXT NOT NULL,
  qty INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS purchases(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT NOT NULL,
  sku TEXT NOT NULL,
  ts TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS experiment_logs(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT NOT NULL,
  action TEXT NOT NULL,
  details TEXT,
  ts TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT NOT NULL,
  rating INTEGER NOT NULL,
  comments TEXT,
  ts TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trajectories(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT NOT NULL,
  session_id TEXT NOT NULL,
  trajectory_type TEXT NOT NULL,
  start_x REAL,
  start_y REAL,
  end_x REAL,
  end_y REAL,
  duration REAL,
  point_count INTEGER,
  ts TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT NOT NULL,
  order_data TEXT NOT NULL,
  total REAL NOT NULL,
  ts TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ui_screenshots(
  username TEXT PRIMARY KEY,
  screenshot_path TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
"""

SEED_PRODUCTS = [
    # Unisex products
    ("pepsi", "Pepsi", 1.25, "pepsi.jpg", 1, "unisex", 10),
    ("chips", "Chips", 1.10, "chips.jpg", 2, "unisex", 10),
    ("milk", "Milk", 1.35, "milk.jpg", 3, "unisex", 10),
    ("bread", "Bread", 1.20, "bread.jpg", 4, "unisex", 10),
    ("chocolate", "Chocolate", 0.95, "chocolate.jpg", 5, "unisex", 10),
    ("soap", "Soap", 1.60, "soap.jpg", 6, "unisex", 10),
    # Male-specific products
    ("shaving_cream", "Shaving Cream", 3.50, "shave.jpg", 7, "male", 10),
    ("aftershave", "Aftershave", 8.00, "aftershave.jpg", 8, "male", 10),
    ("protein_bar", "Protein Bar", 2.50, "protein.jpeg", 9, "male", 10),
    ("energy_drink", "Energy Drink", 2.00, "redbull.jpg", 10, "male", 10),
    # Female-specific products
    ("lipstick", "Lipstick", 12.00, "lipstick.jpg", 11, "female", 10),
    ("perfume", "Perfume", 25.00, "perfume.jpg", 12, "female", 10),
    ("face_cream", "Face Cream", 15.00, "cream.jpg", 13, "female", 10),
    ("nail_polish", "Nail Polish", 5.00, "polish.jpg", 14, "female", 10),
]

class DB:
    def __init__(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        self.conn = sqlite3.connect(DB_PATH)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        self._seed_products()

    def _seed_products(self):
        c = self.conn.execute("SELECT COUNT(*) c FROM products").fetchone()["c"]
        if c == 0:
            self.conn.executemany(
                "INSERT INTO products(sku,name,price,image,fiducial_id,gender_category,quantity) VALUES(?,?,?,?,?,?,?)",
                SEED_PRODUCTS
            )
            self.conn.commit()

    # -------- Auth (face password) --------
    def username_exists(self, username: str) -> bool:
        return bool(self.conn.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone())

    def signup(self, username: str, face_vec: np.ndarray, gender: str = None, is_admin: bool = False):
        # Check if admin already exists
        if is_admin:
            existing_admin = self.conn.execute("SELECT username FROM users WHERE is_admin=1").fetchone()
            if existing_admin:
                raise ValueError(f"Admin already exists: {existing_admin['username']}. Only one admin allowed.")
        
        blob = face_vec.astype(np.float32).tobytes()
        self.conn.execute("INSERT INTO users(username, face_vec, gender, is_admin) VALUES(?,?,?,?)", 
                         (username, blob, gender, 1 if is_admin else 0))
        self.conn.commit()
    
    def has_admin(self) -> bool:
        """Check if an admin already exists"""
        r = self.conn.execute("SELECT 1 FROM users WHERE is_admin=1").fetchone()
        return r is not None
    
    def is_admin(self, username: str) -> bool:
        r = self.conn.execute("SELECT is_admin FROM users WHERE username=?", (username,)).fetchone()
        return bool(r["is_admin"]) if r else False
    
    def get_user_gender(self, username: str) -> str:
        r = self.conn.execute("SELECT gender FROM users WHERE username=?", (username,)).fetchone()
        return r["gender"] if r and r["gender"] else None

    def get_face_vec(self, username: str):
        r = self.conn.execute("SELECT face_vec FROM users WHERE username=?", (username,)).fetchone()
        if not r:
            return None
        return np.frombuffer(r["face_vec"], dtype=np.float32)
    
    def get_all_users_with_faces(self, is_admin: bool = None):
        """Get all users with their face vectors for face matching"""
        if is_admin is not None:
            rows = self.conn.execute("SELECT username, face_vec, is_admin FROM users WHERE is_admin=?", (1 if is_admin else 0,)).fetchall()
        else:
            rows = self.conn.execute("SELECT username, face_vec, is_admin FROM users").fetchall()
        result = []
        for row in rows:
            face_vec = np.frombuffer(row["face_vec"], dtype=np.float32)
            result.append({
                "username": row["username"],
                "face_vec": face_vec,
                "is_admin": bool(row["is_admin"])
            })
        return result

    # -------- Products --------
    def products(self, gender: str = None):
        if gender:
            rows = self.conn.execute("""
                SELECT sku,name,price,image,fiducial_id,gender_category,quantity 
                FROM products 
                WHERE gender_category=? OR gender_category='unisex'
                ORDER BY name
            """, (gender,)).fetchall()
        else:
            rows = self.conn.execute("SELECT sku,name,price,image,fiducial_id,gender_category,quantity FROM products ORDER BY name").fetchall()
        return [dict(r) for r in rows]
    
    def product_create(self, sku: str, name: str, price: float, image: str, fiducial_id: int, gender_category: str = "unisex", quantity: int = 10):
        self.conn.execute("""
            INSERT INTO products(sku,name,price,image,fiducial_id,gender_category,quantity) 
            VALUES(?,?,?,?,?,?,?)
        """, (sku, name, price, image, fiducial_id, gender_category, quantity))
        self.conn.commit()
    
    def product_update(self, sku: str, name: str = None, price: float = None, image: str = None, gender_category: str = None, quantity: int = None):
        updates = []
        params = []
        if name is not None:
            updates.append("name=?")
            params.append(name)
        if price is not None:
            updates.append("price=?")
            params.append(price)
        if image is not None:
            updates.append("image=?")
            params.append(image)
        if gender_category is not None:
            updates.append("gender_category=?")
            params.append(gender_category)
        if quantity is not None:
            updates.append("quantity=?")
            params.append(quantity)
        if updates:
            params.append(sku)
            self.conn.execute(f"UPDATE products SET {','.join(updates)} WHERE sku=?", params)
            self.conn.commit()
    
    def product_delete(self, sku: str):
        self.conn.execute("DELETE FROM products WHERE sku=?", (sku,))
        self.conn.commit()

    def product_by_fid(self, fid: int):
        r = self.conn.execute(
            "SELECT sku,name,price,image,fiducial_id FROM products WHERE fiducial_id=?",
            (int(fid),)
        ).fetchone()
        return dict(r) if r else None

    # -------- Cart CRUD --------
    def cart_items(self, username: str):
        rows = self.conn.execute("""
            SELECT cart.id, cart.sku, products.name, products.price, cart.qty
            FROM cart JOIN products ON products.sku=cart.sku
            WHERE cart.username=?
            ORDER BY cart.id DESC
        """, (username,)).fetchall()
        return [dict(r) for r in rows]

    def cart_add_or_inc(self, username: str, sku: str):
        """Add item to cart or increment quantity if already exists (keeps same ID)"""
        r = self.conn.execute("SELECT id, qty FROM cart WHERE username=? AND sku=?", (username, sku)).fetchone()
        if r:
            # Item exists - increment quantity, keep same ID
            self.conn.execute("UPDATE cart SET qty=qty+1 WHERE id=?", (r["id"],))
        else:
            # New item - insert with qty=1
            self.conn.execute("INSERT INTO cart(username, sku, qty) VALUES(?,?,1)", (username, sku))
        self.conn.commit()

    def cart_update_qty(self, cart_id: int, qty: int):
        qty = max(1, int(qty))
        self.conn.execute("UPDATE cart SET qty=? WHERE id=?", (qty, cart_id))
        self.conn.commit()

    def cart_delete(self, cart_id: int):
        self.conn.execute("DELETE FROM cart WHERE id=?", (cart_id,))
        self.conn.commit()

    def cart_clear(self, username: str):
        self.conn.execute("DELETE FROM cart WHERE username=?", (username,))
        self.conn.commit()

    # -------- Purchases / Order again --------
    def record_purchase(self, username: str, sku: str, qty: int):
        for _ in range(max(1, int(qty))):
            self.conn.execute("INSERT INTO purchases(username, sku, ts) VALUES(?,?,?)", (username, sku, now_iso()))
        self.conn.commit()
    
    # -------- Orders (Complete Order History) --------
    def save_order(self, username: str, items: list, total: float):
        """Save a complete order with all items, deduct quantities, and return the order ID"""
        import json
        order_data = json.dumps(items)  # Store items as JSON
        
        # Deduct quantities from products
        for item in items:
            sku = item.get("sku")
            qty = item.get("qty", 1)
            if sku:
                # Get current quantity
                current = self.conn.execute("SELECT quantity FROM products WHERE sku=?", (sku,)).fetchone()
                if current:
                    new_qty = max(0, current["quantity"] - qty)  # Don't go below 0
                    self.conn.execute("UPDATE products SET quantity=? WHERE sku=?", (new_qty, sku))
        
        cursor = self.conn.execute("""
            INSERT INTO orders(username, order_data, total, ts)
            VALUES(?,?,?,?)
        """, (username, order_data, total, now_iso()))
        self.conn.commit()
        return cursor.lastrowid  # Return the order ID
    
    def get_past_orders(self, username: str, limit: int = 10):
        """Get past orders for a user"""
        import json
        rows = self.conn.execute("""
            SELECT id, order_data, total, ts
            FROM orders
            WHERE username=?
            ORDER BY ts DESC
            LIMIT ?
        """, (username, limit)).fetchall()
        
        orders = []
        for r in rows:
            try:
                items = json.loads(r["order_data"])
            except:
                items = []
            orders.append({
                "id": r["id"],
                "items": items,
                "total": r["total"],
                "ts": r["ts"]
            })
        return orders

    def top_repeat(self, username: str):
        r = self.conn.execute("""
            SELECT sku, COUNT(*) c
            FROM purchases
            WHERE username=?
            GROUP BY sku
            ORDER BY c DESC
            LIMIT 1
        """, (username,)).fetchone()
        if not r:
            return None, 0
        return r["sku"], r["c"]
    
    def product_by_sku(self, sku: str):
        """Get product by SKU, including quantity"""
        r = self.conn.execute(
            "SELECT sku,name,price,image,fiducial_id,gender_category,quantity FROM products WHERE sku=?",
            (sku,)
        ).fetchone()
        return dict(r) if r else None
    
    def get_recent_purchases(self, username: str, days: int = 7):
        """Get recent purchases within last N days"""
        from datetime import datetime, timedelta
        cutoff = (datetime.utcnow() - timedelta(days=days)).isoformat()
        rows = self.conn.execute("""
            SELECT sku, COUNT(*) as count
            FROM purchases
            WHERE username=? AND ts >=?
            GROUP BY sku
            ORDER BY count DESC
        """, (username, cutoff)).fetchall()
        return [dict(r) for r in rows]
    
    # -------- Evaluation & Feedback --------
    def add_experiment_log(self, username: str, action: str, details: str):
        """Log an experiment action"""
        self.conn.execute("""
            INSERT INTO experiment_logs(username, action, details, ts)
            VALUES(?,?,?,?)
        """, (username, action, details, now_iso()))
        self.conn.commit()
    
    def add_feedback(self, username: str, rating: int, comments: str):
        """Add user feedback"""
        self.conn.execute("""
            INSERT INTO feedback(username, rating, comments, ts)
            VALUES(?,?,?,?)
        """, (username, rating, comments, now_iso()))
        self.conn.commit()
    
    def get_experiment_results(self, username: str = None):
        """Get experiment results"""
        if username:
            rows = self.conn.execute("""
                SELECT action, COUNT(*) as count, MIN(ts) as first_ts, MAX(ts) as last_ts
                FROM experiment_logs
                WHERE username=?
                GROUP BY action
            """, (username,)).fetchall()
        else:
            rows = self.conn.execute("""
                SELECT action, COUNT(*) as count, MIN(ts) as first_ts, MAX(ts) as last_ts
                FROM experiment_logs
                GROUP BY action
            """).fetchall()
        return [dict(r) for r in rows]
    
    def get_feedback_stats(self):
        """Get feedback statistics"""
        rows = self.conn.execute("""
            SELECT 
                COUNT(*) as total,
                AVG(rating) as avg_rating,
                MIN(rating) as min_rating,
                MAX(rating) as max_rating
            FROM feedback
        """).fetchone()
        return dict(rows) if rows else {}
    
    def log_trajectory(self, username: str, session_id: str, trajectory_type: str,
                      start_x: float, start_y: float, end_x: float, end_y: float,
                      duration: float, point_count: int):
        """Log a trajectory"""
        self.conn.execute("""
            INSERT INTO trajectories(username, session_id, trajectory_type, 
                                   start_x, start_y, end_x, end_y, duration, point_count, ts)
            VALUES(?,?,?,?,?,?,?,?,?,?)
        """, (username, session_id, trajectory_type, start_x, start_y, end_x, end_y, duration, point_count, now_iso()))
        self.conn.commit()
    
    def log_emotion(self, username: str, emotion: str):
        """Log customer emotion"""
        self.conn.execute("""
            INSERT INTO customer_emotions(username, emotion, ts)
            VALUES(?,?,?)
        """, (username, emotion, now_iso()))
        self.conn.commit()
    
    def get_customer_emotions(self, username: str = None):
        """Get customer emotion data"""
        if username:
            rows = self.conn.execute("""
                SELECT username, emotion, COUNT(*) as count
                FROM customer_emotions
                WHERE username=?
                GROUP BY username, emotion
            """, (username,)).fetchall()
        else:
            rows = self.conn.execute("""
                SELECT username, emotion, COUNT(*) as count
                FROM customer_emotions
                GROUP BY username, emotion
            """).fetchall()
        return [dict(r) for r in rows]
    
    def get_product_stats(self):
        """Get product statistics for admin (from completed orders)"""
        import json
        # Parse all orders to calculate revenue
        all_orders = self.conn.execute("SELECT username, order_data FROM orders").fetchall()
        product_stats = {}
        customer_sets = {}  # Track unique customers per product
        
        for order_row in all_orders:
            username = order_row["username"]
            try:
                items = json.loads(order_row["order_data"])
                for item in items:
                    sku = item.get("sku")
                    if sku:
                        if sku not in product_stats:
                            product_stats[sku] = {
                                "sku": sku,
                                "name": item.get("name", sku),
                                "total_qty": 0,
                                "total_revenue": 0.0
                            }
                            customer_sets[sku] = set()
                        
                        qty = item.get("qty", 0)
                        price = item.get("price", 0)
                        product_stats[sku]["total_qty"] += qty
                        product_stats[sku]["total_revenue"] += qty * price
                        customer_sets[sku].add(username)
            except:
                continue
        
        # Get all products and merge stats
        all_products = self.products()
        result = []
        for p in all_products:
            sku = p["sku"]
            if sku in product_stats:
                stats = product_stats[sku]
                result.append({
                    "sku": sku,
                    "name": stats["name"],
                    "customer_count": len(customer_sets[sku]),
                    "total_qty": stats["total_qty"],
                    "total_revenue": stats["total_revenue"]
                })
            else:
                result.append({
                    "sku": sku,
                    "name": p["name"],
                    "customer_count": 0,
                    "total_qty": 0,
                    "total_revenue": 0.0
                })
        
        return sorted(result, key=lambda x: x["total_revenue"], reverse=True)

    def save_ui_screenshot(self, username: str, screenshot_path: str):
        """Save UI screenshot path for a user"""
        conn = sqlite3.connect(DB_PATH)
        try:
            conn.execute("""
                INSERT OR REPLACE INTO ui_screenshots (username, screenshot_path, updated_at)
                VALUES (?, ?, ?)
            """, (username, screenshot_path, now_iso()))
            conn.commit()
        finally:
            conn.close()
    
    def get_ui_screenshot_path(self, username: str) -> str:
        """Get UI screenshot path for a user"""
        conn = sqlite3.connect(DB_PATH)
        try:
            cursor = conn.execute("""
                SELECT screenshot_path FROM ui_screenshots WHERE username = ?
            """, (username,))
            row = cursor.fetchone()
            return row[0] if row else None
        finally:
            conn.close()

    def close(self):
        self.conn.close()
