import os, csv
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
from app.config import DATA_DIR, GAZE_CSV

def now_iso():
    return datetime.utcnow().isoformat()

def _init():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(GAZE_CSV):
        with open(GAZE_CSV, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["ts","username","x","y","sku_nearest"])

def log_gaze(username: str, x: float, y: float, sku_nearest: str):
    """
    Log gaze data to CSV for heatmap generation.
    IMPORTANT: This function should ONLY be called when pupils_located is True
    (i.e., only for pupil-based eye tracking, NOT head-based cursor tracking).
    """
    _init()
    with open(GAZE_CSV, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([now_iso(), username, float(x), float(y), sku_nearest])

def heatmap(out_path="data/heatmap.png", bins=50, width=1920, height=1080, username: str = None):
    """
    Generate heatmap from gaze data matching the format from Lab 9
    The CSV contains x,y coordinates that need to be mapped to screen dimensions
    If username is provided, only shows that user's gaze data
    """
    if not os.path.exists(GAZE_CSV):
        return False
    
    xs, ys = [], []
    with open(GAZE_CSV, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                # Filter by username if provided
                if username and row.get("username") != username:
                    continue
                # Gaze coordinates are normalized (0-1), convert to pixel coordinates
                x = float(row["x"]) * width
                y = float(row["y"]) * height
                xs.append(x)
                ys.append(y)
            except:
                continue
    
    if len(xs) < 1:  # Very low threshold - even 1 second of looking should show
        return False

    # Create 2D histogram
    h, xedges, yedges = np.histogram2d(xs, ys, bins=[bins, bins], range=[[0, width], [0, height]])
    
    # Check if histogram is empty
    if np.sum(h) == 0:
        print(f"Warning: Empty histogram for heatmap (username={username}, data points={len(xs)})")
        return False

    # Normalize histogram for better visualization (0-1 range)
    h_max = np.max(h)
    if h_max > 0:
        h = h / h_max
    
    # Apply Gaussian smoothing for better visualization
    from scipy import ndimage
    try:
        h = ndimage.gaussian_filter(h, sigma=2.0)
        # Renormalize after smoothing
        h_max = np.max(h)
        if h_max > 0:
            h = h / h_max
    except ImportError:
        print("Warning: scipy not available, skipping Gaussian filter")
    except Exception as e:
        print(f"Warning: Error applying Gaussian filter: {e}")
    
    # Create figure with proper dimensions
    fig, ax = plt.subplots(figsize=(12, 8), facecolor='white')
    
    # Transpose and flip for correct orientation (matching Lab 9 format)
    h_plot = np.flipud(h.T)  # Transpose and flip vertically
    
    # Display heatmap with 'hot' colormap (black-red-yellow-white) matching Lab 9
    im = ax.imshow(h_plot, origin="lower", aspect="auto", cmap="hot", 
                   interpolation="bilinear", extent=[0, width, 0, height],
                   vmin=0, vmax=1)
    
    ax.set_xlabel("X Position (pixels)", fontsize=12)
    ax.set_ylabel("Y Position (pixels)", fontsize=12)
    title = f"Gaze Heatmap - {username if username else 'All Users'} ({len(xs)} points)"
    ax.set_title(title, fontsize=14, fontweight="bold")
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, label="Gaze Density")
    cbar.set_label("Gaze Density", fontsize=11)
    
    # Set axis limits to match screen dimensions
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    
    # Add grid for better visualization
    ax.grid(True, alpha=0.3, linestyle='--')
    
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
    return True

def most_liked_item(username: str):
    if not os.path.exists(GAZE_CSV):
        return None, 0
    counts = {}
    with open(GAZE_CSV, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            if row["username"] != username:
                continue
            sku = row["sku_nearest"]
            counts[sku] = counts.get(sku, 0) + 1
    if not counts:
        return None, 0
    sku = max(counts, key=counts.get)
    return sku, counts[sku]

def write_evaluation_results(db, username: str = None, out_path: str = "data/evaluation_results.txt"):
    """Write evaluation experiment results to a file"""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    results = db.get_experiment_results(username)
    feedback_stats = db.get_feedback_stats()
    
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("EVALUATION EXPERIMENT RESULTS\n")
        f.write("=" * 60 + "\n\n")
        
        if username:
            f.write(f"User: {username}\n\n")
        else:
            f.write("All Users\n\n")
        
        f.write("Experiment Actions:\n")
        f.write("-" * 60 + "\n")
        if results:
            for r in results:
                f.write(f"Action: {r['action']}\n")
                f.write(f"  Count: {r['count']}\n")
                f.write(f"  First occurrence: {r['first_ts']}\n")
                f.write(f"  Last occurrence: {r['last_ts']}\n\n")
        else:
            f.write("No experiment data available.\n\n")
        
        f.write("Feedback Statistics:\n")
        f.write("-" * 60 + "\n")
        if feedback_stats and feedback_stats.get('total', 0) > 0:
            f.write(f"Total feedback entries: {feedback_stats['total']}\n")
            f.write(f"Average rating: {feedback_stats['avg_rating']:.2f}/5.0\n")
            f.write(f"Rating range: {feedback_stats['min_rating']} - {feedback_stats['max_rating']}\n")
        else:
            f.write("No feedback data available.\n")
        
        f.write("\n" + "=" * 60 + "\n")
        f.write(f"Generated: {now_iso()}\n")
    
    return True