"""
Trajectory Classification System
Classifies trajectories as: Skeleton (hand/body), Object (TUIO), or Laser (gaze)
"""
import time
from collections import deque
from typing import List, Tuple, Optional
from dataclasses import dataclass
import numpy as np

@dataclass
class TrajectoryPoint:
    x: float
    y: float
    timestamp: float
    source_type: str  # "skeleton", "object", "laser"

class TrajectoryClassifier:
    def __init__(self, max_history: int = 30):
        self.max_history = max_history
        self.trajectories: dict = {}  # session_id -> deque of TrajectoryPoint
        
    def add_point(self, session_id: str, x: float, y: float, source_type: str):
        """Add a point to a trajectory"""
        if session_id not in self.trajectories:
            self.trajectories[session_id] = deque(maxlen=self.max_history)
        
        point = TrajectoryPoint(x, y, time.time(), source_type)
        self.trajectories[session_id].append(point)
    
    def classify(self, session_id: str) -> Optional[str]:
        """Classify trajectory type based on movement patterns"""
        if session_id not in self.trajectories or len(self.trajectories[session_id]) < 5:
            return None
        
        points = list(self.trajectories[session_id])
        source_type = points[-1].source_type
        
        # If source type is already known, use it
        if source_type in ["skeleton", "object", "laser"]:
            return source_type
        
        # Otherwise, classify based on movement characteristics
        if len(points) < 3:
            return None
        
        # Calculate movement characteristics
        velocities = []
        for i in range(1, len(points)):
            dt = points[i].timestamp - points[i-1].timestamp
            if dt > 0:
                dx = points[i].x - points[i-1].x
                dy = points[i].y - points[i-1].y
                vel = np.sqrt(dx*dx + dy*dy) / dt
                velocities.append(vel)
        
        if not velocities:
            return None
        
        avg_vel = np.mean(velocities)
        std_vel = np.std(velocities)
        
        # Classification heuristics:
        # - Laser (gaze): High velocity, high variance (jittery)
        # - Object (TUIO): Medium velocity, low variance (smooth)
        # - Skeleton (hand): Variable velocity, medium variance
        
        if avg_vel > 0.5 and std_vel > 0.3:
            return "laser"
        elif avg_vel < 0.1 and std_vel < 0.1:
            return "object"
        else:
            return "skeleton"
    
    def get_trajectory_stats(self, session_id: str) -> dict:
        """Get statistics about a trajectory"""
        if session_id not in self.trajectories or len(self.trajectories[session_id]) < 2:
            return {}
        
        points = list(self.trajectories[session_id])
        classification = self.classify(session_id)
        
        # Calculate path length
        path_length = 0.0
        for i in range(1, len(points)):
            dx = points[i].x - points[i-1].x
            dy = points[i].y - points[i-1].y
            path_length += np.sqrt(dx*dx + dy*dy)
        
        duration = points[-1].timestamp - points[0].timestamp if len(points) > 1 else 0
        
        return {
            "classification": classification,
            "point_count": len(points),
            "path_length": path_length,
            "duration": duration,
            "source_type": points[-1].source_type if points else None
        }
    
    def clear_trajectory(self, session_id: str):
        """Clear a trajectory"""
        if session_id in self.trajectories:
            del self.trajectories[session_id]
    
    def clear_all(self):
        """Clear all trajectories"""
        self.trajectories.clear()



