"""
Context Awareness Service
Adapts UI and recommendations based on user context (time, emotion, history, etc.)
"""
from datetime import datetime
from typing import List, Dict, Optional
from app.db import DB

class ContextAwarenessService:
    def __init__(self, db: DB):
        self.db = db
    
    def get_time_context(self) -> str:
        """Get time-based context"""
        hour = datetime.now().hour
        if 6 <= hour < 12:
            return "morning"
        elif 12 <= hour < 17:
            return "afternoon"
        elif 17 <= hour < 21:
            return "evening"
        else:
            return "night"
    
    def get_emotion_context(self, emotion: str) -> str:
        """Get emotion-based context"""
        emotion_lower = emotion.lower()
        if emotion_lower in ["happy", "excited"]:
            return "positive"
        elif emotion_lower in ["sad", "angry", "frustrated"]:
            return "negative"
        else:
            return "neutral"
    
    def get_user_history_context(self, username: str) -> Dict:
        """Get context based on user purchase history"""
        # Get most purchased items
        top_sku, count = self.db.top_repeat(username)
        
        # Get recent purchases (last 7 days)
        recent = self.db.get_recent_purchases(username, days=7)
        
        return {
            "favorite_item": top_sku,
            "favorite_count": count,
            "recent_purchases": recent,
            "is_returning_user": count > 0
        }
    
    def get_recommendations(self, username: str, emotion: str) -> List[str]:
        """Get product recommendations based on context"""
        time_ctx = self.get_time_context()
        emotion_ctx = self.get_emotion_context(emotion)
        history_ctx = self.get_user_history_context(username)
        
        recommendations = []
        
        # Time-based recommendations
        if time_ctx == "morning":
            recommendations.extend(["milk", "bread"])
        elif time_ctx == "evening":
            recommendations.extend(["chips", "pepsi"])
        
        # Emotion-based recommendations
        if emotion_ctx == "positive":
            recommendations.extend(["chocolate", "pepsi"])
        elif emotion_ctx == "negative":
            recommendations.extend(["chocolate"])  # Comfort food
        
        # History-based recommendations
        if history_ctx["favorite_item"]:
            recommendations.append(history_ctx["favorite_item"])
        
        # Remove duplicates while preserving order
        seen = set()
        unique_recs = []
        for rec in recommendations:
            if rec not in seen:
                seen.add(rec)
                unique_recs.append(rec)
        
        return unique_recs[:3]  # Return top 3
    
    def get_contextual_message(self, username: str, emotion: str) -> str:
        """Get a contextual message for the user"""
        time_ctx = self.get_time_context()
        emotion_ctx = self.get_emotion_context(emotion)
        history_ctx = self.get_user_history_context(username)
        
        messages = []
        
        # Time-based messages
        if time_ctx == "morning":
            messages.append("Good morning! Start your day with fresh items.")
        elif time_ctx == "evening":
            messages.append("Good evening! Time for some snacks?")
        
        # Emotion-based messages
        if emotion_ctx == "positive":
            messages.append("You look happy! How about some treats?")
        elif emotion_ctx == "negative":
            messages.append("We hope you feel better. Maybe some comfort food?")
        
        # History-based messages
        if history_ctx["is_returning_user"] and history_ctx["favorite_item"]:
            product = self.db.product_by_sku(history_ctx["favorite_item"])
            if product:
                messages.append(f"Your favorite {product['name']} is available!")
        
        return " | ".join(messages) if messages else "Welcome to Smart Supermarket!"



