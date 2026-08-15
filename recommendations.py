from typing import List, Dict, Any


FEATURES = ["Glucose", "BloodPressure", "BMI", "Age", "Insulin"]


def get_risk_category(score: float) -> str:
    if score <= 39:
        return "LOW RISK"
    if score <= 69:
        return "MODERATE RISK"
    return "HIGH RISK"


def build_recommendations(glucose: float, blood_pressure: float, bmi: float, age: int, insulin: float, risk_score: float, risk_category: str) -> Dict[str, Any]:
    """Build general lifestyle recommendations from the actual features and risk result."""
    risk_percentage = float(risk_score)

    diet_more = [
        {"name": "Leafy Greens", "emoji": "🥬", "description": "Spinach, kale, and other greens are rich in fiber and nutrients.", "why": "Supports balanced eating and steady energy intake."},
        {"name": "Beans & Lentils", "emoji": "🫘", "description": "A versatile source of plant protein and fiber.", "why": "Helps support steady fullness and balanced meals."},
        {"name": "Berries", "emoji": "🫐", "description": "Lower-sugar fruit choices that add flavor and antioxidants.", "why": "A useful option for variety without excess sweetness."},
        {"name": "Avocado", "emoji": "🥑", "description": "Healthy fats that can support satiety.", "why": "A good addition to meals when used in moderation."},
        {"name": "Oats / Whole Grains", "emoji": "🌾", "description": "Whole grains provide fiber and steadier meal energy.", "why": "Can help with more balanced eating patterns."},
    ]

    exercise = [
        {"title": "Brisk Walking", "detail": "30 minutes/day or an appropriate level of movement for your routine."},
        {"title": "Strength Training", "detail": "2 or more days/week, as appropriate for your current fitness and ability."},
        {"title": "Stretching / Flexibility", "detail": "Gentle movement and stretching can help reduce stiffness and support recovery."},
        {"title": "Reduce Prolonged Sitting", "detail": "Break up sitting time with short movement breaks throughout the day."},
    ]

    lifestyle = [
        "Stay hydrated with regular water intake.",
        "Maintain healthy sleep routines and consistent sleep timing.",
        "Manage stress through rest, movement, and simple relaxation habits.",
        "Avoid prolonged sitting and take short movement breaks during the day.",
        "Follow balanced eating habits and monitor health as advised by a professional.",
    ]

    if glucose >= 140 or blood_pressure >= 140 or bmi >= 30 or insulin >= 150:
        diet_more = diet_more[:4] + [{"name": "Fiber-Rich Vegetables", "emoji": "🥦", "description": "Vegetables add fiber and micronutrients with less sugar density.", "why": "Useful for balanced meals and fullness."}]
        exercise = [
            {"title": "Brisk Walking", "detail": "Aim for a comfortable pace that feels sustainable."},
            {"title": "Light Strength Training", "detail": "Focus on safe, consistent movement that fits your ability."},
            {"title": "Stretching / Mobility", "detail": "Gentle movement can support comfort and reduce stiffness."},
        ]

    if risk_percentage >= 70:
        lifestyle = [
            "Prioritize routine check-ins with a healthcare professional where appropriate.",
            "Stay consistent with meals, hydration, and daily activity.",
            "Keep a simple log of your health habits and note patterns over time.",
            "Use this assessment as a screening aid and not a diagnosis.",
        ]

    return {
        "diet_more": diet_more,
        "exercise": exercise,
        "lifestyle": lifestyle,
        "risk_category": risk_category,
        "risk_score": round(risk_percentage, 2),
    }
