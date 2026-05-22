"""
coping_tips.py
--------------
Returns a list of evidence-based coping tips based on the
detected mental health category. Each condition has its own
tailored suggestions.
"""

TIPS = {
    "depression": [
        "🌅  Start small — make your bed or step outside for 5 minutes.",
        "🤝  Reach out to one person you trust, even with a simple text.",
        "🏃  Gentle exercise (a 15-min walk) releases mood-lifting endorphins.",
        "📓  Keep a gratitude journal — write 3 small things you noticed today.",
        "🎵  Listen to music that makes you feel understood, not more sad.",
        "🛌  Aim for consistent sleep and wake times, even on weekends.",
        "🩺  Please consider speaking with a mental-health professional — you deserve support.",
    ],
    "anxiety": [
        "🌬️  Try box-breathing: inhale 4 s → hold 4 s → exhale 4 s → hold 4 s.",
        "🧊  Ground yourself with 5-4-3-2-1: name 5 things you see, 4 you touch…",
        "📵  Limit news and social-media scrolling — it fuels anxious thinking.",
        "☕  Cut back on caffeine; it amplifies the physical symptoms of anxiety.",
        "📝  Write your worries on paper — externalising them reduces their power.",
        "🧘  A 10-minute guided meditation (Headspace / Insight Timer) can reset your nervous system.",
        "🩺  Persistent anxiety responds well to therapy (CBT). Consider booking a session.",
    ],
    "stress": [
        "📋  List your tasks and tackle the smallest one first — momentum helps.",
        "⏱️  Use the Pomodoro method: 25 min focused work → 5 min break.",
        "🚶  A short walk away from your desk resets your cortisol levels.",
        "🚫  Learn to say 'no' to tasks that aren't urgent or yours to carry.",
        "💧  Stay hydrated — dehydration worsens stress symptoms significantly.",
        "🛁  Build a short wind-down ritual before bed (stretch, warm shower, no screens).",
        "👥  Talk to someone — a friend, colleague, or counsellor — about your load.",
    ],
    "normal": [
        "✨  You're doing well! Keep nurturing your mental health proactively.",
        "🌱  Maintain your routine — consistency is the foundation of wellbeing.",
        "🙏  Practice gratitude daily to reinforce a positive mindset.",
        "🏋️  Keep up physical activity; it's one of the best mental-health protectors.",
        "🤗  Invest in relationships — quality social connection boosts resilience.",
        "📚  Learn something new or pursue a creative hobby to stay engaged.",
    ],
}

HOTLINES = {
    "depression": "**iCall (India):** 9152987821  |  **Vandrevala Foundation:** 1860-2662-345 (24/7)",
    "anxiety":    "**iCall (India):** 9152987821  |  **NIMHANS Helpline:** 080-46110007",
    "stress":     "**Vandrevala Foundation:** 1860-2662-345  |  **iCall:** 9152987821",
    "normal":     None,
}


def get_tips(label: str) -> dict:
    """
    Returns a dict with:
      - tips   : list of coping tip strings
      - hotline: crisis hotline string (or None for 'normal')
    """
    label = label.lower().strip()
    if label not in TIPS:
        label = "normal"

    return {
        "tips":    TIPS[label],
        "hotline": HOTLINES.get(label),
    }
