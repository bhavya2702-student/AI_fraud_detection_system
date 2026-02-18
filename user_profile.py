from collections import defaultdict

# Stores simple behavior profile per user
user_profiles = defaultdict(lambda: {
    "avg_amount": 0.0,
    "count": 0
})

def update_profile(user_id, amount):
    profile = user_profiles[user_id]
    profile["count"] += 1
    profile["avg_amount"] = (
        (profile["avg_amount"] * (profile["count"] - 1) + amount)
        / profile["count"]
    )

def get_behavior_score(user_id, amount):
    profile = user_profiles[user_id]

    if profile["count"] < 5:
        return 0.0  # not enough history

    if amount > profile["avg_amount"] * 2:
        return 0.4
    elif amount > profile["avg_amount"] * 1.5:
        return 0.2
    return 0.0
