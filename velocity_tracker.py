from collections import defaultdict
import time

# Stores timestamps of recent transactions per user
user_tx_times = defaultdict(list)

def get_velocity_score(user_id):
    current_time = time.time()
    window = 60  # seconds

    # Keep only transactions in last 60 seconds
    user_tx_times[user_id] = [
        t for t in user_tx_times[user_id]
        if current_time - t <= window
    ]

    # Add current transaction
    user_tx_times[user_id].append(current_time)

    count = len(user_tx_times[user_id])

    # Velocity risk scoring
    if count <= 2:
        return 0.0
    elif count <= 5:
        return 0.3
    else:
        return 0.7
