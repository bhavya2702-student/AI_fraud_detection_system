import numpy as np
import joblib
from tensorflow.keras.models import load_model

from velocity_tracker import get_velocity_score
from user_profile import get_behavior_score, update_profile

# Load models
lstm = load_model("models/lstm_model.h5", compile=False)
auto = load_model("models/autoencoder.h5", compile=False)
scaler = joblib.load("scaler/scaler.pkl")

def predict_fraud(feature_list, user_id="demo_user"):
    # Scale features
    X = scaler.transform([feature_list])

    # AI models
    lstm_prob = lstm.predict(X.reshape(1, 1, X.shape[1]), verbose=0)[0][0]
    recon = auto.predict(X, verbose=0)
    recon_error = np.mean((X - recon) ** 2)

    # Base AI risk
    ai_risk = (0.6 * lstm_prob) + (0.4 * recon_error)

    # Dynamic risk components
    velocity_risk = get_velocity_score(user_id)
    behavior_risk = get_behavior_score(user_id, feature_list[0])

    # Final risk score
    final_risk = ai_risk + velocity_risk + behavior_risk
    final_risk = min(final_risk, 1.0)

    # Update user profile after prediction
    update_profile(user_id, feature_list[0])

    return float(final_risk)
