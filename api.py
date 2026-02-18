from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fraud_engine import predict_fraud

app = FastAPI()

# Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/predict")
def predict(data: dict):
    features = [
        data["amount"],
        data["balance_diff_org"],
        data["balance_diff_dest"],
        data["type_CASH_OUT"],
        data["type_TRANSFER"]
    ]

    user_id = data.get("user_id", "demo_user")

    risk = predict_fraud(features, user_id)

    return {
        "fraud_risk": risk,
        "user_id": user_id
    }
