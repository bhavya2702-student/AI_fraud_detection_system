import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

# ---------------------------
# 1. Load dataset
# ---------------------------
df = pd.read_csv("data/online_payments.csv")

print("Original Shape:", df.shape)

# ---------------------------
# 2. Keep only useful transaction types
# ---------------------------
df = df[df["type"].isin(["CASH_OUT", "TRANSFER"])]

# ---------------------------
# 3. Create behavior features
# ---------------------------
df["balance_diff_org"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
df["balance_diff_dest"] = df["newbalanceDest"] - df["oldbalanceDest"]

# ---------------------------
# 4. Encode transaction type
# ---------------------------
df = pd.get_dummies(df, columns=["type"])

# ---------------------------
# 5. Select features
# ---------------------------
features = [
    "amount",
    "balance_diff_org",
    "balance_diff_dest",
    "type_CASH_OUT",
    "type_TRANSFER"
]

X = df[features]
y = df["isFraud"]

# ---------------------------
# 6. Normalize features
# ---------------------------
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Save scaler
os.makedirs("scaler", exist_ok=True)
joblib.dump(scaler, "scaler/scaler.pkl")

# ---------------------------
# 7. Save arrays
# ---------------------------
os.makedirs("data/processed", exist_ok=True)
np.save("data/processed/X.npy", X_scaled)
np.save("data/processed/y.npy", y.values)

print("Preprocessing completed.")
print("Final Shape:", X_scaled.shape)
