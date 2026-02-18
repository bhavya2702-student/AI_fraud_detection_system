import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.model_selection import train_test_split

X = np.load("data/processed/X.npy")
y = np.load("data/processed/y.npy")

# reshape for LSTM: (samples, time_steps, features)
X = X.reshape((X.shape[0], 1, X.shape[1]))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(1, X.shape[2])),
    LSTM(32),
    Dense(1, activation="sigmoid")
])

model.compile(optimizer="adam",
              loss="binary_crossentropy",
              metrics=["accuracy"])

model.fit(X_train, y_train,
          epochs=5,
          batch_size=512,
          validation_data=(X_test, y_test))

model.save("models/lstm_model.h5")
print("LSTM model saved.")
