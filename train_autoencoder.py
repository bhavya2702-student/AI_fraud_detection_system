from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
import numpy as np

X = np.load("data/processed/X.npy")

# use only normal transactions
X_normal = X[:200000]

input_dim = X.shape[1]

inp = Input(shape=(input_dim,))
enc = Dense(8, activation="relu")(inp)
dec = Dense(input_dim, activation="sigmoid")(enc)

autoencoder = Model(inp, dec)
autoencoder.compile(optimizer="adam", loss="mse")

autoencoder.fit(X_normal, X_normal,
                epochs=10,
                batch_size=256,
                validation_split=0.1)

autoencoder.save("models/autoencoder.h5")
print("Autoencoder saved.")
s