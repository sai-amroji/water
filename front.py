import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# -------------------------------
# 1. Load Dataset
# -------------------------------
df = pd.read_csv("water_quality.csv")

# Example columns:
# Date, pH, Turbidity, DO, Conductivity, Temperature, WQI

df = df.dropna()

# -------------------------------
# 2. Feature & Target Selection
# -------------------------------
features = ['pH', 'Turbidity', 'DO', 'Conductivity', 'Temperature']
target = 'WQI'

X = df[features].values
y = df[target].values.reshape(-1, 1)

# -------------------------------
# 3. Scaling
# -------------------------------
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

# -------------------------------
# 4. Create Sequences for LSTM
# -------------------------------
def create_sequences(X, y, time_steps=10):
    X_seq, y_seq = [], []
    for i in range(len(X) - time_steps):
        X_seq.append(X[i:i+time_steps])
        y_seq.append(y[i+time_steps])
    return np.array(X_seq), np.array(y_seq)

time_steps = 10
X_seq, y_seq = create_sequences(X_scaled, y_scaled, time_steps)

# -------------------------------
# 5. Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_seq, y_seq, test_size=0.2, shuffle=False
)

# -------------------------------
# 6. Build LSTM Model
# -------------------------------
model = Sequential()

model.add(LSTM(64, return_sequences=True, input_shape=(time_steps, len(features))))
model.add(Dropout(0.2))

model.add(LSTM(32))
model.add(Dropout(0.2))

model.add(Dense(1))

model.compile(optimizer='adam', loss='mse')

# -------------------------------
# 7. Train Model
# -------------------------------
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=16,
    validation_data=(X_test, y_test)
)

# -------------------------------
# 8. Predictions
# -------------------------------
predictions = model.predict(X_test)

# Inverse transform
predictions = scaler_y.inverse_transform(predictions)
y_test_actual = scaler_y.inverse_transform(y_test)

# -------------------------------
# 9. Evaluation
# -------------------------------
rmse = np.sqrt(mean_squared_error(y_test_actual, predictions))
print("RMSE:", rmse)

# -------------------------------
# 10. Plot Results
# -------------------------------
plt.figure(figsize=(10,6))
plt.plot(y_test_actual, label="Actual")
plt.plot(predictions, label="Predicted")
plt.legend()
plt.title("Water Quality Prediction using LSTM")
plt.show()