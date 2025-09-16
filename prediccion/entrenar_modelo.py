import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

# --- 1. Cargar y enriquecer los datos ---
df = pd.read_csv("C:/Users/javic/Desktop/MasterIA/TFG/data/Dataset_Plazas.csv")
df['fecha_hora'] = pd.to_datetime(df['fecha_hora'])

# Extraer variables temporales
df['hora'] = df['fecha_hora'].dt.hour + df['fecha_hora'].dt.minute / 60
df['dia_semana'] = df['fecha_hora'].dt.dayofweek

# Codificación cíclica
df['hora_sin'] = np.sin(2 * np.pi * df['hora'] / 24)
df['hora_cos'] = np.cos(2 * np.pi * df['hora'] / 24)
df['dia_sin'] = np.sin(2 * np.pi * df['dia_semana'] / 7)
df['dia_cos'] = np.cos(2 * np.pi * df['dia_semana'] / 7)

# Eliminar redundancia (plazas_ocupadas)
df.set_index('fecha_hora', inplace=True)
variables = df[['plazas_libres', 'hora_sin', 'hora_cos', 'dia_sin', 'dia_cos']]

# --- 2. Escalado separado ---
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_data = scaler_X.fit_transform(variables.drop(columns=['plazas_libres']))
y_data = scaler_y.fit_transform(variables[['plazas_libres']])
data = np.hstack([y_data, X_data])  # y primero

# --- 3. Crear secuencias ---
def crear_secuencias(data, ventana=48):
    X, y = [], []
    for i in range(len(data) - ventana):
        X.append(data[i:i+ventana, 1:])  # solo variables de entrada
        y.append(data[i+ventana, 0])     # solo plazas_libres futura
    return np.array(X), np.array(y)

ventana = 48  # 24h si frecuencia es cada 30 min
X, y = crear_secuencias(data, ventana)
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# --- 4. Modelo LSTM ---
modelo = Sequential([
    LSTM(64, return_sequences=True, input_shape=(ventana, X.shape[2]), dropout=0.2, recurrent_dropout=0.2),
    LSTM(32, dropout=0.2, recurrent_dropout=0.2),
    Dense(1)
])
modelo.compile(optimizer='adam', loss='mean_squared_error')
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

modelo.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.2, callbacks=[early_stop])


# Predecir sobre el conjunto de test
y_pred = modelo.predict(X_test).flatten()

# Invertir la normalización (solo columna 'plazas_libres')
# Creamos una matriz de dos columnas para aplicar el inverse_transform)
y_pred_inv = scaler_y.inverse_transform(y_pred.reshape(-1,1)).flatten()
y_test_inv = scaler_y.inverse_transform(y_test.reshape(-1,1)).flatten()

# Calcular métricas
mae = mean_absolute_error(y_test_inv, y_pred_inv)
rmse = np.sqrt(mean_squared_error(y_test_inv, y_pred_inv))

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")

# Generar gráfica real vs predicción
plt.figure(figsize=(10,5))
plt.plot(y_test_inv, label="Real", alpha=0.7)
plt.plot(y_pred_inv, label="Predicción", alpha=0.7)
plt.title("Comparación entre valores reales y predichos")
plt.xlabel("Índice temporal (muestras)")
plt.ylabel("Plazas libres")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("grafica_prediccion_vs_real.png")  # Se guarda para insertar en la memoria
plt.show()

# --- 5. Guardar modelo y scalers ---
modelo.save("C:/Users/javic/Desktop/MasterIA/TFG/modelo/modelo_lstm_parking.keras")
joblib.dump(scaler_X, "C:/Users/javic/Desktop/MasterIA/TFG/modelo/scaler_X.save")
joblib.dump(scaler_y, "C:/Users/javic/Desktop/MasterIA/TFG/modelo/scaler_y.save")
