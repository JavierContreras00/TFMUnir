import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# --- 1. Cargar modelo y escaladores ---
modelo = load_model("C:/Users/javic/Desktop/MasterIA/TFG/modelo/modelo_lstm_parking.keras")
scaler_X = joblib.load("C:/Users/javic/Desktop/MasterIA/TFG/modelo/scaler_X.save")
scaler_y = joblib.load("C:/Users/javic/Desktop/MasterIA/TFG/modelo/scaler_y.save")

# --- 2. Cargar datos ---
df = pd.read_csv("C:/Users/javic/Desktop/MasterIA/TFG/data/Dataset_Plazas.csv")
df['fecha_hora'] = pd.to_datetime(df['fecha_hora'])
df.set_index('fecha_hora', inplace=True)

# Enriquecer datos
df['hora'] = df.index.hour + df.index.minute / 60
df['dia_semana'] = df.index.dayofweek
df['hora_sin'] = np.sin(2 * np.pi * df['hora'] / 24)
df['hora_cos'] = np.cos(2 * np.pi * df['hora'] / 24)
df['dia_sin'] = np.sin(2 * np.pi * df['dia_semana'] / 7)
df['dia_cos'] = np.cos(2 * np.pi * df['dia_semana'] / 7)

# --- 3. Preprocesar últimos 48 registros ---
X_vars = ['hora_sin', 'hora_cos', 'dia_sin', 'dia_cos']
X_input = scaler_X.transform(df[X_vars])[-48:]

if len(X_input) < 48:
    raise ValueError("No hay suficientes registros para predecir")

entrada = np.array([X_input])
prediccion_normalizada = modelo.predict(entrada)[0][0]
prediccion = scaler_y.inverse_transform([[prediccion_normalizada]])[0][0]

# --- 4. Mostrar resultado ---
print(f"Plazas libres estimadas en la próxima franja horaria: {int(prediccion)}")
