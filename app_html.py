from flask import Flask, render_template, jsonify
from detectar import obtener_estado_parking
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model

app = Flask(__name__)

@app.route('/')
def home():
    print("🌐 Página principal cargada (/)")
    return render_template("index.html")

@app.route('/estado_parking')
def estado_parking():
    print("🔁 Solicitud AJAX recibida (/estado_parking)")
    try:
        estado = obtener_estado_parking(
            imagen_path="static/camara2.jpg",
            json_path="labels_my-project-name_2025-04-03-08-39-57.json"
        )

        if "error" in estado:
            print(f"⚠️ Error detectado: {estado['error']}")
            return jsonify({"error": estado["error"]}), 500

        print("✅ Detección completada.")
        return jsonify(estado)

    except Exception as e:
        print(f"❌ Excepción en el servidor: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/prediccion')
def prediccion():
    print("🔮 Solicitando predicción...")
    try:
        modelo = load_model("modelo/modelo_lstm_parking.keras")
        scaler_X = joblib.load("modelo/scaler_X.save")
        scaler_y = joblib.load("modelo/scaler_y.save")

        df = pd.read_csv("data/Dataset_Plazas.csv")
        print(f"📊 Dataset cargado con {len(df)} filas")

        df['fecha_hora'] = pd.to_datetime(df['fecha_hora'])
        df['hora'] = df['fecha_hora'].dt.hour + df['fecha_hora'].dt.minute / 60
        df['dia_semana'] = df['fecha_hora'].dt.dayofweek
        df['hora_sin'] = np.sin(2 * np.pi * df['hora'] / 24)
        df['hora_cos'] = np.cos(2 * np.pi * df['hora'] / 24)
        df['dia_sin'] = np.sin(2 * np.pi * df['dia_semana'] / 7)
        df['dia_cos'] = np.cos(2 * np.pi * df['dia_semana'] / 7)

        variables = df[['plazas_libres', 'hora_sin', 'hora_cos', 'dia_sin', 'dia_cos']].copy()
        X_data = scaler_X.transform(variables.drop(columns=['plazas_libres']))
        y_data = scaler_y.transform(variables[['plazas_libres']])
        data = np.hstack([y_data, X_data])
        print(f"✅ Datos escalados correctamente. Dimensiones: {data.shape}")

        ventana = 48
        if data.shape[0] < ventana:
            raise ValueError(f"No hay suficientes datos para hacer la predicción (mínimo {ventana})")

        secuencia = np.array([data[-ventana:, 1:]])  # solo variables X
        print(f"📈 Secuencia de entrada con forma: {secuencia.shape}")

        pred_norm = modelo.predict(secuencia)[0][0]
        pred = scaler_y.inverse_transform([[pred_norm]])[0][0]

        mensaje = f"Se espera que en la próxima franja de 30 minutos haya {int(round(pred))} plazas libres."
        print(f"🧠 Predicción generada: {mensaje}")

        return jsonify({"mensaje": mensaje})

    except Exception as e:
        print(f"❌ Error en la predicción: {e}")
        return jsonify({"error": str(e)}), 500

# Esta línea debe ir al final
if __name__ == '__main__':
    print("🚀 Servidor iniciado en http://localhost:5000/")
    app.run(debug=True)
