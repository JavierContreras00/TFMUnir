import json
import cv2
import numpy as np
from ultralytics import YOLO

def obtener_estado_parking(imagen_path, json_path, modelo_path="yolov8n.pt"):
    try:
        print("🚨 detectar.py SE HA EJECUTADO")

        modelo = YOLO(modelo_path)
        imagen = cv2.imread(imagen_path)
        if imagen is None:
            raise FileNotFoundError(f"No se pudo cargar la imagen: {imagen_path}")

        with open(json_path) as f:
            data = json.load(f)

        resultados = modelo.predict(source=imagen, conf=0.15)[0]
        boxes = [box for box in resultados.boxes if int(box.cls[0]) == 2]

        total, ocupadas, libres = 0, 0, 0
        plazas = []
        imagen_dibujo = imagen.copy()

        for i, plaza in enumerate(data["annotations"]):
            puntos = plaza["segmentation"][0]
            coords = [(int(puntos[i]), int(puntos[i+1])) for i in range(0, len(puntos), 2)]
            mascara = np.zeros(imagen.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mascara, [np.array(coords)], 255)

            ocupada = False
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                if mascara[cy, cx] == 255:
                    ocupada = True
                    break

            estado = "Ocupada" if ocupada else "Libre"
            color = (0, 0, 255) if ocupada else (0, 255, 0)
            cv2.polylines(imagen_dibujo, [np.array(coords)], isClosed=True, color=color, thickness=2)
            cv2.putText(imagen_dibujo, estado, coords[0], cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            plazas.append({"id": i + 1, "estado": estado})
            ocupadas += ocupada
            libres += not ocupada
            total += 1

        cv2.imwrite("static/resultado.jpg", imagen_dibujo)

        return {
            "total": total,
            "ocupadas": ocupadas,
            "libres": libres,
            "plazas": plazas
        }

    except Exception as e:
        print(f"❌ Error en detectar.py: {e}")
        return {"error": str(e)}
