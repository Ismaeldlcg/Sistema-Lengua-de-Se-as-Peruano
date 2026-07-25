from flask import Flask, render_template, request, jsonify
import cv2
import torch
import torch.nn as nn
import numpy as np
from torchvision import transforms
from pathlib import Path
import base64
import json
import yaml
from io import BytesIO
from PIL import Image
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

# =============================================================================
# Configuración
# =============================================================================
MODEL_PATH = "./models/best_model.pth"
HYPERPARAMS_PATH = "./best_hyperparameters.yaml"
CLASS_NAMES_PATH = "./models/class_names.json"

# Debe coincidir EXACTAMENTE con el IMG_SIZE usado en Entrenamiento.py
# (alto, ancho)
IMG_SIZE = (180, 180)

# Debe coincidir EXACTAMENTE con la normalización usada en Entrenamiento.py
# (transforms.Normalize con estadísticas de ImageNet). Si esto no coincide
# con el entrenamiento, el modelo recibe píxeles en una escala distinta a
# la que aprendió y las predicciones quedan mal, aunque el modelo esté bien
# entrenado.
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

# Letras por defecto del dataset (24 clases: A-Z sin J y Z, que requieren
# movimiento y no se pueden representar en una imagen estática).
# Se usan SOLO si no existe models/class_names.json. En condiciones
# normales, Entrenamiento.py genera ese archivo con el orden exacto de
# clases que usó ImageFolder al entrenar (orden alfabético de subcarpetas),
# y este servidor lo respeta para que los índices de la predicción nunca
# queden desalineados con los que aprendió el modelo.
DEFAULT_CLASS_NAMES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M',
                        'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y']

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_class_names():
    if Path(CLASS_NAMES_PATH).exists():
        with open(CLASS_NAMES_PATH, encoding="utf-8") as f:
            names = json.load(f)
        print(f"✓ {len(names)} clases cargadas desde {CLASS_NAMES_PATH}: {names}")
        return names
    print(f"⚠ {CLASS_NAMES_PATH} no encontrado, usando DEFAULT_CLASS_NAMES ({len(DEFAULT_CLASS_NAMES)} clases)")
    return DEFAULT_CLASS_NAMES


CLASS_NAMES = load_class_names()


# =============================================================================
# Arquitectura del modelo (idéntica a la de Entrenamiento.py)
# =============================================================================
class CNNModel(nn.Module):
    def __init__(self, num_classes, channels_1=64, channels_2=128, channels_3=256,
                 fc_hidden=512, dropout_rates=[0.2, 0.3, 0.4, 0.5, 0.3],
                 bn_momentum=0.1, kernel_size=3):
        super(CNNModel, self).__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, channels_1, kernel_size=kernel_size, padding=1),
            nn.BatchNorm2d(channels_1, momentum=bn_momentum), nn.ReLU(),
            nn.Conv2d(channels_1, channels_1, kernel_size=kernel_size, padding=1),
            nn.BatchNorm2d(channels_1, momentum=bn_momentum), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(dropout_rates[0]),

            nn.Conv2d(channels_1, channels_2, kernel_size=kernel_size, padding=1),
            nn.BatchNorm2d(channels_2, momentum=bn_momentum), nn.ReLU(),
            nn.Conv2d(channels_2, channels_2, kernel_size=kernel_size, padding=1),
            nn.BatchNorm2d(channels_2, momentum=bn_momentum), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(dropout_rates[1]),

            nn.Conv2d(channels_2, channels_3, kernel_size=kernel_size, padding=1),
            nn.BatchNorm2d(channels_3, momentum=bn_momentum), nn.ReLU(),
            nn.Conv2d(channels_3, channels_3, kernel_size=kernel_size, padding=1),
            nn.BatchNorm2d(channels_3, momentum=bn_momentum), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(dropout_rates[2]),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 3, *IMG_SIZE)
            out = self.conv_layers(dummy)
            flatten_dim = out.view(1, -1).shape[1]

        self.fc_layers = nn.Sequential(
            nn.Flatten(), nn.Linear(flatten_dim, fc_hidden), nn.ReLU(), nn.Dropout(dropout_rates[3]),
            nn.Linear(fc_hidden, 256), nn.ReLU(), nn.Dropout(dropout_rates[4]),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.fc_layers(self.conv_layers(x))


def load_model(best_params=None):
    if best_params is None:
        best_params = {'channels_1': 64, 'channels_2': 128, 'channels_3': 256, 'fc_hidden': 512,
                       'dropout_1': 0.2, 'dropout_2': 0.3, 'dropout_3': 0.4, 'dropout_4': 0.5, 'dropout_5': 0.3,
                       'bn_momentum': 0.1, 'kernel_size': 3}

    model = CNNModel(len(CLASS_NAMES),
                     channels_1=best_params.get('channels_1', 64),
                     channels_2=best_params.get('channels_2', 128),
                     channels_3=best_params.get('channels_3', 256),
                     fc_hidden=best_params.get('fc_hidden', 512),
                     dropout_rates=[best_params.get(f'dropout_{i}', [0.2, 0.3, 0.4, 0.5, 0.3][i-1]) for i in range(1, 6)],
                     bn_momentum=best_params.get('bn_momentum', 0.1),
                     kernel_size=best_params.get('kernel_size', 3))

    if Path(MODEL_PATH).exists():
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        print(f"✓ Modelo cargado desde {MODEL_PATH}")
    else:
        print(f"⚠ Modelo no encontrado en {MODEL_PATH}")
    return model.to(DEVICE).eval()


def base64_to_cv2(base64_string):
    """Convierte base64 a imagen OpenCV (BGR)."""
    try:
        if ',' in base64_string:
            base64_string = base64_string.split(',')[1]

        image_bytes = base64.b64decode(base64_string)
        image = Image.open(BytesIO(image_bytes)).convert('RGB')
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        return frame
    except Exception as e:
        logging.error(f"Error al convertir base64: {e}")
        return None


def is_skin_color(frame):
    """Verifica si la imagen contiene una proporción razonable de color piel,
    usando el espacio YCrCb (más robusto que HSV frente a cambios de luz)."""
    try:
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        lower_skin = np.array([0, 133, 77], dtype=np.uint8)
        upper_skin = np.array([255, 173, 127], dtype=np.uint8)

        mask = cv2.inRange(ycrcb, lower_skin, upper_skin)
        skin_ratio = np.count_nonzero(mask) / mask.size

        return skin_ratio > 0.03, mask
    except Exception as e:
        logging.error(f"Error en validación de color de piel: {e}")
        return False, None


def get_hand_texture_features(gray_frame):
    """Calcula una medida de textura/nitidez (varianza del Laplaciano) para
    descartar imágenes borrosas o vacías."""
    try:
        laplacian_var = cv2.Laplacian(gray_frame, cv2.CV_64F).var()
        return laplacian_var
    except Exception as e:
        logging.error(f"Error en extracción de textura: {e}")
        return 0


def detect_hand(frame, mode='upload'):
    """Heurística de pre-filtro: valida que la imagen contenga probablemente
    una mano (por color de piel + forma del contorno) antes de mandarla al
    modelo. No es un detector perfecto, pero evita predicciones sobre fondos
    vacíos o imágenes irrelevantes."""
    try:
        if frame is None or frame.size == 0:
            return False, 0.0

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if mode == 'realtime':
            area_threshold = 0.05
            texture_min = 10
            threshold = 0.15
        else:  # upload
            area_threshold = 0.02
            texture_min = 4
            threshold = 0.06

        has_skin, mask = is_skin_color(frame)
        if not has_skin:
            logging.info("⚠ No se detectó suficiente color de piel")
            return False, 0.0

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        closed = cv2.dilate(closed, kernel, iterations=1)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) == 0:
            return False, 0.0

        frame_area = frame.shape[0] * frame.shape[1]
        significant_contours = []

        for c in contours:
            area = cv2.contourArea(c)
            if area < frame_area * area_threshold:
                continue
            if area > frame_area * 0.98:
                continue
            significant_contours.append(c)

        if len(significant_contours) < 1:
            return False, 0.0

        total_area = sum(cv2.contourArea(c) for c in significant_contours)
        area_ratio = min(total_area / frame_area, 1.0)

        texture_score = get_hand_texture_features(gray)
        if texture_score < texture_min:
            logging.info(f"⚠ Textura baja: {texture_score}")
            return False, 0.0

        detection_confidence = area_ratio
        is_hand = area_ratio > threshold

        logging.info(f"{'✓' if is_hand else '✗'} Área piel: {area_ratio:.2%}, "
                     f"Textura: {texture_score:.1f} (modo: {mode})")
        return is_hand, detection_confidence

    except Exception as e:
        logging.error(f"Error en detección de mano: {e}")
        return False, 0.0


def predict(frame, model):
    """Realiza la predicción de la letra sobre el frame recibido."""
    try:
        if frame is None or frame.size == 0:
            return None, 0, None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Mismo pipeline que val_transform en Entrenamiento.py: resize,
        # tensor y normalización ImageNet (sin augmentation, como en val/test).
        img = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
        ])(rgb).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            probs = torch.softmax(model(img), dim=1)[0].cpu().numpy()

        confidence = float(np.max(probs))
        class_idx = int(np.argmax(probs))
        class_name = CLASS_NAMES[class_idx] if class_idx < len(CLASS_NAMES) else "?"

        return class_name, confidence, probs.tolist()
    except Exception as e:
        logging.error(f"Error en predicción: {e}")
        return None, 0, None


# =============================================================================
# Carga del modelo al iniciar el servidor
# =============================================================================
best_params = None
if Path(HYPERPARAMS_PATH).exists():
    with open(HYPERPARAMS_PATH) as f:
        best_params = yaml.safe_load(f)
        print("✓ Hiperparámetros cargados")

model = load_model(best_params)
print(f"✓ Dispositivo: {DEVICE}")
print(f"✓ Clases activas ({len(CLASS_NAMES)}): {CLASS_NAMES}")


# =============================================================================
# Rutas
# =============================================================================
@app.route('/')
def index():
    return render_template('index.html', class_names=CLASS_NAMES)


@app.route('/predict', methods=['POST'])
def predict_endpoint():
    """Endpoint principal de reconocimiento de señas."""
    try:
        data = request.json

        if not data or 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400

        mode = data.get('mode', 'upload')  # 'upload' o 'realtime'
        skip_detection = bool(data.get('skip_detection', False))

        frame = base64_to_cv2(data['image'])
        if frame is None:
            return jsonify({'error': 'Invalid image'}), 400

        if frame.shape[1] > 640:
            scale = 640 / frame.shape[1]
            frame = cv2.resize(frame, None, fx=scale, fy=scale)

        if not skip_detection:
            has_hand, det_confidence = detect_hand(frame, mode=mode)
            if not has_hand:
                return jsonify({
                    'has_hand': False,
                    'message': 'No se detectó una mano válida en la imagen',
                    'confidence': float(det_confidence)
                })

        class_name, pred_confidence, probs = predict(frame, model)

        if class_name is None:
            return jsonify({
                'has_hand': False,
                'message': 'Predicción fallida'
            })

        top5_idx = np.argsort(probs)[::-1][:5]
        top5 = [{'class': CLASS_NAMES[i], 'probability': float(probs[i])} for i in top5_idx]

        return jsonify({
            'has_hand': True,
            'class': class_name,
            'confidence': float(pred_confidence),
            'top5': top5,
            'probabilities': dict(zip(CLASS_NAMES, [float(p) for p in probs]))
        })

    except Exception as e:
        logging.error(f"Error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/classes', methods=['GET'])
def classes():
    """Expone las clases activas para que el frontend arme el abecedario
    sin tener que duplicar la lista en JavaScript."""
    return jsonify({'class_names': CLASS_NAMES, 'num_classes': len(CLASS_NAMES)})


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'device': str(DEVICE),
        'num_classes': len(CLASS_NAMES)
    })


if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("Servidor Flask - Reconocimiento LSP (21 letras estáticas)")
    print("=" * 50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)