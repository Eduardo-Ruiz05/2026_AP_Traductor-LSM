import cv2

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Ruta del modelo
MODELO = "hand_landmarker.task"


# Configuración del detector
base_options = python.BaseOptions(
    model_asset_path=MODELO
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2
)


# Crear el detector
detector = vision.HandLandmarker.create_from_options(options)


# Abrir cámara
camara = cv2.VideoCapture(0)

if not camara.isOpened():
    print("No se pudo abrir la cámara.")
    exit()

print("Detector de manos iniciado.")
print("Presiona ESC para salir.")


# Conexiones entre los 21 puntos de la mano
CONEXIONES = [
    # Palma
    (0, 1), (1, 5), (5, 9), (9, 13), (13, 17), (17, 0),

    # Pulgar
    (1, 2), (2, 3), (3, 4),

    # Índice
    (5, 6), (6, 7), (7, 8),

    # Medio
    (9, 10), (10, 11), (11, 12),

    # Anular
    (13, 14), (14, 15), (15, 16),

    # Meñique
    (17, 18), (18, 19), (19, 20)
]


timestamp_ms = 0


while True:

    ret, frame = camara.read()

    if not ret:
        print("No se pudo recibir un fotograma.")
        break

    # Convertir BGR -> RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Crear imagen compatible con MediaPipe
    mp_image = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=frame_rgb
    )

    # Incrementar timestamp
    timestamp_ms += 33

    # Detectar manos
    resultado = detector.detect_for_video(
        mp_image,
        timestamp_ms
    )

    # Dibujar cada mano detectada
    for mano in resultado.hand_landmarks:

        alto, ancho, _ = frame.shape

        puntos = []

        for landmark in mano:

            x = int(landmark.x * ancho)
            y = int(landmark.y * alto)

            puntos.append((x, y))

            cv2.circle(
                frame,
                (x, y),
                5,
                (0, 255, 0),
                -1
            )

        # Dibujar conexiones
        for inicio, fin in CONEXIONES:

            cv2.line(
                frame,
                puntos[inicio],
                puntos[fin],
                (255, 0, 0),
                2
            )

    # Mostrar imagen
    cv2.imshow(
        "Traductor LSM - Deteccion de manos",
        frame
    )

    # ESC para salir
    if cv2.waitKey(1) == 27:
        break


# Liberar recursos
camara.release()
detector.close()
cv2.destroyAllWindows()