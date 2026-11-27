import cv2
import csv
import os

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# CONFIGURACIÓN
# ==========================================

MODELO = "hand_landmarker.task"

NUM_MUESTRAS = 500

CARPETA_DATASET = "dataset"


# ==========================================
# SELECCIONAR LA SEÑA
# ==========================================

print("======================================")
print("      RECOLECTOR DE DATOS LSM")
print("======================================")
print()

etiqueta = input(
    "Escribe el nombre de la seña que vas a registrar: "
).strip().lower()

if not etiqueta:
    print("No se introdujo ninguna etiqueta.")
    exit()


# Crear carpeta dataset si no existe
os.makedirs(CARPETA_DATASET, exist_ok=True)

archivo_csv = os.path.join(
    CARPETA_DATASET,
    f"{etiqueta}.csv"
)


# ==========================================
# CONFIGURAR MEDIAPIPE
# ==========================================

base_options = python.BaseOptions(
    model_asset_path=MODELO
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2
)

detector = vision.HandLandmarker.create_from_options(
    options
)


# ==========================================
# ABRIR CÁMARA
# ==========================================

camara = cv2.VideoCapture(0)

if not camara.isOpened():
    print("No se pudo abrir la cámara.")
    detector.close()
    exit()


# ==========================================
# PREPARAR ARCHIVO CSV
# ==========================================

archivo_nuevo = not os.path.exists(archivo_csv)

archivo = open(
    archivo_csv,
    mode="a",
    newline=""
)

writer = csv.writer(archivo)


# Encabezado
if archivo_nuevo:

    encabezado = ["etiqueta"]

    for mano in range(1, 3):

        for punto in range(21):

            encabezado.append(
                f"mano{mano}_x{punto}"
            )

            encabezado.append(
                f"mano{mano}_y{punto}"
            )

            encabezado.append(
                f"mano{mano}_z{punto}"
            )

    writer.writerow(encabezado)


# ==========================================
# VARIABLES
# ==========================================

muestras = 0
timestamp_ms = 0

print()
print(f"Seña seleccionada: {etiqueta}")
print(f"Objetivo: {NUM_MUESTRAS} muestras")
print()
print("Coloca tu mano frente a la cámara.")
print("Presiona ESPACIO para comenzar a registrar.")
print("Presiona ESC para cancelar.")
print()


# ==========================================
# ESPERAR INICIO
# ==========================================

iniciando = True

while iniciando:

    ret, frame = camara.read()

    if not ret:
        break

    cv2.putText(
        frame,
        f"SEÑA: {etiqueta}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "ESPACIO = comenzar",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "ESC = salir",
        (20, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "Recolector LSM",
        frame
    )

    tecla = cv2.waitKey(1) & 0xFF

    if tecla == 32:
        iniciando = False

    elif tecla == 27:
        archivo.close()
        camara.release()
        detector.close()
        cv2.destroyAllWindows()
        exit()


# ==========================================
# RECOLECCIÓN
# ==========================================

print("¡Comenzando recolección!")

while muestras < NUM_MUESTRAS:

    ret, frame = camara.read()

    if not ret:
        print("No se pudo recibir el fotograma.")
        break

    frame_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=frame_rgb
    )

    timestamp_ms += 33

    resultado = detector.detect_for_video(
        mp_image,
        timestamp_ms
    )


    # ======================================
    # PROCESAR MANOS
    # ======================================

    if len(resultado.hand_landmarks) > 0:

        fila = [etiqueta]

        # Procesamos hasta 2 manos
        for indice_mano in range(2):

            if indice_mano < len(
                resultado.hand_landmarks
            ):

                mano = resultado.hand_landmarks[
                    indice_mano
                ]

                for landmark in mano:

                    fila.append(landmark.x)
                    fila.append(landmark.y)
                    fila.append(landmark.z)

            else:

                # Si solamente hay una mano,
                # rellenamos la segunda con ceros.

                for punto in range(21):

                    fila.append(0.0)
                    fila.append(0.0)
                    fila.append(0.0)


        writer.writerow(fila)

        muestras += 1


    # ======================================
    # MOSTRAR INFORMACIÓN
    # ======================================

    cv2.putText(
        frame,
        f"SENA: {etiqueta}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Muestras: {muestras}/{NUM_MUESTRAS}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "ESC = cancelar",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.imshow(
        "Recolector LSM",
        frame
    )


    if cv2.waitKey(1) & 0xFF == 27:
        break


# ==========================================
# FINALIZAR
# ==========================================

archivo.close()
camara.release()
detector.close()
cv2.destroyAllWindows()

print()
print("======================================")
print("       RECOLECCIÓN TERMINADA")
print("======================================")
print(f"Seña: {etiqueta}")
print(f"Muestras guardadas: {muestras}")
print(f"Archivo: {archivo_csv}")