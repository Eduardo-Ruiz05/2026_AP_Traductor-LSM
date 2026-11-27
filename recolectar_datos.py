
import cv2
import csv
import os
import time
import re

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# CONFIGURACIÓN
# ==========================================

RUTA_MODELO = "hand_landmarker.task"
CARPETA_DATASET = "dataset_secuencias"

NUM_FOTOGRAMAS = 30
NUM_MANOS = 2

# En nuestra prueba anterior, la mano derecha fue
# clasificada como izquierda. Por eso invertimos
# las etiquetas devueltas por MediaPipe.
INVERTIR_LATERALIDAD = True

os.makedirs(CARPETA_DATASET, exist_ok=True)


# ==========================================
# CONEXIONES DEL ESQUELETO DE LA MANO
# ==========================================

CONEXIONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# ==========================================
# COLUMNAS DEL CSV
# ==========================================

COLUMNAS = [
    "etiqueta",
    "secuencia",
    "fotograma",
    "mano_izquierda_presente",
    "mano_derecha_presente"
]

for mano in ["izquierda", "derecha"]:
    for punto in range(21):
        for coordenada in ["x", "y", "z"]:
            COLUMNAS.append(
                f"{mano}_{coordenada}{punto}"
            )


# ==========================================
# CORREGIR LATERALIDAD
# ==========================================

def corregir_lateralidad(lateralidad):
    if INVERTIR_LATERALIDAD:
        if lateralidad == "Left":
            return "Right"
        elif lateralidad == "Right":
            return "Left"

    return lateralidad


# ==========================================
# EXTRAER COORDENADAS DE LAS MANOS
# ==========================================

def obtener_datos_manos(resultado):

    datos_izquierda = [0.0] * 63
    datos_derecha = [0.0] * 63

    izquierda_presente = 0
    derecha_presente = 0

    if not resultado.hand_landmarks:
        return (
            datos_izquierda,
            datos_derecha,
            izquierda_presente,
            derecha_presente
        )

    for indice, landmarks in enumerate(resultado.hand_landmarks):

        if indice >= len(resultado.handedness):
            continue

        if not resultado.handedness[indice]:
            continue

        lateralidad_original = (
            resultado.handedness[indice][0].category_name
        )

        lateralidad = corregir_lateralidad(
            lateralidad_original
        )

        coordenadas = []

        for punto in landmarks:
            coordenadas.extend([
                punto.x,
                punto.y,
                punto.z
            ])

        if lateralidad == "Left":
            datos_izquierda = coordenadas
            izquierda_presente = 1

        elif lateralidad == "Right":
            datos_derecha = coordenadas
            derecha_presente = 1

    return (
        datos_izquierda,
        datos_derecha,
        izquierda_presente,
        derecha_presente
    )


# ==========================================
# DIBUJAR MANOS EN PANTALLA
# ==========================================

def dibujar_manos(frame, resultado):

    if not resultado.hand_landmarks:
        return

    alto, ancho, _ = frame.shape

    for indice, landmarks in enumerate(resultado.hand_landmarks):

        if indice >= len(resultado.handedness):
            continue

        if not resultado.handedness[indice]:
            continue

        lateralidad_original = (
            resultado.handedness[indice][0].category_name
        )

        lateralidad = corregir_lateralidad(
            lateralidad_original
        )

        # Dibujar conexiones
        for inicio, fin in CONEXIONES:

            punto_inicio = landmarks[inicio]
            punto_fin = landmarks[fin]

            x1 = int(punto_inicio.x * ancho)
            y1 = int(punto_inicio.y * alto)

            x2 = int(punto_fin.x * ancho)
            y2 = int(punto_fin.y * alto)

            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

        # Dibujar los 21 puntos
        for punto in landmarks:

            x = int(punto.x * ancho)
            y = int(punto.y * alto)

            cv2.circle(
                frame,
                (x, y),
                4,
                (0, 0, 255),
                -1
            )

        # Mostrar lateralidad corregida
        x_texto = int(landmarks[0].x * ancho)
        y_texto = int(landmarks[0].y * alto) + 30

        texto = (
            "Mano derecha"
            if lateralidad == "Right"
            else "Mano izquierda"
        )

        cv2.putText(
            frame,
            texto,
            (x_texto, y_texto),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )


# ==========================================
# GENERAR IDENTIFICADOR DE SECUENCIA
# ==========================================

def siguiente_numero_secuencia(ruta_csv, etiqueta):

    if not os.path.exists(ruta_csv):
        return 1

    numeros = []

    with open(
        ruta_csv,
        "r",
        newline="",
        encoding="utf-8"
    ) as archivo:

        lector = csv.DictReader(archivo)

        for fila in lector:

            nombre = fila.get("secuencia", "")

            coincidencia = re.fullmatch(
                re.escape(etiqueta) + r"_(\d+)",
                nombre
            )

            if coincidencia:
                numeros.append(int(coincidencia.group(1)))

    return max(numeros, default=0) + 1


# ==========================================
# GUARDAR SECUENCIA EN CSV
# ==========================================

def guardar_secuencia(etiqueta, numero, filas):

    nombre_archivo = f"{etiqueta}.csv"

    ruta_csv = os.path.join(
        CARPETA_DATASET,
        nombre_archivo
    )

    archivo_existe = os.path.exists(ruta_csv)

    # Comprobar que un archivo anterior tenga
    # exactamente la misma estructura.
    if archivo_existe and os.path.getsize(ruta_csv) > 0:

        with open(
            ruta_csv,
            "r",
            newline="",
            encoding="utf-8"
        ) as archivo:

            encabezado_existente = next(csv.reader(archivo))

        if encabezado_existente != COLUMNAS:
            raise ValueError(
                "El CSV existente tiene una estructura diferente. "
                "No se agregarán datos para evitar mezclar formatos."
            )

    with open(
        ruta_csv,
        "a",
        newline="",
        encoding="utf-8"
    ) as archivo:

        escritor = csv.writer(archivo)

        if not archivo_existe or os.path.getsize(ruta_csv) == 0:
            escritor.writerow(COLUMNAS)

        escritor.writerows(filas)
        archivo.flush()

    print(
        f"Secuencia {etiqueta}_{numero:04d} guardada correctamente."
    )


# ==========================================
# CAPTURAR UNA SECUENCIA
# ==========================================

def capturar_secuencia(
    camara,
    detector,
    etiqueta,
    numero_secuencia,
    inicio_timestamp
):

    filas = []
    manos_detectadas = False
    ultimo_timestamp = inicio_timestamp

    nombre_secuencia = (
        f"{etiqueta}_{numero_secuencia:04d}"
    )

    print(f"\nGrabando {nombre_secuencia}...")

    for fotograma in range(NUM_FOTOGRAMAS):

        correcto, frame = camara.read()

        if not correcto:
            print("No se pudo leer la cámara.")
            break

        # Vista tipo espejo
        frame = cv2.flip(frame, 1)

        # Convertir a RGB
        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        imagen_mp = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frame_rgb
        )

        # MediaPipe VIDEO necesita timestamps crecientes
        timestamp = int(
            (time.monotonic_ns() - inicio_timestamp)
            / 1_000_000
        )

        timestamp = max(timestamp, ultimo_timestamp + 1)
        ultimo_timestamp = timestamp

        resultado = detector.detect_for_video(
            imagen_mp,
            timestamp
        )

        dibujar_manos(frame, resultado)

        (
            datos_izquierda,
            datos_derecha,
            izquierda_presente,
            derecha_presente
        ) = obtener_datos_manos(resultado)

        if izquierda_presente or derecha_presente:
            manos_detectadas = True

        fila = [
            etiqueta,
            nombre_secuencia,
            fotograma,
            izquierda_presente,
            derecha_presente
        ]

        fila.extend(datos_izquierda)
        fila.extend(datos_derecha)

        filas.append(fila)

        # Mostrar progreso
        cv2.putText(
            frame,
            f"Grabando: {fotograma + 1}/{NUM_FOTOGRAMAS}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.imshow("Recolector de datos LSM", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            print("Secuencia cancelada.")
            return ultimo_timestamp

    if len(filas) == NUM_FOTOGRAMAS:

        if manos_detectadas:

            guardar_secuencia(
                etiqueta,
                numero_secuencia,
                filas
            )

        else:
            print(
                "No se detectaron manos. "
                "La secuencia no fue guardada."
            )

    else:
        print("Secuencia incompleta. No se guardó.")

    return ultimo_timestamp


# ==========================================
# PROGRAMA PRINCIPAL
# ==========================================

def main():

    if not os.path.exists(RUTA_MODELO):
        print(
            f"No se encontró el modelo: {RUTA_MODELO}"
        )
        return

    etiqueta = input(
        "Escribe la etiqueta de la seña: "
    ).strip().lower()

    if not etiqueta:
        print("La etiqueta no puede estar vacía.")
        return

    if not re.fullmatch(r"[a-z0-9_-]+", etiqueta):
        print(
            "Usa únicamente letras sin acentos, "
            "números, guiones o guiones bajos."
        )
        return

    ruta_csv = os.path.join(
        CARPETA_DATASET,
        f"{etiqueta}.csv"
    )

    numero_secuencia = siguiente_numero_secuencia(
        ruta_csv,
        etiqueta
    )

    # Configurar MediaPipe
    opciones_base = python.BaseOptions(
        model_asset_path=RUTA_MODELO
    )

    opciones_detector = vision.HandLandmarkerOptions(
        base_options=opciones_base,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=NUM_MANOS
    )

    detector = vision.HandLandmarker.create_from_options(
        opciones_detector
    )

    # Abrir cámara
    camara = cv2.VideoCapture(0)

    if not camara.isOpened():
        print("No se pudo abrir la cámara.")
        detector.close()
        return

    inicio_timestamp = time.monotonic_ns()
    ultimo_timestamp = 0

    print("\n===================================")
    print("       RECOLECTOR DE DATOS LSM")
    print("===================================")
    print(f"Seña: {etiqueta}")
    print(f"Fotogramas por secuencia: {NUM_FOTOGRAMAS}")
    print(f"Primera secuencia: {numero_secuencia:04d}")
    print("\nControles:")
    print("ESPACIO: comenzar una secuencia")
    print("ESC: salir")
    print("===================================\n")

    try:

        while True:

            correcto, frame = camara.read()

            if not correcto:
                print("Error al leer la cámara.")
                break

            # Vista espejo
            frame = cv2.flip(frame, 1)

            frame_rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            imagen_mp = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=frame_rgb
            )

            timestamp = int(
                (time.monotonic_ns() - inicio_timestamp)
                / 1_000_000
            )

            timestamp = max(timestamp, ultimo_timestamp + 1)
            ultimo_timestamp = timestamp

            resultado = detector.detect_for_video(
                imagen_mp,
                timestamp
            )

            dibujar_manos(frame, resultado)

            cv2.putText(
                frame,
                f"Sena: {etiqueta}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "ESPACIO: grabar | ESC: salir",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "Recolector de datos LSM",
                frame
            )

            tecla = cv2.waitKey(1) & 0xFF

            if tecla == 27:
                break

            elif tecla == 32:

                ultimo_timestamp = capturar_secuencia(
                    camara,
                    detector,
                    etiqueta,
                    numero_secuencia,
                    inicio_timestamp
                )

                numero_secuencia += 1

    finally:

        camara.release()
        detector.close()
        cv2.destroyAllWindows()

        print("\nRecolector finalizado.")
        print("Los datos guardados se conservaron.")


if __name__ == "__main__":
    main()
