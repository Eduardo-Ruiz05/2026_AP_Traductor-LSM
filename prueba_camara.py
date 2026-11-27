import cv2

camara = cv2.VideoCapture(0)

if not camara.isOpened():
    print("No se pudo abrir la cámara.")
    exit()

print("Cámara iniciada correctamente.")
print("Presiona ESC para salir.")

while True:
    ret, frame = camara.read()

    if not ret:
        print("No se pudo recibir un fotograma.")
        break

    cv2.imshow("Prueba de camara - Traductor LSM", frame)

    if cv2.waitKey(1) == 27:
        break

camara.release()
cv2.destroyAllWindows()