import cv2
import numpy as np

cap = cv2.VideoCapture("prácticaautopilot.mp4")

ANCHO, ALTO = 640, 360
vertices = np.array([[(330, 270), (520, 270), (420, 150), (260, 150)]], dtype=np.int32)

mascara = np.zeros((ALTO, ANCHO), dtype=np.uint8)
cv2.fillPoly(mascara, vertices, 255)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (ANCHO, ALTO))
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    suave = cv2.GaussianBlur(gris, (5, 5), 0)
    bordes = cv2.Canny(suave, 50, 150)
    bordes = cv2.bitwise_and(bordes, mascara)

    lineas = cv2.HoughLinesP(bordes, 1, np.pi / 180, 20, minLineLength=25, maxLineGap=20)


    vista = frame.copy()
    cv2.polylines(vista, vertices, True, (255, 160, 0), 2)

    if lineas is not None:
        for x1, y1, x2, y2 in lineas.reshape(-1, 4):
            dx = x2 - x1
            dy = y2 - y1
            angulo = np.degrees(np.arctan2(abs(dy), abs(dx)))
            if dx * dy > 0 and 20 < angulo < 80:
                color = (0, 255, 0)
            else:
                color = (0, 0, 255)
            cv2.line(vista, (x1, y1), (x2, y2), color, 2)

    cv2.imshow("vista", vista)
    cv2.imshow("bordes", bordes)

    k = cv2.waitKey(5) & 0xFF
    if k == 27:
        break

cap.release()
cv2.destroyAllWindows()