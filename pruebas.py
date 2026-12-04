import cv2
import numpy as np

cap = cv2.VideoCapture("prácticaautopilot.mp4")

ANCHO, ALTO = 640, 360
vertices = np.array([[(390, 290), (610, 290), (470, 185), (340, 185)]], dtype=np.int32)

mascara = np.zeros((ALTO, ANCHO), dtype=np.uint8)
cv2.fillPoly(mascara, vertices, 255)

ultima_recta = None
suavizado = 0.25
estado_seguimiento = "SIN REFERENCIA"
frames_perdidos = 0
limite_perdida = 30
distancia_maxima = 90

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (ANCHO, ALTO))
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    suave = cv2.GaussianBlur(gris, (5, 5), 0)
    bordes = cv2.Canny(suave, 100, 200)
    bordes = cv2.bitwise_and(bordes, mascara)

    lineas = cv2.HoughLinesP(bordes, 1, np.pi / 180, 20, minLineLength=20, maxLineGap=25)


    vista = frame.copy()
    cv2.polylines(vista, vertices, True, (255, 160, 0), 2)

    candidatos = []

    if lineas is not None:
        for x1, y1, x2, y2 in lineas.reshape(-1, 4):
            dx = x2 - x1
            dy = y2 - y1
            angulo = np.degrees(np.arctan2(abs(dy), abs(dx)))
            if dx * dy > 0 and 20 < angulo < 80:
                if dy != 0:
                    m_segmento, b_segmento = np.polyfit([y1, y2], [x1, x2], 1)
                    longitud = np.hypot(dx, dy)
                    candidatos.append((m_segmento, b_segmento, longitud, x1, y1, x2, y2))

    xs = []
    ys = []

    if candidatos:
        if ultima_recta is None:
            candidato_elegido = max(
                candidatos,
                key=lambda candidato: candidato[0] * 290 + candidato[1]
            )
            distancia = 0
        else:
            m_anterior, b_anterior = ultima_recta
            x_anterior_superior = m_anterior * 185 + b_anterior
            x_anterior_inferior = m_anterior * 290 + b_anterior

            candidato_elegido = min(
                candidatos,
                key=lambda candidato: (
                    np.hypot(
                        candidato[0] * 185 + candidato[1] - x_anterior_superior,
                        candidato[0] * 290 + candidato[1] - x_anterior_inferior
                    )
                )
            )
            distancia = np.hypot(
                candidato_elegido[0] * 185 + candidato_elegido[1] - x_anterior_superior,
                candidato_elegido[0] * 290 + candidato_elegido[1] - x_anterior_inferior
            )

        if ultima_recta is None or distancia <= distancia_maxima:
            m_elegido, b_elegido = candidato_elegido[0], candidato_elegido[1]

            for m_segmento, b_segmento, longitud, x1, y1, x2, y2 in candidatos:
                diferencia_superior = abs(
                    (m_segmento * 185 + b_segmento) - (m_elegido * 185 + b_elegido)
                )
                diferencia_inferior = abs(
                    (m_segmento * 290 + b_segmento) - (m_elegido * 290 + b_elegido)
                )
                if diferencia_superior < 35 and diferencia_inferior < 35:
                    xs.extend([x1, x2])
                    ys.extend([y1, y2])

    if len(xs) >= 2:
        m, b = np.polyfit(ys, xs, 1)
        recta_actual = np.array([m, b])
        if ultima_recta is None:
            ultima_recta = recta_actual
            estado_seguimiento = "DETECTADA"
        else:
            ultima_recta = (1 - suavizado) * ultima_recta + suavizado * recta_actual
            estado_seguimiento = "DETECTADA"
        frames_perdidos = 0
    else:
        estado_seguimiento = "ESTIMADA"
        frames_perdidos += 1

    if frames_perdidos >= limite_perdida:
        ultima_recta = None
        frames_perdidos = 0
        estado_seguimiento = "SIN REFERENCIA"

    if ultima_recta is not None:
        m, b = ultima_recta
        y1_dibujo = 290
        y2_dibujo = 185
        x1_dibujo = int(m * y1_dibujo + b)
        x2_dibujo = int(m * y2_dibujo + b)
        cv2.line(vista, (x1_dibujo, y1_dibujo), (x2_dibujo, y2_dibujo), (0, 255, 0), 4)
        if estado_seguimiento == "DETECTADA":
            cv2.putText(vista, estado_seguimiento, (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            cv2.putText(vista, estado_seguimiento, (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("vista", vista)
    cv2.imshow("bordes", bordes)

    k = cv2.waitKey(5) & 0xFF
    if k == 27:
        break

cap.release()
cv2.destroyAllWindows()