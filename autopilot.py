import cv2  # importa la librería OpenCV, herramienta para procesar 
            # imágenes y videos
import numpy as np # importa la librería NumPy, herramienta para trabajar con
            # arreglos numéricos y matrices

cap = cv2.VideoCapture("prácticaautopilot.mp4") # crea un objeto de captura de video para leer el archivo "prácticaautopilot.mp4"
            # permite leer el video fotograma por fotograma en un bucle

ANCHO, ALTO = 640, 360 
# Define el tamaño estándar al que se redimensionarán los fotogramas del video para procesarlos más rápido.
vertices = np.array([[(390, 290), (610, 290), (470, 185), (340, 185)]], dtype=np.int32)
# Define las coordenadas (x, y) de los 4 puntos que forman un polígono (un trapecio). 
# Este polígono delimita la zona de la carretera donde esperamos encontrar las líneas del carril, ignorando el cielo, los árboles o los autos alrededor.
# Básicamente, vertices del trapecio que representa región de interés

mascara = np.zeros((ALTO, ANCHO), dtype=np.uint8)
# Crea una imagen negra (matriz de ceros) del tamaño del video (360x640)
cv2.fillPoly(mascara, vertices, 255) 
# Rellena con color blanco (255) el interior del polígono definido por los vértices anteriores dentro de esa imagen negra. 
# Esto servirá como filtro (máscara) para quedarnos únicamente con lo que ocurra dentro de ese trapecio.

ultima_recta = None
suavizado = 0.25
estado_seguimiento = "SIN REFERENCIA"
frames_perdidos = 0
limite_perdida = 30
distancia_maxima = 90

while True: # bucle principal para procesar el video (fotograma por fotograma)
    ret, frame = cap.read() # ret guarda True si la lectura fue exitosa, False si el video terminó
    if not ret:             # frame es la imagen actual del video en formato matricial BGR (azul, verde y rojo)
        break

    frame = cv2.resize(frame, (ANCHO, ALTO)) # Redimensiona el fotograma actual a 640x360 píxeles para mantener un rendimiento fluido.
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Convierte la imagen de colores (BGR) a escala de grises. 
    # Esto simplifica los cálculos porque pasamos de 3 canales de color por píxel a solo 1 (intensidad de luz).
    
    suave = cv2.GaussianBlur(gris, (5, 5), 0)
    # Aplica un filtro de desenfoque Gaussiano, elimina el ruido visual
    # Para no confundir al detector de bordes
    
    bordes = cv2.Canny(suave, 70, 160) # toda la imagen en negro, menos los bordes en blanco
    # Algoritmo de Canny para detectar cambios bruscos de intensidad en la imagen (BORDES). 
    # Los valores 70 y 160 son los umbrales mínimo y máximo para aceptar un borde.
    bordes = cv2.bitwise_and(bordes, mascara)
    # operación lógica "Y" bit a bit entre la imagen de bordes y la máscara poligonal que creamos al inicio
    # solo se conservan los bordes que están dentro del trapecio de la carretera, todo lo demás negro

    lineas = cv2.HoughLinesP(bordes, 1, np.pi / 180, 20, minLineLength=25, maxLineGap=20)
    # Busca patrones de líneas rectas en la imagen de bordes utilizando la Transformada de Hough probabilística
    # 1 resolución espacial en pixeles y np.pi/180 resolución angular en radianes
    # 20 umbral votos mínimos necesarios para considerar que una línea es válida
    # minLineLength=25: Longitud mínima en píxeles que debe tener una línea para ser detectada
    # maxLineGap=20: Distancia máxima permitida entre segmentos para unirlos en una sola línea
    # lineas es una lista de coordenadas [x1, y1, x2, y2] de las lineas encontradas
    # None si no encontró líneas

    vista = frame.copy() 
    # Crea una copia del fotograma original a color para poder dibujar encima 
    # sin alterar el fotograma base.
    cv2.polylines(vista, vertices, True, (255, 160, 0), 2)
    # Dibuja el polígono de la máscara sobre la vista, en azul, lo que vemos encima del video

    candidatos = []

    if lineas is not None: # si existen o no líneas detectadas
        for x1, y1, x2, y2 in lineas.reshape(-1, 4):
            # Recorre cada una de las líneas detectadas, extrayendo sus puntos de inicio (x1, y1) y fin (x2, y2)
            
            dx = x2 - x1 
            dy = y2 - y1
            # Calcula la distancia horizontal y vertical de la línea.

            angulo = np.degrees(np.arctan2(abs(dy), abs(dx)))
            # Calcula el ángulo de inclinación de la línea en grados respecto a la horizontal

            if dx * dy > 0 and 20 < angulo < 80: 
                # Filtra las líneas según su pendiente y ángulo. 
                # Busca líneas diagonales que tengan una inclinación lógica para un carril (entre 20 y 80 grados)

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


    cv2.imshow("vista", vista) # Muestra en "vista" el resultado final con trapecio y líneas en verde y rojo
    cv2.imshow("bordes", bordes)
    # Muestra en otra ventana llamada "bordes" el resultado blanco y negro 
    # después de aplicar Canny y la máscara (lo que la computadora "ve" realmente para calcular las líneas)

    k = cv2.waitKey(5) & 0xFF
    if k == 27:
        break
    # Pausa la ejecución durante 5 milisegundos por fotograma y espera a que presiones una tecla.
    # Si presionas la tecla ESC (cuyo código ASCII es 27), el bucle se rompe para cerrar el programa.

cap.release() # libera el archivo de video para que el sistema deje de usarlo
cv2.destroyAllWindows() # cierra las ventanas emergentes que abrió OpenCV

# Seguimiento, por ejemplo usar coordenadas de frame anterior y distancia euclidea a los puntos de 
# los frames siguientes para determinar que distancia euclidea es menor 
# y por lo tanto, ese sería el frame siguiente, con posibilidad de pequeño error