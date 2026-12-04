import cv2  # importa la librería OpenCV, herramienta para procesar 
            # imágenes y videos
import numpy as np # importa la librería NumPy, herramienta para trabajar con
            # arreglos numéricos y matrices

cap = cv2.VideoCapture("prácticaautopilot.mp4") # crea un objeto de captura de video para leer el archivo "prácticaautopilot.mp4"
            # permite leer el video fotograma por fotograma en un bucle

ANCHO, ALTO = 640, 360 
# Define el tamaño estándar al que se redimensionarán los fotogramas del video para procesarlos más rápido.
vertices = np.array([[(330, 270), (520, 270), (420, 150), (260, 150)]], dtype=np.int32)
# Define las coordenadas (x, y) de los 4 puntos que forman un polígono (un trapecio). 
# Este polígono delimita la zona de la carretera donde esperamos encontrar las líneas del carril, ignorando el cielo, los árboles o los autos alrededor.
# Básicamente, vertices del trapecio que representa región de interés

mascara = np.zeros((ALTO, ANCHO), dtype=np.uint8)
# Crea una imagen negra (matriz de ceros) del tamaño del video (360x640)
cv2.fillPoly(mascara, vertices, 255) 
# Rellena con color blanco (255) el interior del polígono definido por los vértices anteriores dentro de esa imagen negra. 
# Esto servirá como filtro (máscara) para quedarnos únicamente con lo que ocurra dentro de ese trapecio.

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
    
    bordes = cv2.Canny(suave, 100, 200) # toda la imagen en negro, menos los bordes en blanco
    # Algoritmo de Canny para detectar cambios bruscos de intensidad en la imagen (BORDES). 
    # Los valores 100 y 200 son los umbrales mínimo y máximo para aceptar un borde.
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

                color = (0, 255, 0) # Si es línea de carril válida, VERDE
            else:
                color = (0, 0, 255) # Si es línea no válida, ROJO
            cv2.line(vista, (x1, y1), (x2, y2), color, 2)
            # Dibuja la línea sobre la imagen vista con el color correspondiente y un grosor de 2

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