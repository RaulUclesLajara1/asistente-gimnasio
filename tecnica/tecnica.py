import math
import os
import subprocess
import sys
import unicodedata
import urllib.request

import cv2
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

CARPETA = os.path.dirname(os.path.abspath(__file__))
RUTA_MODELO = os.path.join(CARPETA, "modelos", "pose_landmarker_full.task")
URL_MODELO = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
SEGUNDOS_MAX = 15

PUNTOS_IZQ = {"nariz": 0, "hombro": 11, "codo": 13, "muneca": 15, "cadera": 23, "rodilla": 25, "tobillo": 27, "talon": 29}
PUNTOS_DER = {"nariz": 0, "hombro": 12, "codo": 14, "muneca": 16, "cadera": 24, "rodilla": 26, "tobillo": 28, "talon": 30}

NOMBRES = {"sentadilla": "sentadilla", "flexion": "flexión", "dominada": "dominada"}
REFERENCIAS = {"sentadilla": "sentadilla_ref.mp4", "flexion": "flexion_ref.mp4", "dominada": "dominada_ref.mp4"}

SENTADILLA_RODILLA_ABAJO_MAX = 100
SENTADILLA_EXTENSION_MIN = 155
SENTADILLA_TRONCO_MAX = 55
SENTADILLA_TALON_MAX = 0.08
FLEXION_CODO_ABAJO_MAX = 90
FLEXION_EXTENSION_MIN = 125
FLEXION_CUERPO_MIN = 160
FLEXION_CABEZA_MAX = 0.32
DOMINADA_EXTENSION_MIN = 150
DOMINADA_ALTURA_MAX = 0.5
DOMINADA_SIMETRIA_MAX = 20


def quitar_tildes(texto):
    texto = unicodedata.normalize("NFD", texto)
    return "".join(c for c in texto if unicodedata.category(c) != "Mn")


def ejercicio_de_la_orden(orden):
    texto = quitar_tildes(orden.lower())
    if "sentadilla" in texto:
        return "sentadilla"
    if "flexion" in texto:
        return "flexion"
    if "dominada" in texto:
        return "dominada"
    return None


def crear_detector():
    if not os.path.exists(RUTA_MODELO):
        os.makedirs(os.path.dirname(RUTA_MODELO), exist_ok=True)
        urllib.request.urlretrieve(URL_MODELO, RUTA_MODELO)
    opciones = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=RUTA_MODELO),
        running_mode=vision.RunningMode.VIDEO,
    )
    return vision.PoseLandmarker.create_from_options(opciones)


def extraer_poses(ruta_video):
    detector = crear_detector()
    cap = cv2.VideoCapture(ruta_video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fotogramas = []
    poses = []
    total = 0
    while total < fps * SEGUNDOS_MAX:
        ok, fotograma = cap.read()
        if not ok:
            break
        alto = fotograma.shape[0]
        ancho = fotograma.shape[1]
        rgb = cv2.cvtColor(fotograma, cv2.COLOR_BGR2RGB)
        imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        resultado = detector.detect_for_video(imagen, int(total * 1000 / fps))
        total = total + 1
        if len(resultado.pose_landmarks) == 0:
            continue
        pose = []
        for p in resultado.pose_landmarks[0]:
            pose.append([p.x * ancho, p.y * alto, p.visibility])
        fotogramas.append(fotograma)
        poses.append(np.array(pose))
    cap.release()
    detector.close()
    return fotogramas, poses, fps, total


def punto(pose, puntos, nombre):
    return pose[puntos[nombre]][:2]


def angulo(a, b, c):
    v1 = a - b
    v2 = c - b
    coseno = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    coseno = np.clip(coseno, -1, 1)
    return math.degrees(math.acos(coseno))


def angulo_en(pose, puntos, a, b, c):
    return angulo(punto(pose, puntos, a), punto(pose, puntos, b), punto(pose, puntos, c))


def suavizar(valores):
    valores = np.pad(np.array(valores), 2, mode="edge")
    return np.convolve(valores, np.ones(5) / 5, mode="valid")


def elegir_lado(poses):
    vis_izq = 0
    vis_der = 0
    for pose in poses:
        for nombre in ["hombro", "codo", "cadera", "rodilla", "tobillo"]:
            vis_izq = vis_izq + pose[PUNTOS_IZQ[nombre]][2]
            vis_der = vis_der + pose[PUNTOS_DER[nombre]][2]
    if vis_izq >= vis_der:
        return PUNTOS_IZQ
    return PUNTOS_DER


def curva_principal(poses, ejercicio, puntos):
    angulos = []
    for pose in poses:
        if ejercicio == "sentadilla":
            angulos.append(angulo_en(pose, puntos, "cadera", "rodilla", "tobillo"))
        elif ejercicio == "flexion":
            angulos.append(angulo_en(pose, puntos, "hombro", "codo", "muneca"))
        else:
            izq = angulo_en(pose, PUNTOS_IZQ, "hombro", "codo", "muneca")
            der = angulo_en(pose, PUNTOS_DER, "hombro", "codo", "muneca")
            angulos.append((izq + der) / 2)
    return suavizar(angulos)


def error(grave, puntos, texto):
    return {"grave": grave, "puntos": puntos, "texto": texto}


def reglas_sentadilla(poses, puntos, curva, clave):
    errores = []
    metricas = {}

    abajo = curva[clave]
    metricas["rodilla abajo"] = abajo
    if abajo > SENTADILLA_RODILLA_ABAJO_MAX:
        errores.append(error(True, ["cadera", "rodilla"], "no has bajado lo suficiente"))

    inicio = np.max(curva[:clave + 1])
    final = np.max(curva[clave:])
    metricas["rodilla al empezar"] = inicio
    metricas["rodilla al terminar"] = final
    if inicio < SENTADILLA_EXTENSION_MIN or final < SENTADILLA_EXTENSION_MIN:
        errores.append(error(True, ["rodilla"], "no has empezado o terminado con las piernas estiradas"))

    hombro = punto(poses[clave], puntos, "hombro")
    cadera = punto(poses[clave], puntos, "cadera")
    tronco = math.degrees(math.atan2(abs(hombro[0] - cadera[0]), cadera[1] - hombro[1]))
    metricas["inclinación del tronco abajo"] = tronco
    if tronco > SENTADILLA_TRONCO_MAX:
        errores.append(error(False, ["hombro", "cadera"], "has inclinado demasiado el tronco hacia delante"))

    talon_inicio = punto(poses[0], puntos, "talon")[1]
    pierna = np.linalg.norm(punto(poses[0], puntos, "rodilla") - punto(poses[0], puntos, "tobillo"))
    subida_max = 0
    for pose in poses:
        subida = (talon_inicio - punto(pose, puntos, "talon")[1]) / pierna
        if subida > subida_max:
            subida_max = subida
    metricas["subida máxima del talón"] = subida_max
    if subida_max > SENTADILLA_TALON_MAX:
        errores.append(error(False, ["talon"], "se te han levantado los talones"))
    return errores, metricas


def reglas_flexion(poses, puntos, curva, clave):
    errores = []
    metricas = {}

    abajo = curva[clave]
    metricas["codo abajo"] = abajo
    if abajo > FLEXION_CODO_ABAJO_MAX:
        errores.append(error(True, ["codo"], "no has bajado lo suficiente"))

    inicio = np.max(curva[:clave + 1])
    final = np.max(curva[clave:])
    metricas["codo al empezar"] = inicio
    metricas["codo al terminar"] = final
    if inicio < FLEXION_EXTENSION_MIN or final < FLEXION_EXTENSION_MIN:
        errores.append(error(True, ["codo"], "no has empezado o terminado con los brazos estirados"))

    cuerpo_min = 180
    for pose in poses:
        cuerpo = angulo_en(pose, puntos, "hombro", "cadera", "tobillo")
        if cuerpo < cuerpo_min:
            cuerpo_min = cuerpo
    metricas["alineación mínima del cuerpo"] = cuerpo_min
    if cuerpo_min < FLEXION_CUERPO_MIN:
        errores.append(error(False, ["cadera"], "mantén el cuerpo recto, sin hundir ni subir la cadera"))

    hombro = punto(poses[clave], puntos, "hombro")
    cadera = punto(poses[clave], puntos, "cadera")
    nariz = punto(poses[clave], puntos, "nariz")
    cabeza = (nariz[1] - hombro[1]) / np.linalg.norm(cadera - hombro)
    metricas["caída de la cabeza"] = cabeza
    if cabeza > FLEXION_CABEZA_MAX:
        errores.append(error(False, ["nariz"], "has bajado la cabeza antes que el pecho"))
    return errores, metricas


def reglas_dominada(poses, curva, clave):
    errores = []
    metricas = {}

    inicio = np.max(curva[:clave + 1])
    metricas["codo al empezar"] = inicio
    if inicio < DOMINADA_EXTENSION_MIN:
        errores.append(error(True, ["codo"], "no has empezado colgado con los brazos estirados"))

    pose = poses[clave]
    y_hombros = (punto(pose, PUNTOS_IZQ, "hombro")[1] + punto(pose, PUNTOS_DER, "hombro")[1]) / 2
    y_munecas = (punto(pose, PUNTOS_IZQ, "muneca")[1] + punto(pose, PUNTOS_DER, "muneca")[1]) / 2
    antebrazo = np.linalg.norm(punto(pose, PUNTOS_IZQ, "codo") - punto(pose, PUNTOS_IZQ, "muneca"))
    altura = (y_hombros - y_munecas) / antebrazo
    metricas["distancia de los hombros a la barra"] = altura
    if altura > DOMINADA_ALTURA_MAX:
        errores.append(error(True, ["hombro", "muneca"], "no has subido lo suficiente"))

    diferencia_max = 0
    for pose in poses:
        izq = angulo_en(pose, PUNTOS_IZQ, "hombro", "codo", "muneca")
        der = angulo_en(pose, PUNTOS_DER, "hombro", "codo", "muneca")
        if abs(izq - der) > diferencia_max:
            diferencia_max = abs(izq - der)
    metricas["diferencia máxima entre codos"] = diferencia_max
    if diferencia_max > DOMINADA_SIMETRIA_MAX:
        errores.append(error(False, ["codo"], "un brazo ha tirado más que el otro"))
    return errores, metricas


def dtw(a, b):
    n = len(a)
    m = len(b)
    coste = np.full((n + 1, m + 1), np.inf)
    coste[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = abs(a[i - 1] - b[j - 1])
            coste[i, j] = d + min(coste[i - 1, j], coste[i, j - 1], coste[i - 1, j - 1])
    return coste[n, m] / max(n, m)


def analizar_clip(ruta_video, ejercicio):
    fotogramas, poses, fps, total = extraer_poses(ruta_video)
    if total == 0 or len(poses) < 0.6 * total:
        return None
    puntos = elegir_lado(poses)
    curva = curva_principal(poses, ejercicio, puntos)
    clave = int(np.argmin(curva))
    if ejercicio == "sentadilla":
        errores, metricas = reglas_sentadilla(poses, puntos, curva, clave)
    elif ejercicio == "flexion":
        errores, metricas = reglas_flexion(poses, puntos, curva, clave)
    else:
        errores, metricas = reglas_dominada(poses, curva, clave)
    valida = True
    for e in errores:
        if e["grave"]:
            valida = False
    return {"ejercicio": ejercicio, "fotogramas": fotogramas, "poses": poses, "fps": fps,
            "puntos": puntos, "curva": curva, "clave": clave,
            "errores": errores, "metricas": metricas, "valida": valida}


def dibujar(fotograma, pose, resultado, textos):
    imagen = fotograma.copy()
    if resultado["ejercicio"] == "dominada":
        lados = [PUNTOS_IZQ, PUNTOS_DER]
    else:
        lados = [resultado["puntos"]]

    lineas = []
    for p in lados:
        lineas.append((p["hombro"], p["cadera"]))
        lineas.append((p["cadera"], p["rodilla"]))
        lineas.append((p["rodilla"], p["tobillo"]))
        lineas.append((p["tobillo"], p["talon"]))
        if resultado["ejercicio"] != "sentadilla":
            lineas.append((p["hombro"], p["codo"]))
            lineas.append((p["codo"], p["muneca"]))

    rojos = []
    for e in resultado["errores"]:
        for p in lados:
            for nombre in e["puntos"]:
                rojos.append(p[nombre])

    for a, b in lineas:
        pa = (int(pose[a][0]), int(pose[a][1]))
        pb = (int(pose[b][0]), int(pose[b][1]))
        cv2.line(imagen, pa, pb, (255, 255, 255), 3)

    for a, b in lineas:
        for i in [a, b]:
            centro = (int(pose[i][0]), int(pose[i][1]))
            cv2.circle(imagen, centro, 8, (0, 200, 0), -1)
    for i in rojos:
        centro = (int(pose[i][0]), int(pose[i][1]))
        cv2.circle(imagen, centro, 10, (0, 0, 255), -1)

    y = 40
    for texto, color in textos:
        cv2.putText(imagen, texto, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 6)
        cv2.putText(imagen, texto, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        y = y + 40
    return imagen


def guardar_salidas(resultado, referencia, parecido, carpeta):
    os.makedirs(carpeta, exist_ok=True)
    ejercicio = resultado["ejercicio"]
    curva = resultado["curva"]
    if resultado["valida"]:
        veredicto = ("VALIDA", (0, 200, 0))
    else:
        veredicto = ("NO VALIDA", (0, 0, 255))
    if ejercicio == "sentadilla":
        nombre_angulo = "Rodilla"
    else:
        nombre_angulo = "Codo"

    clave = resultado["clave"]
    textos = [veredicto, (f"{nombre_angulo}: {curva[clave]:.0f} grados", (255, 255, 255))]
    for e in resultado["errores"]:
        if e["grave"]:
            color = (0, 0, 255)
        else:
            color = (0, 200, 255)
        textos.append((quitar_tildes(e["texto"]), color))
    imagen = dibujar(resultado["fotogramas"][clave], resultado["poses"][clave], resultado, textos)
    cv2.imwrite(os.path.join(carpeta, f"{ejercicio}_clave.jpg"), imagen)

    alto = imagen.shape[0]
    ancho = imagen.shape[1]
    temporal = os.path.join(carpeta, "temporal.mp4")
    video = cv2.VideoWriter(temporal, cv2.VideoWriter_fourcc(*"mp4v"), resultado["fps"], (ancho, alto))
    for i in range(len(resultado["fotogramas"])):
        textos = [veredicto, (f"{nombre_angulo}: {curva[i]:.0f} grados", (255, 255, 255))]
        video.write(dibujar(resultado["fotogramas"][i], resultado["poses"][i], resultado, textos))
    video.release()
    ruta_video = os.path.join(carpeta, f"{ejercicio}_anotado.mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-i", temporal,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", ruta_video], check=True)
    os.remove(temporal)

    plt.figure(figsize=(7, 4))
    plt.plot(np.linspace(0, 100, len(curva)), curva, label="Tu repetición")
    plt.plot(np.linspace(0, 100, len(referencia["curva"])), referencia["curva"], "--", label="Referencia")
    plt.xlabel("Progreso de la repetición (%)")
    plt.ylabel(f"Ángulo de {nombre_angulo.lower()} (grados)")
    plt.title(f"{NOMBRES[ejercicio].capitalize()}: parecido con la referencia {parecido:.0f} %")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(carpeta, f"{ejercicio}_curvas.png"))
    plt.close()


def generar_respuesta(resultado, parecido):
    nombre = NOMBRES[resultado["ejercicio"]]
    if resultado["valida"]:
        texto = f"Repetición de {nombre} válida."
    else:
        texto = f"Repetición de {nombre} no válida."
    for e in resultado["errores"]:
        if e["grave"]:
            texto = texto + f" {e['texto'].capitalize()}."
    for e in resultado["errores"]:
        if not e["grave"]:
            texto = texto + f" Para mejorar: {e['texto']}."
    if len(resultado["errores"]) == 0:
        texto = texto + " La técnica es correcta."
    texto = texto + f" Se parece a la técnica de referencia en un {parecido:.0f} por ciento."
    return texto


def analizar_tecnica(ruta_video, orden, carpeta_salida="salida_tecnica"):
    if not os.path.exists(ruta_video):
        return f"No encuentro el vídeo {ruta_video}", None

    ejercicio = ejercicio_de_la_orden(orden)
    if ejercicio is None:
        return "No sé qué ejercicio quieres que analice. Puedo analizar sentadillas, flexiones y dominadas.", None

    ruta_referencia = os.path.join(CARPETA, "referencias", REFERENCIAS[ejercicio])
    if not os.path.exists(ruta_referencia):
        return f"No encuentro el vídeo de referencia {ruta_referencia}", None

    resultado = analizar_clip(ruta_video, ejercicio)
    if resultado is None:
        return "No te veo bien en el vídeo. Grábate de cuerpo entero y con buena luz.", None

    referencia = analizar_clip(ruta_referencia, ejercicio)
    distancia = dtw(resultado["curva"], referencia["curva"])
    parecido = 100 - distancia
    if parecido < 0:
        parecido = 0
    resultado["parecido"] = parecido

    guardar_salidas(resultado, referencia, parecido, carpeta_salida)
    texto = generar_respuesta(resultado, parecido)
    return texto, resultado


def hablar(texto, ruta_mp3):
    from gtts import gTTS
    gTTS(texto, lang="es").save(ruta_mp3)


if __name__ == "__main__":
    video = sys.argv[1]
    orden = sys.argv[2]
    carpeta = "salida_tecnica"
    if len(sys.argv) > 3:
        carpeta = sys.argv[3]
    texto, resultado = analizar_tecnica(video, orden, carpeta)
    print(texto)
    if resultado is not None:
        for nombre in resultado["metricas"]:
            print(f"  {nombre}: {resultado['metricas'][nombre]:.2f}")
