import os
import re
import sys
import unicodedata

import cv2
from rapidocr_onnxruntime import RapidOCR

CARPETA = os.path.dirname(os.path.abspath(__file__))

NOMBRES_NUTRIENTES = {
    "calorias": "calorías",
    "saturadas": "grasas saturadas",
    "grasas": "grasas",
    "azucares": "azúcares",
    "hidratos": "hidratos de carbono",
    "fibra": "fibra",
    "proteinas": "proteínas",
    "sal": "sal",
}

PALABRAS = {
    "calorias": "calori",
    "saturadas": "satura",
    "grasas": "grasa",
    "azucares": "azuc",
    "hidratos": "hidrat",
    "fibra": "fibra",
    "proteinas": "prote",
    "sal": "sal",
}


def quitar_tildes(texto):
    texto = unicodedata.normalize("NFD", texto)
    return "".join(c for c in texto if unicodedata.category(c) != "Mn")


def nutriente_de_la_orden(orden):
    for nutriente in PALABRAS:
        if menciona(orden, nutriente):
            return nutriente
    return None


def menciona(texto, nutriente):
    texto = quitar_tildes(texto.lower())
    return PALABRAS[nutriente] in texto


def crear_lector():
    return RapidOCR()


def leer_texto(imagen, lector):
    escala = max(1, round(1200 / imagen.shape[1]))
    grande = cv2.resize(imagen, None, fx=escala, fy=escala, interpolation=cv2.INTER_CUBIC)
    cajas = []
    resultado, _ = lector(grande)
    if resultado is None:
        return []
    for puntos, texto, confianza in resultado:
        xs = [p[0] / escala for p in puntos]
        ys = [p[1] / escala for p in puntos]
        cajas.append({"texto": texto, "x1": min(xs), "x2": max(xs), "y1": min(ys), "y2": max(ys)})
    cajas.sort(key=lambda c: (c["y1"], c["x1"]))
    return cajas


def es_numero(texto):
    try:
        float(texto.replace(",", "."))
        return True
    except ValueError:
        return False


def limpiar_valor(texto):
    valor = texto.replace(" ", "").replace(".", ",")
    if valor.endswith("g") or valor.endswith("9"):
        valor = valor[:-1]
    if es_numero(valor):
        return valor
    return None


def buscar_calorias(cajas):
    for caja in cajas:
        texto = caja["texto"].lower()
        if "kcal" in texto:
            valor = texto.split("kcal")[0].split("/")[-1].strip()
            if es_numero(valor):
                return valor, [caja]
    return None, []


def buscar_nutriente(cajas, nutriente):
    for rotulo in cajas:
        if not menciona(rotulo["texto"], nutriente):
            continue
        centro = (rotulo["y1"] + rotulo["y2"]) / 2
        alto = rotulo["y2"] - rotulo["y1"]
        fila = []
        for caja in cajas:
            centro_caja = (caja["y1"] + caja["y2"]) / 2
            if caja["x1"] > rotulo["x2"] and abs(centro_caja - centro) < alto * 0.7:
                fila.append(caja)
        if len(fila) == 0:
            continue
        fila.sort(key=lambda c: c["x1"])
        valor = limpiar_valor(fila[0]["texto"])
        if valor is not None:
            return valor, [rotulo, fila[0]]
    return None, []


def dibujar_etiqueta(imagen, cajas, texto):
    salida = imagen.copy()
    grosor = max(2, imagen.shape[1] // 300)
    for caja in cajas:
        cv2.rectangle(salida, (int(caja["x1"]) - 3, int(caja["y1"]) - 3), (int(caja["x2"]) + 3, int(caja["y2"]) + 3), (0, 0, 255), grosor)
    escala = imagen.shape[1] / 900
    (ancho, alto), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor)
    cv2.rectangle(salida, (0, 0), (ancho + 20, alto + 20), (0, 0, 0), -1)
    cv2.putText(salida, texto, (10, alto + 10), cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 255), grosor)
    return salida


def leer_etiqueta(ruta_imagen, orden, ruta_salida, lector=None):
    nutriente = nutriente_de_la_orden(orden)
    if nutriente is None:
        return "No he entendido qué dato de la etiqueta quieres saber.", None
    if lector is None:
        lector = crear_lector()

    imagen = cv2.imread(ruta_imagen)
    cajas = leer_texto(imagen, lector)

    if nutriente == "calorias":
        valor, usadas = buscar_calorias(cajas)
    else:
        valor, usadas = buscar_nutriente(cajas, nutriente)

    if valor is None:
        return f"No he podido leer bien el dato de {NOMBRES_NUTRIENTES[nutriente]}. Acerca más la cámara a la etiqueta.", None

    if nutriente == "calorias":
        texto = f"Tiene {valor} kilocalorías por cada 100 gramos."
        resumen = f"{valor} kcal / 100 g"
    else:
        texto = f"Tiene {valor} gramos de {NOMBRES_NUTRIENTES[nutriente]} por cada 100 gramos."
        resumen = f"{NOMBRES_NUTRIENTES[nutriente]}: {valor} g / 100 g"

    salida = dibujar_etiqueta(imagen, usadas, quitar_tildes(resumen))
    carpeta = os.path.dirname(ruta_salida)
    if carpeta != "":
        os.makedirs(carpeta, exist_ok=True)
    cv2.imwrite(ruta_salida, salida)
    return texto, salida


EJEMPLOS = [
    ("pollo.png", "¿Cuántas proteínas tiene esto?", "pollo_proteinas"),
    ("pollo.png", "¿Cuántas calorías tiene?", "pollo_calorias"),
    ("pollo.png", "¿Cuánta sal lleva?", "pollo_sal"),
    ("pollo.png", "¿Cuánto azúcar tiene?", "pollo_azucares"),
    ("hamburguesa.png", "¿Cuántas proteínas tiene la hamburguesa?", "hamburguesa_proteinas"),
    ("hamburguesa.png", "¿Cuántas grasas tiene la hamburguesa?", "hamburguesa_grasas"),
    ("postre_cafe.png", "¿Cuántas calorías tiene el postre?", "postre_cafe_calorias"),
    ("postre_cafe.png", "¿Cuánto azúcar tiene el postre?", "postre_cafe_azucares"),
    ("pasta.png", "¿Cuántas proteínas tiene la pasta?", "pasta_proteinas"),
    ("pasta.png", "¿Cuántos hidratos tiene la pasta?", "pasta_hidratos"),
    ("cafe.png", "¿Cuánta proteína tiene el café?", "cafe_proteinas"),
    ("cafe.png", "¿Cuánta fibra tiene el café?", "cafe_fibra"),
]


if __name__ == "__main__":
    if len(sys.argv) > 2:
        nombre = os.path.splitext(os.path.basename(sys.argv[1]))[0]
        texto, _ = leer_etiqueta(sys.argv[1], sys.argv[2], os.path.join(CARPETA, "ejemplos", "salida", nombre + ".jpg"))
        print(texto)
    else:
        lector = crear_lector()
        for imagen, orden, nombre in EJEMPLOS:
            ruta_imagen = os.path.join(CARPETA, "ejemplos", "entrada", imagen)
            ruta_salida = os.path.join(CARPETA, "ejemplos", "salida", nombre + ".jpg")
            texto, _ = leer_etiqueta(ruta_imagen, orden, ruta_salida, lector)
            print(f"{nombre}: {orden} -> {texto}")
