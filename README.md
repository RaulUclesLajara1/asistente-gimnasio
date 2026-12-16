# Especificación del asistente de gimnasio

Asistente para gafas de realidad aumentada pensado para un entrenador personal. El usuario hace una pregunta por voz, el asistente analiza lo que ven las gafas (una foto o un vídeo corto) y responde con la imagen anotada y con voz.

| Funcionalidad | Qué hace | Modelo principal |
|---|---|---|
| 1. Grupo muscular de una máquina | Dice para qué grupo muscular es la máquina de la foto | Grounding DINO + CLIP |
| 2. Análisis de la técnica | Dice si una repetición de un ejercicio está bien hecha | MediaPipe Pose Landmarker |
| 3. Etiquetas nutricionales | Lee un dato de la tabla nutricional de un producto | RapidOCR (PaddleOCR) |

## Parte común: voz

Las tres funcionalidades comparten la entrada y la salida por voz:

- **Voz a texto:** Whisper (`openai/whisper-small`) pasa la pregunta del usuario a texto.
- **Texto a voz:** MMS-TTS de Meta (`facebook/mms-tts-spa`) convierte la respuesta en audio, con la función `texto_a_voz` del cuaderno.

De la pregunta transcrita se sacan los datos que necesita cada funcionalidad (el ejercicio, el grupo muscular o el nutriente) buscando palabras clave.

## Funcionalidad 1: grupo muscular de una máquina

**Ejemplo:** "¿Esta máquina es para pecho?" con una foto de una máquina.

**Qué hace:** dice si la máquina de la foto sirve para espalda, pecho o pierna.

**Modelos:**
- **Grounding DINO** (`IDEA-Research/grounding-dino-tiny`): detector de objetos que busca lo que se le describe con texto. Se le pide "gym machine" y devuelve dónde está la máquina.
- **CLIP** (`openai/clip-vit-base-patch32`): convierte el recorte de la máquina en un vector (embedding) que resume cómo es.

**Cómo funciona:**
1. Grounding DINO encuentra la máquina y se recorta.
2. CLIP calcula el embedding del recorte.
3. Ese embedding se compara con los de unas fotos de referencia de cada grupo muscular. Las 5 más parecidas votan (k-NN) y gana el grupo con más votos.

**Salida:** la foto con la máquina recuadrada y el grupo muscular, y la respuesta por voz.

**Uso:**

```python
from maquinas import clasificar_maquina

grupo, imagen = clasificar_maquina("press.jpeg", "salida/press.jpg")
```

Fotos de referencia en `maquinas/referencias/`, sus embeddings en `maquinas/embeddings/` (se calculan con `calcular_embeddings.py`) y ejemplos en `maquinas/ejemplos/`.

## Funcionalidad 2: análisis de la técnica

**Ejemplo:** "¿Qué tal esta sentadilla?" con un vídeo de una repetición.

**Qué hace:** analiza un vídeo corto con una sola repetición de sentadilla, flexión o dominada. Responde si la repetición es válida, qué errores tiene y cuánto se parece a una repetición de referencia bien hecha.

**Modelo:** MediaPipe Pose Landmarker. Detecta 33 puntos del cuerpo (hombros, codos, caderas, rodillas...) en cada fotograma del vídeo.

**Cómo funciona:**
1. Con los puntos del cuerpo se calcula en cada fotograma el ángulo de la articulación principal, que es la rodilla en la sentadilla y el codo en la flexión y la dominada.
2. Unas reglas sencillas con umbrales detectan los errores. Por ejemplo, en la sentadilla el ángulo de la rodilla tiene que llegar a 90 grados o menos en el punto más bajo. Los errores graves hacen que la repetición no sea válida y los leves se dan como consejo.
3. La curva del ángulo se compara con la de un vídeo de referencia para dar un porcentaje de parecido.

**Salida:** la imagen del momento clave con el esqueleto dibujado (las articulaciones con error en rojo), el vídeo anotado, una gráfica que compara las dos curvas y la respuesta por voz.

**Uso:**

```python
from tecnica import analizar_tecnica

texto, resultado = analizar_tecnica("sentadilla.mp4", "¿qué tal esta sentadilla?", "salida_tecnica")
```

Ejemplos en `tecnica/ejemplos/` y vídeos de referencia en `tecnica/referencias/`.

## Funcionalidad 3: etiquetas nutricionales

**Ejemplo:** "¿Cuántas proteínas tiene esto?" con una foto de la tabla nutricional.

**Qué hace:** lee en la etiqueta el dato que se pregunta, que puede ser calorías, grasas, grasas saturadas, hidratos, azúcares, fibra, proteínas o sal.

**Modelo:** RapidOCR, una versión ligera de PaddleOCR (reconocimiento de texto en imágenes). Encuentra cada trozo de texto de la foto y lo lee. Se eligió frente a EasyOCR porque en las pruebas leía bien muchos más valores.

**Cómo funciona:**
1. De la pregunta se saca el nutriente con palabras clave.
2. RapidOCR lee todo el texto de la etiqueta.
3. Se busca el rótulo del nutriente (por ejemplo, "Proteínas") y se coge el número que tiene a su derecha. Para las calorías se coge el número que va delante de "kcal".
4. Se limpia el número, porque el OCR a veces lee la "g" de los gramos como un "9". Si no queda un número válido, el asistente pide acercar la cámara.

**Salida:** la foto con el rótulo y el valor recuadrados en rojo, y la respuesta por voz, por ejemplo "Tiene 23 gramos de proteínas por cada 100 gramos".

**Uso:**

```python
from etiquetas import crear_lector, leer_etiqueta

lector = crear_lector()
texto, imagen = leer_etiqueta("pollo.png", "¿Cuántas proteínas tiene?", "salida/pollo.jpg", lector)
```

Ejemplos en `etiquetas/ejemplos/`. En Colab hace falta `pip install rapidocr_onnxruntime`.
