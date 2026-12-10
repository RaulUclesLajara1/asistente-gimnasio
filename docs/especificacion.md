# Especificación del asistente de gimnasio

Asistente para gafas de realidad aumentada pensado para un entrenador personal. El entrenador da una orden por voz, el sistema actúa sobre lo que ven las gafas (imagen o clip de vídeo) y responde con la imagen anotada y con voz.

| Funcionalidad | Responsable | Estado |
|---|---|---|
| 1. Análisis de la técnica de un ejercicio | Unai | Implementada en `tecnica/tecnica.py`, probada con los clips de referencia |
| 2. Detección de máquinas y rutina | Raúl | En desarrollo (`app.py`, `calcular_embeddings.py`) |
| 3. Por definir | | |
| Parte común (voz, elección de funcionalidad, respuesta hablada) | | Pendiente |

## Parte común

Todas las peticiones pasan por el mismo inicio y el mismo final:

1. **Voz a texto** con Whisper (Colab base).
2. **Elección de la funcionalidad** con un clasificador *zero-shot* multilingüe de HuggingFace (por ejemplo `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`). Recibe el texto y unas etiquetas ("analizar la técnica de un ejercicio", "crear una rutina con las máquinas") y devuelve la más probable. Si ninguna supera un umbral, se pide repetir la orden.
3. **Datos de la orden** (ejercicio, grupos musculares) con palabras clave o spaCy, según la funcionalidad.
4. **Funcionalidad concreta.**
5. **Texto a voz** con gTTS o `facebook/mms-tts-spa`.

---

## Funcionalidad 1: análisis de la técnica

**Orden de ejemplo:** "¿Qué tal esta sentadilla?"

**Entrada:** un clip corto con **una sola repetición** de sentadilla, flexión o dominada, más la orden de voz. No se cuentan repeticiones: el sistema dice si esa repetición es válida y qué errores tiene.

**Salida:**
- Imagen del momento clave de la repetición (punto más bajo o más alto) con el esqueleto, el ángulo principal, el veredicto y las articulaciones con error en rojo.
- El clip con el esqueleto y el ángulo dibujados en cada fotograma.
- Gráfica del ángulo principal a lo largo de la repetición, comparado con la referencia.
- Respuesta por voz, por ejemplo: "Repetición de flexión válida. Para mejorar: has bajado la cabeza antes que el pecho. Se parece a la técnica de referencia en un 94 por ciento."

### Ejercicios y vista de la cámara

| Ejercicio | Vista | Ángulo principal | Momento clave |
|---|---|---|---|
| Sentadilla | Perfil | Rodilla (cadera, rodilla, tobillo) | Mínimo: punto más bajo |
| Flexión | Perfil | Codo (hombro, codo, muñeca) | Mínimo: punto más bajo |
| Dominada | Espalda | Codo, media de los dos brazos | Mínimo: punto más alto |

El ejercicio se saca de la orden con palabras clave ("sentadilla", "flexión", "dominada"). Si no aparece ninguno, el asistente responde que no sabe qué ejercicio analizar.

### Cómo funciona

1. **Pose en cada fotograma** con MediaPipe Pose Landmarker (modelo `full`, API de Tasks, igual que en la práctica del bloque 2). Devuelve 33 puntos del cuerpo con su posición y su visibilidad. Si se detecta pose en menos del 60 % de los fotogramas, se responde que no se ve bien a la persona. Solo se analizan los primeros 15 segundos del vídeo, para no llenar la memoria de Colab.
2. **Lado del cuerpo.** De perfil, el lado más alejado de la cámara está tapado y MediaPipe lo estima peor. Se usa el lado con más visibilidad media. En la dominada se usan los dos.
3. **Curva del ángulo principal.** En cada fotograma se calcula el ángulo en una articulación $B$ a partir de los puntos vecinos $A$ y $C$:

$$\theta = \arccos\left(\frac{\vec{u} \cdot \vec{v}}{\lVert \vec{u} \rVert \, \lVert \vec{v} \rVert}\right), \quad \vec{u} = A - B, \quad \vec{v} = C - B$$

   La curva se suaviza con una media móvil de 5 fotogramas porque los puntos de MediaPipe tiemblan.
4. **Momento clave:** el fotograma con el ángulo principal mínimo.
5. **Reglas del ejercicio** (tabla siguiente). Cada regla es **grave** (la repetición no cuenta) o un **aviso** (cuenta, pero se puede mejorar). Es el criterio de los jueces de powerlifting: una sentadilla sin profundidad no cuenta y una con el tronco algo inclinado sí.
6. **Parecido con la referencia** mediante DTW (*Dynamic Time Warping*) entre la curva del ángulo principal del usuario y la del clip de referencia. DTW alinea las dos curvas aunque una repetición sea más lenta que la otra. El resultado es la diferencia media en grados por fotograma, y el parecido se calcula como $100 - \text{diferencia}$ (mínimo 0). No es un porcentaje en sentido estricto: un 94 % significa que de media la curva se separa 6 grados de la referencia. Los ángulos no dependen de la distancia a la cámara ni de la estatura, por eso se pueden comparar personas distintas.
7. **Salidas y respuesta** a partir del veredicto y de los errores.

### Reglas

Las reglas son sencillas a propósito: cada una es una comparación con un umbral, lo justo para que funcionen en la demo. Los umbrales son valores iniciales sacados de los clips de referencia y hay que calibrarlos con vídeos propios. La columna "Referencia" es el valor que da el clip de referencia correcto.

**Sentadilla**

| Regla | Tipo | Cómo se mide | Umbral | Referencia |
|---|---|---|---|---|
| Profundidad | Grave | Ángulo de rodilla en el punto más bajo | ≤ 100° | 72° |
| Empezar y terminar de pie | Grave | Ángulo máximo de rodilla antes y después del punto más bajo | ≥ 155° | 168° y 162° |
| Tronco inclinado | Aviso | En el punto más bajo, ángulo de la recta hombro-cadera respecto a la vertical | ≤ 55° | 46° |
| Talones levantados | Aviso | En ningún fotograma el talón sube respecto a su posición en el primero más de una fracción de la longitud rodilla-tobillo | ≤ 0,08 | 0,02 |

**Flexión**

| Regla | Tipo | Cómo se mide | Umbral | Referencia |
|---|---|---|---|---|
| Profundidad | Grave | Ángulo de codo en el punto más bajo | ≤ 90° | 62° |
| Empezar y terminar con los brazos estirados | Grave | Ángulo máximo de codo antes y después del punto más bajo | ≥ 125° | 130° y 149° |
| Cuerpo recto | Aviso | Ángulo mínimo hombro-cadera-tobillo durante la repetición | ≥ 160° | 175° |
| Cabeza antes que el pecho | Aviso | En el punto más bajo, cuánto queda la nariz por debajo del hombro, dividido por la longitud del tronco | ≤ 0,32 | 0,27 (la flexión mal hecha da 0,36) |

El umbral de extensión de la flexión es bajo (125°) porque MediaPipe da unos 130-150° con el brazo estirado en esta vista.

**Dominada**

| Regla | Tipo | Cómo se mide | Umbral | Referencia |
|---|---|---|---|---|
| Empezar colgado | Grave | Ángulo máximo de codo antes del punto más alto | ≥ 150° | 173° |
| Subir lo suficiente | Grave | En el punto más alto, altura de los hombros por debajo de las muñecas (la barra), dividida por la longitud del antebrazo | ≤ 0,5 | −0,03 (hombros a la altura de la barra) |
| Simetría | Aviso | Diferencia máxima entre el ángulo de los dos codos | ≤ 20° | 12,5° |

Desde la espalda no se ve la barbilla, así que "barbilla por encima de la barra" se sustituye por la altura de los hombros respecto a las muñecas. En la dominada no se comprueba que termine colgado, porque el clip de referencia corta antes de volver abajo.

### Clips de referencia

Repeticiones correctas sacadas de vídeos de YouTube, solo como referencia para la práctica. Están en `tecnica/referencias/`, en H.264 y sin audio. Los vídeos originales están en `ejemplos/referencia/` de la carpeta de la práctica.

| Clip | Origen | Tramo |
|---|---|---|
| `sentadilla_ref.mp4` | https://www.youtube.com/shorts/NHD0vH7XXgw | 6,6 a 9,3 s |
| `flexion_ref.mp4` | https://www.youtube.com/shorts/TvF4RpRzQQw (mitad superior de la imagen) | 0,15 a 2,75 s |
| `dominada_ref.mp4` | https://www.youtube.com/shorts/nO8pU3aujio | 8,5 a 12,4 s |

La mitad inferior del vídeo de la flexión muestra el error de bajar la cabeza antes que el pecho. Una repetición (0,3 a 2,7 s) está guardada como ejemplo de entrada `flexion_mal_cabeza.mp4`.

### Pruebas hechas

| Clip | Resultado |
|---|---|
| Las tres referencias | Válidas, sin errores |
| Flexión mal hecha | Válida con el aviso de la cabeza; 94 % de parecido |
| Sentadilla propia (vídeo de WhatsApp) | Válida, sin errores; 96 % de parecido |
| Sentadilla cortada antes de llegar abajo | No válida por profundidad y por no terminar de pie |
| Dominada cortada antes de llegar arriba | No válida por no subir lo suficiente |
| Orden sin ejercicio | Pide que se diga el ejercicio |
| Vídeo que no existe | Dice que no encuentra el vídeo |

### Limitaciones y pendiente

- Solo hay un ejemplo de error real (la cabeza en la flexión). Hay que grabar clips propios con cada error hecho a propósito para calibrar los umbrales y medir aciertos y fallos.
- No se comprueba la vista de la cámara. Si la sentadilla se graba de frente, las medidas de perfil salen mal.
- El valgo de rodilla (rodillas hacia dentro) necesita vista frontal y no está incluido.
- La comparación es con una sola referencia por ejercicio. Lo ideal serían varias, de personas distintas.
- Las reglas de la sentadilla y la dominada solo se han probado con repeticiones correctas y con clips cortados a medias; los avisos (tronco, talones, cuerpo recto, simetría) no tienen ningún ejemplo de error.
- Falta conectarla con la parte común (Whisper, clasificador y TTS). La función `hablar` ya genera el audio con gTTS.

### Uso

```python
from tecnica import analizar_tecnica, hablar

texto, resultado = analizar_tecnica("mi_flexion.mp4", "¿qué tal esta flexión?", "salida_tecnica")
hablar(texto, "salida_tecnica/respuesta.mp3")
```

En Colab hace falta `pip install mediapipe gtts imageio-ffmpeg`. El modelo de pose se descarga solo la primera vez en `tecnica/modelos/`. Hay que importar `tecnica.py` (no pegar su código en una celda), porque las rutas al modelo y a las referencias se calculan desde la carpeta del fichero.

---

## Funcionalidad 2: detección de máquinas y rutina

**Orden de ejemplo:** "Hazme un entreno de espalda y bíceps con lo que hay aquí".

**Entrada:** una o varias fotos del gimnasio, más la orden de voz.

**Salida prevista:** las fotos con las máquinas útiles recuadradas en verde y numeradas en el orden de la rutina, y la rutina leída por voz. Si falta una máquina, se avisa y se sustituye por un ejercicio con material libre.

### Idea

Se separan dos problemas:
- **Dónde hay una máquina:** un detector de vocabulario abierto recorta las máquinas de la foto.
- **Qué máquina es:** cada recorte se convierte en un embedding y se compara con un banco de fotos de referencia etiquetadas.

Así se resuelve que máquinas parecidas (jalón, remo sentado) se confundan con un detector de texto, y añadir una máquina nueva solo exige añadir fotos al banco, sin reentrenar.

### Lo implementado hasta ahora (Raúl)

- **Detector:** Grounding DINO (`IDEA-Research/grounding-dino-tiny`) con el texto `"gym machine. weight machine. exercise equipment."`, umbral de caja 0,35 y de texto 0,25. Descarta recortes de menos de 20 píxeles de lado.
- **Embeddings:** codificador de imagen de CLIP (`openai/clip-vit-base-patch32`), normalizados.
- **Banco de referencia:** `embeddings.pt`, calculado con `calcular_embeddings.py` a partir de tres fotos de una máquina de remo (`remo_dorian*.jpeg`), es decir, una sola clase ("Espalda").
- **Dataset de máquinas:** `dataset/<grupo>/maquina_<grupo>_NN.jpg`, con una carpeta por grupo muscular, que es la etiqueta de cada foto. Ahora hay `pecho/` (15 fotos) y `pierna/` (25 fotos). Para añadir un grupo se crea otra carpeta con el mismo formato.
- **Comparación:** similitud del coseno con todas las referencias. Si la máxima es ≥ 0,6, el recorte se recuadra en verde como "Espalda"; si no, en rojo como "Otro".
- **Prueba:** `sala.png` da como resultado `resultado.jpg`.

### Lo que falta respecto al plan

- Banco con varias clases de máquina (jalón, remo, prensa, poleas, mancuernas, barra, banco) y clasificación por k-NN con voto de las $k$ referencias más parecidas.
- Diccionario de material útil por grupo muscular y montaje de la rutina con series y repeticiones, sustituyendo lo que falte.
- Numerar las máquinas en el orden de la rutina y generar la respuesta hablada.
- Validación: acierto del clasificador por clase y comprobar con fotos reales que la rutina solo usa máquinas que hay.

En `pruebas/deteccion_maquinas/` (fuera del repo) hay pruebas anteriores con YOLO-World como detector y con DINOv2 y CLIP para el k-NN, sobre fotos de Wikimedia Commons con licencia libre.

---

## Funcionalidad 3

Por definir.
