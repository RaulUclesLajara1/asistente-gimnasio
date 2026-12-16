# Especificación del asistente de gimnasio

Asistente para gafas de realidad aumentada pensado para un entrenador personal. El entrenador da una orden por voz, el sistema actúa sobre lo que ven las gafas (imagen o clip de vídeo) y responde con la imagen anotada y con voz.

| Funcionalidad | Responsable | Estado |
|---|---|---|
| 1. Análisis de la técnica de un ejercicio | Unai | Implementada en `tecnica/tecnica.py`, probada con los clips de `tecnica/ejemplos/entrada/` |
| 2. Grupo muscular de una máquina | Raúl | Implementada en `maquinas/maquinas.py` (`clasificar_maquina`), probada con las fotos de `maquinas/ejemplos/entrada/` |
| 3. Lectura de etiquetas nutricionales | Unai | Implementada en `etiquetas/etiquetas.py` (`leer_etiqueta`), probada con las fotos de `etiquetas/ejemplos/entrada/` |
| Parte común (voz, elección de funcionalidad, respuesta hablada) | | Pendiente |

## Parte común

Todas las peticiones pasan por el mismo inicio y el mismo final:

1. **Voz a texto** con Whisper (Colab base).
2. **Elección de la funcionalidad** con un clasificador *zero-shot* multilingüe de HuggingFace (por ejemplo `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`). Recibe el texto y unas etiquetas ("analizar la técnica de un ejercicio", "decir para qué grupo muscular es una máquina", "leer un dato de una etiqueta nutricional") y devuelve la más probable. Si ninguna supera un umbral, se pide repetir la orden.
3. **Datos de la orden** (ejercicio, grupos musculares) con palabras clave o spaCy, según la funcionalidad.
4. **Funcionalidad concreta.**
5. **Texto a voz** con MMS-TTS (`facebook/mms-tts-spa`), con la función `texto_a_voz` del cuaderno.

---

## Funcionalidad 1: análisis de la técnica

**Orden de ejemplo:** "¿Qué tal esta sentadilla?"

**Entrada:** un clip corto con **una sola repetición** de sentadilla, flexión o dominada, más la orden de voz. No se cuentan repeticiones: el sistema dice si esa repetición es válida y qué errores tiene.

**Salida:**
- Imagen del momento clave de la repetición (punto más bajo o más alto) con el esqueleto, el ángulo principal, el veredicto y las articulaciones con error en rojo.
- El clip con el esqueleto y el ángulo dibujados en cada fotograma.
- Gráfica del ángulo principal a lo largo de la repetición, comparado con la referencia.
- Respuesta por voz, por ejemplo: "Repetición de flexión válida. Para mejorar: has bajado la cabeza antes que el pecho. Se parece a la técnica de referencia en un 84 por ciento."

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
6. **Parecido con la referencia.** Las dos curvas (la del usuario y la del clip de referencia) casi nunca tienen el mismo número de fotogramas, así que se estiran a 100 puntos cada una con interpolación lineal (`np.interp`), de forma que el punto 50 es la mitad de la repetición en las dos. Después se calcula la diferencia media en grados entre las dos curvas, punto a punto, y el parecido es $100 - \text{diferencia}$ (mínimo 0). No es un porcentaje en sentido estricto: un 84 % significa que de media la curva se separa 16 grados de la referencia. Estirar las curvas compensa que una repetición sea más lenta que otra en conjunto, pero no que cambie de ritmo dentro de la repetición (por ejemplo, bajar despacio y subir rápido). El parecido es solo informativo: el veredicto lo deciden las reglas. Los ángulos no dependen de la distancia a la cámara ni de la estatura, por eso se pueden comparar personas distintas.
7. **Salidas y respuesta** a partir del veredicto y de los errores.

### Reglas

Las reglas son sencillas a propósito: cada una es una comparación con un umbral, lo justo para que funcionen en la demo. Los umbrales son valores iniciales sacados de los clips de referencia y hay que calibrarlos con vídeos propios. La columna "Referencia" es el valor que da el clip de referencia correcto.

**Sentadilla**

| Regla | Tipo | Cómo se mide | Umbral | Referencia |
|---|---|---|---|---|
| Profundidad | Grave | Ángulo de rodilla en el punto más bajo | ≤ 90° | 72° |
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

Repeticiones correctas sacadas de vídeos de YouTube, solo como referencia para la práctica. Están en `tecnica/referencias/`, en H.264 y sin audio. Los vídeos originales están en `tecnica/referencias/originales/`, que no se sube al repo.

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
| Flexión mal hecha | Válida con el aviso de la cabeza; 84 % de parecido |
| Sentadilla propia (vídeo de WhatsApp) | Válida, sin errores (96 % de parecido medido con la versión anterior, con DTW) |
| Sentadilla cortada antes de llegar abajo | No válida por profundidad y por no terminar de pie |
| Dominada cortada antes de llegar arriba | No válida por no subir lo suficiente |
| Orden sin ejercicio | Pide que se diga el ejercicio |
| Vídeo que no existe | Dice que no encuentra el vídeo |

### Limitaciones y pendiente

- Solo hay un ejemplo de error real (la cabeza en la flexión). Hay que grabar clips propios con cada error hecho a propósito para calibrar los umbrales y medir aciertos y fallos.
- Las reglas que miran toda la repetición (talones, cuerpo recto y simetría) suponen que el clip empieza al ir a bajar; si incluye la colocación, pueden dar falsos avisos. Se podría acotar la repetición entre los puntos más estirados de la curva antes y después del mínimo.
- No se comprueba la vista de la cámara. Si la sentadilla se graba de frente, las medidas de perfil salen mal.
- El valgo de rodilla (rodillas hacia dentro) necesita vista frontal y no está incluido.
- La comparación es con una sola referencia por ejercicio. Lo ideal serían varias, de personas distintas.
- Las reglas de la sentadilla y la dominada solo se han probado con repeticiones correctas y con clips cortados a medias; los avisos (tronco, talones, cuerpo recto, simetría) no tienen ningún ejemplo de error.
- Falta conectarla con la parte común (Whisper y clasificador). La voz se genera en el cuaderno con `texto_a_voz` (MMS-TTS).

### Uso

```python
from tecnica import analizar_tecnica

texto, resultado = analizar_tecnica("mi_flexion.mp4", "¿qué tal esta flexión?", "salida_tecnica")
```

En Colab hace falta `pip install mediapipe imageio-ffmpeg`. El modelo de pose se descarga solo la primera vez en `tecnica/modelos/`. Hay que importar `tecnica.py` (no pegar su código en una celda), porque las rutas al modelo y a las referencias se calculan desde la carpeta del fichero.

---

## Funcionalidad 2: grupo muscular de una máquina

**Orden de ejemplo:** "¿Para qué es esta máquina?"

**Entrada:** una foto con una máquina de gimnasio, más la orden de voz.

**Salida:** la foto con la máquina recuadrada en verde y el grupo muscular con los votos (por ejemplo, "Pecho (4/5)"), y la respuesta por voz. Si no se detecta ninguna máquina, se avisa.

### Cambio de planteamiento

La primera versión buscaba en una foto de la sala todas las máquinas del grupo muscular que pedía el usuario y las recuadraba, con la idea de montar después una rutina. Como no daba buenos resultados, se cambió a una tarea más acotada: dada una foto de una máquina, decir para qué grupo muscular es. La rutina queda descartada.

### Cómo funciona

Se separan dos problemas:
- **Dónde está la máquina:** Grounding DINO (`IDEA-Research/grounding-dino-tiny`), un detector de vocabulario abierto, con el texto `"gym machine. weight machine. exercise equipment. gym."`, umbral de caja 0,2 y de texto 0,25. Se queda solo con la caja de mayor puntuación.
- **Para qué grupo es:** el recorte se pasa por el codificador de imagen de CLIP (`openai/clip-vit-base-patch32`) y su embedding normalizado se compara por similitud del coseno con todas las fotos del banco de referencia. Se clasifica con **k-NN** ($k = 5$): cada una de las 5 fotos más parecidas vota por su grupo, gana el grupo con más votos y, si hay empate, el que suma más similitud.

Con k-NN no hace falta fijar un umbral de similitud, y añadir un grupo nuevo solo exige añadir fotos al banco, sin reentrenar.

### Banco de referencia

- **Fotos:** `maquinas/referencias/<grupo>/`, una carpeta por grupo muscular, que es la etiqueta de cada foto: `espalda/` (16), `pecho/` (15) y `pierna/` (25).
- **Embeddings:** `maquinas/embeddings/<grupo>.pt`, uno por grupo, calculados con `calcular_embedding(carpeta)` de `maquinas/calcular_embeddings.py`.

### Pruebas

En `maquinas/ejemplos/entrada/` hay fotos de prueba (press, peck deck, prensa y remo) y dos audios con preguntas. El resultado anotado de cada foto se guarda en `maquinas/ejemplos/salida/`.

### Pendiente

- Medir el acierto por grupo con fotos que no estén en el banco.
- Respuesta hablada y conexión con la parte común.

### Uso

```python
from app import clasificar_maquina

grupo, imagen = clasificar_maquina("foto.jpg", "maquinas/ejemplos/salida/foto.jpg")
```

Ahora `maquinas.py` ejecuta una prueba al importarse (la llamada final con `press.jpeg`); para usarlo como módulo hay que meter esa llamada bajo `if __name__ == "__main__":`.

---

## Funcionalidad 3: lectura de etiquetas nutricionales

**Orden de ejemplo:** "¿Cuántas proteínas tiene esto?"

**Entrada:** una foto de la tabla de información nutricional de un producto, más la orden de voz.

**Salida:** la foto con el rótulo y el valor leídos recuadrados en rojo y un resumen arriba (por ejemplo, "proteinas: 23 g / 100 g"), y la respuesta por voz: "Tiene 23 gramos de proteínas por cada 100 gramos". Si el valor no se puede leer, se pide acercar la cámara a la etiqueta.

### Cómo funciona

1. **Nutriente de la orden.** Se busca en el texto una palabra clave por nutriente (diccionario `PALABRAS`): calorías, grasas saturadas, grasas, azúcares, hidratos, fibra, proteínas y sal. Son trozos de palabra ("prote", "hidrat", "azuc") para que una misma clave sirva para singular y plural y para "carbohidratos". El orden importa: "saturadas" se comprueba antes que "grasas".
2. **Lectura del texto.** La foto se amplía hasta unos 1200 px de ancho y se pasa por RapidOCR (`rapidocr_onnxruntime`), que usa los modelos de detección y reconocimiento de texto de PaddleOCR en formato ONNX. Devuelve cada trozo de texto con su caja.
3. **Búsqueda del valor.**
   - Calorías: el trozo que contiene "kcal"; el número es lo que queda delante de "kcal" y detrás de la última "/" (en "634 kJ / 151 kcal" queda 151).
   - Resto de nutrientes: se busca el rótulo (el trozo que contiene la clave, por ejemplo "Proteínas") y se toma el primer trozo a su derecha en la misma fila.
4. **Limpieza.** Se quitan los espacios, el punto pasa a coma y se quita la "g" final. El OCR lee a menudo la "g" como un "9" ("12 g" sale "129"), así que también se quita un "9" final. Si lo que queda no es un número, el valor se da por no leído.
5. **Respuesta.** Se recuadran en la foto el rótulo y el valor y se genera la frase de respuesta, que pasa a voz con `texto_a_voz` (MMS-TTS).

### Elección del OCR

Se probaron dos OCR con 12 etiquetas reales, comparando cada valor leído con el real (85 valores en total):

| OCR | Bien | Sin leer | Mal |
|---|---|---|---|
| EasyOCR | 44 | 9 | 32 |
| RapidOCR | 69 | 11 | 5 |

EasyOCR pierde la coma decimal y confunde la "g" con "9" o "0" con mucha más frecuencia. RapidOCR pesa unos 15 MB, funciona en CPU y tarda alrededor de 1,5 s por etiqueta.

También se probó a leer las pantallas de las cintas de correr, pero los dígitos de segmentos y de puntos LED no se leen con ninguno de los dos, por lo que se descartó.

### Pruebas

En `etiquetas/ejemplos/entrada/` hay cinco etiquetas (pollo, hamburguesa, postre de café, pasta y café) y en `EJEMPLOS` doce órdenes sobre ellas. Once devuelven el valor correcto y una (los azúcares del pollo, que el OCR no lee) da el aviso de que no se ha podido leer. Las salidas anotadas están en `etiquetas/ejemplos/salida/`.

### Limitaciones

- Si los valores no están a la altura de su rótulo (por ejemplo, rótulos de dos líneas en dos idiomas con el valor en la segunda), se puede tomar el valor de la fila de al lado.
- En etiquetas con una columna "por porción", las calorías pueden salir de esa columna si aparece antes que la de 100 g.
- Un valor mal leído pero con forma de número (por ejemplo, 76 en vez de 1,6) no se detecta como error.
- La palabra "sal" también aparece en "salsa" o "salmón"; solo afecta a órdenes que no nombran otro nutriente.

### Uso

```python
from etiquetas import crear_lector, leer_etiqueta

lector = crear_lector()
texto, imagen = leer_etiqueta("etiqueta.png", "¿Cuántas proteínas tiene?", "salida/etiqueta.jpg", lector)
```

En Colab hace falta `pip install rapidocr_onnxruntime`. El lector se crea una vez y se pasa a cada llamada. Ejecutar `python etiquetas.py` sin argumentos regenera todos los ejemplos.
