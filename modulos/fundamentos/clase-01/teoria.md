# Clase 01. Introducción a la inteligencia artificial y al aprendizaje automático

**IRBIS ML · Módulo I · Unidad 1 · Edición universitaria extendida**

**Tiempo sugerido:** 9 horas (4 de teoría, 3 de laboratorio y 2 de ejercicios). No necesitas experiencia previa en programación: los bloques de Python anticipan la Clase 02. Como estudiante de física, sí utilizaremos derivadas elementales, vectores y sumatorias, explicando cada operación.

## 0. Itinerario de aprendizaje y bibliografía

Esta clase responde a una pregunta central: ¿cómo pasamos de observar fenómenos físicos a construir un programa que pueda realizar predicciones a partir de observaciones? No vamos a comenzar por redes neuronales complicadas. Primero necesitamos comprender qué significa un modelo, cómo se ajusta y por qué su rendimiento debe comprobarse con datos independientes.

| Bloque | Meta | Lectura orientativa |
|---|---|---|
| I. Conceptos | Distinguir IA, ML, DL y aprendizaje | Bhatia, §§1.1–1.6 y 1.9; Prince, introducción |
| II. Formulación | Definir datos, modelos, parámetros y pérdidas | Deisenroth et al., cap. 1; Rauf, §§1.1–1.2 |
| III. Paradigmas | Comprender regresión, clasificación, aprendizaje no supervisado y por refuerzo | Bhatia, §§1.6–1.8; Prince, §§1.1–1.3 |
| IV. Validación | Diferenciar aprendizaje de memorización | Deisenroth et al., §1.1; Prince, §1.4 |
| V. Aplicaciones | Deducir estimadores, programar y comprobar resultados | Desarrollo didáctico IRBIS ML |

Las lecturas pertenecen a los PDF de la biblioteca del proyecto; los ejemplos físicos, ecuaciones desarrolladas, conjuntos sintéticos y experimentos computacionales de esta clase son elaboración docente. Consulta [Referencias](referencias.md) para localizar las páginas. Al finalizar deberás poder formular una tarea de aprendizaje, resolver un ajuste escalar por mínimos cuadrados, implementar una función de pérdida y explicar los límites de una predicción.

## 1. Motivación: del fenómeno físico al problema de aprendizaje

Imagina un experimento de caída libre. Desde una altura suficiente soltamos una esfera y medimos el desplazamiento mediante una cámara. Despreciamos el rozamiento, suponemos gravedad constante y tomamos hacia abajo el sentido positivo. Según la segunda ley de Newton, la aceleración es constante:

$$\frac{d^2y}{dt^2}=g.$$

Integramos respecto a $t$:

$$v(t)=v_0+gt.$$

Integramos de nuevo:

$$y(t)=y_0+v_0t+\frac12gt^2.$$

Si elegimos el origen en la posición inicial y soltamos la esfera desde el reposo, $y_0=v_0=0$. En consecuencia,

$$\boxed{y(t)=\frac12gt^2.}$$

Esta ley relaciona una variable independiente (tiempo), una dependiente (posición) y un parámetro físico (gravedad). El signo positivo de $g$ depende de la convención del eje; no estamos diciendo que la gravedad sea positiva respecto a cualquier eje. La ecuación es válida durante el vuelo, no después del impacto.

Supongamos las siguientes observaciones simuladas, redondeadas y con pequeñas perturbaciones:

| Tiempo $t$ (s) | Desplazamiento observado $y$ (m) | Predicción con $g=9.81$ m/s² (m) |
|---:|---:|---:|
| 0 | 0.00 | 0.0000 |
| 0.2 | 0.20 | 0.1962 |
| 0.4 | 0.78 | 0.7848 |
| 0.6 | 1.77 | 1.7658 |
| 0.8 | 3.14 | 3.1392 |

Observa que el modelo ideal no coincide exactamente con la medición. Esto puede ocurrir por incertidumbre instrumental, redondeo, ruido, condiciones iniciales imprecisas o limitaciones físicas del modelo. No tenemos un experimento real: la tabla es sintética y sirve para practicar.

Se distinguen tres problemas:

- **Directo:** conocida la ley y sus parámetros, calcular la respuesta física. Con $g=9.81$ m/s² y $t=0.6$ s, predecimos $y=1.7658$ m.
- **Inverso:** conocida la forma de la ley, estimar sus parámetros a partir de observaciones. Si $g$ es desconocida, las parejas $(t_i,y_i)$ aportan información sobre ella.
- **Descubrimiento de modelos:** desconocida la relación funcional, buscar una representación adecuada de los datos. No basta con obtener un ajuste exacto: diferentes funciones pueden pasar por los mismos puntos y discrepar fuera de ellos.

Los tres problemas se relacionan, pero no son equivalentes. El ajuste de un parámetro dentro de una ley conocida se practica desde mucho antes del ML moderno. Es también un excelente modelo de aprendizaje supervisado elemental: tenemos ejemplos entrada–salida y ajustamos un parámetro minimizando una discrepancia. De aquí partiremos hacia redes con muchos parámetros.

**Reflexión:** si un algoritmo obtiene $g\approx9.8$ usando la familia $y=gt^2/2$, ¿ha descubierto la ley de caída libre? No. La dependencia cuadrática fue incorporada por nosotros; el algoritmo estimó una constante. Para hablar de descubrimiento se requeriría comparar hipótesis alternativas, examinar condiciones de validez y probar predicciones nuevas.

## 2. Inteligencia artificial, aprendizaje automático y aprendizaje profundo

Bhatia (§1.9) distingue varias disciplinas que frecuentemente se confunden. Prince (cap. 1) sitúa el ML dentro de la IA y los modelos neuronales profundos dentro del ML. Usaremos esas distinciones, sin pretender que exista una frontera universal e inmutable entre campos de investigación.

### 2.1. Inteligencia artificial (IA)

La IA estudia métodos computacionales que realizan tareas asociadas con capacidades cognitivas: percepción, planificación, razonamiento, búsqueda, generación y decisión. Un sistema de IA no necesita aprender necesariamente de datos. Por ejemplo, un programa que busca una ruta óptima en un grafo mediante reglas explícitas puede formar parte de la IA clásica sin ajustar parámetros a partir de ejemplos.

En un laboratorio, un controlador que activa un calentador cuando la temperatura cae por debajo de un umbral ejecuta una regla diseñada por una persona. Puede automatizar la decisión, pero esa automatización, por sí sola, no constituye aprendizaje. Si ajusta un modelo de transferencia térmica a datos históricos para decidir cómo controlar el calentador, aparece un componente de ML.

### 2.2. Machine Learning (ML)

El aprendizaje automático desarrolla procedimientos que extraen regularidades de datos o experiencia para mejorar un desempeño medible. En lugar de especificar todas las asociaciones entrada–salida una por una, elegimos una familia de modelos, una medida de desempeño y un procedimiento de ajuste. El programa sigue estando escrito explícitamente; lo que se aprende son parámetros o estructuras que no especificamos directamente.

Por ejemplo, en el ajuste $F=ma$, conocer la masa permite predecir la fuerza. Si la masa es desconocida, el algoritmo obtiene una estimación usando pares de aceleración y fuerza. Un clasificador de materiales, por su parte, puede aprender fronteras entre clases a partir de conductividad, densidad y otras variables.

### 2.3. Deep Learning (DL)

El aprendizaje profundo utiliza redes neuronales con varias capas de transformaciones. Una descripción abstracta de una red es la composición

$$f_\theta(\mathbf x)=f_L\circ f_{L-1}\circ\cdots\circ f_1(\mathbf x),$$

con estados intermedios $\mathbf h^{(0)}=\mathbf x$ y

$$\mathbf h^{(l)}=\sigma_l(W_l\mathbf h^{(l-1)}+\mathbf b_l).$$

Aquí $W_l$ representa una matriz de pesos, $\mathbf b_l$ un vector de sesgos y $\sigma_l$ una transformación, habitualmente no lineal. $\theta$ agrupa todos los parámetros entrenables. Por ahora solo necesitas reconocer que cada capa transforma una representación y la entrega a la siguiente. Estudiaremos matrices en la Unidad 3, derivadas en la Unidad 4 y redes en el Módulo III.

**Ejemplo numérico resuelto:** una neurona recibe $\mathbf x=(2,-1)$, pesos $\mathbf w=(3,4)$ y sesgo $b=1$. Su entrada afín vale $z=3(2)+4(-1)+1=3$. Si utiliza ReLU, $\sigma(z)=\max(0,z)$, la salida es 3. Con $\mathbf x=(0,-1)$, $z=-3$ y la salida es 0. Esta operación es una evaluación del modelo, no entrenamiento. Entrenar consistiría en encontrar pesos y sesgos útiles para una tarea.

### 2.4. Mapa de disciplinas

```mermaid
graph TD
    A[Inteligencia artificial] --> B[IA basada en reglas y búsqueda]
    A --> C[Machine Learning]
    C --> D[Modelos lineales, árboles y kernels]
    C --> E[Deep Learning]
    E --> F[Redes profundas, CNN, Transformers]
```

En esta taxonomía simplificada, $DL\subseteq ML\subseteq IA$. No significa que toda herramienta de IA sea una red neuronal, ni que una red más profunda sea siempre mejor. Los métodos lineales son particularmente valiosos cuando conocemos la estructura física, necesitamos interpretar parámetros o disponemos de pocas mediciones.

| Disciplina | Pregunta dominante | Ejemplo científico |
|---|---|---|
| IA | ¿Cómo resolver una tarea inteligente? | Planificar una secuencia experimental |
| ML | ¿Qué regularidad predictiva puede aprenderse? | Estimar parámetros a partir de mediciones |
| DL | ¿Qué representaciones complejas pueden aprender varias capas? | Procesar imágenes de microscopía |
| Data Science | ¿Cómo convertir datos en conocimiento útil? | Limpiar, visualizar y analizar señales |
| Data Mining | ¿Qué patrones aparecen en grandes conjuntos? | Encontrar grupos de espectros semejantes |
| Scientific ML | ¿Cómo combinar datos, modelos físicos y aprendizaje? | Resolver o identificar ecuaciones diferenciales |

La ciencia de datos incluye adquisición, estadística, visualización, interpretación y comunicación; no equivale únicamente a entrenar modelos. Scientific ML incorpora conocimiento físico como parte de la representación, del modelo, de la pérdida o de la validación. Esta última categoría es una ampliación del curso: la desarrollaremos específicamente en el Módulo V.

## 3. ¿Qué significa aprender? Tarea, experiencia y desempeño

En Bhatia (§1.4) aparece la definición de Tom Mitchell (1997), organizada en tres elementos: tarea $T$, experiencia $E$ y medida de desempeño $P$. En términos operativos, un sistema aprende si su desempeño en la tarea mejora como resultado de la experiencia, según la medida elegida.

No interpretamos la definición como garantía de que agregar cualquier dato siempre mejore el resultado. La calidad, representatividad y distribución de los datos importan, y la medida de desempeño debe corresponder a la tarea.

**Ejemplo:** predicción de la temperatura de un cuerpo que se enfría. La tarea $T$ es predecir temperatura a partir del tiempo y las condiciones ambientales. La experiencia $E$ son las mediciones de ensayos previos. El desempeño $P$ puede medirse mediante el error absoluto medio (MAE) sobre ensayos nuevos, en grados Celsius de diferencia. Si un modelo inicial obtiene un MAE de 3 °C y, tras ajustar con datos, obtiene 0.8 °C en el mismo conjunto independiente, se observa una mejora de la medida. No bastaría con comparar el error inicial de prueba con el error final de entrenamiento: la comparación debe ser homogénea.

Supón una tarea de clasificación con 20 mediciones etiquetadas, de las cuales el modelo acierta 17. La exactitud es

$$\mathrm{accuracy}=\frac{17}{20}=0.85=85\%.$$

Si una segunda versión acierta 19 de las mismas 20, la exactitud aumenta en 10 puntos porcentuales. No sabemos si esa diferencia se debe a azar, cambios en los datos o aprendizaje sin un protocolo controlado. Tampoco sabemos si el modelo se comporta bien en cada clase. Por eso la evaluación se diseñará cuidadosamente.

### Breve perspectiva histórica

La sección 1.3 de Bhatia recorre antecedentes, etapas de desarrollo y expansión contemporánea del ML. Conviene entender la historia como acumulación de ideas: estadística y optimización aportaron métodos de ajuste; la computación hizo posible entrenar modelos mayores; las redes neuronales, los datos y el hardware ampliaron el conjunto de aplicaciones. No existe una sustitución completa de los métodos anteriores por DL. En física continuamos utilizando desde el ajuste lineal y la inferencia bayesiana hasta arquitecturas neuronales, según la pregunta y los datos disponibles.

## 4. Programación tradicional frente a aprendizaje automático

Bhatia (§1.5) compara el flujo de programación tradicional con el de aprendizaje. En el primero se especifica una transformación y se evalúa. En el segundo se necesita una etapa de ajuste. Conviene distinguir tres objetos: algoritmo de entrenamiento, modelo entrenado y algoritmo de inferencia (predicción). Deisenroth et al., §1.1, advierten que la palabra «algoritmo» se usa para más de uno de estos conceptos.

```mermaid
graph LR
    A[Entrada nueva] --> B[Regla física conocida]
    B --> C[Resultado]
    D[Entradas y objetivos] --> E[Ajuste de parámetros]
    E --> F[Modelo entrenado]
    G[Entrada nueva] --> F
    F --> H[Predicción]
```

### Ejemplo resuelto 1: segunda ley de Newton

Conocemos $F=ma$. Una masa de 5 kg recibe una aceleración de 3 m/s². Por sustitución directa $F=5(3)=15$ N. Para un problema inverso, presentamos los datos ideales:

| $a$ (m/s²) | $F$ (N) |
|---:|---:|
| 1 | 5 |
| 2 | 10 |
| 3 | 15 |
| 4 | 20 |
| 5 | 25 |

Elegimos $\hat F(a;m)=ma$, con $m$ desconocida. Si $a\ne0$, cada pareja ideal determina $m_i=F_i/a_i=5$ kg. Todas coinciden. En un experimento real esos cocientes pueden discrepar; incluso un $a_i$ cercano a cero amplifica los errores al dividir. En lugar de promediar cocientes arbitrariamente, formularemos un criterio explícito que considera simultáneamente todos los datos.

La entrada $a$, el objetivo $F$, el parámetro $m$ y la regla física tienen papeles distintos. Cambiar la masa modifica el modelo; cambiar la aceleración solo cambia la entrada de una predicción. Si conocemos masa y aceleración y solo calculamos $F$, no hay una etapa de aprendizaje.

## 5. Datos: de la medición a la representación matemática

Rauf (cap. 1) sitúa el análisis de datos en el contexto de la física, la probabilidad y el diseño experimental. Un sensor convierte una magnitud en una señal registrada; esa señal adquiere significado cuando conocemos unidades, condiciones, calibración y procedencia. Un modelo no corrige automáticamente una mala medición.

### 5.1. Tipos de variables

Según Bhatia (§1.5), las variables pueden ser numéricas o categóricas, con las siguientes distinciones:

| Tipo | Definición | Ejemplo físico |
|---|---|---|
| Continua | Puede tomar valores en un intervalo | Temperatura, voltaje |
| Discreta | Toma valores separados, frecuentemente enteros | Número de fotones detectados |
| Nominal | Categorías sin orden intrínseco | Material: Cu, Si, vidrio |
| Ordinal | Categorías con orden, no necesariamente distancias iguales | Daño bajo, medio, alto |
| Binaria | Dos categorías | Sensor operativo o no operativo |

Que un sensor digital devuelva valores discretizados no cambia necesariamente el carácter continuo de la magnitud física subyacente. Codificar cobre como 0, silicio como 1 y vidrio como 2 tampoco convierte el tipo de material en una distancia física. Veremos codificación y escalamiento en la Clase 04.

### 5.2. Observaciones, características y objetivos

Una observación es un caso o medición; una característica es una variable utilizada como entrada. Para un mol de gas ideal $pV=nRT$, utilizaremos temperatura y volumen como entradas y presión como objetivo. Con $n=1$ mol y $R=8.314$ J/(mol K), obtenemos la tabla ideal aproximada:

| Temperatura (K) | Volumen (m³) | Presión (Pa) |
|---:|---:|---:|
| 300 | 0.025 | 99768 |
| 320 | 0.025 | 106419 |
| 340 | 0.030 | 94225 |
| 360 | 0.030 | 99768 |
| 380 | 0.035 | 90266 |

Cada fila corresponde a una observación. El vector de características de la primera fila es $\mathbf x_1=(300,0.025)^\top$. La matriz de datos es

$$X=\begin{pmatrix}300&0.025\\320&0.025\\340&0.030\\360&0.030\\380&0.035\end{pmatrix}\in\mathbb R^{5\times2},\qquad \mathbf y=\begin{pmatrix}99768\\106419\\94225\\99768\\90266\end{pmatrix}.$$

Hay $N=5$ observaciones, $d=2$ características y cinco objetivos escalares. Un vector puede representar coordenadas físicas, un conjunto de mediciones o una entidad matemática abstracta; esta distinción se discute en Deisenroth et al., §1.1. Aunque escribimos ambos valores en un vector, tienen unidades distintas. Una norma calculada directamente sobre temperatura y volumen no posee una interpretación física simple; se deben considerar unidades y escalas antes de utilizar distancias.

### 5.3. Datos etiquetados y no etiquetados

En aprendizaje supervisado disponemos de parejas $\mathcal D=\{(\mathbf x_i,y_i)\}_{i=1}^N$. El objetivo puede ser una medición continua o una categoría. Si únicamente conocemos $\{\mathbf x_i\}_{i=1}^N$ y buscamos estructura, nos encontramos ante un problema no supervisado. Una etiqueta no es necesariamente correcta: puede provenir de una clasificación humana incierta o de un sensor de referencia mal calibrado.

**Ejemplo resuelto 2:** tenemos 250 espectros, cada uno registrado en 1024 canales. El conjunto puede representarse como $X\in\mathbb R^{250\times1024}$. Si cada espectro tiene una etiqueta entre tres materiales, $\mathbf y$ contiene 250 etiquetas. Si los espectros son de varios puntos del mismo espécimen, las filas pueden estar correlacionadas: 250 filas no equivalen necesariamente a 250 experimentos independientes. Un espectro complejo puede exigir canales real e imaginario separados; no debemos descartar esa información sin justificación.

## 6. Modelo matemático y parámetros

Deisenroth et al. organizan el aprendizaje en tres elementos: datos, modelo y aprendizaje. El modelo es una representación simplificada del proceso de interés, no una copia de toda la realidad.

Sea $f_\theta:\mathbb R^d\to\mathbb R^m$, con $\theta$ el conjunto de parámetros. Para un problema de regresión escalar $m=1$ y

$$\hat y_i=f_\theta(\mathbf x_i).$$

Usamos $y_i$ para el objetivo observado y $\hat y_i$ para la predicción. En una familia lineal con una característica,

$$\hat y=wx+b.$$

El parámetro $w$ es la pendiente y $b$ el intercepto. Si $x$ se mide en segundos e $y$ en metros, $w$ tiene unidades m/s y $b$ metros. Si empleamos $x=t^2$, $w$ tiene unidades m/s². No se debe identificar un parámetro con una magnitud física únicamente porque sus unidades coincidan: la interpretación procede de la hipótesis que dio origen a la familia.

**Ejemplo resuelto 3:** para $x=(0,1,2,3,4)$ y $y=(1,3,5,7,9)$, la recta $w=2$, $b=1$ predice exactamente los cinco puntos. La recta $w=1$, $b=1$ produce $(1,2,3,4,5)$. En el primer caso los residuos son nulos; en el segundo son $(0,1,2,3,4)$. La primera familia explica los datos ideales, pero no garantiza que la relación siga siendo lineal fuera del rango observado.

Distingue parámetros aprendidos (pendientes, pesos) de hiperparámetros elegidos o seleccionados (grado de polinomio, número de capas, regularización). Un hiperparámetro también afecta las predicciones; generalmente se escoge usando datos de validación, no los de prueba final.

## 7. Funciones de pérdida y métricas

Definimos el residuo con la convención $e_i=y_i-\hat y_i$. Otros textos pueden usar el signo contrario; para el cuadrado o valor absoluto ambos producen la misma pérdida. Un residuo positivo indica que el modelo subestima la medición.

### 7.1. Error cuadrático medio (MSE)

$$\ell_i=(y_i-\hat y_i)^2,\qquad \mathcal L(\theta)=\frac1N\sum_{i=1}^N[y_i-f_\theta(\mathbf x_i)]^2.$$

Elevamos al cuadrado para impedir cancelaciones entre errores positivos y negativos y penalizar con mayor intensidad los residuos grandes. Es no negativo y se anula solamente si todas las predicciones coinciden con los objetivos. Si $y$ está en N, el MSE está en N². La división por $N$ facilita comparar tamaños muestrales, pero los conjuntos deben representar tareas y unidades comparables.

### 7.2. MAE y RMSE

$$\mathrm{MAE}=\frac1N\sum_i|e_i|,\qquad \mathrm{RMSE}=\sqrt{\frac1N\sum_i e_i^2}.$$

Ambas tienen las unidades de la variable objetivo. El MAE crece linealmente con el módulo del residuo; el MSE crece cuadráticamente. El RMSE es útil para comunicar un error en unidades originales. Minimizar MSE y RMSE sobre el mismo conjunto da el mismo argmin porque la raíz cuadrada es creciente. El MAE puede dar otro óptimo.

### Ejemplo resuelto 4: comparar dos modelos

Para $x=(1,2,3)$ y $y=(3,5,7)$, consideremos A: $\hat y=x+1$ y B: $\hat y=2x+1$. Sus predicciones son $(2,3,4)$ y $(3,5,7)$. Los residuos de A son $(1,2,3)$, mientras que los de B son $(0,0,0)$.

$$\mathrm{MSE}_A=\frac{1+4+9}{3}=\frac{14}{3},\quad \mathrm{MAE}_A=2,\quad \mathrm{RMSE}_A=\sqrt{14/3}\approx2.160.$$

Para B las tres métricas valen 0. No podemos inferir a partir de tres mediciones ideales cómo se desempeñaría B con ruido o fuera del rango. En el laboratorio modificaremos la pendiente y el sesgo para observar la superficie de pérdida.

### 7.3. Error relativo

Cuando existe un valor de referencia no nulo $q_{\rm ref}$, puede ser útil

$$\varepsilon_{\rm rel}=\frac{|\hat q-q_{\rm ref}|}{|q_{\rm ref}|}\times100\%.$$

Este cociente no se define si la referencia vale cero. Tampoco representa por sí solo una incertidumbre estadística. Un ajuste con error pequeño frente a un valor tabulado puede tener incertidumbre elevada, y viceversa.

## 8. Entrenamiento como problema de optimización

Ajustar un modelo mediante MSE significa encontrar

$$\theta^*=\arg\min_\theta\mathcal L(\theta).$$

El símbolo $\arg\min$ devuelve el argumento (parámetro) que minimiza la función; $\min\mathcal L$ devuelve su valor mínimo. En una dimensión, si el óptimo está en el interior del dominio y la pérdida es diferenciable, la derivada se anula. Esto no basta para probar un mínimo: $-x^2$ tiene derivada nula en cero y allí alcanza un máximo. Una segunda derivada positiva en un punto estacionario garantiza mínimo local estricto; si la función es estrictamente convexa en todo el dominio, ese mínimo es global y único.

La comparación con física variacional es útil: en mecánica se buscan trayectorias estacionarias de una acción $S$; aquí se optimizan parámetros de una pérdida empírica. No identificamos $\mathcal L$ con la acción física. Tampoco todos los problemas de entrenamiento se resuelven por derivación analítica: los modelos complejos se ajustan iterativamente.

### 8.1. Derivación general: ajuste lineal por el origen

Sean observaciones $(x_i,y_i)$ y la familia $\hat y=wx$. Definimos

$$\mathcal L(w)=\frac1N\sum_i(y_i-wx_i)^2.$$

Desarrollamos el cuadrado:

$$\mathcal L(w)=\frac1N\left[\sum_i y_i^2-2w\sum_i x_i y_i+w^2\sum_i x_i^2\right].$$

Derivamos respecto de $w$, tratando las observaciones como constantes:

$$\frac{d\mathcal L}{dw}=\frac2N\left(w\sum_i x_i^2-\sum_i x_i y_i\right).$$

Igualando a cero y despejando,

$$\boxed{w^*=\frac{\sum_i x_i y_i}{\sum_i x_i^2}}.$$

La segunda derivada es $2\sum_i x_i^2/N>0$ si al menos una entrada no es cero. Por tanto se trata de un mínimo global único. Si todas las entradas son cero, la pérdida no depende de $w$ y el parámetro es inidentificable con esas mediciones.

También podemos demostrar el resultado completando cuadrados. Definimos $S_{xx}=\sum_i x_i^2$ y $S_{xy}=\sum_i x_i y_i$. Sustituimos $w^*=S_{xy}/S_{xx}$ y obtenemos

$$\mathcal L(w)=\mathcal L(w^*)+\frac{S_{xx}}N(w-w^*)^2.$$

El segundo término nunca es negativo. Esta identidad explica la forma parabólica de la pérdida y cuantifica cuánto empeora el ajuste al cambiar el parámetro. En el laboratorio veremos este mínimo mediante búsqueda discreta.

### 8.2. Anticipo: recta con intercepto

Si permitimos $\hat y=wx+b$, minimizar $\sum_i(y_i-wx_i-b)^2$ respecto a $b$ implica $\sum_i(y_i-wx_i-b)=0$. Despejamos $b=\bar y-w\bar x$. Sustituyendo, el residuo queda $(y_i-\bar y)-w(x_i-\bar x)$. Aplicando la derivación anterior a las variables centradas obtenemos

$$w^*=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{\sum_i(x_i-\bar x)^2},\qquad b^*=\bar y-w^*\bar x.$$

El denominador debe ser positivo; si todos los $x_i$ son iguales, solo es identificable la combinación $wx_i+b$. No confundas un intercepto libre con un parámetro físico obligatorio: puede representar un offset instrumental, pero requiere justificación.

## 9. Aprendizaje supervisado

Bhatia (§1.6.1) y Prince (§1.1) describen la predicción supervisada mediante pares entrada–salida. El sistema se ajusta a ejemplos y posteriormente evalúa entradas nuevas. Hay dos familias básicas.

### 9.1. Regresión

Se busca una salida cuantitativa. Por ejemplo, presión, energía, temperatura, rapidez o concentración. Puede ser un escalar o un vector, como la posición tridimensional. Una relación no lineal en las entradas puede ser lineal en los parámetros; $y=wt^2$ tiene esa propiedad. Regresión no significa necesariamente ajuste lineal.

El modelo con una sola entrada $x$ puede generalizarse a $\hat y=\mathbf w^\top\mathbf x+b$. El producto escalar combina características con pesos. En este nivel nos interesa la formulación, no resolver todavía problemas matriciales generales. Lo haremos después de álgebra lineal.

### 9.2. Clasificación

La salida representa una categoría. Ejemplo: distinguir señales de sensores válidas y defectuosas. Podemos construir una función de puntuación $s(\mathbf x)$, convertirla en una probabilidad estimada y decidir según un umbral. Si $s$ ya es una probabilidad, un umbral de 0.5 puede producir una clase binaria; no es obligatorio ni universal. Para tres clases, una salida de puntuaciones o probabilidades puede llevar a una decisión mediante argmax. Las probabilidades estimadas no están automáticamente calibradas.

### Ejemplo resuelto 5: confusión entre clases

En 20 señales sintéticas, 8 contienen un evento y 12 no. El clasificador acierta 6 de los 8 eventos y 10 de los 12 no eventos. Tenemos 6 verdaderos positivos (VP), 2 falsos negativos (FN), 10 verdaderos negativos (VN) y 2 falsos positivos (FP).

| Observado / predicho | Evento | Sin evento |
|---|---:|---:|
| Evento | 6 | 2 |
| Sin evento | 2 | 10 |

$$\mathrm{accuracy}=\frac{VP+VN}{20}=0.80,\quad \mathrm{precision}=\frac{VP}{VP+FP}=0.75,\quad \mathrm{recall}=\frac{VP}{VP+FN}=0.75.$$

Si el objetivo experimental es detectar la mayor cantidad de eventos, los falsos negativos son especialmente importantes. En un conjunto donde solo 1 de cada 100 observaciones contiene un evento, un algoritmo que siempre prediga ausencia puede alcanzar 99 % de exactitud, pero sensibilidad cero. Esta es la razón para no elegir una métrica sin pensar en el problema. Profundizaremos en clasificación en el Módulo II.

## 10. Aprendizaje no supervisado y representaciones latentes

Bhatia (§1.6.2) presenta métodos que encuentran estructura sin disponer de objetivos supervisados. Prince (§1.2) explica además el papel de modelos generativos y variables latentes.

### 10.1. Agrupamiento (clustering)

Consideremos configuraciones de un sistema de espines. Podemos describir cada configuración por magnetización y energía por espín, ambas convenientemente adimensionalizadas. Un algoritmo de agrupamiento busca subconjuntos de observaciones semejantes. Por ejemplo, k-means minimiza una suma de distancias cuadráticas a centros:

$$\min_{\{\boldsymbol\mu_j\},\{c_i\}}\sum_{i=1}^N\|\mathbf x_i-\boldsymbol\mu_{c_i}\|^2.$$

Aquí $c_i$ identifica el centro asignado y $\boldsymbol\mu_j$ es un centro. Este objetivo ejemplifica el aprendizaje de estructura, pero no hay etiquetas de fase disponibles durante el ajuste. Dos agrupamientos no prueban la existencia de dos fases termodinámicas: habría que analizar tamaño del sistema, temperatura, simetrías, observables y equilibrio.

**Ejemplo resuelto 6:** en una representación adimensional, observamos $(0,0),(0,2),(4,0),(4,2)$. Para los centros $(0,1)$ y $(4,1)$, cada observación queda a distancia 1 de su centro más próximo; la suma de cuadrados es 4. Con un único centro $(2,1)$, cada distancia al cuadrado vale $2^2+1^2=5$, y la suma es 20. Reducir la pérdida al agregar centros no implica necesariamente que más centros sean científicamente correctos.

### 10.2. Reducción dimensional

Si un espectro se representa mediante 1000 canales, puede existir una estructura de dimensión menor. PCA busca direcciones lineales que capturen gran parte de la variabilidad y permite proyectar $\mathbf x\in\mathbb R^d$ a $\mathbf z\in\mathbb R^k$ con $k<d$. Elegir $k=3$ no garantiza conservar todos los rasgos relevantes: una línea espectral pequeña puede ser decisiva aunque explique poca varianza. Estudiaremos PCA con autovalores y SVD más adelante.

### 10.3. Modelos generativos y otras modalidades

Un modelo generativo aprende una distribución o mecanismo de generación de muestras. En una descripción probabilística, $\mathbf x'\sim p_\theta(\mathbf x)$. Si entrenamos con señales de laboratorio, podríamos producir señales sintéticas; su parecido visual no prueba que respeten la distribución real, la física o la incertidumbre. Una variable latente es una representación no observada directamente que ayuda a explicar o generar observaciones. No tiene por qué coincidir con una magnitud física interpretable.

El aprendizaje semisupervisado combina observaciones etiquetadas y no etiquetadas. El autosupervisado construye objetivos a partir de los propios datos, por ejemplo predecir una parte ocultada de una señal. Estas categorías son ampliaciones de la taxonomía básica; un mismo sistema puede combinar varias etapas.

## 11. Aprendizaje por refuerzo

Bhatia (§1.8) y Prince (§1.3) presentan el problema de aprender decisiones a través de interacción y recompensas. La diferencia central con la regresión supervisada es que no se proporciona necesariamente la acción correcta para cada estado. La decisión actual puede afectar los estados futuros y una recompensa puede llegar con retraso.

| Símbolo | Significado | Ejemplo: péndulo invertido |
|---|---|---|
| $s_t$ | Estado | Posición, velocidad, ángulo, velocidad angular |
| $a_t$ | Acción | Fuerza aplicada al carro |
| $r_{t+1}$ | Recompensa | Medida de estabilidad después de actuar |
| $\pi$ | Política | Regla de selección de acciones |
| $\gamma$ | Descuento | Importancia relativa de recompensas futuras |

```mermaid
graph LR
    A[Agente: política] -->|acción| B[Entorno físico]
    B -->|estado y recompensa| A
```

Para una tarea episódica, el retorno desde $t$ puede escribirse como

$$G_t=\sum_{j=0}^{H-1}\gamma^j r_{t+j+1},$$

con horizonte de $H$ recompensas y $0\le\gamma\le1$. En horizonte infinito, con recompensas acotadas, $\gamma<1$ garantiza que la serie converja absolutamente. Una política intenta maximizar el retorno esperado, no simplemente la recompensa inmediata. La formulación de procesos de decisión de Markov y los algoritmos Q-learning se estudiarán en el Módulo IV.

### Ejemplo resuelto 7: recompensas diferidas

Comparamos dos secuencias hipotéticas: A obtiene $(5,0,0)$ y B obtiene $(0,4,4)$. Para $\gamma=0.9$, $G_A=5$ y

$$G_B=0+0.9(4)+0.9^2(4)=6.84.$$

Para $\gamma=0.5$, $G_B=2+1=3$, por debajo de A. El descuento cambia la preferencia entre recompensas inmediatas y tardías. Elegir una recompensa incorrecta puede llevar a una política que maximice el criterio numérico sin cumplir el propósito físico. Explorar acciones puede revelar mejores estrategias; explotar utiliza las conocidas. En hardware real la exploración está restringida por seguridad, límites mecánicos y consumo; se practica primero en simulación.

## 12. Entrenamiento, validación, prueba e inferencia

La meta destacada por Deisenroth et al., cap. 1, es el rendimiento sobre observaciones no utilizadas para ajustar el modelo. Memorizar los datos conocidos puede ser fácil y, sin embargo, resultar inútil para el futuro.

- **Entrenamiento:** los parámetros se estiman a partir del conjunto de entrenamiento.
- **Validación:** seleccionamos familia, hiperparámetros y decisiones de procesamiento utilizando datos separados.
- **Prueba:** estimamos el rendimiento final con datos no usados en entrenamiento ni selección.
- **Inferencia:** evaluamos el modelo ya ajustado con entradas nuevas. No implica modificarlo.

Una separación ilustrativa es 70/15/15. Con 200 observaciones serían 140 de entrenamiento, 30 de validación y 30 de prueba; no es una regla rígida. Para conjuntos muy pequeños se emplean estrategias de validación apropiadas, que estudiaremos más adelante.

### Ejemplo de fuga de información

Supongamos cinco muestras de entrenamiento y cinco de prueba. Si calculamos la media y desviación estándar de las diez para normalizarlas, hemos utilizado información de la prueba en una transformación previa. En general, las transformaciones que se ajustan con datos deben aprender sus parámetros solo con entrenamiento y aplicarse después al resto. Tampoco debemos utilizar la prueba para elegir la mejor de muchas arquitecturas.

En física experimental importa la unidad independiente: si hay 50 mediciones consecutivas de una misma planta o espécimen, repartirlas aleatoriamente entre entrenamiento y prueba puede permitir que el modelo reconozca peculiaridades del espécimen, no el fenómeno de interés. Conviene separar por espécimen, ensayo o sesión según el objetivo. Si se predice el futuro, una división temporal evita usar observaciones posteriores para predecir las anteriores.

## 13. Generalización, subajuste y sobreajuste

Sea $p(\mathbf x,y)$ una distribución de observaciones futuras (desconocida). El riesgo esperado de un modelo es

$$R(\theta)=\mathbb E_{(\mathbf x,y)\sim p}[\ell(y,f_\theta(\mathbf x))].$$

El riesgo empírico es el promedio de las pérdidas en una muestra. En la práctica no conocemos el riesgo esperado exacto. Un conjunto independiente y representativo permite estimarlo, con incertidumbre. Si la distribución cambia (otro sensor, otra temperatura o material), el error estimado antes puede dejar de representar el nuevo escenario.

**Subajuste:** una recta que intenta describir $y=t^2$ puede fallar incluso con los datos de entrenamiento. **Sobreajuste:** un polinomio de grado alto puede seguir pequeñas fluctuaciones de medición y producir predicciones inestables fuera de los puntos ajustados. No depende únicamente del número de parámetros: tamaño muestral, ruido, regularización y procedimiento también influyen. Un modelo más complejo puede ser apropiado con información suficiente y validación adecuada.

En el laboratorio D compararemos polinomios de grados 1, 2 y 8 en datos de caída libre con ruido. Los parámetros se estimarán solamente con entrenamiento y el grado se seleccionará con validación. La prueba se mantiene reservada hasta elegirlo. El gráfico permitirá distinguir ajuste a puntos conocidos de capacidad de predicción. Es una demostración sintética, no una conclusión universal sobre los polinomios.

## 14. Ejercicio resuelto 8: estimación de la gravedad

Volvemos a la tabla inicial. Entrenamos con $t=0,0.2,0.4,0.6$ s y reservamos $t=0.8$ s como prueba ilustrativa. Suponemos $y_0=v_0=0$ conocidos. Definimos $w=g/2$ y una característica transformada $z=t^2$:

$$\hat y=wz=wt^2,\qquad \mathcal L(w)=\frac14\sum_{i=1}^4(y_i-wt_i^2)^2.$$

La derivada, aplicando la regla de la cadena, es

$$\frac{d\mathcal L}{dw}=-\frac24\sum_i t_i^2(y_i-wt_i^2).$$

Al igualarla a cero obtenemos $w\sum_i t_i^4=\sum_i t_i^2y_i$. Calculamos cada término:

| $t$ (s) | $y$ (m) | $t^2$ (s²) | $t^2y$ (m s²) | $t^4$ (s⁴) |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 |
| 0.2 | 0.20 | 0.04 | 0.0080 | 0.0016 |
| 0.4 | 0.78 | 0.16 | 0.1248 | 0.0256 |
| 0.6 | 1.77 | 0.36 | 0.6372 | 0.1296 |
| Total | | | 0.7700 | 0.1568 |

$$w^*=\frac{0.7700}{0.1568}=4.9107142857\ \mathrm{m/s^2},$$

$$\boxed{\hat g=2w^*=9.8214285714\ \mathrm{m/s^2}.}$$

Comprobación: $d^2\mathcal L/dw^2=2(0.1568)/4=0.0784\ \mathrm{s^4}>0$. La pérdida, medida en m², es estrictamente convexa en $w$. Sustituimos para obtener los residuos:

| $t$ (s) | $y$ (m) | $\hat y$ (m) | $e$ (m) |
|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 |
| 0.2 | 0.20 | 0.196429 | 0.003571 |
| 0.4 | 0.78 | 0.785714 | −0.005714 |
| 0.6 | 1.77 | 1.767857 | 0.002143 |

Con cifras sin redondear, $\sum e_i^2=0.00005000$ m², así que $\mathrm{MSE}=0.00001250$ m² y $\mathrm{RMSE}\approx0.003536$ m. Este es el valor corregido respecto de la cifra errónea que apareció en la explicación inicial del chat. El error relativo frente al valor de referencia ilustrativo 9.81 m/s² es 0.1165 %. No es una determinación experimental de la gravedad local.

Para el dato de prueba $t=0.8$ s, $\hat y=4.9107142857(0.64)=3.142857$ m. El error absoluto es $|3.14-3.142857|=0.002857$ m. Es importante que 3.14 no se utilizó al calcular $w$. La prueba contiene solo un dato, de modo que su error no permite estimar confiablemente el riesgo esperado.

### Implementación desde cero

```python
t = [0.0, 0.2, 0.4, 0.6]
y = [0.0, 0.20, 0.78, 1.77]
z = [ti**2 for ti in t]
w = sum(zi*yi for zi, yi in zip(z,y))/sum(zi**2 for zi in z)
residuos = [yi-w*zi for zi,yi in zip(z,y)]
mse = sum(e**2 for e in residuos)/len(y)
print(2*w, mse, w*0.8**2)
```

Con NumPy, las sumas de productos se expresan mediante `np.dot`. Con scikit-learn, `LinearRegression(fit_intercept=False)` ajusta una recta por el origen. El argumento `fit_intercept=False` es esencial: el supuesto físico fija la posición inicial. El laboratorio implementa las tres opciones y verifica que coincidan dentro de una tolerancia numérica.

## 15. Ejercicio resuelto 9: ley de Hooke

La fuerza restauradora de un resorte ideal satisface $F_{\rm resorte}=-kx$. Si medimos la magnitud de la fuerza externa que mantiene una elongación positiva en equilibrio, $F=kx$. No se contradicen los signos: se trata de fuerzas distintas.

| $x$ (m) | $F$ (N) | $xF$ (N m) | $x^2$ (m²) |
|---:|---:|---:|---:|
| 0.1 | 2.1 | 0.21 | 0.01 |
| 0.2 | 3.9 | 0.78 | 0.04 |
| 0.3 | 6.2 | 1.86 | 0.09 |
| 0.4 | 7.8 | 3.12 | 0.16 |
| Total | | 5.97 | 0.30 |

Son mediciones simuladas. Ajustamos $\hat F=kx$ con MSE. Por la deducción de la sección 8,

$$\boxed{k^*=\frac{5.97}{0.30}=19.9\ \mathrm{N/m}.}$$

Predicciones: $(1.99,3.98,5.97,7.96)$ N. Residuos: $(0.11,-0.08,0.23,-0.16)$ N. Entonces

$$\mathcal L(k^*)=\frac{0.0121+0.0064+0.0529+0.0256}{4}=0.02425\ \mathrm{N^2}.$$

En $x=0.25$ m, $\hat F=4.975$ N. Es una predicción interpolada dentro del rango observado, no una medición de prueba, porque no disponemos de su fuerza observada. Si predecimos a 2 m, la extrapolación puede violar el límite elástico. La calidad de ajuste en el régimen lineal no justifica extender indefinidamente la ley.

### Efecto de un offset

Si el instrumento registra $F=kx+b$, con $b$ un offset, forzar el origen introduce un sesgo potencial. Con puntos ideales $(1,3),(2,5),(3,7)$, el modelo real supuesto es $y=2x+1$. El ajuste por el origen produce $w=(3+10+21)/(1+4+9)=34/14\approx2.4286$. La pendiente ya no es 2. En cambio, usando la fórmula centrada de la sección 8.2, $\bar x=2$, $\bar y=5$, $w=(2+0+2)/(1+0+1)=2$ y $b=1$. Este ejemplo ilustra que el conocimiento físico debe acompañarse de calibración y comprobación de supuestos.

## 16. El ruido y la interpretación estadística

Una manera sencilla de representar mediciones es $y_i=f_{\theta_0}(x_i)+\epsilon_i$. $\theta_0$ representa el parámetro del proceso simulado y $\epsilon_i$ la discrepancia aleatoria. Si asumimos errores independientes gaussianos, de media cero y varianza común conocida $\sigma^2$, y entradas exactas, la densidad condicional de cada observación es

$$p(y_i\mid x_i,\theta)=\frac{1}{\sqrt{2\pi\sigma^2}}\exp\left[-\frac{(y_i-f_\theta(x_i))^2}{2\sigma^2}\right].$$

Para observaciones independientes, la verosimilitud es el producto de esas densidades. Tomar el logaritmo negativo transforma productos en sumas:

$$-\log p(\mathbf y\mid X,\theta)=\frac N2\log(2\pi\sigma^2)+\frac{1}{2\sigma^2}\sum_i(y_i-f_\theta(x_i))^2.$$

El primer término no depende de $\theta$; el segundo es proporcional al MSE con factor positivo. Así, bajo estas hipótesis, minimizar MSE equivale a maximizar la verosimilitud. Es un anticipo didáctico de la Unidad 5, no una suposición automática sobre cualquier experimento. Si las varianzas difieren, corresponde revisar ponderaciones; si existen errores en las entradas, correlación o sesgo instrumental, la formulación cambia.

Una desviación estándar de los residuos, un error relativo y una incertidumbre del parámetro no son lo mismo. Repetir mediciones y registrar su procedencia permite analizar incertidumbre y reproducibilidad. No atribuiremos significación científica a los números de nuestros conjuntos simulados.

## 17. Aplicaciones a la física y otras herramientas de IA

| Área | Problema y representación | Método posible | Comprobación necesaria |
|---|---|---|---|
| Mecánica clásica | Trayectorias y fuerzas | Regresión, redes de dinámica | Conservación, unidades y condiciones iniciales |
| Física estadística | Configuraciones de espines, energía, magnetización | Clustering, clasificación, modelos generativos | Equilibrio, tamaño finito, simetrías |
| Estado sólido | Espectros, estructuras, propiedades | Regresión, CNN, GNN | Fases, simetrías, datos independientes |
| Mecánica cuántica | Función de onda, energías | Redes variacionales, aproximación numérica | Normalización y condiciones de frontera |
| Física matemática | Temperatura en espacio y tiempo | PINN y métodos numéricos | Residuo de EDP y solución de referencia |
| Física experimental | Señales y calibración | Filtrado, clasificación, estimación de parámetros | Ruido, falsos positivos, incertidumbre |

Por ejemplo, la ecuación del calor $\partial_t T=\alpha\nabla^2T$ impone una relación entre las derivadas de temperatura. Una PINN puede aprender una aproximación $T_\theta(\mathbf r,t)$ y penalizar tanto desacuerdo con las mediciones como residuo de la ecuación. De forma ilustrativa,

$$\mathcal L=\mathcal L_{\rm datos}+\lambda\mathcal L_{\rm fisica}+\mu\mathcal L_{\rm frontera}.$$

Los términos deben escalarse de manera coherente; sumar indiscriminadamente pérdidas con unidades diferentes no tiene interpretación simple. Los pesos $\lambda,\mu$ permiten balancear restricciones. Esto es una vista previa del Módulo V: aún no necesitamos entrenar una PINN. También estudiaremos modelos probabilísticos, Transformers y modelos generativos; no son herramientas intercambiables. La pregunta física determina qué técnica vale la pena estudiar.

Prince (§1.4) introduce cuestiones éticas vinculadas al ML. En ciencia destacan trazabilidad, representatividad de los datos, reproducibilidad y comunicar resultados negativos. No se deben ocultar ejemplos fallidos ni presentar simulaciones como mediciones reales. Un ajuste correlacional no establece causalidad por sí solo; la interpretación causal necesita supuestos, diseño experimental y evidencia apropiados.

## 18. Ruta práctica de entrenamiento reproducible

Antes de programar, formula la pregunta y escribe las unidades, dominio y supuestos. Después registra datos originales y crea una copia para procesamiento. Separa los conjuntos según la unidad experimental. Elige una línea base sencilla (por ejemplo una media constante o una ley física conocida). Define la pérdida de entrenamiento y la métrica de evaluación; pueden ser distintas. Ajusta únicamente con entrenamiento, selecciona únicamente con validación y reserva prueba para la evaluación final. Registra las versiones de software y la semilla si hay aleatoriedad. Finalmente analiza residuos y casos de fallo, revisa si el resultado es compatible con las leyes físicas y documenta conclusiones y limitaciones.

El proceso no tiene que ser lineal: si la validación indica que el modelo falla, podemos regresar a adquisición o selección de características. Pero una vez que utilizamos el conjunto de prueba para elegir ajustes, deja de ser prueba independiente y debemos reservar otro conjunto apropiado. En el laboratorio seguiremos este flujo con datos didácticos.

## 19. Laboratorios y actividades guiadas

Abre el [cuaderno de laboratorio](laboratorio.ipynb) en VS Code o JupyterLab. Las celdas ya tienen resultados de una ejecución reproducible. Lee el planteamiento antes de ejecutar, predice a mano qué ocurrirá y después cambia un parámetro a la vez.

| Práctica | Actividad | Resultado que debes interpretar |
|---|---|---|
| A | Datos, rectas y superficie de MSE | Pendiente e intercepto; argmin |
| B | Caída libre y tres implementaciones | Gravedad, residuos, prueba reservada |
| C | Ley de Hooke y búsqueda discreta | Parámetro óptimo y pérdida |
| D | Comparar grados de polinomios | Validación, subajuste, sobreajuste |
| E | Clasificación binaria y agrupamiento | Métricas y ausencia de etiquetas |

**Antes de la Clase 02:** no necesitas memorizar la sintaxis. Entiende qué representa cada variable, qué operaciones corresponden a las ecuaciones y qué comprobación permite detectar errores. Si tienes problemas al ejecutar, consulta la guía de instalación del sitio. En la Clase 02 construiremos la base de Python desde cero.

## 20. Formulario y errores frecuentes

| Concepto | Expresión o condición |
|---|---|
| Datos supervisados | $\mathcal D=\{(\mathbf x_i,y_i)\}_{i=1}^N$ |
| Matriz de características | $X\in\mathbb R^{N\times d}$ |
| Predicción | $\hat y=f_\theta(\mathbf x)$ |
| Residuo | $e_i=y_i-\hat y_i$ |
| MSE | $N^{-1}\sum_i e_i^2$ |
| MAE | $N^{-1}\sum_i\lvert e_i\rvert$ |
| RMSE | $\sqrt{\mathrm{MSE}}$ |
| Ajuste por el origen | $w^*=\sum_i x_i y_i/\sum_i x_i^2$ |
| Ajuste afín | $b^*=\bar y-w^*\bar x$; pendiente con datos centrados |
| Gravedad desde el reposo | $g=2w$ para $\hat y=wt^2$ |
| Exactitud | $(VP+VN)/N$ |
| Retorno | $G_t=\sum_{j=0}^{H-1}\gamma^j r_{t+j+1}$ |

Errores que debes evitar: confundir dato con parámetro, comparar MSE en unidades distintas, deducir causalidad de una correlación, elegir modelo con prueba, tomar el error de entrenamiento como prueba de generalización, asumir que más datos o parámetros siempre son mejores y llamar descubrimiento físico a un ajuste cuya forma impusimos. También evita redondear demasiado pronto en una deducción numérica. Comprueba las dimensiones y el signo de cada ecuación antes de ejecutar el código.

## 21. Glosario bilingüe

| Inglés | Español |
|---|---|
| Artificial intelligence | Inteligencia artificial |
| Machine learning | Aprendizaje automático |
| Deep learning | Aprendizaje profundo |
| Dataset / sample | Conjunto de datos / muestra |
| Observation | Observación |
| Feature | Característica |
| Target / label | Objetivo / etiqueta |
| Model / predictor | Modelo / predictor |
| Weight / bias | Peso / sesgo o intercepto según contexto |
| Parameter / hyperparameter | Parámetro / hiperparámetro |
| Loss / residual | Pérdida / residuo |
| Training / inference | Entrenamiento / inferencia |
| Validation / test | Validación / prueba |
| Generalization | Generalización |
| Underfitting / overfitting | Subajuste / sobreajuste |
| Data leakage | Fuga de información |
| Ground truth | Referencia observada |
| Clustering | Agrupamiento |
| Reward / policy | Recompensa / política |
| Uncertainty | Incertidumbre |

## 22. Proyecto y evaluación

Elabora un informe corto con una pregunta física y un modelo, utilizando los datos simulados de caída libre o de Hooke. Incluye una tabla con unidades, la deducción del estimador, una gráfica de observaciones y predicciones, la función de pérdida, un cálculo del error, una limitación física y una propuesta de medición independiente. Distingue resultados observados, simulados y predichos. No necesitas buscar datos reales para completar esta clase.

Resuelve [Ejercicios propuestos](ejercicios.ipynb) sin consultar la [clave y soluciones](soluciones.ipynb). La [Evaluación](evaluacion.md) tiene 10 puntos conceptuales y 10 prácticos. La meta sugerida es 14/20; revisa cualquier error conceptual aunque obtengas una nota alta. El registro académico no se considera completado hasta que realices las actividades.

**Conclusión:** aprender a partir de datos consiste en formular una tarea, construir una representación, elegir un modelo, optimizarlo y evaluar sus predicciones independientemente. La física añade un criterio imprescindible: contrastar el resultado con supuestos, unidades, experimentación y leyes conocidas. Esa será la metodología de todo IRBIS ML.

[Laboratorio](laboratorio.ipynb) · [Ejercicios](ejercicios.ipynb) · [Soluciones](soluciones.ipynb) · [Evaluación](evaluacion.md) · [Referencias](referencias.md)
