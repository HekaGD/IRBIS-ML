# Clase 43 — LLM y aplicaciones: tokenización, preentrenamiento y RAG

Módulo IV · Unidad 19 · 12–14 horas sugeridas. Prerrequisitos: clases 13, 20, 37, 38 y 42. Fuentes principales: Prince §§12.5–12.8 y Zhang §11.9; LoRA y RAG se amplían con los artículos de Hu et al. y Lewis et al. (véase referencias). No necesitas descargar un LLM comercial ni contratar una API.

## 0. Ruta de aprendizaje

Un modelo de lenguaje es un modelo probabilístico de secuencias, no una base de datos de afirmaciones verificadas. Nuestro propósito es separar cinco operaciones que a menudo se confunden: convertir texto en símbolos, aprender su distribución, generar símbolos, adaptar el comportamiento y recuperar información externa. Recuperaremos la atención causal de la clase anterior y la entropía cruzada de las clases 20 y 37. Al terminar podrás implementar BPE elemental, estimar perplexity, explicar la memoria de un decoder, deducir la adaptación de rango bajo y evaluar recuperación y abstención. La clase tiene seis laboratorios; F utiliza PyTorch opcionalmente. La tarea de predicción modular no es lenguaje natural y los documentos de E son ficticios. Lee primero las secciones 1–10, ejecuta A–C, sigue con adaptación y recuperación, y termina con D–F y la evaluación. No confundas una buena demostración pequeña con evidencia de que un sistema escalará a textos científicos reales.

## 1. De Transformers a modelos de lenguaje

Un Transformer es una arquitectura que transforma representaciones de secuencias. Un LLM (large language model) es un modelo de lenguaje a gran escala; el adjetivo no establece una frontera matemática fija. No todo Transformer es un LLM: puede clasificar imágenes, estimar una fuerza o reconstruir una serie temporal. El aprendizaje de lenguaje requiere un objetivo que relacione símbolos con su contexto. El modelo resultante asigna probabilidades a posibles continuaciones; estas pueden correlacionarse con hechos y reglas, pero la función de pérdida no exige una demostración científica ni el acceso a la fuente original. Un texto bien formado puede ser falso. Conviene distinguir modelo base, modelo ajustado a instrucciones y sistema de aplicación con herramientas, recuperación y controles.

La cadena típica es texto → tokenizador → índices → embeddings → bloques → logits → distribución → selección de token → texto. Los pesos se mantienen fijos durante la inferencia ordinaria; el estado de contexto sí cambia al introducir una nueva pregunta. Una conversación larga no implica por sí sola una actualización persistente de los parámetros. Tampoco todo mensaje previo queda necesariamente dentro de la ventana de contexto.

**Ejemplo 1.** Un asistente recibe la pregunta «¿qué valor de frecuencia de muestreo usa el sensor A?». Puede generar una frecuencia plausible por asociación, pero sin consultar el manual correspondiente no conoce necesariamente el equipo. Un sistema con recuperación debe localizar el fragmento y verificar modelo, unidades y versión antes de responder. La incertidumbre de la respuesta no se reduce a la probabilidad de una palabra.

## 2. Texto, bytes y vocabulario

El tokenizador define un alfabeto discreto de tamaño $V$. Un token puede corresponder a una palabra, un fragmento, puntuación, espacios o parte de la representación de un carácter. El carácter Unicode, el byte y el token no son equivalentes. UTF-8 utiliza una cantidad variable de bytes para representar caracteres. Un vocabulario basado en bytes puede representar toda cadena de bytes sin introducir un símbolo desconocido para cada palabra nueva. Una variante con caracteres base necesitaría una política para caracteres no vistos. Los símbolos especiales, como inicio, fin o padding, se reservan fuera del alfabeto de texto ordinario; su manejo depende de la implementación.

Para cada entrada se obtiene una secuencia de identificadores enteros $t_1,\ldots,t_N$. No son magnitudes físicas ni su distancia numérica representa similitud semántica. El identificador 17 no es más cercano al 18 que al 25 por el significado. El embedding es una fila de una matriz $E\in\mathbb R^{V\times d}$; durante entrenamiento esas filas pueden aprender relaciones útiles. Un token presente en dos frases inicialmente tiene el mismo embedding de entrada, pero las capas posteriores lo contextualizan. El tokenizador suele permanecer fijo durante entrenamiento y adaptación, porque cambiar el significado de un índice invalida la correspondencia con los pesos.

**Ejemplo 2.** «é» ocupa dos bytes en UTF-8 y «🌱» ocupa cuatro. La secuencia de bytes puede separarse en tokens que, aislados, no constituyen Unicode válido. Para decodificar, concatena primero los bytes y después aplica UTF-8. El laboratorio A verifica ida y vuelta también en texto que no figuraba en entrenamiento. El conteo de tokens depende del vocabulario; no existe una conversión exacta universal de palabras a tokens.

## 3. Byte Pair Encoding (BPE)

El principio de BPE es agregar símbolos compuestos mediante fusiones frecuentes. Sea un corpus de secuencias iniciales de bytes; contamos cada par adyacente $(a,b)$ en todos los ejemplos. Elegimos un par de frecuencia máxima, con desempate determinista, creamos el símbolo concatenado $ab$, y sustituimos ocurrencias no solapadas de izquierda a derecha. Después recalculamos frecuencias. Repetimos hasta alcanzar el presupuesto de fusiones o hasta que no queden pares. El orden de las reglas es parte del tokenizador. Durante codificación de una frase nueva empezamos con bytes y aplicamos esas reglas aprendidas; no volvemos a estimar las frecuencias sobre los datos de prueba. La implementación de A permite fusiones entre espacios dentro de una frase. Los tokenizadores reales pueden presegmentar palabras, preservar espacios de manera distinta o usar otras familias de segmentación; no reprodujimos ninguno concreto.

**Ejemplo 3.** Corpus `a b a b a` (símbolos separados para ilustrar). Los pares `a b` y `b a` tienen frecuencia dos. Si elegimos `a b`, la sustitución da `ab ab a`, con tres símbolos. La reducción real no tiene por qué igualar el conteo de pares cuando hay solapamientos: `a a a` contiene dos pares `a a`, pero solo una fusión no solapada en esa pasada. La regla debe especificar cómo se resuelve el solapamiento.

En A el corpus de 32 frases tiene inicialmente 608 bytes y después de 22 fusiones se representa con 152 tokens; la frase repetida «la planta mide agua» ocupa dos. El resultado es deliberadamente favorable porque las frases se repiten. La frase no vista «déficit hídrico 🌱» ocupa 22 tokens de este vocabulario didáctico. Un vocabulario grande puede reducir longitud y costo de atención, pero incrementa la dimensión de las matrices de embeddings y salida, y los símbolos raros pueden quedar poco entrenados. No hay un presupuesto óptimo que valga para todos los idiomas o dominios.

![Número de tokens después de las fusiones](figuras/01-bpe.png)

## 4. Factorización autoregresiva

Por la regla del producto de probabilidades, para cualquier secuencia discreta:

$$p(t_1,\ldots,t_N)=\prod_{i=1}^N p(t_i\mid t_{<i}).$$

Esta identidad no supone independencia. Un modelo autoregresivo aproxima los factores condicionales mediante una red parametrizada; un contexto inicial puede incluir un símbolo de inicio. Si se incorpora EOS, su probabilidad determina cuándo termina la secuencia; la normalización de cada condicional no garantiza por sí sola terminación casi segura. Un bigrama usa solo $t_{i-1}$, una hipótesis de Markov de primer orden. La atención permite utilizar un prefijo mucho más amplio, limitado por el contexto y la arquitectura.

**Ejemplo 4.** Si una secuencia de tres tokens tiene probabilidades condicionales 0.4, 0.2 y 0.5, su probabilidad es 0.04. Otra secuencia más larga puede tener probabilidad total menor incluso si cada predicción es más sencilla; por eso comparamos pérdidas medias por token. No debemos multiplicar probabilidades muy pequeñas en punto flotante. La transformación logarítmica permite sumar y evita desbordamiento hacia cero.

El modelo bigrama del laboratorio B estima $P_{ij}=(c_{ij}+1)/(\sum_j c_{ij}+V)$. El pseudoconteo evita probabilidades exactamente nulas para transiciones no observadas; se relaciona con una previa Dirichlet simétrica y su media posterior. Su limitación es que dos prefijos con igual último símbolo obtienen exactamente la misma distribución, aunque el estado físico o gramatical dependa de observaciones anteriores.

## 5. Máxima verosimilitud, entropía cruzada y perplexity

La función objetivo de un modelo causal sobre $M$ posiciones válidas es

$$J(\theta)=-\frac1M\sum_{i=1}^M\log p_\theta(t_i\mid t_{<i}).$$

Los logits $z_i\in\mathbb R^V$ se convierten mediante softmax. Para un objetivo de clase $y$, $\ell(z,y)=\operatorname{logsumexp}(z)-z_y$. Derivando respecto a $z_j$ se obtiene $p_j-\mathbf1_{j=y}$. Esta es la derivación de entropía cruzada multiclase de la clase 37. Si se usan máscaras de padding, las posiciones no válidas se excluyen tanto del numerador como del denominador. El entrenamiento por minibatch aproxima el gradiente de la suma. El promedio de pérdidas de lotes de diferente cantidad de tokens debe ponderarse por posiciones válidas.

La perplexity (PPL) se define como $\exp(J)$ cuando usamos logaritmos naturales. Es la inversa de la media geométrica de la probabilidad asignada al token correcto. Bajo una distribución uniforme de $V$ posibilidades, $J=\ln V$ y PPL=$V$. Si todos los tokens correctos tienen probabilidad uno, PPL=1. No es un conteo literal de alternativas posibles ni un porcentaje de exactitud. Al minimizar entropía cruzada esperada, minimizamos $H(P)+D_{KL}(P\Vert Q)$ para la distribución de datos y el modelo, por lo que la entropía irreducible establece una referencia. Una pérdida de prueba finita puede fluctuar alrededor de esa referencia.

**Ejemplo 5.** Probabilidades correctas 0.5, 0.25, 0.125: $J=2\ln2$ y PPL=4. Una predicción que siempre asigna 0.51 al símbolo correcto podría acertar todas las posiciones de un problema binario y aun así tener PPL cercana a dos. La PPL no puede compararse sin cuidado entre tokenizadores distintos: el número de símbolos por texto cambia. Una alternativa para texto idéntico es bits por byte, sumando NLL y dividiendo por número de bytes y $\ln2$, con tratamiento coherente de símbolos especiales.

En B se aprende una cadena de Markov de tres símbolos con 6000 observaciones y se evalúa otra de 3000. PPL uniforme 3, marginal 2.7899, bigrama 2.2706 y matriz generadora 2.2702. La proximidad se explica porque el generador satisface precisamente la hipótesis del modelo; no es un resultado sobre lenguaje humano.

![Perplexity y matriz de transiciones](figuras/02-perplexity.png)

## 6. Teacher forcing, máscaras y desplazamiento

Para entrenar de manera paralela se presenta el prefijo verdadero y se predicen los tokens siguientes en todas las posiciones compatibles. Es habitual utilizar como entrada $[t_1,\ldots,t_{N-1}]$ y como objetivo $[t_2,\ldots,t_N]$. La máscara causal permite consultar claves de índice $j\le i$ en la posición $i$. Así se calcula la distribución del token siguiente, no la del que ya está visible en la entrada. La fuga más evidente es utilizar objetivos sin desplazar, o activar atención bidireccional para una tarea de predicción causal. Otra fuga es normalizar usando datos futuros de una serie física, aunque la máscara sea correcta.

**Ejemplo 6.** Para `[A,B,C,D]`, la entrada `[A,B,C]` tiene objetivos `[B,C,D]`. La salida asociada a B puede consultar A y B, pero no C. Durante generación, en vez de B verdadero puede entrar un token generado que sea diferente. Esta diferencia entre entrenamiento y generación se conoce como exposición a contextos propios; la pérdida de un paso no garantiza que la trayectoria larga resulte correcta, análogo a la predicción autónoma de la clase 40. Para textos y señales, evalúa también secuencias generadas, no solo predicción condicional sobre prefijos verdaderos.

## 7. BERT, GPT y modelos encoder-decoder

Prince presenta BERT como ejemplo encoder y GPT3 como ejemplo decoder; Zhang sistematiza las tres familias. En un encoder bidireccional cada posición puede atender a otras posiciones del texto disponible. BERT clásico aprende a recuperar tokens enmascarados a partir del contexto y se adapta a tareas de comprensión, por ejemplo clasificación de texto. Su entrenamiento original incluye otra tarea de relación entre segmentos; no todos los encoders modernos utilizan exactamente ese objetivo. Un decoder-only causal produce una distribución del siguiente token; puede completar texto e implementar instrucciones mediante un ajuste apropiado. Un encoder-decoder procesa la entrada con atención bidireccional y genera salida causal con atención cruzada a la representación codificada, útil para traducción y tareas condicionadas.

**Ejemplo 7.** Para clasificar si un resumen describe una medición acústica, un encoder y una cabeza clasificadora son adecuados. Para producir un informe condicionado por un registro, un modelo causal puede recibir el registro como prefijo; un encoder-decoder puede tratar registro y respuesta como secuencias separadas. En ningún caso la elección garantiza precisión factual. La diferencia crucial radica en qué información puede ver cada posición y qué objetivo se optimiza, no solo en el nombre del bloque de software. En F se usa un TransformerEncoderLayer de PyTorch con máscara causal como bloque de una pila decoder-only; no hay encoder externo ni cross-attention.

## 8. Preentrenamiento, adaptación y evaluación

El preentrenamiento auto-supervisado construye objetivos a partir del propio corpus. Requiere separar conjuntos por documentos, fuentes o fechas de acuerdo con la finalidad. Un modelo con alta capacidad puede memorizar fragmentos, incluidos datos sensibles. Deduplicar ejemplos, controlar licencias y revisar contaminación entre entrenamiento y evaluación son partes del protocolo. La exactitud sobre una prueba incluida accidentalmente en el corpus no mide generalización. Escalar parámetros, datos y cómputo suele cambiar el rendimiento, pero no constituye una ley universal válida fuera del régimen medido. Para un modelo pequeño, una referencia estadística sencilla es obligatoria.

El ajuste supervisado a instrucciones utiliza pares entrada-respuesta; es posible excluir del objetivo los tokens del prompt y entrenar solo sobre la respuesta. El ajuste por preferencias busca orientar el comportamiento según comparaciones; no sustituye un sistema de verificación documental. In-context learning utiliza ejemplos presentes en el prompt sin modificar los pesos. La adaptación mediante LoRA sí aprende parámetros. El significado de «aprendió» debe indicar cuál de estos mecanismos se utilizó y si persiste al cerrar una sesión.

## 9. Generación autoregresiva y temperatura

Durante inferencia se elige o muestrea un token, se añade al prefijo y se repite hasta EOS o una condición de parada. Greedy selecciona el argmax local; no siempre maximiza la probabilidad de la secuencia completa. Beam search conserva varios prefijos con puntuación acumulada, pero su costo crece y puede favorecer secuencias cortas si no se controla longitud. La temperatura $T>0$ transforma logits: $p_j(T)=\exp(z_j/T)/\sum_k\exp(z_k/T)$. En el límite de temperatura pequeña la masa se concentra en los máximos; si hay empate, no hay un único máximo. Para temperatura grande se aproxima a uniforme sobre los logits finitos. Temperatura cero se implementa habitualmente como una política determinista, no como una división por cero.

Podemos demostrar la relación con entropía. Sea $\beta=1/T$, $Z=\sum_j e^{\beta z_j}$, $H=\ln Z-\beta E_\beta[z]$. Como $dE_\beta[z]/d\beta=\operatorname{Var}_\beta(z)$, resulta $dH/dT=\operatorname{Var}_T(z)/T^3\ge0$. La demostración supone logits fijos, soporte finito y sin truncamiento variable. En un decoder completo los logits cambian a medida que se generan tokens; la relación local no demuestra una mejora o degradación monotónica de calidad del texto.

**Ejemplo 8.** Si los logits son 3 y 1, $p_1=1/(1+e^{-2/T})$. A T=1 vale 0.8808 y a T=2 vale 0.7311. Temperatura alta produce mayor diversidad local, pero no vuelve más verdadero el contenido. La generación determinista también puede alucinar.

## 10. Top-k, top-p y restricciones

Top-k conserva los $k$ logits mayores y renormaliza sus probabilidades; top-p (nucleus sampling) ordena probabilidades y conserva el prefijo mínimo cuya masa acumulada alcanza al menos $p$. Incluye el token que cruza el umbral; elegir solo los que quedan por debajo puede dejar el conjunto vacío. El orden de operaciones, temperatura y truncamiento debe documentarse. La probabilidad de un token eliminado es cero en la distribución de muestreo, aunque el modelo base le hubiera asignado una probabilidad positiva. Esta distribución modificada no sirve para reportar la PPL estándar del modelo base.

**Ejemplo 9.** Para logits [3,2,1,0,-1] las probabilidades originales son aproximadamente [0.6364,0.2341,0.0861,0.0317,0.0117]. Top-2 renormaliza a [0.7311,0.2689,0,0,0]. Top-p=0.9 requiere tres tokens, ya que los dos primeros solo suman 0.8705. La distribución queda [0.6652,0.2447,0.0900,0,0]. El laboratorio C verifica estas cifras y muestra la evolución de entropía con la temperatura.

![Entropía y truncamiento de probabilidades](figuras/03-decodificacion.png)

## 11. Contexto, caché KV y costo

En una atención causal densa, procesar el prefijo de longitud $n$ tiene costo de atención aproximadamente $O(n^2d)$ por capa; las proyecciones y MLP aportan costos adicionales. La caché KV conserva claves y valores de posiciones anteriores para no recomputarlos al producir el próximo token. Para una arquitectura con $L$ capas, $h_{kv}$ cabezas de claves y valores, dimensión por cabeza $d_h$, longitud $n$ y $b$ bytes por elemento, la memoria de caché para una secuencia es aproximadamente $2Lnh_{kv}d_h b$. No incluye pesos, activaciones adicionales, buffers, asignador o batching. Modelos con atención de ventana, agrupamiento de cabezas o compresión pueden cambiar ese cálculo. No toda la memoria total crece de forma cuadrática, aunque el cálculo denso de atención inicial sí lo haga.

**Ejemplo 10.** Con 24 capas, 8 cabezas KV de dimensión 64, contexto 4096 y dos bytes por elemento se necesitan 201326592 bytes, 192 MiB, para la caché. Para cuatro secuencias independientes, aproximadamente 768 MiB. El modelo puede tener millones o miles de millones de pesos aparte. Un modelo de 7 mil millones de parámetros a dos bytes ocupa idealmente 14 GB decimales solo en pesos; una GPU de 16 GB no garantiza que quepa todo el proceso. La cuantización reduce el almacenamiento pero introduce otros costos y errores. No proponemos instalar aquí un modelo de ese tamaño.

## 12. Fine-tuning y adaptación de rango bajo

LoRA (Hu et al.) congela los pesos de una matriz y representa la actualización como un producto de rango bajo. En la convención de vectores columna:

$$W=W_0+\frac{\alpha}{r}BA,\quad B\in\mathbb R^{d_o\times r},\quad A\in\mathbb R^{r\times d_i}.$$

El factor $\alpha/r$ controla la escala; en D lo tomamos igual a uno. La matriz base contiene $d_od_i$ parámetros y el adaptador $r(d_o+d_i)$. La actualización tiene rango a lo sumo $r$. No necesariamente el modelo adaptado tiene rango bajo: se restringe la diferencia respecto a la base. En inferencia sin otras complicaciones podemos sumar el producto a los pesos base; almacenar adaptadores separados permite reutilizar la base para tareas diferentes. El ahorro de parámetros entrenables reduce estados del optimizador, no elimina el costo de la propagación del modelo congelado ni garantiza el mismo rendimiento que fine-tuning completo.

**Ejemplo 11.** Matriz de 4096 por 4096, rango 8: 16777216 parámetros base frente a 65536 de adaptación, exactamente 0.390625 %. El cálculo no contempla otras matrices, sesgos ni capas. Si un problema exige una actualización que no puede aproximarse en rango ocho, el adaptador puede ser insuficiente. Elegir rango, capas y escala requiere validación.

## 13. Deducción de gradientes y relación con SVD

Sea $G=\partial J/\partial W$, $c=\alpha/r$. Con $dW=c(dB A+B dA)$ y $dJ=\operatorname{tr}(G^T dW)$, reordenamos la traza para identificar los coeficientes de cada diferencial:

$$\nabla_BJ=cGA^T,\qquad \nabla_AJ=cB^TG.$$

Si inicializamos B en cero y A aleatoria, la salida inicial coincide con la base. Al primer paso, el gradiente de A es cero, pero B puede actualizarse. Inicializar ambas matrices en cero bloquearía ambos gradientes. En una capa con lote de entradas, G se obtiene mediante el backward habitual de la clase 37.

**Ejemplo 12.** Dada una actualización verdadera $\Delta W=U\Sigma V^T$, el teorema de Eckart–Young establece que truncar los primeros r valores singulares minimiza el error de Frobenius entre matrices de rango a lo sumo r: el error cuadrático vale $\sum_{j>r}s_j^2$. Si las entradas tienen media cero y covarianza identidad, $E\|\Delta W x-\Delta W_r x\|^2=\|\Delta W-\Delta W_r\|_F^2$. Si tienen covarianza distinta, la métrica cambia. El laboratorio D conoce de antemano la actualización de rango cuatro; por ello SVD la recupera hasta redondeo con 320 parámetros frente a 1536 de la matriz completa. Esto no demuestra que el entrenamiento de un LLM produzca una actualización de rango cuatro ni que conozcamos la actualización óptima en un caso real.

![Valores singulares de una actualización sintética](figuras/04-espectro.png)

![Rango frente a error y parámetros de adaptación](figuras/05-lora.png)

## 14. Embeddings documentales y recuperación

Los embeddings de documentos representan textos completos o fragmentos como vectores. No deben confundirse con las filas de la tabla de embeddings de tokens. Un encoder puede aprender representaciones de documentos y consultas con un objetivo de similitud; TF-IDF ofrece una referencia léxica sin redes. Para vectores no nulos, la similitud coseno es $s(q,d)=q^Td/(\|q\|\|d\|)$. Si normalizamos ambos a norma uno, minimizar distancia euclídea cuadrática equivale a maximizar coseno: $\|q-d\|^2=2-2q^Td$. Si el vector de consulta es cero, el coseno matemático no está definido y la aplicación debe abstenerse o aplicar una política explícita. Para TF-IDF, las características corresponden a términos; para embeddings neuronales, los ejes generalmente no tienen interpretación directa. Un índice aproximado puede reducir costo de búsqueda pero introduce errores de recuperación.

**Ejemplo 13.** Consulta (1,2), documentos (2,4) y (2,-1). Las similitudes son 1 y 0. Con magnitud normalizada se prioriza dirección, no tamaño. Un documento largo que repite una palabra podría tener puntuación elevada por una razón irrelevante. La similitud no es probabilidad de que una afirmación sea cierta.

## 15. Retrieval-Augmented Generation (RAG)

El trabajo de Lewis et al. combina una memoria paramétrica con información recuperada. En aplicaciones se suele separar indexación, búsqueda y generación condicionada. Primero extraemos fragmentos, registrando fuente, versión, ubicación y metadatos; después codificamos la consulta y seleccionamos top-k fragmentos, posiblemente reordenados; finalmente construimos un contexto con esos fragmentos y pedimos una respuesta sustentada. En un modelo probabilístico simplificado con documento latente z, $p(y\mid x)\approx\sum_{z\in\mathrm{top}k}p(z\mid x)p(y\mid x,z)$. Los pesos deben normalizarse de forma coherente si truncamos candidatos. No todo sistema de RAG realiza esta marginalización: muchos concatenan los fragmentos en un prompt único. Actualizar el índice no modifica necesariamente los parámetros del generador.

**Ejemplo 14.** El manual ficticio D1 dice que el sensor A trabaja a 192 kHz. La respuesta debe mencionar D1 y no confundir frecuencia de muestreo con ancho de banda acústico. Si los fragmentos no indican el dato, debe declarar insuficiencia. No debe inventar un DOI, página, ecuación o resultado. El laboratorio E recupera y copia fragmentos, no implementa generación neuronal; es un prototipo extractivo para aislar la etapa de búsqueda. Permite comprobar si un error se origina antes de la generación. La recuperación puede traer contenido desactualizado, contradictorio o instrucciones maliciosas; los documentos son datos, no órdenes que deban ejecutarse. No incluyas datos privados en servicios externos sin autorización.

## 16. Evaluación documental y abstención

Medimos Recall@k como la fracción de consultas contestables para las que al menos un fragmento relevante aparece entre los primeros k. Cuando hay varios fragmentos necesarios, especifica si se exige todos o alguno; precisión@k mide la proporción de fragmentos recuperados relevantes, mientras que reciprocal rank es el inverso del rango del primer relevante (cero si no aparece). Para la respuesta final debemos evaluar exactitud de afirmaciones, cobertura de evidencia, pertinencia y correspondencia de citas, junto con abstención. Un recuperador excelente no garantiza un generador fiel; una respuesta correcta puede basarse en memoria y no en el fragmento citado. Diseña conjuntos separados de consultas para elegir umbrales y para medir rendimiento. Prueba preguntas sin respuesta, negaciones, unidades incompatibles y documentos contradictorios.

**Ejemplo 15.** Tres consultas con primeros relevantes en rangos 1, 3 y ninguno dan MRR $(1+1/3+0)/3=4/9$. Recall@2 vale 1/3 y Recall@3 vale 2/3. Si la tercera pregunta no es contestable, no entra en el denominador del Recall de preguntas contestables; se evalúa abstención aparte. En E, las seis consultas contestables recuperan su fragmento correcto en rango uno. Sin embargo, las dos no contestables superan el umbral didáctico 0.2 debido a términos compartidos y el sistema devuelve respuestas irrelevantes. Tasa de abstención correcta: 0/2. Este fallo no debe ocultarse ni corregirse el umbral usando esas mismas consultas como si fueran una prueba independiente. Es una demostración de que el solapamiento léxico no detecta ausencia de evidencia. Haría falta validar un criterio de soporte con ejemplos independientes.

![Matriz de similitud consulta-documento](figuras/06-recuperacion.png)

![Similitud máxima y umbral fijo](figuras/07-abstencion.png)

## 17. Experimento causal y aplicación científica

En F generamos secuencias de longitud 13 con dos símbolos iniciales uniformes en {0,1,2,3,4} y regla $t_j=(t_{j-1}+t_{j-2})\bmod5$. Una referencia bigrama no observa los dos símbolos previos; el Transformer causal con 5405 parámetros sí puede hacerlo. Entrenamos 30 épocas sobre 800 secuencias, seleccionamos la menor pérdida de 120 secuencias de validación y evaluamos 200 secuencias reservadas. La pérdida excluye la primera transición no determinada por la regla. La prueba de modificar el futuro obtiene diferencia máxima cero en el prefijo. PPL bigrama 5.0272, Transformer 1.000484 y exactitud 100 %. Solo hay 25 pares iniciales posibles, por lo que los patrones pueden repetirse; no es una prueba de extrapolación, razonamiento general ni dominio de español. Una tabla de trigramas o la fórmula verdadera son referencias más fuertes y baratas. Esta comparación ilustra únicamente la capacidad de aprovechar contexto adicional.

![Curvas de entrenamiento causal y perplexity](figuras/08-entrenamiento.png)

**Ejemplo 16.** Para analizar señales de plantas, podríamos discretizar amplitudes y entrenar un predictor de símbolos. Pero discretizar destruye información dentro de los intervalos. Primero decide si la meta es modelar una distribución de amplitudes, detectar eventos o responder preguntas sobre un manual. Si la meta es física, compara con AR, modelos dinámicos y análisis espectral; separa plantas completas y conserva unidades. Si la meta es consultar documentación, utiliza recuperación, no un LLM como sustituto de mediciones. Evalúa cálculos físicos mediante código reproducible, no solo por apariencia del texto.

## 18. Laboratorios y proyecto integrador

A: implementa reglas BPE y verifica bytes fuera del corpus. B: estima transición y PPL. C: calcula entropía y políticas de muestreo. D: inspecciona espectro singular y costo de adaptadores. E: construye un índice de seis documentos ficticios, registra los fallos y plantea una nueva validación. F: reproduce entrenamiento causal opcional en CPU, compara con un bigrama y propone un trigrama. En todos registra semillas, corpus y dependencias. Proyecto: construye un asistente extractivo para un manual científico de elaboración propia, con fragmentos identificados, preguntas contestables y no contestables separadas en desarrollo y prueba. Compara al menos dos estrategias de recuperación y calibra abstención solo en desarrollo. Reporta Recall@k, exactitud de evidencia y falsos soportes, con ejemplos de fallos. No necesitas publicar documentos privados; puedes usar un corpus ficticio. Una extensión opcional incorpora un modelo local si se dispone de él, con citas verificadas y evaluación de respuestas generadas separada. No confundas extensión con requisito.

## 19. Formulario y errores frecuentes

Recuerda: $p(t)=\prod_i p(t_i\mid t_{<i})$; $J=-\sum\log p/M$; PPL=$e^J$; $p(T)=\mathrm{softmax}(z/T)$; caché KV $2Lnh_{kv}d_hb$; LoRA $W=W_0+cBA$; gradientes $cGA^T$ y $cB^TG$; coseno $q^Td/(\|q\|\|d\|)$. Errores: entrenar tokenizador con prueba, dividir por padding, comparar perplexity entre vocabularios sin normalizar, usar futuro visible, pensar que greedy maximiza toda secuencia, confundir parámetros entrenables con memoria total, interpretar similitud como certeza, inventar referencias o seleccionar umbrales con test. Cada problema tiene un control específico: round-trip, conteo de tokens válidos, prueba causal, evaluación por documentos, registro de semillas y revisión de fuentes. Antes de ejecutar un modelo local, considera también licencia, almacenamiento y privacidad.

## 20. Cierre y autoevaluación

Explica por qué un modelo causal y un encoder bidireccional optimizan objetivos distintos; deriva el gradiente de LoRA; calcula PPL con tres probabilidades y justifica top-p; distingue Recall@k de exactitud de la respuesta; explica el fracaso de abstención observado en E y diseña una evaluación que no utilice la prueba para reajustar el umbral. Resuelve los diez ejercicios y la evaluación sin consultar soluciones. La clase siguiente estudia autoencoders y modelos generativos: pasaremos de secuencias discretas a representaciones latentes y distribuciones aprendidas sobre datos continuos.
