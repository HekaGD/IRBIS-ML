# Clase 42 — Mecanismos de atención y Transformers

Módulo IV · Unidad 18 · 12–14 horas sugeridas

## 0. Ruta de aprendizaje

Comenzamos el módulo de IA avanzada y generativa. El mecanismo de atención será una herramienta transversal: aparece en lenguaje, visión, predicción temporal, modelos generativos y aprendizaje sobre sistemas de partículas. No estudiaremos todavía el entrenamiento de un gran modelo lingüístico; nuestro objetivo es comprender la operación que transforma una colección de representaciones en otra, sus derivadas y sus limitaciones. Al terminar deberás poder construir una capa de atención desde cero, justificar las dimensiones de sus parámetros, demostrar su simetría, programar una máscara causal y diagnosticar una evaluación incorrecta. Recupera la regresión por kernels de la Clase 27, softmax y backpropagation de la Clase 37, LayerNorm de la Clase 38 y las conexiones residuales de la Clase 41. La bibliografía base es Prince, capítulo 12, y Zhang et al., capítulo 11. Las pruebas numéricas y aplicaciones físicas son elaboraciones didácticas propias.

## 1. De la recurrencia a la atención

Una RNN procesa la entrada en una sucesión de estados. Si el primer elemento influye sobre el último, la información debe atravesar muchos pasos de la recurrencia. En una CNN, la distancia entre posiciones que pueden interactuar depende del campo receptivo. La atención global construye conexiones entre todas las posiciones de una secuencia en una sola capa: una posición puede utilizar información distante sin esperar a que atraviese muchas capas. Las conexiones dependen de las representaciones actuales, no únicamente de la distancia entre índices. Esto no equivale a memoria ilimitada: una representación finita y una cantidad finita de contexto siguen limitando la información disponible.

Imagina medir un sistema con un sensor principal y varios sensores auxiliares. La medida actual de un sensor puede ayudar a decidir cuáles observaciones históricas son relevantes. Una atención no es simplemente la media de los sensores: calcula pesos distintos para cada consulta. Sin embargo, compartir parámetros entre posiciones no convierte automáticamente la arquitectura en un modelo de la evolución física. Debemos imponer las restricciones de causalidad y diseñar la entrada para que sus unidades y tiempos sean significativos.

**Ejemplo 1.** Para una secuencia de 100 muestras, una CNN de kernel 3, stride 1 y sin dilatación necesita 50 capas para cubrir una extensión de 101 muestras; una capa de atención global permite la interacción directa entre las 100. Una RNN puede usar todas las anteriores en un estado, pero con una ruta temporal de hasta 99 pasos. La longitud de ruta no mide por sí sola el tiempo de cómputo ni la calidad de la predicción.

## 2. Tokens, embeddings y representación

Un token es una unidad de procesamiento: puede ser una palabra, un fragmento de palabra, una muestra temporal, una ventana espectral o un parche de imagen. Un identificador discreto $i$ se transforma mediante una tabla $E\in\mathbb R^{V\times d}$ en una fila $E_i$, donde $V$ es el tamaño del vocabulario. En una señal continua con $c$ canales podemos usar $x_iW_e+b_e$, con $W_e\in\mathbb R^{c\times d}$. La dimensión $d$ del modelo no tiene por qué coincidir con el número de mediciones originales. Esta transformación permite que todas las posiciones compartan una misma interfaz algebraica.

Una tabla de embeddings es entrenable: los índices no son coordenadas geométricas, y sus distancias no tienen significado antes del aprendizaje. En contraste, una codificación continua de temperatura, tiempo o frecuencia puede conservar información cuantitativa explícita. Si escalamos el tiempo a segundos y luego a milisegundos, debemos ajustar la escala de la representación. No conviene convertir magnitudes continuas en categorías arbitrarias sin considerar la pérdida de resolución.

**Ejemplo 2.** Una tabla de 2000 símbolos y dimensión 64 tiene 128 000 parámetros. Una proyección de tres canales físicos a 64, con sesgo, contiene $3\cdot64+64=256$. La primera tabla memoriza representaciones para índices; la segunda transforma cualquier vector continuo de tres canales. Ambas producen una matriz de tamaño $n\times64$ para una secuencia de $n$ elementos.

## 3. Consultas, claves y valores

En atención, una consulta $q$ especifica qué información busca una posición; una clave $k_j$ permite comparar cada elemento disponible; un valor $v_j$ es la información que se transporta. Para $n_q$ consultas y $n_k$ claves escribimos $Q\in\mathbb R^{n_q\times d_k}$, $K\in\mathbb R^{n_k\times d_k}$ y $V\in\mathbb R^{n_k\times d_v}$. Los espacios de comparación y contenido pueden diferir. Dos claves parecidas pueden transportar valores diferentes.

Definimos una puntuación $s_{ij}=a(q_i,k_j)$, la normalizamos por fila y formamos $o_i=\sum_j\alpha_{ij}v_j$. La atención con producto escalar usa $a(q,k)=q^Tk$; la aditiva usa, por ejemplo, $w^T\tanh(W_q q+W_k k+b)$ en convención de vectores columna. La segunda aprende una función de similitud no lineal. En ambas, una consulta puede compararse contra muchas claves. No hay obligación de que las consultas pertenezcan al mismo conjunto que las claves.

**Ejemplo 3.** Una consulta de un detector de picos puede ser $q=(1,0)$, claves $k_1=(2,0)$ y $k_2=(0,2)$, con valores $v_1=10$, $v_2=30$. La primera clave es más compatible; la salida quedará más cerca de 10. El valor más alto no es necesariamente el más relevante porque la puntuación no utiliza directamente la magnitud del valor.

## 4. Softmax y atención escalada

La operación central es

$$S=\frac{QK^T}{\sqrt{d_k}},\quad A=\operatorname{softmax}_{\rm fila}(S),\quad O=AV.$$

Cada fila satisface $\alpha_{ij}=e^{s_{ij}}/\sum_r e^{s_{ir}}$ y $\sum_j\alpha_{ij}=1$. El producto $QK^T$ tiene dimensión $n_q\times n_k$ y la salida $n_q\times d_v$. Cada salida antes de la proyección final está en la envolvente convexa de los valores. Esto no restringe toda la red a esa envolvente: las proyecciones lineales y las ramas residuales pueden alterar magnitudes y direcciones.

Para evitar overflow calculamos $m_i=\max_j s_{ij}$ y sustituimos $s_{ij}$ por $s_{ij}-m_i$. El cociente no cambia porque el factor $e^{-m_i}$ se cancela. No se normaliza sobre las consultas: hacerlo por columnas cambiaría el significado del resultado. Con puntuaciones iguales, cada clave recibe el mismo peso. Con diferencias grandes, el peso se concentra en la clave dominante; en el límite se aproxima una selección discreta, aunque el softmax con logits finitos sigue siendo diferenciable.

**Ejemplo 4.** Sean dos claves con logits 2 y 0. Sus pesos son aproximadamente 0.880797 y 0.119203. Si sus valores son 10 y 30, la salida es 12.38406. Si sumamos 1000 a ambas puntuaciones, el resultado matemático permanece idéntico, pero calcular las exponenciales directamente puede fallar.

![Pesos y salida de una atención rectangular](figuras/01-qkv.png)

## 5. Deducción estadística del factor de escala

Supongamos que las componentes $q_l,k_l$ son independientes entre sí y entre pares, de esperanza cero y varianza unitaria. Para $s=q^Tk=\sum_l q_l k_l$, $E[q_lk_l]=0$ y $E[(q_lk_l)^2]=E[q_l^2]E[k_l^2]=1$. Las covarianzas cruzadas se anulan bajo las hipótesis indicadas. Entonces $\operatorname{Var}(s)=d_k$. Dividir por $\sqrt{d_k}$ produce varianza uno. Este razonamiento es una motivación de escala, no una identidad universal para representaciones entrenadas, que pueden presentar correlaciones y normas muy distintas.

El Jacobiano de softmax tiene elementos $\partial a_i/\partial s_j=a_i(\delta_{ij}-a_j)$. Si una fila se acerca a una distribución degenerada, muchos términos del Jacobiano son pequeños. Por eso una escala descontrolada puede dificultar la optimización. La entropía $H(a)=-\sum a_j\ln a_j$ mide la dispersión, con máximo $\ln n_k$ cuando los pesos son uniformes. Alta entropía tampoco es automáticamente deseable: una consulta puede necesitar un elemento muy específico. Una temperatura $\tau>0$ aplicada a las puntuaciones controla la concentración, pero requiere evaluación.

**Ejemplo 5.** Con $d_k=256$, la desviación típica sin escalar es 16, y escalada es uno bajo el modelo independiente. En el laboratorio B, con $d_k=1024$ y 16 claves, las entropías medias fueron 0.0962 y 2.3631 nats sin y con escala, respectivamente. El máximo posible es $\ln16\approx2.773$. Esta diferencia confirma el mecanismo en esa simulación, no una propiedad exacta de cualquier Transformer.

![Desviación de logits y entropía simuladas](figuras/03-escala.png)

## 6. Backpropagation matricial de atención

Sean $G=\partial J/\partial O$ y $c=\sqrt{d_k}$. El diferencial de $O=AV$ es $dO=dA\,V+A\,dV$. Usando $dJ=\operatorname{tr}(G^TdO)$ y reordenando la traza, obtenemos

$$G_V=A^TG,\qquad G_A=GV^T.$$

Aplicamos el Jacobiano de softmax independientemente en cada fila. Su producto vector-Jacobiano puede expresarse sin formar una matriz tridimensional: $G_{S,ij}=A_{ij}(G_{A,ij}-\sum_r A_{ir}G_{A,ir})$. La suma de cada fila de $G_S$ es cero, consecuencia de la invariancia frente a sumar una constante. Para una máscara fija, las entradas bloqueadas tienen peso y derivada cero.

Ahora $dS=(dQ\,K^T+Q\,dK^T)/c$. Sustituyendo y reorganizando,

$$G_Q=G_SK/c,\qquad G_K=G_S^TQ/c.$$

Para self-attention con $Q=XW_Q$, $K=XW_K$, $V=XW_V$ debemos acumular todas las contribuciones al adjunto de $X$: $G_X=G_QW_Q^T+G_KW_K^T+G_VW_V^T$, y además las rutas residuales si existen. Las matrices de pesos reciben $X^TG_Q$, $X^TG_K$ y $X^TG_V$. Esto recupera la regla de la cadena de Clase 37: el mismo tensor participa en tres ramas. No confundas el adjunto respecto a $A$ con el de $S$; omitir el Jacobiano de softmax produce gradientes incorrectos.

**Ejemplo 6.** Con una sola consulta, $A=(0.25,0.75)$, $V=(2,6)^T$, y pérdida $J=O$, $O=5$, $G_A=(2,6)$ y $G_S=(-0.75,0.75)$. Los dos elementos suman cero. El laboratorio A verifica todos los elementos de Q, K y V mediante diferencias finitas centrales y obtiene errores relativos inferiores a $4.20\times10^{-11}$ para el problema concreto.

![Verificación numérica de los tres adjuntos](figuras/02-gradientes.png)

## 7. Self-attention y cross-attention

En self-attention, las tres matrices se calculan a partir de la misma secuencia $X\in\mathbb R^{n\times d}$:

$$Q=XW_Q,\quad K=XW_K,\quad V=XW_V.$$

Con $W_Q,W_K\in\mathbb R^{d\times d_k}$ y $W_V\in\mathbb R^{d\times d_v}$, los parámetros se reutilizan para todos los tokens. Self-attention puede ser bidireccional, local o causal. No es necesario que $W_Q=W_K$: la interacción de una posición con otra no tiene por qué ser simétrica. Incluso si $S$ es simétrica, normalizar por filas puede producir una matriz $A$ no simétrica.

En cross-attention la consulta proviene de una secuencia $X$ y las claves y valores de otra $Y$. Por ejemplo, la representación de una consulta sobre un instante podría atender a mediciones de distintos sensores en tiempos anteriores. En un traductor, el decoder consulta representaciones del encoder. El número de consultas puede diferir del número de claves; la salida sigue teniendo tantas filas como consultas. Es importante que cada clave esté alineada con su valor: una permutación distinta de las claves y valores rompe el significado de la agregación.

**Ejemplo 7.** Con 12 consultas de dimensión 32 y 80 registros de claves y valores, el mapa de atención tiene $12\times80=960$ pesos. Si $d_v=16$, la salida es $12\times16$. Permutar los 80 registros conjuntamente no cambia ninguna salida, en ausencia de máscaras o posiciones que queden fijas.

## 8. Máscaras y causalidad

Una máscara aditiva $M$ contiene cero para pares permitidos y $-\infty$ para los prohibidos. La atención utiliza $\operatorname{softmax}(S+M)$. Para predicción causal, $M_{ij}=0$ si $j\le i$ y $-\infty$ si $j>i$. La diagonal se permite porque la salida en $i$ puede representar la predicción de $i+1$. Si la etiqueta en $i$ es el valor actual que está presente en la entrada, esa convención no evita fuga. Debe verificarse la alineación de entradas y etiquetas.

Una máscara de padding evita consultar posiciones de relleno en secuencias de diferente longitud. Puede ser necesario excluir también las consultas de padding al calcular la pérdida o un promedio global. Si todas las claves están prohibidas, softmax no está definido: evita dichas filas o define explícitamente un resultado y su gradiente. Un número negativo muy grande puede aproximar el bloqueo, pero el valor apropiado depende de la precisión numérica. En nuestro código NumPy, True significa permitido; en `nn.MultiheadAttention` una máscara booleana True significa bloqueado. Comprueba siempre la API concreta.

**Ejemplo 8.** Para cuatro posiciones, las filas de la máscara causal permiten 1, 2, 3 y 4 claves. Hay diez pares permitidos de dieciséis. Cambiar los elementos tercero y cuarto no puede alterar las dos primeras salidas de una capa causal si el preprocesamiento también es causal. En el laboratorio C cambiamos el futuro y obtenemos diferencia cero en el prefijo causal, mientras que la atención bidireccional sí cambia.

![Atención bidireccional y causal](figuras/04-mascara.png)

## 9. Equivarian­cia ante permutaciones

Sea $P$ una matriz de permutación, de modo que $P^TP=I$. Para self-attention sin codificación posicional ni máscara dependiente del índice, cambiar $X$ por $PX$ transforma $Q,K,V$ en $PQ,PK,PV$. Por ello $S'=PSP^T$. El softmax por fila conmuta con las permutaciones de filas y columnas: $A'=PAP^T$. Finalmente $O'=PAP^TPV=PO$. Una MLP por posición, residual y LayerNorm por token preservan esta propiedad. Si después usamos una media de todas las filas, la salida es invariante a la permutación. La misma demostración funciona con una máscara que se permuta conjuntamente, no con una máscara causal fija.

En lenguaje, «A antes que B» y «B antes que A» poseen los mismos símbolos pero significados diferentes. Un encoder sin posición seguido de promedio no puede distinguir las dos secuencias; más parámetros y más épocas no solucionan una imposibilidad de representación. En conjuntos de partículas, en cambio, la invariancia ante renombrar partículas puede ser deseable. La estructura matemática adecuada depende del sistema que estudiamos.

**Ejemplo 9.** Un conjunto de seis sensores no tiene un orden físico intrínseco si cada nodo lleva su ubicación. Permutar los registros conjuntamente no debería modificar una estimación global. Para una señal sí importa si un pulso ocurre antes o después de otro. La práctica C verifica la equivariancia con error máximo $4.44\times10^{-16}$.

## 10. Codificación posicional sinusoidal

Para $d$ par se define $P_{t,2j}=\sin(t\omega_j)$ y $P_{t,2j+1}=\cos(t\omega_j)$, con $\omega_j=10000^{-2j/d}$. Se suma $P$ a los embeddings. Cada par utiliza una frecuencia distinta, permitiendo distinguir variaciones rápidas y lentas. Para un desplazamiento $\Delta$,

$$\begin{pmatrix}\sin((t+\Delta)\omega)\\\cos((t+\Delta)\omega)\end{pmatrix}=\begin{pmatrix}\cos(\Delta\omega)&\sin(\Delta\omega)\\-\sin(\Delta\omega)&\cos(\Delta\omega)\end{pmatrix}\begin{pmatrix}\sin(t\omega)\\\cos(t\omega)\end{pmatrix}.$$

El desplazamiento es una transformación lineal ortogonal en cada par. Además, el producto escalar de los vectores posicionales en $t$ y $s$ suma términos $\cos((t-s)\omega_j)$, que dependen solo de la diferencia. Esto explica por qué las posiciones sinusoidales facilitan representar desplazamientos relativos. No garantiza que la red aprenda esa relación ni que generalice a longitudes nunca vistas. Otras opciones incluyen embeddings absolutos aprendidos, sesgos relativos y rotaciones dependientes de posición (RoPE, introducción conceptual). Si las medidas no son equiespaciadas, la posición del índice no basta para describir el tiempo físico: incorpora los tiempos reales con una escala razonada.

**Ejemplo 10.** Para $\omega=1$, el vector en $t=0$ es $(0,1)$; al desplazar $\pi/2$ se transforma en $(1,0)$. La norma permanece uno. En el laboratorio D verificamos el operador para 32 canales y desplazamiento 7 con error máximo $5.39\times10^{-15}$.

![Codificación posicional de múltiples frecuencias](figuras/05-posicion.png)

## 11. Atención multicabeza

Cada cabeza $r$ posee sus propias proyecciones $W_Q^r,W_K^r,W_V^r$ y calcula $H_r=\operatorname{Att}(XW_Q^r,XW_K^r,XW_V^r)$. Las salidas se concatenan y proyectan:

$$\operatorname{MHA}(X)=[H_1\;H_2\;\cdots\;H_h]W_O.$$

En una configuración común, $d_k=d_v=d/h$ para $h$ cabezas, con $h$ divisor de $d$. Las proyecciones totales Q, K, V y O contienen $4d^2$ pesos (más $4d$ sesgos si se incluyen). Más cabezas no implica necesariamente más parámetros, ya que se puede reducir la dimensión de cada cabeza. Una cabeza podría detectar relaciones locales y otra relaciones lejanas, pero no se garantiza una especialización interpretable. Las cabezas pueden ser redundantes y sus contribuciones se mezclan mediante $W_O$.

**Ejemplo 11.** Para $d=128$ y ocho cabezas, cada una tiene dimensión 16. MHA tiene 65 536 pesos y, con sesgos, 66 048 parámetros. El mapa de atención conceptual para 200 tokens tiene $8\cdot200^2=320000$ entradas, independientemente del número de parámetros. La figura siguiente muestra dos patrones diseñados manualmente para ilustrar localidad y retardo, no cabezas aprendidas de un modelo real.

![Dos patrones de atención construidos](figuras/06-cabezas.png)

## 12. Arquitectura de un bloque Transformer

Un bloque combina dos subcapas: atención y una red feed-forward por posición. La primera mezcla información entre posiciones; la segunda transforma los canales de cada posición independientemente. Un bloque post-norm típico es $U=\operatorname{LN}(X+\operatorname{MHA}(X))$, $Y=\operatorname{LN}(U+\operatorname{FFN}(U))$. FFN puede ser $\phi(UW_1+b_1)W_2+b_2$, con un ancho intermedio $d_f$. Una variante pre-norm aplica LayerNorm antes de cada rama residual: $U=X+\operatorname{MHA}(\operatorname{LN}(X))$, $Y=U+\operatorname{FFN}(\operatorname{LN}(U))$. Las variantes no son algebraicamente equivalentes. Recupera la Clase 41 para entender la ruta de identidad y la Clase 38 para las dimensiones de normalización. Si el dropout está activo durante entrenamiento, utiliza modo evaluación para inferencia determinista.

**Ejemplo 12.** Con $d=64$ y $d_f=256$, FFN contiene $2\cdot64\cdot256+256+64=33088$ parámetros; MHA con sesgos contiene 16 640. Dos LayerNorm afines añaden $4d=256$. Un bloque tiene 49 984 parámetros antes de embeddings, cabeza final y otros componentes. El tamaño de la secuencia no aparece en este conteo.

## 13. Encoder, decoder y generación

Un encoder bidireccional transforma toda una entrada disponible en representaciones contextualizadas. Puede utilizar una cabeza de clasificación por token o una agregación global. Un decoder autoregresivo usa atención causal y representa la distribución del token siguiente. En un encoder-decoder, cada bloque del decoder suele incluir atención causal interna y cross-attention a la salida del encoder. El encoder puede leer toda la entrada fuente, siempre que esté disponible al momento de predecir. El entrenamiento autoregresivo minimiza $-\sum_t\ln p_\theta(x_{t+1}\mid x_{\le t})$. Durante entrenamiento se conocen los tokens verdaderos y se pueden procesar las posiciones en paralelo con máscaras; durante generación se deben producir tokens sucesivamente. El error puede acumularse en generación, como el rollout de Clase 40.

Prince presenta BERT como ejemplo de encoder, GPT-3 como ejemplo de decoder y traducción como encoder-decoder. Aquí no estudiaremos sus configuraciones de escala ni entrenaremos un LLM. Una atención aislada no es un Transformer completo; faltan capas, normalizaciones, residual, entrada/salida y un objetivo. Un Transformer tampoco es automáticamente generativo: puede usarse para regresión o clasificación.

**Ejemplo 13.** Con la secuencia [inicio, A, B, C], las entradas [inicio, A, B] predicen [A, B, C]. Si el token B participa directamente en la entrada que predice B, el modelo puede copiarlo en lugar de aprender la distribución condicional. La máscara triangular no corrige esa alineación errónea.

## 14. Complejidad, contexto y cache

Para longitud $n$ y ancho $d$, las proyecciones cuestan del orden de $nd^2$. La atención densa calcula del orden de $n^2d$ operaciones y, si materializa todos los mapas, requiere del orden de $hn^2$ elementos de memoria. La FFN cuesta del orden de $ndd_f$. Una implementación eficiente puede evitar materializar todo el mapa simultáneamente, sin cambiar el objetivo exacto ni necesariamente el orden del cómputo aritmético. La atención local reduce los pares evaluados a aproximadamente $nw$ para ventana $w$, pero pierde interacción global directa. La cache de claves y valores en generación causal permite reutilizar proyecciones pasadas; ocupa memoria creciente con la longitud y no elimina el costo de comparar cada nueva consulta con el contexto disponible. Estas son estimaciones de operaciones y memoria, no predicciones de rendimiento real de hardware.

**Ejemplo 14.** Para ocho cabezas y 4096 posiciones, un mapa explícito float32 contiene $8\cdot4096^2\cdot4=536870912$ bytes, es decir, 512 MiB por elemento del lote y por capa, solo para los pesos. No incluye activaciones, gradientes, otros tensores ni reservas. Duplicar la longitud cuadruplica esta cantidad. La aproximación local de ancho 128 tendría un número de pares mucho menor, pero cambia la información accesible.

## 15. Aplicación física: atención como suavizado

Zhang conecta atención con regresión Nadaraya–Watson. Para mediciones $y_j$ en tiempos $t_j$ y consulta $t$, una puntuación gaussiana $s_j=-(t-t_j)^2/(2h^2)$ produce $\hat y(t)=\sum_j\operatorname{softmax}(s)_j y_j$. Es una combinación convexa de medidas. El ancho de banda $h$ expresa una escala temporal: cuando es pequeño, la atención favorece observaciones cercanas; cuando es grande, promedia sobre una región más amplia. Si elegimos $h$ mirando la prueba, la evaluación pierde independencia. Podemos seleccionar el ancho con validación y analizar por separado interpolación y extrapolación.

**Ejemplo 15.** Con tiempos 0 y 2 s, valores 4 y 8, consulta 1 s y $h=0.5$ s, ambas puntuaciones son iguales y la predicción vale 6. Para una consulta muy lejos del soporte, la clave más próxima domina; no aparece por sí misma una ley dinámica. En laboratorio E reconstruimos $x(t)=e^{-0.17t}\cos(2.4t)$ mediante observaciones irregulares y ruidosas. El ancho de banda seleccionado es 0.1 s y obtenemos RMSE 0.06406 dentro del intervalo 0–6 s y 0.21694 fuera hasta 9 s. La malla utiliza una referencia analítica sintética, no nuevas mediciones independientes. La práctica es un suavizador bidireccional, no una predicción causal ni un Transformer entrenado.

![Reconstrucción y extrapolación de una señal amortiguada](figuras/07-fisica.png)

## 16. Experimento de orden y PyTorch

En laboratorio F implementamos un pequeño encoder con embeddings continuos de dimensión 24, cuatro cabezas, FFN de ancho 48, dos LayerNorm y una salida binaria sobre la media temporal. Las secuencias tienen longitud 12, exactamente un símbolo +1 y uno −1. La clase indica cuál aparece primero. Comparamos el mismo bloque sin posición y con posición sinusoidal. Los conjuntos se generan independientemente con 1000, 250 y 400 secuencias; pueden repetirse patrones entre conjuntos porque existen solo 132 arreglos. Se conserva el estado que minimiza la pérdida de validación. Cada modelo tiene 4970 parámetros entrenables, y la matriz posicional fija es un buffer sin gradiente. La tarea aísla una limitación de simetría, no mide generalización composicional ni extrapolación a longitudes nuevas.

**Ejemplo 16.** Invertir la secuencia intercambia la etiqueta, pero la salida de un encoder sin posición y con promedio no cambia. El experimento obtiene exactitud balanceada 0.5 sin posición y 1.0 con ella. El error máximo al invertir las primeras ocho secuencias del modelo sin posición es aproximadamente $1.19\times10^{-7}$, atribuible a precisión finita. La atención de PyTorch con máscara causal da error cero en el prefijo al cambiar las entradas futuras. Una sola semilla y una tarea pequeña no justifican afirmaciones sobre todos los Transformers.

![Entrenamiento y prueba del encoder pequeño](figuras/08-orden.png)

## 17. Diseño experimental e interpretación

En una investigación de emisiones acústicas, podemos tokenizar ventanas temporales o bandas espectrales. Debemos decidir qué información está disponible al instante de la predicción. Una normalización de la señal con media de toda una grabación puede utilizar muestras futuras, incluso si la atención está enmascarada. Separar plantas, sesiones o dispositivos completos antes de construir ventanas evita que segmentos vecinos de una misma medición contaminen la prueba. Si la meta es predecir eventos futuros, una división temporal con un margen al menos igual a la longitud de la ventana puede ser necesaria. La evaluación depende de la unidad experimental, no solo de la arquitectura.

Los mapas de atención muestran pesos de agregación en una capa, no una explicación causal fiable del resultado final. Dos modelos pueden producir la misma salida con pesos diferentes si sus valores son redundantes; además, otras cabezas y capas modifican la información. Una manera de investigar relevancia consiste en diseñar perturbaciones controladas, ablar entradas o cabezas, medir el cambio de salida y comparar con controles físicos. No confundas una asociación en el mapa con una interacción física real. Para señales irregulares compara una base con tiempo real, una codificación por índice y un modelo clásico de referencia. Reporta el intervalo de muestreo, unidades, ruido, partición, semillas, parámetros y costo.

## 18. Laboratorios y proyecto integrador

Ejecuta [el laboratorio](laboratorio.ipynb) en orden: A, matrices y derivadas; B, escala estadística; C, permutaciones y causalidad; D, posiciones y cabezas; E, suavizado físico; F, encoder con PyTorch opcional. Antes de ejecutar una celda, predice la forma de cada tensor y explica qué resultado invalidaría la hipótesis. Si PyTorch no está instalado, puedes completar A–E y consultar los resultados guardados de F. Repite el último experimento cambiando el horizonte y reservando arreglos de posiciones no vistos, en lugar de únicamente nuevas extracciones del mismo conjunto finito. Registra si la exactitud se conserva.

Proyecto: estima una variable física a partir de registros temporales multicanal simulados. Genera al menos 40 trayectorias independientes con parámetros conocidos, divide por trayectoria y compara una referencia física o autorregresiva, una media ponderada causal y un Transformer pequeño. Especifica un horizonte, impide que la etiqueta aparezca en la entrada, selecciona hiperparámetros con validación y reporta RMSE por horizonte y costo. Incluye una ablation sin posición y un control con orden permutado. Distingue la evidencia de interpolación, predicción y extrapolación. No interpretes los resultados sintéticos como evidencia experimental de un sistema real. Revisa [ejercicios](ejercicios.ipynb), [soluciones](soluciones.ipynb), [evaluación](evaluacion.md) y [referencias](referencias.md).

## 19. Formulario y errores frecuentes

- Atención: $O=AV$, $A=\mathrm{softmax}_{\rm fila}(QK^T/\sqrt{d_k}+M)$.
- Backward: $G_V=A^TG$, $G_A=GV^T$, $G_S=A\odot(G_A-\operatorname{sum}_{\rm fila}(A\odot G_A))$, $G_Q=G_SK/\sqrt{d_k}$, $G_K=G_S^TQ/\sqrt{d_k}$. La suma se difunde por fila.
- Causal: claves con índice $j\le i$; verifica alineación, padding y filas sin claves válidas.
- Posición: pares seno/coseno de frecuencias diferentes, o alternativas absolutas y relativas.
- Bloque: MHA, FFN por token, residual y LayerNorm; distingue encoder, decoder y encoder-decoder.
- Costo de atención densa: $O(n^2d)$, no incluye todas las otras operaciones del bloque.

Errores frecuentes: normalizar por columna; dividir por $d_k$ en lugar de su raíz sin justificar temperatura; confundir atención con causalidad física; confundir máscaras booleanas entre bibliotecas; contar embeddings como pesos de atención; usar la etiqueta actual como entrada; omitir posición cuando el orden es relevante; asumir que cualquier cabeza aprende una interacción física; comparar modelos sin controlar particiones o presupuesto; extrapolar una conclusión de una semilla; tratar una reconstrucción bidireccional como un pronóstico.

## 20. Cierre y autoevaluación

Comprueba si puedes explicar por qué la dimensión de salida depende de los valores, por qué una consulta puede atender a una posición distante, de dónde sale la raíz de $d_k$, cómo se deriva el adjunto de softmax y cuándo la atención es equivariante. Debes poder distinguir máscara causal de padding, encoder de decoder y costo de parámetros de costo de activaciones. Pregúntate qué estructura de información física se pierde al omitir el tiempo real, cuándo es útil una representación invariante y cómo se detectaría fuga de información. La próxima clase abordará LLM, tokenización, objetivos de preentrenamiento y aplicaciones documentales. No se presume aprobación del material hasta resolver la evaluación.
