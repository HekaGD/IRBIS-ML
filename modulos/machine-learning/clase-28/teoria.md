# Clase 28 — Árboles de decisión para clasificación y regresión

**IRBIS ML · Módulo II · Unidad 9: Árboles y ensambles**

## 0. Ruta de aprendizaje

Dedica unas 12–14 horas: cuatro a la teoría y las deducciones, cuatro a los laboratorios, tres a los ejercicios y dos a la evaluación y al diseño de un experimento. Revisa la clase 20 (entropía), la 21 (mínimos cuadrados), la 22 (regularización y validación), y la 23 (probabilidades de clase). No se necesitan nuevas bibliotecas. Al terminar debes poder construir un árbol pequeño a mano, implementar la búsqueda de divisiones, interpretar el efecto de los hiperparámetros, seleccionar una poda y explicar las limitaciones físicas y estadísticas del resultado. El [laboratorio](laboratorio.ipynb) genera las ocho figuras; trabaja primero en [ejercicios](ejercicios.ipynb) y consulta después [soluciones](soluciones.ipynb). La [evaluación](evaluacion.md) tiene rúbrica independiente.

## 1. Del hiperplano a las reglas locales

Las SVM de las clases 26–27 construían una función global de decisión. Un árbol, en cambio, divide el dominio en regiones y asigna a cada una una predicción local. Imagina un sensor de vibración que discrimina un estado de resonancia únicamente cuando la frecuencia está cerca de un umbral y la amplitud supera un nivel. Una regla condicional puede expresarlo sin ajustar una única recta a todas las observaciones. Esta capacidad de representar interacciones no implica que el árbol haya descubierto la ecuación del movimiento: simplemente ha encontrado reglas predictivas dentro de los datos observados.

Sea $D=\{(x_i,y_i)\}_{i=1}^n$, con $x_i\in\mathbb R^d$. Cada nodo contiene un subconjunto $D_t$; la raíz contiene todas las observaciones de entrenamiento. Un nodo interno contiene una condición, las ramas representan sus resultados y una hoja contiene una predicción. CART (Classification and Regression Trees) usa divisiones binarias recursivas. ID3 utiliza ganancia de información y, originalmente, divisiones categóricas que pueden ser múltiples; C4.5 amplía esas ideas. No todos los algoritmos de árboles son CART. Aquí trabajaremos con divisiones binarias de características numéricas y pérdida de Gini, entropía o cuadrática. ESL §9.2 es el fundamento de la formulación; Bhatia §9.7 complementa la clasificación.

**Ejemplo 1.** Un detector declara estado activo si $f>1200$ Hz y $A>0.3$ V. Una raíz sobre frecuencia y una rama posterior sobre amplitud representan esta conjunción con tres hojas. La rama de baja frecuencia no necesita preguntar por amplitud. La profundidad máxima es dos y el número de hojas es tres. Es una regla hipotética, no una calibración de un instrumento real.

## 2. Particiones recursivas y predicción por regiones

Para una característica $j$ y umbral $s$, definimos $R_L=\{x\in R_t:x_j\le s\}$ y $R_R=\{x\in R_t:x_j>s\}$. Son conjuntos disjuntos cuya unión es $R_t$. La frontera pertenece a la izquierda; el convenio debe mantenerse durante entrenamiento y predicción. Una secuencia de divisiones determina una partición del dominio en rectángulos (o hiperrectángulos) alineados con los ejes. Las regiones pueden ser no acotadas. La función de predicción de regresión es

$$f(x)=\sum_{m=1}^{M}c_m\mathbf 1_{x\in R_m}.$$

En clasificación, $c_m$ puede ser una clase o un vector de probabilidades. Una función escalonada puede aproximar una curva, pero no es continua en sus fronteras; la derivada dentro de cada región es cero, y en un salto no existe en el sentido clásico. Por ello, derivar una predicción de temperatura de un árbol no recupera la tasa de enfriamiento real. La geometría es dependiente de la representación: una rotación de los ejes puede hacer que la misma frontera requiera muchas más hojas.

**Ejemplo 2.** Con $x_1\le2$ y, en la rama derecha, $x_2\le3$, las regiones son $x_1\le2$, $x_1>2,x_2\le3$, y $x_1>2,x_2>3$. La consulta $(2,8)$ va a la primera hoja, mientras $(2.01,8)$ va a la tercera. Un pequeño error de medición cerca de un umbral puede provocar un salto de predicción.

## 3. Probabilidades empíricas e impureza

Si un nodo contiene $N_t$ muestras, $N_{tk}$ de la clase $k$, la estimación de máxima verosimilitud de la distribución categórica local es $p_{tk}=N_{tk}/N_t$. Se obtiene maximizando $\sum_k N_{tk}\log p_{tk}$ bajo $\sum_kp_{tk}=1$. Con un multiplicador de Lagrange, $N_{tk}/p_{tk}=\eta$ y al sumar resulta $\eta=N_t$; los conteos nulos se resuelven en la frontera. Bajo pérdida 0–1 la mejor decisión es la clase más frecuente. Con costos asimétricos se debe minimizar el riesgo condicional, no necesariamente elegir la mayoría. Una hoja de una sola muestra proporciona una frecuencia de 0 o 1; eso no es una certeza física sobre la población.

Las tres impurezas más habituales son error de clasificación $E=1-\max_k p_k$, Gini $G=1-\sum_kp_k^2$ y entropía $H=-\sum_kp_k\log p_k$, con $0\log0=0$. Usaremos logaritmos de base 2 para la entropía en bits. Cambiar de base multiplica todos los valores por una constante positiva y no altera las comparaciones, aunque sí cambia la escala de la poda. Para dos clases $G=2p(1-p)$. Gini es la probabilidad de que dos etiquetas extraídas independientemente de la distribución empírica sean distintas. También es la suma de varianzas de indicadores de clase. Se anula en hojas puras y su máximo es $1-1/K$ para $K$ clases equiprobables, por Cauchy–Schwarz: $(\sum p_k)^2\le K\sum p_k^2$. La entropía alcanza $\log_2K$ en el mismo punto (clase 20).

**Ejemplo 3.** Para conteos $(6,3,1)$, $p=(.6,.3,.1)$, $E=.4$, $G=1-(.36+.09+.01)=.54$ y $H\approx1.2955$ bits. No confundas Gini de impureza con el coeficiente de desigualdad económica. Tampoco confundas el índice Gini de un nodo con el error de prueba de un clasificador.

![Comparación calculada de las tres impurezas binarias](figuras/01-impurezas.png)

## 4. Ganancia de información y reducción de Gini

Una división es útil cuando los hijos son, en promedio ponderado, menos impuros. Con $a=N_L/N_t$, $p_t=ap_L+(1-a)p_R$, definimos

$$\Delta I=I(p_t)-aI(p_L)-(1-a)I(p_R).$$

No se usa el promedio simple de las impurezas si los tamaños son diferentes. Para Gini, expandimos el cuadrado de la mezcla:

$$\Delta G=a\|p_L\|^2+(1-a)\|p_R\|^2-\|ap_L+(1-a)p_R\|^2=a(1-a)\|p_L-p_R\|^2.$$

Esta identidad demuestra no negatividad y muestra por qué una separación de una sola observación puede aportar menos que una separación balanceada. Para entropía, si $B$ indica la rama, $H(Y)-H(Y\mid B)=I(Y;B)\ge0$. La ganancia es información mutua empírica entre rama y clase, no información mutua entre toda la característica y clase, ni garantía de causalidad. El error de clasificación puede quedar inalterado aunque mejore la pureza, porque no distingue distribuciones que conservan la misma clase mayoritaria.

**Ejemplo 4.** Un padre contiene 5 positivos y 5 negativos. Una división deja $(4,1)$ y $(1,4)$. Gini inicial .5; cada hijo .32; ganancia .18. Entropía inicial 1 bit y cada hijo .721928; ganancia .278072 bits. Si otro umbral deja un hijo con dos positivos puros y el otro con tres positivos y cinco negativos, su Gini ponderado es $.8(2\cdot3/8\cdot5/8)=.375$, ganancia .125. El primer umbral gana según Gini.

## 5. Búsqueda de umbrales y algoritmo CART

En una característica continua se ordenan los valores distintos $v_1<\dots<v_m$; cualquier umbral entre dos valores adyacentes produce la misma partición de entrenamiento. Se suele usar el punto medio. Nunca se separan dos observaciones con el mismo valor de la característica usando esa característica. Para cada columna y corte factible se calcula la ganancia; se selecciona la mejor pareja $(j,s)$. El proceso se aplica recursivamente a cada hijo hasta un criterio de parada. No se compara solamente la media de cada clase ni se busca un umbral de probabilidad .5 en los datos originales. El umbral de una característica tiene sus propias unidades.

Una implementación ingenua vuelve a calcular conteos para cada corte. Con ordenación y sumas acumuladas de conteos es posible actualizar las impurezas al desplazar el corte; para regresión bastan conteos, sumas y sumas de cuadrados. En un nodo de tamaño $m$, ordenar cada una de $d$ columnas cuesta aproximadamente $O(dm\log m)$ y el barrido $O(dmK)$ para $K$ clases (o menos con actualización incremental). El coste total depende de profundidad, estrategia de ordenación, características consideradas y balance; no siempre es $O(n\log n)$. El laboratorio implementa un buscador exhaustivo sencillo, no el código optimizado de una biblioteca.

**Ejemplo 5.** Para $x=(0,1,2,3,4,5)$ e $y=(0,0,1,0,1,1)$, el padre tiene Gini .5. En $s=1.5$, izquierda $(2,0)$ y derecha $(1,3)$, Gini ponderado $4/6\times.375=.25$ y ganancia .25. En $s=3.5$ se obtiene la misma ganancia. Una regla determinista que conserva el primer máximo selecciona 1.5; otra implementación puede resolver el empate de modo distinto. Ambos son óptimos locales equivalentes en ganancia, no necesariamente en predicción futura.

![Barrido real de todos los cortes admisibles de un ejemplo discreto](figuras/02-umbrales.png)

## 6. Criterio voraz, interacciones y XOR

CART es un algoritmo voraz: selecciona la mejor división inmediata sin enumerar todas las estructuras posibles. Una elección de raíz condiciona todos los nodos posteriores. El óptimo local no tiene por qué ser parte del árbol globalmente óptimo de tamaño dado. Una restricción fuerte de ganancia mínima puede bloquear una interacción cuya utilidad sólo aparece tras dos divisiones. En un árbol más profundo aparecen interacciones porque el efecto de una característica depende de las reglas anteriores.

**Ejemplo 6.** XOR tiene las cuatro combinaciones binarias equiprobables $(0,0),(0,1),(1,0),(1,1)$ con etiquetas $(0,1,1,0)$. Cualquier primera división por $x_1$ o $x_2$ deja dos hijos con Gini .5, por lo que la ganancia inmediata es cero. Tras dividir ambos hijos por la otra característica, todas las hojas son puras. Un algoritmo que exige estrictamente ganancia positiva no lo aprende; uno que permite el primer corte de ganancia cero sí puede hacerlo. No se debe afirmar que todos los árboles fracasan con XOR. La geometría de un árbol entrenado puede ser muy distinta bajo una pequeña perturbación de los datos.

## 7. Regresión: deducción de la constante óptima

Para las observaciones de una hoja, queremos minimizar $S(c)=\sum_{i\in R}(y_i-c)^2$. Su derivada es $S'(c)=2Nc-2\sum_i y_i$. La segunda derivada es $2N>0$, por lo tanto el único mínimo es $c=\bar y$. La pérdida mínima es $S_R=\sum y_i^2-(\sum y_i)^2/N$. Esta expresión permite hacer barridos acumulados, aunque puede sufrir cancelación cuando los valores son muy grandes respecto a la dispersión: centrar o usar algoritmos estables resulta recomendable.

El riesgo cuadrático poblacional se minimiza con la esperanza condicional. El árbol estima esa esperanza por promedios locales. Si se utiliza error absoluto, una mediana minimiza la suma de desviaciones absolutas: a la izquierda y derecha del candidato, el número de observaciones determina la pendiente de la función por tramos; el cambio de signo se produce en la mediana. No es necesario que el ruido sea gaussiano para definir mínimos cuadrados, pero un modelo gaussiano homocedástico da una interpretación adicional de máxima verosimilitud.

**Ejemplo 7.** Una hoja de temperaturas $(20,21,22,37)$ tiene media 25 y mediana 21.5. La suma de cuadrados alrededor de 25 es $25+16+9+144=194$; la suma de desviaciones absolutas alrededor de 21.5 es 18. La lectura de 37 desplaza más la media. Debe investigarse si es un evento real o un fallo, no borrarse sólo por ser extremo.

## 8. Reducción de varianza en un árbol de regresión

Sea $\bar y_t=a\bar y_L+(1-a)\bar y_R$. Al escribir $y_i-\bar y_t=(y_i-\bar y_L)+(\bar y_L-\bar y_t)$ en el hijo izquierdo, el término cruzado se anula porque $\sum_L(y_i-\bar y_L)=0$. Análogamente para el derecho:

$$S_t-S_L-S_R=\frac{N_LN_R}{N_t}(\bar y_L-\bar y_R)^2.$$

La mejora por observación del nodo es $a(1-a)(\bar y_L-\bar y_R)^2$. Se parece formalmente a la descomposición de Gini. Es una descomposición de variabilidad dentro y entre grupos, relacionada con el análisis de varianza, pero el corte se ha elegido observando los datos: no es válido aplicar sin ajuste un contraste ANOVA convencional a ese corte y reportar su valor p como si estuviese prefijado.

**Ejemplo 8.** Para $y=(1,2,7,8)$ ordenados por $x$, el corte central genera medias 1.5 y 7.5. La media padre es 4.5; $S_t=37$, $S_L+S_R=1$, reducción $2\cdot2/4\times6^2=36$. La mejora de MSE del nodo es 9, en unidades de $y^2$. El valor del objetivo no tiene las mismas unidades que la temperatura original.

![Árbol de regresión propio y de biblioteca sobre los mismos datos](figuras/03-cart.png)

## 9. Pre-poda: profundidad, tamaño y regularización

Un árbol que continúa hasta hojas puras puede memorizar el ruido, especialmente si hay muchas características. La profundidad máxima limita el número de condiciones por ruta; una profundidad $h$ admite hasta $2^h$ hojas. El mínimo de muestras por hoja impide estimaciones locales demasiado pequeñas. El mínimo de muestras para dividir limita qué nodos pueden ser internos, pero no sustituye al mínimo por hoja. `min_impurity_decrease` en Scikit-learn usa la reducción ponderada por la proporción de peso del nodo respecto a la raíz, no sólo la ganancia local. `max_leaf_nodes` limita el número de regiones; la estrategia concreta de crecimiento depende de la implementación.

Estas restricciones son formas de regularización estructural, no penalizaciones sobre un vector de coeficientes. Una profundidad baja puede omitir una transición real; una muy alta puede representar ruido de medición. La selección debe hacerse con validación, no buscando el mejor error de entrenamiento. La profundidad no es una medida completa de complejidad: dos árboles de la misma profundidad pueden tener números de hojas y estructuras muy diferentes.

**Ejemplo 9.** En 128 observaciones, con `min_samples_leaf=10`, como máximo hay 12 hojas no vacías que cumplen ese mínimo. Si además `max_depth=3`, el límite pasa a ocho hojas. No significa que el algoritmo construirá exactamente ocho; sólo es una cota. Aumentar el mínimo por hoja reduce la fragmentación de la muestra.

![Fronteras ajustadas con distintas profundidades](figuras/04-fronteras.png)

## 10. Poda por costo-complejidad

La pre-poda puede detener una división útil a largo plazo. La poda posterior parte de un árbol grande $T_0$ y considera subárboles obtenidos al reemplazar ramas por hojas. Definimos $R(T)=\sum_{t\in\mathrm{hojas}(T)}N_t I_t/N$ usando impureza normalizada por el tamaño raíz (en ESL se presenta también el criterio de sumas de cuadrados sin esta normalización). El objetivo es

$$R_\alpha(T)=R(T)+\alpha|T|,$$

donde $|T|$ es el número de hojas. Una rama $T_t$ con $L_t$ hojas se puede reemplazar por el nodo $t$ como hoja. La diferencia de objetivos entre reemplazarla y conservarla es $R(t)-R(T_t)-\alpha(L_t-1)$. El punto de indiferencia es

$$g(t)=\frac{R(t)-R(T_t)}{L_t-1}.$$

La poda del eslabón más débil elimina las ramas con menor $g(t)$, recalcula el criterio y produce una secuencia de subárboles anidados hasta la raíz. La elección de $\alpha$ se realiza mediante validación. La familia óptima dentro de los subárboles del árbol inicial no implica el óptimo entre todas las posibles estructuras. El teorema de la secuencia de eslabón más débil se enuncia; aquí se deduce el umbral de indiferencia.

**Ejemplo 10.** Una rama de cuatro hojas tiene riesgo normalizado .08; reemplazarla por una hoja produce .20. $g=(.20-.08)/3=.04$. Para $\alpha=.03$, conservar cuesta .20 y colapsar .23; para .05, conservar cuesta .28 y colapsar .25. Al cambiar la normalización de riesgo, también debe cambiar la escala de $\alpha$. El laboratorio usa una rejilla fija de alfas y validación cruzada sobre entrenamiento, reservando prueba.

![Curvas de error y de poda sobre entrenamiento y validación](figuras/05-poda.png)

## 11. Pesos, clases desbalanceadas y calibración

Con pesos no negativos $w_i$ usamos $W_t=\sum_{i\in t}w_i$, conteos ponderados $W_{tk}$ y $p_{tk}=W_{tk}/W_t$. La ganancia se pondera con $W_L/W_t$ y $W_R/W_t$. En regresión la media ponderada $\sum w_iy_i/W_t$ minimiza la suma de cuadrados ponderada. Los pesos deben tener una motivación: precisión instrumental, población objetivo, costos o diseño de muestreo. El peso inverso de varianza es adecuado para ciertos problemas de medición, pero no elimina por sí solo correlaciones entre observaciones de una misma planta.

Ponderar clases cambia las frecuencias efectivas y puede cambiar las divisiones. La probabilidad de hoja entrenada con pesos no es automáticamente una posterior calibrada para la población real. Para un árbol no ponderado con conteos de hoja $n_k$, un suavizado de Dirichlet simétrico produce $(n_k+\beta)/(N_t+K\beta)$ (clase 19), que evita probabilidades extremas pero no garantiza calibración. Evalúa Brier, entropía cruzada y diagramas de confiabilidad con datos independientes. El umbral de decisión puede seleccionarse con costos sin volver a entrenar el árbol si las probabilidades ya son adecuadas.

**Ejemplo 11.** Una hoja contiene nueve normales y un evento anómalo. Su frecuencia anómala es .1. Si cada anomalía pesa 9 y cada normal pesa 1, la frecuencia ponderada es .5. Con suavizado Beta(1,1) sobre los conteos originales, la media posterior es $2/12\approx.167$. Son tres cantidades con significados diferentes; no son tres mediciones del mismo parámetro bajo idénticos supuestos.

## 12. Características categóricas, faltantes y unidades

El CART clásico puede considerar subconjuntos de categorías para una división binaria. Para $q$ categorías no ordenadas existen $2^{q-1}-1$ biparticiones no triviales, ignorando el intercambio de ramas. ESL explica casos donde se pueden ordenar categorías según la respuesta y simplificar la búsqueda. El árbol numérico de nuestro laboratorio utiliza codificación explícita y no implementa ese algoritmo categórico. Para categorías nominales puede usarse one-hot dentro de un pipeline; asignar números arbitrarios introduce un orden ficticio. Los identificadores de instrumentos o plantas de alta cardinalidad pueden provocar sobreajuste.

Los valores faltantes no deben sustituirse indiscriminadamente por cero. CART clásico usa divisiones sustitutas; las implementaciones concretas pueden diferir. En este curso se adopta la estrategia portable de imputar dentro del fold de entrenamiento, opcionalmente con un indicador de dato faltante, y documentar el mecanismo. Una medición saturada tampoco es necesariamente un dato ausente. Un árbol exacto basado en orden es invariante, en entrenamiento, a transformaciones estrictamente crecientes de una característica porque preservan el conjunto de particiones. El umbral numérico cambia y los puntos de prueba que caen entre valores de entrenamiento pueden no recorrer exactamente la misma ruta para transformaciones no lineales, según la interpolación del umbral. Para un cambio afín positivo de unidades y aritmética exacta, la ruta se conserva. Redondeo, discretización y tolerancias numéricas pueden modificar esta propiedad. No se requiere estandarizar sólo para CART; un pipeline común con otros modelos puede hacerlo por conveniencia.

**Ejemplo 12.** Si el umbral de amplitud es 0.3 V, se convierte en 300 mV. La condición física sigue siendo la misma. Codificar tres sensores nominales como 1, 2 y 3, en cambio, impone una vecindad arbitraria y restringe qué conjuntos puede separar una única división numérica.

## 13. Predicción física, continuidad y extrapolación

Un árbol de regresión con media en hojas produce valores dentro del intervalo de respuestas de entrenamiento (para pesos positivos), pues cada predicción es una combinación convexa. No puede extrapolar naturalmente una ley lineal ilimitada. Aun dentro del dominio, una variación suave puede aparecer como saltos. Para un resorte, ajustar $F=kx+b$ tiene sentido cuando se conoce el régimen elástico; el árbol puede ser útil para capturar regímenes o residuos, pero sus escalones no deben interpretarse como una derivada física. Una combinación híbrida podría ajustar la ley física y entrenar un árbol sobre residuos, usando validación que respete las unidades. Esto no demuestra que el híbrido extrapole bien: fuera del dominio, el residuo también puede cambiar.

**Ejemplo 13.** Un resorte ideal con $k=20$ N/m y $x\in[0,.2]$ m produce $F\in[0,4]$ N. Para $x=.3$ m, la ley predice 6 N si sigue vigente el régimen elástico; un árbol de medias entrenado sin ruido no supera 4 N. Una prueba dentro del intervalo y otra fuera responden preguntas diferentes. No se debe confiar en ninguna extrapolación sin justificar que se mantiene el régimen.

![Comparación de una ley física y una regresión por escalones](figuras/06-regresion.png)

## 14. Inestabilidad, importancia de variables e interpretación

Un árbol individual puede tener alta varianza: cerca de un empate, unas pocas observaciones cambian la raíz y, en consecuencia, todas las regiones posteriores. Para diagnosticarlo se pueden generar remuestras bootstrap de las unidades independientes, repetir el entrenamiento y comparar las predicciones y los cortes. El número de veces que una variable aparece en la raíz no constituye una probabilidad causal ni una prueba de significación.

La importancia por reducción de impureza (MDI) suma la reducción ponderada de todos los nodos que usan una característica y normaliza por la reducción total cuando ésta es positiva. Es fácil de calcular, pero favorece a características con muchas oportunidades de corte y puede repartir de modo arbitrario la importancia entre características correlacionadas. La importancia por permutación mide cuánto disminuye una métrica en un conjunto independiente al permutar una columna. Mide dependencia predictiva del modelo respecto a esa columna bajo esa perturbación; no es causal. Si las columnas son redundantes, permutar sólo una puede no deteriorar el rendimiento, o generar combinaciones físicamente improbables. Para señales correlacionadas conviene considerar permutaciones agrupadas y restricciones físicas.

**Ejemplo 14.** Un árbol tiene una reducción ponderada .18 en la raíz (frecuencia) y .06 y .06 en dos descendientes (amplitud). La suma es .30: MDI de frecuencia .6 y amplitud .4. No significa que la frecuencia cause el 60 % de la respuesta. Si una copia de frecuencia sustituye a la original en la raíz, el modelo puede tener el mismo rendimiento y cambiar drásticamente las importancias individuales.

![Remuestras de árboles e importancia por permutación](figuras/07-estabilidad.png)

## 15. Validación experimental y pseudorreplicación

Recuerda la clase 18: veinte ventanas de una misma planta no son veinte plantas independientes. Un árbol profundo puede reconocer huellas individuales de un sensor, día o espécimen y asignarles la etiqueta memorizada. Si la meta es generalizar a nuevas plantas, usa un identificador de grupo únicamente para particionar, y verifica que los conjuntos de grupos sean disjuntos. El preprocesamiento, la selección de variables y la poda deben estar dentro de la validación. Para una serie temporal en la que se quiere predecir el futuro, respeta el orden temporal y evita ventanas superpuestas que crucen el límite de prueba. Para intervenciones asignadas por planta o parcela, evalúa también a ese nivel, no sólo por ventana.

**Ejemplo 15.** Con 40 plantas y 20 ventanas por planta hay 800 filas. Una división de 75 % por filas puede contener casi todas las plantas en ambos conjuntos; separar diez plantas completas produce 200 ventanas de prueba que provienen de diez unidades realmente nuevas. Las métricas de ventana pueden ponderar demasiado las plantas con más ventanas. Una métrica por planta exige definir previamente la agregación de probabilidades o decisiones. El laboratorio F simula huellas individuales no causales para ilustrar esta fuga de información, no para afirmar cómo se comportan plantas reales.

![Validación por ventanas frente a validación por unidades independientes](figuras/08-grupos.png)

## 16. Implementación reproducible y diagnóstico

Usa `DecisionTreeClassifier` y `DecisionTreeRegressor`, fijando `random_state`. Lee `tree_.feature`, `tree_.threshold` y `tree_.children_left/right` o utiliza `plot_tree` para visualizar reglas. No evalúes sobre el mismo conjunto con el que elegiste parámetros. Una pauta reproducible es reservar prueba externa, seleccionar profundidad, mínimo por hoja y alfa con `GridSearchCV` y folds apropiados, volver a entrenar sobre todos los datos de entrenamiento y evaluar una sola vez sobre prueba. Elige criterios de acuerdo con el objetivo: exactitud balanceada o costo si hay desequilibrio, log-loss para probabilidades, RMSE o MAE en unidades físicas para regresión. Registra semillas, tamaños, unidades, distribución de clases, parámetros, profundidad y hojas. Si sólo se dispone de pocos grupos, considera validación anidada y reporta incertidumbre elevada. Un buen árbol para decisiones de campo puede requerir calibración externa y límites de uso explícitos.

El laboratorio compara el buscador propio con la biblioteca en un caso unidimensional sin empates relevantes. No exigimos identidad de estructuras en todos los datos: el orden de exploración, los empates, las tolerancias y el algoritmo de crecimiento pueden producir árboles igualmente válidos. Verifica invariantes más importantes: hijos disjuntos, todos los datos asignados, ganancia no negativa salvo redondeo, y predicciones calculadas con las estadísticas de las hojas.

**Ejemplo 16.** Una profundidad 2 tiene RMSE de validación 0.8 N y una profundidad 8 tiene 1.4 N, aunque en entrenamiento sus errores son 0.7 y 0.01 N respectivamente. El criterio predefinido de validación selecciona profundidad 2. Si el RMSE de prueba después resulta 1.0 N, se reporta 1.0 N sin volver a buscar la profundidad usando esa prueba.

## 17. Conexión con los ensambles

El sesgo de árboles poco profundos y la varianza de árboles profundos motivan los ensambles. Bagging entrena árboles sobre remuestras y promedia las predicciones; Random Forest agrega aleatoriedad en las características para reducir correlación entre árboles. Gradient Boosting construye árboles de manera secuencial para aproximar direcciones de mejora de una pérdida. No confundas la poda de un árbol con promediar árboles. Un ensamble puede mejorar la estabilidad sin convertir automáticamente sus predicciones en explicaciones causales. En las siguientes clases deduciremos esas técnicas. Por ahora, comprende bien cómo una única división produce una mejora medible y cómo su error se propaga a los descendientes.

## 18. Laboratorios y proyecto integrador

A: impurezas, búsqueda exhaustiva y ganancia de información. B: construcción recursiva propia, comparación de clasificación y regresión y XOR. C: fronteras radiales, profundidad, curva de poda y validación. D: ley de Hooke, extrapolación y limitaciones de continuidad. E: estabilidad por bootstrap e importancia de variables en prueba independiente. F: pseudorreplicación y separación de grupos. Los datos son sintéticos y las semillas fijas. Cada laboratorio incluye comprobaciones matemáticas; modifica una variable de cada uno y explica el cambio en lugar de limitarte a ejecutar celdas.

Proyecto: diseña un clasificador para dos estados físicos a partir de frecuencia, amplitud y energía relativa. Crea un simulador con por lo menos 40 unidades, asigna etiquetas a nivel de unidad y define qué parte de las señales depende realmente del estado. Reserva unidades completas para prueba; selecciona hiperparámetros con validación agrupada. Compara con regresión logística, documenta errores, probabilidades, importancia de variables y sensibilidad a un cambio de unidad física. Incluye una regla de hoja y explica sus límites. Entrega un notebook reproducible, un informe con tres gráficos y una ficha de supuestos. Rúbrica adicional en evaluación. No uses resultados sintéticos como evidencias empíricas de una tesis.

## 19. Formulario y errores frecuentes

| Concepto | Expresión |
|---|---|
| Gini | $1-\sum_kp_k^2$ |
| Entropía | $-\sum_kp_k\log_2p_k$ |
| Ganancia | $I_t-aI_L-(1-a)I_R$ |
| Ganancia Gini | $a(1-a)\|p_L-p_R\|^2$ |
| Hoja cuadrática | $\bar y_t$ |
| Reducción SSE | $N_LN_R(\bar y_L-\bar y_R)^2/N_t$ |
| Poda | $R(T)+\alpha|T|$ |
| Eslabón débil | $[R(t)-R(T_t)]/(|T_t|-1)$ |

No confundir la profundidad con el número de hojas; la entropía de nodo con el log-loss sobre prueba; un umbral de característica con el umbral de decisión probabilística; una importancia de variable con un efecto causal; o un ajuste perfecto con generalización. El Gini de clase no tiene unidades, mientras que el error cuadrático tiene unidades de respuesta al cuadrado. Un árbol no requiere estandarización para cambios afines positivos en aritmética exacta, pero sí requiere un tratamiento correcto de los datos y del objetivo experimental. La regularización se selecciona sobre validación, no sobre la prueba final. Una hoja pura puede tener gran incertidumbre si es pequeña. No extrapolar reglas más allá de los regímenes observados sin evidencia física.

## 20. Glosario y cierre

**Nodo:** conjunto de observaciones que cumplen las reglas anteriores. **Raíz:** nodo inicial. **Hoja:** región terminal con predicción. **Impureza:** heterogeneidad interna de la respuesta. **Ganancia:** reducción ponderada de impureza. **CART:** familia de árboles binarios de clasificación y regresión. **Poda:** eliminación de ramas para regularizar la estructura. **MDI:** importancia por disminución de impureza. **Bootstrap:** remuestreo con reemplazo de unidades de análisis apropiadas. **Fuga de información:** acceso indirecto a información que no estará disponible al aplicar el modelo.

Antes de pasar a la siguiente clase, deduce sin consultar apuntes la media óptima de una hoja y la ganancia Gini; explica por qué XOR desafía una búsqueda estrictamente voraz; construye dos cortes a mano; selecciona alfa sin contaminar la prueba y comprueba si tu modelo extrapola. Consulta las [referencias](referencias.md) para profundizar. La próxima clase aborda Bagging y Random Forest; las propiedades de varianza de los árboles serán su punto de partida.
