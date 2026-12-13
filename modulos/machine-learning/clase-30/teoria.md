# Clase 30 — Boosting, AdaBoost y Gradient Boosting

**Módulo II · Unidad 9: Árboles y ensambles.** Tiempo orientativo: 12–14 horas. Requisitos: clases 11–12 (optimización), 20 (entropía), 23 (logística), 28–29 (CART y bosques).

## 0. Ruta de aprendizaje

El objetivo es pasar de un conjunto de predictores entrenados independientemente a un modelo construido por correcciones sucesivas. Al terminar podrás derivar AdaBoost desde su pérdida exponencial, implementar boosting de mínimos cuadrados, interpretar los pseudorresiduos para otras pérdidas, calcular pesos óptimos de hojas por Newton y la ganancia regularizada de una división. También podrás escoger profundidad, número de árboles y tasa de aprendizaje mediante validación, y reconocer cuándo un excelente resultado es consecuencia de fuga entre mediciones de una misma unidad experimental.

Estudia primero las secciones 1–7 con lápiz y papel; reproduce A y B del [laboratorio](laboratorio.ipynb). Dedica después tiempo a las secciones 8–14 y los experimentos C–E. Finalmente, resuelve el laboratorio F, el proyecto, los [ejercicios](ejercicios.ipynb) y la [evaluación](evaluacion.md) antes de consultar las [soluciones](soluciones.ipynb). Las ocho figuras de este texto se exportaron de la ejecución del laboratorio. Los datos son sintéticos, no mediciones de un sistema real.

## 1. Del promedio de árboles a las correcciones sucesivas

Un árbol aislado puede representar interacciones no lineales, pero sus divisiones dependen mucho de la muestra. En Bagging promediamos árboles construidos sobre remuestras. En Random Forest añadimos aleatorización de características en cada nodo. Ambas estrategias explotan la reducción de varianza del promedio. Boosting utiliza una idea diferente: el nuevo componente se construye teniendo en cuenta todos los componentes anteriores. No es necesario remuestrear; podemos usar ponderaciones de observaciones o ajustar el gradiente de la pérdida actual. Cada ronda modifica el modelo que se utilizará en la ronda siguiente.

Sea $F_m(x)=F_{m-1}(x)+\nu b_m(x)$, donde $F_0$ es un predictor inicial, $b_m$ un aprendiz base y $\nu$ una tasa de aprendizaje. En lugar de resolver simultáneamente todos los parámetros de un modelo enorme, hacemos una búsqueda secuencial. La flexibilidad del conjunto crece con el número de etapas, la profundidad de sus árboles y las variables disponibles. Un árbol de profundidad uno, llamado *stump*, contiene una única división y dos hojas. La suma de muchos stumps es un modelo aditivo en características individuales; no puede representar interacciones arbitrarias sin una transformación de entradas. Árboles de mayor profundidad permiten interacciones en sus rutas.

**Ejemplo 1.** Un detector predice inicialmente una fuerza de 2 N para todas las elongaciones. Un primer árbol añade −0.6 N para elongaciones bajas y +0.6 N para altas. Con tasa 0.5, las predicciones pasan a 1.7 y 2.3 N. Un segundo árbol utiliza los errores de estas nuevas predicciones, no los errores del predictor inicial. Las dos correcciones se suman, no se promedian como en Bagging.

## 2. AdaBoost: problema binario y pérdida exponencial

Usamos etiquetas $y_i\in\{-1,1\}$ y funciones base $h_m(x)\in\{-1,1\}$. La puntuación es $F(x)=\sum_{m=1}^M a_m h_m(x)$ y la decisión es el signo de $F$. Fijamos el desempate a favor de +1. El margen funcional $y_iF(x_i)$ es positivo cuando la decisión es correcta; no es una distancia geométrica como el margen normalizado de una SVM. Un margen negativo grande indica un error de alta confianza en la puntuación.

La pérdida exponencial es

$$L(F)=\frac1n\sum_i\exp[-y_iF(x_i)].$$

Es convexa como función de los valores de $F$ sobre las observaciones. La derivada respecto de una puntuación es $-y_i\exp(-y_iF_i)/n$. Para un error o empate, $y_i F_i\leq 0$ y la pérdida individual es al menos uno. En consecuencia, la tasa de error empírica está acotada superiormente por $L$. Esta cota puede superar uno y no es una estimación de error de prueba. La convexidad sobre las puntuaciones tampoco garantiza optimización global sobre estructuras discretas de árboles.

**Ejemplo 2.** Con márgenes 2, 0 y −2, las pérdidas exponenciales son 0.1353, 1 y 7.3891. La última observación domina la suma. En comparación, el error 0–1 no distingue la magnitud del margen; solo considera si se tomó una decisión equivocada.

## 3. Deducción de la etapa de AdaBoost

Dado $F_{m-1}$, buscamos $h$ y $a$ que reduzcan $L(F_{m-1}+ah)$. Definimos pesos normalizados $w_i\propto\exp[-y_iF_{m-1}(x_i)]$, de modo que su suma sea uno. Sea $e=\sum_i w_i\mathbf 1[y_i\ne h(x_i)]$ el error ponderado. El cociente entre la nueva pérdida y la anterior es

$$Z(a)=(1-e)e^{-a}+ee^a.$$

Derivamos:

$$Z'(a)=-(1-e)e^{-a}+ee^a,$$

$$Z''(a)=(1-e)e^{-a}+ee^a>0.$$

Si $0<e<1$, el punto estacionario es el mínimo único:

$$a^*=\frac12\ln\frac{1-e}{e}.$$

Al sustituir, $Z(a^*)=2\sqrt{e(1-e)}$. Para obtener un coeficiente positivo necesitamos $e<1/2$. Con $a\ge0$ fijo, $Z$ aumenta con $e$, de modo que buscar un aprendiz con error ponderado pequeño es coherente con el objetivo. Si el error es 1/2, la etapa óptima no añade nada. Si el algoritmo devuelve error superior a 1/2, invertir todas sus decisiones reduciría el error; si no admitimos esa inversión, detenemos o cambiamos el aprendiz. Si el error es exactamente cero, el ínfimo se alcanza solo cuando $a\to+\infty$; en una implementación se detiene tras un coeficiente finito limitado.

ESL utiliza también una convención de voto con coeficiente $\ln[(1-e)/e]$, que equivale al doble de nuestro $a$. No hay contradicción: la función signo es invariante ante multiplicar todas las puntuaciones por dos. Lo importante es mantener coherentes la actualización de pesos y la escala de la pérdida.

**Ejemplo 3.** Con $e=0.2$, $a=\ln2=0.693147$ y $Z=0.8$. Una pérdida anterior de 0.5 pasa a 0.4, si utilizamos la etapa exacta. Un alumno que utilice el doble de este coeficiente dentro de nuestra pérdida no obtendrá esa reducción óptima.

## 4. Actualización de pesos y cota de entrenamiento

Tras la etapa, los pesos se actualizan como

$$w_i^{(m+1)}=\frac{w_i^{(m)}\exp[-a_m y_i h_m(x_i)]}{Z_m}.$$

Los errores reciben un factor $e^{a_m}$ y los aciertos un factor $e^{-a_m}$. La razón entre ambos factores es $e^{2a_m}=(1-e_m)/e_m$. Con la etapa exacta, los puntos que fueron mal clasificados por el aprendiz de esa ronda tienen masa total $e_me^{a_m}/Z_m=1/2$. Esto no significa que la mitad de observaciones sea incorrecta: se trata de masa ponderada.

Partiendo de $F_0=0$, $L(F_0)=1$. Por telescopaje:

$$L(F_M)=\prod_{m=1}^M Z_m.$$

Si el error ponderado es $e_m=1/2-\delta_m$, entonces $Z_m=\sqrt{1-4\delta_m^2}\leq \exp(-2\delta_m^2)$, usando $\ln(1-u)\le -u$. Por tanto, la tasa de error de entrenamiento está acotada por $\exp[-2\sum_m\delta_m^2]$. La cota requiere etapas que tengan ventaja positiva y la actualización exacta. No prueba por sí sola generalización, ni asegura que una familia de stumps tenga ventaja positiva en cada ronda.

**Ejemplo 4.** Si 20 etapas tienen error ponderado 0.4, la cota exacta del producto es $(2\sqrt{0.4(0.6)})^{20}=0.96^{10}\approx0.6648$. La cota exponencial más simple es $e^{-0.4}\approx0.6703$. Pueden ser débiles aun si el clasificador real tiene pocos errores.

![Peso final de observaciones y evolución de masa de etiquetas invertidas](figuras/01-pesos.png)

## 5. Implementación estable y ruido de etiquetas

Al multiplicar muchos factores exponenciales surgen problemas de rango dinámico. Mantener log-pesos es preferible: $\ell_i\gets\ell_i-a y_i h_i$ y después $\ell_i\gets\ell_i-\operatorname{logsumexp}(\ell)$. Para convertir a pesos usamos la exponencial del vector normalizado. El error ponderado se calcula con esos pesos, no con el número ordinario de fallos. En el laboratorio A la función `Ada.fit` reutiliza CART como aprendiz base; construye explícitamente el ensamble y conserva pesos y pérdidas. No implementa CART de nuevo porque ya lo hicimos en la clase 28. Se limita a clasificación binaria.

Si una etiqueta es incorrecta por una falla de instrumentación o por anotación, elevar su peso puede llevar al modelo a memorizar un error. No se deben eliminar automáticamente las observaciones con mayor peso: un evento difícil puede ser precisamente la señal física importante. Es necesario examinar su trazabilidad, incertidumbre instrumental y representatividad. En la simulación de 240 observaciones se invirtieron deliberadamente 11 etiquetas. Al final, su peso medio fue 0.02229 frente a 0.003296 en el resto. En datos reales, no disponemos del indicador de contaminación; aquí lo conocemos únicamente por diseño.

![Evolución de pérdida exponencial y distribución final de márgenes](figuras/02-margenes.png)

**Ejemplo 5.** Para cuatro pesos iniciales iguales y un aprendiz que falla solo en el último caso, $e=1/4$, $a=\frac12\ln3$. El peso del caso erróneo será 1/2 y el de cada caso correcto 1/6. El número de casos sigue siendo cuatro; no hemos creado observaciones independientes.

## 6. Relación entre AdaBoost, Bayes y probabilidad

Sea $p=P(Y=1\mid X=x)$. El riesgo condicional exponencial es $p e^{-F}+(1-p)e^F$. Si $0<p<1$, su derivada se anula cuando $e^{2F}=p/(1-p)$; la segunda derivada es positiva. Por consiguiente,

$$F^*(x)=\frac12\ln\frac{p}{1-p},\qquad p=\sigma(2F^*).$$

El signo del minimizador poblacional coincide con la decisión de Bayes de costos iguales. Pero una suma finita de árboles entrenada en una muestra no tiene por qué ser el minimizador poblacional, especialmente si hay ruido, regularización o cambio de distribución. La transformación sigmoide de la puntuación es una interpretación motivada por el riesgo, no una prueba de calibración. Evalúa Brier, pérdida logarítmica y curvas de fiabilidad en datos no usados para ajustar el predictor o su calibrador. Si trabajas con un estimador de biblioteca, comprueba la convención de su `decision_function` y `predict_proba` en lugar de multiplicar automáticamente por dos.

**Ejemplo 6.** Si $F^*=\ln2$, entonces $e^{2F^*}=4$ y $p=0.8$. La sigmoide de $F^*$ daría 2/3, que corresponde a otra convención de escala. En la clase 23, el logit completo era $\ln[p/(1-p)]$.

## 7. Modelo aditivo y descenso funcional

Generalizamos a una pérdida diferenciable $\ell(y,F)$. El problema empírico es $\mathcal R(F)=\sum_i\ell(y_i,F(x_i))$. El vector $\mathbf F=(F(x_1),\dots,F(x_n))$ vive en $\mathbb R^n$; su gradiente tiene componentes $g_i=\partial\ell(y_i,F_i)/\partial F_i$. El descenso sin restricciones cambiaría cada puntuación en dirección $-g_i$. Pero no predice nada sobre una entrada nueva. Buscamos una función base que aproxime esa dirección en las observaciones y pueda evaluarse fuera de ellas:

$$b_m=\arg\min_{b\in\mathcal B}\sum_i(r_{im}-b(x_i))^2,\qquad r_{im}=-g_i.$$

Los $r_{im}$ son pseudorresiduos. Después se elige un paso por minimización unidimensional o por valores óptimos en las hojas. Con $b_m$ fijo, $\frac{d}{d\eta}\mathcal R(F+\eta b_m)|_{\eta=0}=g^Tb_m$. Si este producto es negativo, existe un paso positivo suficientemente pequeño que reduce la pérdida. CART aproxima el gradiente, no optimiza directamente todas las estructuras posibles. Para una partición fija, la media del pseudorresiduo en cada hoja es su proyección por mínimos cuadrados; así $r^Tb=\|b\|^2\ge0$ y la dirección es de descenso salvo que $b$ sea cero.

**Ejemplo 7.** Para gradiente $g=(2,-1,-3)$, un árbol que predice $b=(-2,2,2)$ tiene producto $g^Tb=-12<0$. Una corrección suficientemente pequeña reduce la pérdida. El nuevo árbol se entrena sobre estos pseudorresiduos, no sobre las etiquetas originales.

## 8. Gradient Boosting de mínimos cuadrados

Con $\ell(y,F)=(y-F)^2/2$, el predictor constante inicial óptimo es la media de $y$. El pseudorresiduo es $r=y-F$. Ajustamos un árbol de regresión a $r$. Si sus regiones son $R_j$, el valor óptimo de la corrección por hoja se obtiene minimizando $\sum_{i\in R_j}(r_i-c)^2/2$, por lo que $c_j=\bar r_j$. El modelo se actualiza con $F_m=F_{m-1}+\nu\sum_j c_j\mathbf 1_{R_j}$. Para $0<\nu<2$, la reducción de pérdida en entrenamiento es

$$\mathcal R(F_{m-1})-\mathcal R(F_m)=(\nu-\nu^2/2)\sum_j n_j c_j^2.$$

En efecto, expandimos $(r_i-\nu c_j)^2$ y usamos $\sum_{i\in R_j}r_i=n_jc_j$. El mínimo por etapa para esa partición ocurre en $\nu=1$. Un paso menor ralentiza la mejora inmediata y suele facilitar la regularización. Esto no es una demostración de que una tasa menor siempre generalice mejor. El laboratorio B verifica la identidad cualitativa por el descenso monótono de MSE y la igualdad numérica de nuestra implementación con `GradientBoostingRegressor` para una entrada unidimensional y parámetros equivalentes.

**Ejemplo 8.** Sean $y=(1,2,5,6)$ y $F_0=3.5$. Los residuos son $(-2.5,-1.5,1.5,2.5)$. Un árbol divide los primeros dos y los últimos dos; las correcciones son −2 y +2. Con $\nu=0.5$ obtenemos predicciones 2.5, 2.5, 4.5, 4.5. La suma de errores cuadrados baja de 17 a 5. Con tasa uno, baja a 1. Sin embargo, una pérdida menor en estos cuatro datos no implica que la interpolación de nuevas mediciones sea mejor.

![Pseudorresiduos del primer árbol y aproximación de oscilación amortiguada](figuras/03-residuos.png)

## 9. Tasa de aprendizaje, profundidad y etapas

La tasa de aprendizaje y el número de árboles deben considerarse conjuntamente. Una tasa pequeña necesita más etapas para representar una corrección acumulada grande. Una tasa excesiva puede sobrepasar el mínimo cuando el árbol no tiene una búsqueda de paso exacta. La profundidad controla la complejidad de cada corrección y la capacidad de representar interacciones: con dos niveles de divisiones, un camino puede depender de dos variables. Un modelo con numerosos stumps sigue siendo una suma de funciones univariadas y puede fallar en XOR exacto. El tamaño mínimo de hoja reduce el ajuste a pequeñas fluctuaciones, sobre todo en presencia de ruido.

En regresión, el error de entrenamiento puede seguir bajando mientras que el error de prueba aumenta. La detención temprana utiliza una métrica de validación independiente o predicciones fuera de fold para elegir la ronda. No debe elegirse el mínimo sobre el conjunto de prueba final. En el laboratorio B mostramos curvas contra la función verdadera, que conocemos solo por simulación, para visualizar el compromiso. En un experimento real las curvas se construirían con mediciones de validación y su incertidumbre.

![Evolución de error de entrenamiento y error respecto a la ley verdadera para varias tasas](figuras/04-convergencia.png)

## 10. Gradient Boosting logístico

Para etiquetas $y\in\{0,1\}$ usamos el logit completo $F$ y $p=\sigma(F)$. La pérdida estable es $\ell(y,F)=\log(1+e^F)-yF$, implementada con `logaddexp(0,F)`. Sus derivadas son

$$g=p-y,\qquad h=p(1-p),\qquad r=y-p.$$

Inicializamos $F_0=\ln[\bar y/(1-\bar y)]$ si están presentes ambas clases. Para la pérdida binaria, la corrección óptima de una hoja se define por $\sum_{i\in R_j}[\sigma(F_i+c_j)-y_i]=0$. En general no existe fórmula cerrada cuando los logits iniciales difieren. Una iteración de Newton alrededor de cero da

$$c_j\approx\frac{\sum_{i\in R_j}(y_i-p_i)}{\sum_{i\in R_j}p_i(1-p_i)}.$$

Si el denominador es muy pequeño, la corrección puede ser enorme. Pueden utilizarse regularización de hojas, límites o pasos conservadores. Esta es una aproximación local, no un mínimo exacto de la pérdida original. Una hoja pura puede tener mínimo únicamente en el límite infinito si no hay regularización. La implementación C comprueba que un pequeño paso mejora la pérdida sobre su muestra. Después utiliza el estimador de biblioteca para comparar modelos.

**Ejemplo 9.** Cuatro observaciones tienen $p=0.5$ y etiquetas 1,1,1,0. El numerador es 1 y el denominador 1; Newton propone $c=1$. El mínimo exacto de esa hoja es $\ln3\approx1.0986$. Con $\nu=0.1$ añadimos 0.1 al logit, produciendo $p\approx0.525$, un paso parcial hacia el óptimo.

![Superficies probabilísticas de CART, Random Forest y Gradient Boosting](figuras/05-clasificacion.png)

## 11. Extensión multiclase

Para $K$ clases, sean $F_k$ las puntuaciones y $p_k=e^{F_k}/\sum_j e^{F_j}$. La pérdida multiclase es $-\sum_k y_k\ln p_k$ con etiqueta one-hot. Derivando la expresión $\operatorname{logsumexp}(F)-F_{y}$ obtenemos $g_k=p_k-y_k$. El Hessiano tiene la forma $\operatorname{diag}(p)-pp^T$, positiva semidefinida. Es singular en la dirección de unos, porque sumar la misma constante a todos los logits no altera las probabilidades. Una formulación puede fijar un logit de referencia o centrar puntuaciones. Una aproximación frecuente entrena árboles sobre pseudorresiduos por clase, con correcciones compatibles con la pérdida conjunta. No debe confundirse con entrenar clasificadores independientes sin normalización; softmax acopla las probabilidades.

**Ejemplo 10.** Si $p=(0.2,0.3,0.5)$ y la clase verdadera es la segunda, $r=(-0.2,0.7,-0.5)$. Su suma es cero, reflejando la invariancia ante un desplazamiento común de los logits. Aumentar la puntuación de la segunda clase y reducir las otras es una dirección razonable de corrección.

## 12. Pérdidas robustas para experimentos físicos

Para errores de medición con colas pesadas, la pérdida cuadrática asigna gradiente proporcional al residuo y puede dejar que unos pocos puntos controlen el ajuste. La pérdida absoluta tiene pseudorresiduo $\operatorname{sign}(y-F)$, tomando subgradiente cero en el origen, y su predictor constante óptimo es una mediana. Huber combina una región cuadrática y colas lineales:

$$\ell_\delta(r)=\begin{cases}r^2/2& |r|\le\delta\\\delta(|r|-\delta/2)& |r|>\delta.\end{cases}$$

El pseudorresiduo es $\operatorname{clip}(r,-\delta,\delta)$. En cada hoja, el valor óptimo para Huber resuelve $\sum_i\operatorname{clip}(r_i-c,-\delta,\delta)=0$. El signo del pseudorresiduo no basta para establecer la magnitud final de corrección en pérdidas no cuadráticas; para pérdida absoluta se utiliza una mediana de residuos. Algunas bibliotecas adaptan el umbral de Huber mediante cuantiles durante el entrenamiento. Aquí la fórmula muestra el caso de $\delta$ fijo y la práctica utiliza el estimador de biblioteca. La robustez debe elegirse por el mecanismo de ruido y el objetivo físico, no solo por la exactitud.

**Ejemplo 11.** Con residuos 0.2, −0.4 y 7 N y umbral 1 N, los pseudorresiduos cuadrados son esos mismos valores, los absolutos son 1,−1,1 y los Huber 0.2,−0.4,1. La influencia de 7 N queda acotada. Si ese evento es una transición física real, recortarlo puede reducir sensibilidad a la transición.

![Comparación de pérdidas bajo contaminación de mediciones de Hooke](figuras/06-robustez.png)

## 13. Boosting regularizado de segundo orden: fundamento de XGBoost

En esta sección hacemos una ampliación matemática del tratamiento de gradientes funcionales de ESL. XGBoost construye árboles aditivos y utiliza una aproximación cuadrática de la pérdida por observación junto con penalizaciones de la estructura. Sea el nuevo árbol $b(x)=w_{q(x)}$, donde $q$ asigna una hoja y $w_j$ es su valor. Definimos $g_i=\partial_F\ell_i$ y $h_i=\partial_F^2\ell_i$ en el modelo anterior. Taylor da, omitiendo constantes independientes del nuevo árbol,

$$\tilde{\mathcal R}(b)=\sum_i[g_i b_i+\tfrac12h_i b_i^2]+\gamma J+\tfrac\lambda2\sum_{j=1}^J w_j^2.$$

Aquí $J$ es el número de hojas, $\lambda\ge0$ penaliza su magnitud y $\gamma\ge0$ penaliza hojas adicionales. La pérdida está expresada como suma, no promedio. Con $G_j=\sum_{q(i)=j}g_i$ y $H_j=\sum_{q(i)=j}h_i$, cada término es $G_jw_j+(H_j+\lambda)w_j^2/2+\gamma$. Si $H_j+\lambda>0$, la derivada se anula en

$$w_j^*=-\frac{G_j}{H_j+\lambda}.$$

Al sustituir, el costo óptimo aproximado de la hoja es $-G_j^2/[2(H_j+\lambda)]+\gamma$. Con pérdida cuadrática, la aproximación de Taylor es exacta; con logística es local. La actualización práctica puede multiplicarse después por una tasa de aprendizaje. Esta formulación no equivale a una búsqueda global de todos los árboles. Existen restricciones de curvatura mínima, muestreo, algoritmos de histogramas y opciones de regularización adicionales; no se implementan todas aquí.

**Ejemplo 12.** Para $G=-3$, $H=2$, $\lambda=1$, obtenemos $w=1$ y reducción aproximada 1.5 antes de penalizar la estructura. Con $\lambda=4$, $w=0.5$ y reducción 0.75. La penalización hace menor la corrección y su beneficio aparente.

## 14. Ganancia de una división regularizada

Si dividimos una hoja en izquierda y derecha, las sumas satisfacen $G=G_L+G_R$ y $H=H_L+H_R$. Restando el costo óptimo de las dos hojas al de la hoja padre:

$$\operatorname{Gain}=\frac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma.$$

Se resta solo un $\gamma$ porque el número de hojas aumenta en una. Una división con ganancia no positiva no mejora este objetivo local, aunque una estrategia que permita explorar divisiones posteriores podría encontrar interacciones. Al igual que en CART, examinamos umbrales entre valores distintos y respetamos restricciones de tamaño o curvatura. Para $h_i=1,\lambda=\gamma=0$, la expresión coincide con la mitad de la reducción de suma de cuadrados de los residuos, conectando con la clase 28. El laboratorio E evalúa siete umbrales y verifica por sustitución directa que la ganancia coincide con la reducción del objetivo aproximado.

**Ejemplo 13.** Si $G_L=2,G_R=-2,H_L=H_R=1,\lambda=1,\gamma=0.1$, la ganancia es $0.5(2+2-0)-0.1=1.9$. Las correcciones son −1 y +1. Si $\gamma=2.1$, la ganancia se vuelve −0.1 y el algoritmo no realiza esa división bajo el criterio local.

![Evaluación de umbrales por ganancia de segundo orden y predicción resultante](figuras/07-newton.png)

## 15. Comparación, calibración y limitaciones

Bagging entrena componentes en paralelo y promedia; boosting entrena secuencialmente, lo que restringe el paralelismo entre etapas, aunque puede paralelizar operaciones dentro de cada árbol. Random Forest suele requerir menos ajuste fino de la tasa de aprendizaje, que no posee en su forma estándar. Gradient Boosting permite adaptar la pérdida al objetivo de predicción y controlar gradualmente la capacidad. No existe una garantía de superioridad universal: ruido, dimensión, estructura, tamaño de muestra, presupuesto y mecanismo físico cambian la elección.

Un conjunto de árboles de regresión produce funciones por tramos constantes. Fuera del intervalo de una característica, las rutas permanecen constantes si las demás entradas se mantienen fijas; no reproduce automáticamente una pendiente o una dinámica asintótica. A diferencia de un solo árbol que promedia respuestas, la suma de árboles puede superar el rango de etiquetas originales. Por eso no debemos atribuir a boosting la cota de rango de Random Forest. En el laboratorio B se aproxima $e^{-0.22t}\cos(2.5t)$: el RMSE dentro de 0–6 s fue 0.08178 y fuera hasta 9 s fue 0.25239. Para extrapolar, considera una base física o un modelo de corrección de residuos con comportamiento asintótico justificado.

En clasificación, una puntuación muy grande puede corresponder a una probabilidad extrema. La discriminación y calibración son propiedades diferentes; utiliza las métricas desarrolladas en la clase 23. En C, boosting obtuvo exactitud balanceada 0.91686 y pérdida logarítmica 0.16686, frente a bosque 0.91457 y 0.18400. Son resultados de una sola partición simulada, sin inferencia de superioridad estadística. Un árbol puro tiene probabilidades 0 o 1, razón por la que un error puede producir una pérdida logarítmica muy alta.

## 16. Selección de hiperparámetros sin fuga

Reserva primero las unidades de prueba. En entrenamiento, define una búsqueda con profundidad, tasa, número de estimadores, tamaño mínimo de hoja y eventualmente `subsample`. Las combinaciones deben evaluarse con los mismos folds y métrica. Si la finalidad es estimar probabilidades, selecciona log-loss o Brier y evalúa posteriormente la discriminación. Si el error tiene costo físico desigual, define un criterio de decisión y ajusta el umbral sin consultar prueba. El laboratorio C utiliza cuatro folds estratificados en entrenamiento, con ocho combinaciones y pérdida logarítmica. Escogió 40 árboles, profundidad 3 y tasa 0.15; la elección solo vale para esa grilla y simulación. Se compara con CART y bosque de configuración fija; no es una competición con presupuesto de búsqueda idéntico.

La detención temprana debe respetar también la estructura experimental. No uses una división aleatoria automática si las ventanas de un mismo sensor o planta deben permanecer juntas. Para un modelo final, usa CV agrupada, selecciona la ronda y vuelve a entrenar con las unidades de entrenamiento completas. Una validación temporal debe respetar la flecha del tiempo: no deben usarse mediciones futuras para decidir un modelo que supuestamente funciona en el pasado. El muestreo estocástico de filas puede regularizar boosting, pero no sustituye la validación externa. El preprocesamiento aprendido y las transformaciones deben ajustarse dentro del fold, mediante `Pipeline` cuando corresponda.

**Ejemplo 14.** Tienes 50 plantas y 100 ventanas por planta. Si buscas 3 profundidades, 4 tasas y 5 números de árboles, son 60 combinaciones. En 5 folds hay 300 ajustes y un ajuste final. El costo computacional depende también del número de etapas de cada modelo. La unidad de partición es la planta, no las 5000 ventanas, si el objetivo es generalizar a plantas nuevas.

## 17. Dependencia experimental y evaluación reproducible

En señales acústicas puede haber rasgos estables por planta, sensor o sesión. Un modelo muy flexible puede reconocer esa identidad aunque la asignación del tratamiento sea aleatoria. El laboratorio F usa 40 plantas sintéticas, 20 ventanas cada una, huellas aleatorias e identidad one-hot; deliberadamente no hay señal causal del tratamiento. Con una división por ventanas, la exactitud balanceada fue 0.9975. Con `StratifiedGroupKFold` agrupando por planta, bajó a 0.4125. Esta cifra inferior a 0.5 no demuestra que el algoritmo sea peor que azar en general: depende de una muestra pequeña y etiquetas aleatorias. El contraste es una demostración controlada de fuga y no un resultado de investigación real. La pérdida Brier por grupos también empeora. La partición agrupada no garantiza buen desempeño, pero evalúa el objetivo de generalización correcto.

![Comparación de exactitud balanceada por ventanas y plantas independientes](figuras/08-grupos.png)

**Ejemplo 15.** Si entrenamos en ventanas de todas las plantas y probamos otras ventanas de esas mismas plantas, podemos responder a la pregunta de predicción dentro de plantas conocidas. Para identificar estados hídricos de plantas nuevas, esa estimación es inadecuada. La partición agrupada, el diseño de adquisición y la independencia de la unidad experimental son decisiones distintas de la elección de algoritmo.

## 18. Laboratorios y proyecto integrador

Abre el [laboratorio](laboratorio.ipynb) y ejecuta todas las celdas. A: deriva el error ponderado y reproduce los pesos de AdaBoost. B: implementa una suma de árboles de residuos y verifica el descenso de la pérdida y la equivalencia con la biblioteca. C: deduce la corrección logística, valida hiperparámetros y compara pérdidas de prueba. D: evalúa robustez de tres pérdidas usando contaminación conocida. E: calcula el objetivo de Taylor y la ganancia de las divisiones. F: compara la división por ventanas frente a plantas. Registra semilla, versiones de bibliotecas, configuración y resultados. Repite con al menos dos semillas, sin seleccionar la más favorable para tu informe.

Proyecto: crea un sistema sintético de sensores que mida un estado continuo o binario. Incluye una relación física no lineal explícita, ruido de medición y unidades repetidas. Define el objetivo de predicción, reserva unidades completas para prueba y compara una referencia física o lineal, CART, Random Forest y Gradient Boosting. Elige hiperparámetros por CV agrupada en entrenamiento. Para clasificación informa exactitud balanceada, matriz de confusión, Brier y log-loss; para regresión informa MAE, RMSE y gráficos de residuos. Analiza la influencia de la tasa y profundidad con curvas de validación. Entrega un notebook ejecutable y un informe con incertidumbres, limitaciones y un análisis de errores por unidad. No presentes una simulación como si fuera una medición de laboratorio. La rúbrica adicional está en la evaluación.

**Ejemplo 16.** Para una calibración con ley $F=20x+0.3$ N y 10 % de mediciones contaminadas por errores grandes, el laboratorio D obtuvo RMSE de 0.38840 N con pérdida cuadrática, 0.07646 N con absoluta y 0.07554 N con Huber. Se compara con la ley verdadera, no con las etiquetas ruidosas de entrenamiento. Si la meta fuese predecir las lecturas contaminadas en lugar de la fuerza subyacente, la métrica y el resultado podrían cambiar.

## 19. Formulario y errores frecuentes

| Concepto | Expresión / condición |
|---|---|
| Ensamble aditivo | $F_m=F_{m-1}+\nu b_m$ |
| Error ponderado AdaBoost | $e=\sum_iw_i\mathbf 1[y_i\ne h_i]$ |
| Coeficiente AdaBoost | $a=\frac12\ln[(1-e)/e]$, $0<e<1/2$ |
| Normalizador | $Z=2\sqrt{e(1-e)}$ en paso exacto |
| Pseudorresiduo cuadrático | $y-F$ |
| Pseudorresiduo logístico | $y-\sigma(F)$ |
| Hessiano logístico | $p(1-p)$ |
| Pseudorresiduo Huber | $\operatorname{clip}(y-F,-\delta,\delta)$ |
| Peso de hoja de segundo orden | $-G/(H+\lambda)$ |
| Costo por hoja óptima | $-G^2/[2(H+\lambda)]+\gamma$ |

Errores frecuentes: confundir error ponderado con proporción de fallos; usar el coeficiente doble de AdaBoost en la actualización de medio log-odds; convertir cualquier puntuación en probabilidad calibrada; ajustar pseudorresiduos como si fueran siempre residuos ordinarios; interpretar un paso Newton como óptimo exacto; omitir la penalización por hoja en la ganancia; escoger número de árboles usando prueba; confundir reducción de pérdida de entrenamiento con capacidad de generalización; aplicar importancia por impureza como prueba de causalidad; o asumir que boosting extrapola leyes físicas automáticamente.

## 20. Cierre y autoevaluación

Explica en voz alta la diferencia entre Bagging y Boosting sin mencionar nombres de bibliotecas. Deriva el coeficiente de AdaBoost y verifica por qué la masa de errores es 1/2 después del paso exacto. Deriva luego los pseudorresiduos de pérdida cuadrática y logística. Obtén la ganancia de segundo orden a partir de la minimización de cada hoja, prestando atención a la convención de suma de pérdidas. Si puedes reproducir estas deducciones, interpretar los seis laboratorios y defender el diseño de validación, estás en condiciones de realizar la evaluación. Este material cierra la Unidad 9, no implica que esté aprobada. La siguiente clase iniciará aprendizaje no supervisado con K-means y agrupamiento basado en distancias.

Consulta [referencias](referencias.md) para la correspondencia con el libro y la delimitación de las ampliaciones.
