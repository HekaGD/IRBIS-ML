# Clase 23 — Regresión logística y clasificación probabilística

**Módulo II · Unidad 7. Clasificación · 12–14 horas de trabajo sugeridas.**

## 0. Ruta de aprendizaje

En las clases 21 y 22 ajustamos respuestas continuas con mínimos cuadrados. Ahora la respuesta es una categoría: presencia de un pulso, estado de un sensor, condición física de una muestra. No basta con reemplazar la variable continua por cero y uno: debemos respetar la naturaleza de la observación y decidir qué cantidad queremos predecir. La regresión logística modela una probabilidad condicional, no una temperatura ni una frecuencia. Aprenderemos a deducir su objetivo de máxima verosimilitud, derivar gradiente y Hessiano, implementar Newton amortiguado, interpretar pesos y fronteras, y evaluar probabilidades y decisiones separadamente. Al final podrás entrenar y auditar un detector probabilístico en datos simulados sin confundir la calidad de la clasificación con una demostración causal.

Prerequisitos: clases 9–12 (cálculo y optimización), 13–20 (probabilidad, inferencia, entropía cruzada), 21–22 (regresión, bases y regularización). Lee los apartados 1–10, ejecuta los laboratorios A y B, sigue con 11–18 y termina las prácticas C–F, los ejercicios y la evaluación. Mantén un registro de unidades, semillas, convenciones de regularización y supuestos de independencia. La bibliografía especifica el alcance de las fuentes; los ejemplos físicos son modelos didácticos propios, no datos reales.

## 1. De la regresión a la clasificación

Sea $x\in\mathbb R^d$ el vector de características y $Y\in\{0,1\}$ la etiqueta. Definimos $p(x)=P(Y=1\mid X=x)$. Por las propiedades de una Bernoulli, $E[Y\mid X=x]=p(x)$ y $\operatorname{Var}(Y\mid X=x)=p(x)(1-p(x))$. La varianza depende de la entrada; un ruido normal aditivo de varianza constante no describe exactamente esta respuesta binaria. Una regresión lineal directa puede producir valores negativos o superiores a uno. Un umbral sobre esa salida puede clasificar, pero no convierte sus valores en probabilidades válidas. La logística construye una función cuyo rango está en (0,1) y un criterio de entrenamiento derivado del modelo de observación.

**Ejemplo 1.** Un detector entrega una característica de amplitud $x$ estandarizada. Si $p(x)=0.8$, la predicción probabilística no significa que el estado de una observación particular sea 80 % positivo: la etiqueta sigue siendo binaria. Entre observaciones comparables con esa probabilidad, la frecuencia de positivos debería aproximarse a 0.8 si el modelo está calibrado. La varianza condicional de $Y$ vale $0.8(0.2)=0.16$. Una decisión de declarar evento puede utilizar un umbral, que no es necesariamente 0.5.

Distingue clasificación discriminativa, que ajusta $P(Y\mid X)$ directamente, de clasificación generativa, que ajusta $P(X\mid Y)$ y $P(Y)$ y aplica Bayes. Un modelo discriminativo no está obligado a explicar la distribución de amplitudes de todas las clases. Esto ahorra parámetros en muchos casos, pero no permite generar señales físicas a partir de la etiqueta sin un modelo adicional.

## 2. Odds, logit y sigmoide

Para $0<p<1$, las odds o razón de probabilidades son $o=p/(1-p)$. Su logaritmo, el logit, tiene dominio real. El modelo supone que el logit es afín en las características:

$$\ln\frac{p(x)}{1-p(x)}=b+w^Tx=z.$$

Despejando, $p=e^z(1-p)$, por lo que

$$p=\sigma(z)=\frac{1}{1+e^{-z}}.$$

La sigmoide es monótona y satisface $\sigma(-z)=1-\sigma(z)$. Al derivar, $\sigma'(z)=e^{-z}/(1+e^{-z})^2=\sigma(z)(1-\sigma(z))$. La derivada máxima es 1/4 en cero; en los extremos es pequeña. Esto no implica que la pérdida logística tenga gradiente casi nulo para un ejemplo muy mal clasificado: veremos que el logaritmo de la verosimilitud cancela este factor.

**Ejemplo 2.** Si $z=\ln 3$, entonces las odds valen 3 y $p=3/4$. Si incrementamos el logit en $\ln 2$, las odds se duplican a 6, pero la probabilidad cambia a 6/7, no a 1.5. El mismo cambio de logit tiene diferente efecto sobre la probabilidad según el punto inicial. Una relación multiplicativa en odds no equivale a una diferencia constante en probabilidades.

![Sigmoide y derivada calculadas numéricamente](figuras/01-sigmoide.png)

El logit es adimensional. Si una característica se mide en voltios, su coeficiente debe tener unidades de voltio inverso. Después de estandarizar, el coeficiente mide el cambio de logit por una desviación estándar de la característica, manteniendo las demás fijas. Al comparar sensores con unidades distintas, la escala importa tanto en la interpretación como en la penalización.

## 3. Una derivación generativa desde Bayes

Sean dos clases con probabilidades previas $\pi_0,\pi_1$ y densidades normales multivariadas con medias $\mu_0,\mu_1$ y covarianza común positiva definida $\Sigma$. Por Bayes,

$$\ln\frac{P(Y=1\mid x)}{P(Y=0\mid x)}=\ln\frac{\pi_1}{\pi_0}+\ln\frac{p(x\mid 1)}{p(x\mid 0)}.$$

Expande ambas formas cuadráticas en las densidades. Los términos $x^T\Sigma^{-1}x$ y los determinantes se cancelan. Queda $w^Tx+b$ con

$$w=\Sigma^{-1}(\mu_1-\mu_0),\quad b=\ln(\pi_1/\pi_0)-\tfrac12(\mu_1^T\Sigma^{-1}\mu_1-\mu_0^T\Sigma^{-1}\mu_0).$$

Si las covarianzas difieren, no se cancela el término cuadrático. Esto motiva características de segundo grado sin afirmar que todos los datos sean normales. La regresión logística puede ajustar el mismo posterior lineal sin estimar separadamente medias y covarianza de las clases. No exige normalidad de las características; exige una aproximación adecuada de las log-odds.

**Ejemplo 3.** Para $X\mid 0\sim N(0,1)$, $X\mid 1\sim N(2,1)$ y prevalencia 0.2, $w=2$ y $b=\ln(0.2/0.8)-2=-3.3863$. La frontera para umbral 0.5 es $x=1.6931$. Con prevalencia 0.5 se movería a 1. Este desplazamiento se debe a la tasa base, no a cambios en la distribución del sensor. Una señal intermedia puede tener alta verosimilitud bajo ambas hipótesis; la tasa base modifica cómo las combinamos.

## 4. Verosimilitud Bernoulli y entropía cruzada

Para una muestra de $n$ observaciones condicionalmente independientes, fijamos la matriz de diseño $A$ con una columna de unos y un vector de parámetros $\theta=(b,w^T)^T$. Los logits son $z=A\theta$. Dada la entrada, cada etiqueta tiene masa $p_i^{y_i}(1-p_i)^{1-y_i}$. El producto de esas masas es la verosimilitud condicional. Tomando logaritmos y cambiando signo obtenemos

$$J_0(\theta)=\frac1n\sum_{i=1}^n[-y_i\ln p_i-(1-y_i)\ln(1-p_i)].$$

Es la entropía cruzada binaria (BCE) media, en nats. Usando $\ln\sigma(z)=z-\ln(1+e^z)$ y $\ln(1-\sigma(z))=-\ln(1+e^z)$, queda

$$J_0(\theta)=\frac1n\sum_i[\operatorname{softplus}(z_i)-y_i z_i].$$

En los cálculos para etiquetas binarias también puede escribirse $\operatorname{softplus}(-(2y_i-1)z_i)$. Esta última forma evita la cancelación de dos números grandes para positivos bien clasificados. La función de riesgo poblacional condicional es $H(p_*,q)=H(p_*)+D_{KL}(p_*\Vert q)$. Por la clase 20, se minimiza cuando $q=p_*$ si el modelo puede representar la verdad. La función logarítmica penaliza fuertemente la seguridad equivocada. La independencia condicional justifica el producto, y no se obtiene automáticamente al segmentar una misma medición en múltiples ventanas.

**Ejemplo 4.** Para una etiqueta 1, las predicciones 0.8 y 0.01 producen pérdidas $-\ln0.8=0.2231$ y $-\ln0.01=4.6052$. Para etiqueta 0, la predicción 0.8 cuesta $-\ln0.2=1.6094$. Todos estos casos tienen el mismo tamaño de muestra (uno), pero distintas contribuciones al entrenamiento. La exactitud binaria solo distingue en qué lado del umbral cae la probabilidad.

## 5. Estabilidad numérica: trabajar con logits

Una implementación ingenua evalúa $e^{-z}$ y después el logaritmo de la probabilidad. En precisión flotante, un logit de magnitud 1000 puede provocar desbordamiento o una probabilidad redondeada a exactamente uno. Para $z>0$, $\ln(1+e^z)=z+\ln(1+e^{-z})$; para $z\leq0$ la forma original es estable. Unificamos con $\max(z,0)+\ln(1+e^{-|z|})$. NumPy ofrece `logaddexp(0,z)` y SciPy `expit(z)`; ambas son apropiadas para estos problemas. No uses `log(sigmoid(z))` cuando puedas trabajar directamente con logits. Recortar probabilidades puede ser necesario para una métrica en software que recibe probabilidades, pero modifica el objetivo y oculta valores extremos si se utiliza en el entrenamiento sin cuidado.

**Ejemplo 5.** Con $z=1000$ e $y=0$, la pérdida estable es aproximadamente 1000; con $y=1$, aproximadamente cero. El gradiente para el primer ejemplo respecto al logit es aproximadamente 1, no cero. Para $z=-1000,y=1$, la pérdida también es 1000 y su gradiente es aproximadamente -1. Comprueba esto en el laboratorio A y piensa por qué una sigmoide seguida de una pérdida cuadrática no tiene el mismo comportamiento.

![Pérdidas logísticas según etiqueta y logit](figuras/02-perdida.png)

## 6. Gradiente, Hessiano y convexidad

Derivamos cada sumando $\ell_i=\operatorname{softplus}(z_i)-y_i z_i$. La derivada de softplus es la sigmoide, y $\partial z_i/\partial\theta=a_i$. Por la regla de la cadena,

$$\nabla J_0(\theta)=\frac1n A^T(p-y).$$

Derivando nuevamente, con $R=\operatorname{diag}(p_i(1-p_i))$,

$$\nabla^2 J_0(\theta)=\frac1n A^T R A.$$

Para cualquier vector $v$, $v^T H v=\sum_i p_i(1-p_i)(a_i^Tv)^2/n\geq0$. Así se prueba la convexidad de la pérdida, no de la sigmoide. Si $A$ tiene rango columna completo y todos los logits son finitos, la expresión es estrictamente positiva para $v\ne0$. Esto garantiza a lo sumo un minimizador finito, pero no garantiza que exista. Si hay colinealidad, algunos parámetros no son identificables sin restricciones. Para cualquier $v$, $v^THv\leq\|Av\|^2/(4n)$; de aquí una cota de Lipschitz para el gradiente $L\leq\|A\|_2^2/(4n)$.

**Ejemplo 6.** Con $x=(-1,0,1)$, $y=(0,1,1)$ e intercepto y peso inicialmente cero, $p_i=0.5$. El gradiente es $(-1/6,-1/3)^T$ y el Hessiano diagonal es $\operatorname{diag}(1/4,1/6)$. Con un paso de descenso de longitud 1 los parámetros se convierten en $(1/6,1/3)$. El paso de Newton sin regularización en ese punto es $(2/3,2)^T$. Ambos son direcciones de descenso locales, pero Newton ajusta la dirección a la curvatura y no requiere el mismo número de iteraciones.

## 7. Optimización: descenso del gradiente y Newton

Por la clase 11, un paso de gradiente suficientemente pequeño reduce una función diferenciable con gradiente Lipschitz. Utilizamos $\theta_{k+1}=\theta_k-\eta g_k$ y podemos tomar $\eta\leq1/L$ para una cota válida. Con muchas observaciones es posible usar minibatches; si se promedian gradientes de un muestreo uniforme, estos estiman el gradiente empírico completo sin sesgo. Si se balancean las clases al muestrear, la función efectiva cambia a menos que se corrijan los pesos. Para problemas pequeños, Newton aprovecha el Hessiano: resuelve $Hd=-g$ y busca un paso que reduzca la pérdida. No calcula la inversa explícita. Una búsqueda de Armijo reduce el paso hasta satisfacer una condición suficiente de descenso. Una tolerancia en la norma del gradiente, junto con un límite de iteraciones, es preferible a confiar en que una curva visual parece plana.

IRLS (mínimos cuadrados reponderados iterativamente) es una expresión alternativa de Newton. Para el objetivo sin penalizar, si $R$ es invertible, definimos la pseudo-respuesta $u=A\theta+R^{-1}(y-p)$. Las ecuaciones normales ponderadas son $A^TRA\theta_{nuevo}=A^TRu$. Al sustituir $u$, se recupera el paso de Newton. Los pesos $R_{ii}$ cambian en cada iteración; no son varianzas instrumentales conocidas de antemano como en WLS de clase 21. Para logits saturados, dividir por $R_{ii}$ puede ser inestable, por lo que implementamos gradiente y Hessiano directamente.

![Convergencia de descenso y Newton en el mismo objetivo](figuras/03-optimizacion.png)

**Ejemplo 7.** Para un diseño con norma espectral 20, $n=100$ y penalización Ridge 0.1, se tiene $L\leq400/400+0.1=1.1$. Una tasa de aprendizaje 0.8 es inferior a $1/1.1=0.9091$. Es una garantía conservadora, no una tasa óptima universal. Escalar las características utilizando solo el entrenamiento puede disminuir la condición del problema y facilitar la convergencia.

## 8. Separabilidad y regularización

Si existe una dirección $v$ para la que $(2y_i-1)a_i^Tv>0$ en todos los ejemplos, multiplicarla por un factor $c\to\infty$ lleva la pérdida a cero sin alcanzar cero para ningún parámetro finito. Por tanto, no existe MLE finito en separación completa. Con datos casi separables, los pesos pueden ser muy grandes y sensibles a observaciones individuales. Esto no es una prueba de que los estados físicos sean perfectamente distinguibles en nuevas mediciones. La separación puede ser consecuencia de pocos datos o una característica que revela la etiqueta directamente.

Definimos la convención de esta clase:

$$J_\lambda=J_0+\frac{\lambda}{2}\|w\|_2^2,$$

sin penalizar el intercepto. Sea $D=\operatorname{diag}(0,1,\ldots,1)$. El gradiente agrega $\lambda D\theta$ y el Hessiano agrega $\lambda D$. Con ambas clases presentes, $\lambda>0$ garantiza coercividad también en el intercepto (si los pesos permanecen acotados, llevar el intercepto a infinito aumenta la pérdida de una clase). La solución es única por la positividad estricta del Hessiano. Un prior normal independiente sobre $w$ con varianza $1/(n\lambda)$ corresponde a esta penalización MAP si el intercepto tiene prior plano. El prior depende de la convención de promedio; no confundas $\lambda$ con el parámetro `C` del software. Con el solver `lbfgs`, sin pesos muestrales, el objetivo equivalente de Scikit-learn es la suma de BCE más $\|w\|^2/(2C)$, por lo que $C=1/(n\lambda)$. La penalización L1 puede seleccionar características pero la interpretación exige cautela.

**Ejemplo 8.** Si $x=(-2,-1,1,2)$ y $y=(0,0,1,1)$, con $b=0$ y $w=c>0$ la pérdida disminuye indefinidamente hacia cero. Ridge obliga a equilibrar BCE y tamaño de los coeficientes. Para $n=100$, $\lambda=0.02$, corresponde `C=0.5`; al aumentar $\lambda$, la penalización aumenta, pero `C` disminuye. El laboratorio B verifica esta equivalencia con los gradientes en un problema con solapamiento.

![Separación completa y objetivos penalizados](figuras/04-separacion.png)

## 9. Fronteras de decisión y funciones de base

La regla que declara clase 1 cuando $p\geq\tau$, para $0<\tau<1$, equivale a $w^Tx+b\geq\ln(\tau/(1-\tau))$. En dos dimensiones la frontera es una recta, con $w$ perpendicular a ella; en dimensión $d$ es un hiperplano. Si $w=0$, la decisión es constante. La distancia euclidiana con signo a la frontera es el logit desplazado dividido por $\|w\|$, en las coordenadas usadas para entrenar; no es por sí misma incertidumbre calibrada ni distancia física. Al utilizar funciones de base $\phi(x)$, el hiperplano en ese espacio puede proyectarse como una curva en la entrada. La convexidad respecto a los pesos se conserva si $\phi$ es fija.

**Ejemplo 9.** Si $w=(2,-1)$, $b=-0.5$, la frontera a umbral 0.5 es $x_2=2x_1-0.5$. Para umbral 0.8 cambia a $x_2=2x_1-0.5-\ln4$. Aumentar el umbral reduce el conjunto de puntos declarados positivos. Con la característica $\phi(x)=x_1^2+x_2^2$, un logit $3(\phi-1)$ produce una frontera circular de radio 1. No se ha usado una red neuronal, sino una transformación de entrada conocida.

![Fronteras lineal y cuadrática sobre datos sintéticos](figuras/05-fronteras.png)

## 10. Interpretar parámetros e incertidumbre

En un modelo afín, incrementar $x_j$ una unidad multiplica las odds por $e^{w_j}$ manteniendo las otras características fijas. Para una variación $\Delta x_j$, el factor es $e^{w_j\Delta x_j}$. El efecto marginal sobre la probabilidad es $p(1-p)w_j$, distinto para cada entrada. Con funciones de base o interacciones, debe aplicarse la regla de la cadena: el coeficiente de una interacción no es un efecto constante sobre la variable original. La interpretación es asociativa, no causal. Si una característica depende del tratamiento o del instrumento, su peso puede reflejar una confusión o un artefacto.

La información observada para el MLE sin penalizar es $A^TRA$ (suma). En condiciones regulares y con independencia, la covarianza asintótica se aproxima por $(A^TRA)^{-1}$. La información esperada condicional a $A$ tiene la misma expresión evaluada en el parámetro verdadero. El inverso del Hessiano penalizado no es automáticamente la covarianza frecuentista de un estimador Ridge; hay sesgo, y una interpretación posterior de Laplace requiere especificar el prior. La incertidumbre de parámetros no se obtiene de las probabilidades predichas. Los errores agrupados requieren otros métodos de inferencia, como estimaciones robustas por conglomerados o bootstrap de unidades independientes.

**Ejemplo 10.** Si $w_j=0.7$ por unidad de amplitud estandarizada, las odds se multiplican por $e^{0.7}=2.014$. Si la probabilidad inicial es 0.2, las odds pasan de 0.25 a 0.5034 y la probabilidad a 0.3348. Si era 0.8, pasan de 4 a 8.055 y la probabilidad a 0.8896. Un solo coeficiente tiene dos cambios de probabilidad muy diferentes.

## 11. Clasificación multiclase y Softmax

Para $K$ clases mutuamente excluyentes, definimos $z_k=b_k+w_k^Tx$ y

$$p_k=\frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}},\qquad \sum_k p_k=1.$$

La transformación no cambia si sumamos la misma constante a todos los logits de una observación. Esto implica que hay redundancia de parámetros en la forma de $K$ vectores; podemos fijar una clase de referencia o regularizar y elegir una convención. La pérdida para etiqueta entera $y$ es $\operatorname{logsumexp}(z)-z_y$. Para estabilidad, resta $m=\max_j z_j$ antes de exponenciar. Con etiqueta one-hot $t_k$, el gradiente respecto al logit es $p_k-t_k$. Para deducirlo deriva logsumexp: $\partial\ln\sum_j e^{z_j}/\partial z_k=p_k$. La matriz Hessiana respecto a los logits es $\operatorname{diag}(p)-pp^T$; su forma cuadrática es la varianza ponderada de los componentes del vector, no negativa. Tiene una dirección nula (todos unos). La pérdida en los parámetros lineales es convexa, pero una parametrización redundante no garantiza unicidad sin condiciones adicionales.

**Ejemplo 11.** Para logits $(2,1,0)$, resta el máximo para obtener $(0,-1,-2)$. Las probabilidades son $(0.66524,0.24473,0.09003)$. Si la clase observada es la segunda, la pérdida vale aproximadamente 1.4076 y el gradiente $(0.66524,-0.75527,0.09003)$. La suma de componentes es cero, coherente con la invariancia a un desplazamiento común. En un detector de tres estados (reposo, pulso, saturación), si los estados son excluyentes, esta normalización es útil. Si varios estados pueden coexistir, se requiere un modelo multilabel con varias sigmoides, no una softmax obligatoria.

![Regiones y probabilidades multiclase](figuras/06-softmax.png)

## 12. De la probabilidad a la acción: costos

Sean $C_{FP},C_{FN}>0$ los costos de falsa alarma y omisión, y cero los costos de aciertos. Dado $x$, declarar positivo tiene riesgo $C_{FP}(1-p)$ y declarar negativo tiene riesgo $C_{FN}p$. Elige positivo si

$$p\geq \frac{C_{FP}}{C_{FP}+C_{FN}}.$$

La deducción resulta de comparar los dos riesgos. Requiere probabilidades calibradas en la población objetivo y costos consistentes con la decisión. No implica que ese umbral sea óptimo para F1, exactitud balanceada o cualquier otra métrica. Si existe un costo por activar una medición adicional o una opción de abstenerse, deben incluirse acciones y riesgos adicionales. El criterio se elige antes de evaluar la prueba final; optimizar el umbral sobre test contamina la evaluación.

**Ejemplo 12.** Si perder un pulso cuesta nueve veces una falsa alarma, el umbral bayesiano es 0.1. Un evento con $p=0.2$ tiene riesgo 0.8 al activar y 1.8 al no activar (en unidades de costo de falsa alarma). Por tanto activamos, aunque el resultado más probable sea negativo. En un instrumento físico los costos pueden representar tiempo de inspección y oportunidad de registrar fenómenos, no necesariamente dinero.

## 13. Métricas de decisión y de probabilidad

La matriz de confusión cuenta TP, FP, TN y FN. Sensibilidad $TP/(TP+FN)$, especificidad $TN/(TN+FP)$, precisión positiva $TP/(TP+FP)$, exactitud $(TP+TN)/n$ y F1 $2TP/(2TP+FP+FN)$. Los denominadores cero deben tratarse explícitamente. La curva ROC representa TPR frente a FPR al variar el umbral; AUC es la probabilidad de que un positivo aleatorio obtenga una puntuación superior a un negativo, más media contribución de los empates. La curva precisión-recall destaca el comportamiento cuando los positivos son escasos. Su referencia sin información depende de la prevalencia. ROC AUC no evalúa si las probabilidades son correctas, y no fija un punto operativo. Una curva PR puede cambiar al modificar la prevalencia aunque las distribuciones condicionales de puntuación no cambien.

La pérdida logarítmica y el Brier $n^{-1}\sum_i(p_i-y_i)^2$ evalúan las probabilidades. Ambas son reglas de puntuación propias: para Brier, el riesgo condicional es $p_*(1-p_*)+(q-p_*)^2$, por expansión del cuadrado. La entropía cruzada tiene la misma propiedad por KL. Un clasificador que emite siempre la prevalencia puede estar calibrado pero carecer de discriminación. Debemos medir ambas dimensiones. Las métricas deben calcularse sobre las mismas observaciones para comparar modelos.

**Ejemplo 13.** En 1000 ventanas independientes, hay 50 eventos; un clasificador detecta 40 de ellos y emite 95 falsas alarmas. Sensibilidad 0.8, especificidad 0.9, precisión $40/135=0.2963$ y exactitud 0.895. Un modelo que siempre declara negativo tiene exactitud 0.95, pero sensibilidad cero. La exactitud puede favorecer el modelo menos útil según el objetivo. Elige métricas y costos según el experimento, no por el valor más atractivo.

## 14. Calibración y cambio de prevalencia

Una curva de confiabilidad divide las predicciones en intervalos y compara su promedio con la fracción observada de positivos. Con pocas observaciones en un bin la estimación es ruidosa; no interpretes una pequeña desviación como evidencia concluyente. El número de bins, la incertidumbre y el conjunto usado deben registrarse. Un modelo logístico no está garantizado a estar calibrado: puede estar mal especificado, regularizado o entrenado bajo una distribución distinta. La calibración posterior (por ejemplo una regresión logística sobre los logits o calibración isotónica) requiere datos de validación independientes del ajuste principal y se comprueba finalmente en test.

Si el único cambio entre entrenamiento y despliegue es la prevalencia, es decir $p_{train}(x\mid y)=p_{target}(x\mid y)$, entonces la razón de verosimilitudes se mantiene. La corrección es

$$\operatorname{logit}p_{target}(x)=\operatorname{logit}p_{train}(x)+\operatorname{logit}\pi_{target}-\operatorname{logit}\pi_{train}.$$

No sirve si las características condicionales cambian por otro instrumento, distinta especie o procedimiento. Ponderar clases o sobremuestrear positivos puede mejorar una decisión particular, pero modifica el objetivo y puede distorsionar la interpretación probabilística. Reporta la prevalencia de entrenamiento y la esperada en aplicación.

**Ejemplo 14.** Un modelo calibrado en un entrenamiento balanceado asigna $p=0.8$ a una lectura. Con prevalencia de aplicación 0.1 y cambio exclusivo de prior, las odds objetivo son $4\times(0.1/0.9)=4/9$ y la probabilidad es $4/13=0.3077$. Usar directamente 0.8 sobreestima la probabilidad. El laboratorio E compara esta corrección con el ajuste sin corregir y muestra por qué AUC puede permanecer idéntica.

![Calibración y costo de decisiones bajo cambio de prevalencia](figuras/07-calibracion.png)

## 15. Diseño experimental y fuga de información

En una investigación acústica con plantas, cada ventana puede tener energía relativa, frecuencia dominante, ruido de fondo y tasa de pulsos. Las ventanas de una misma planta comparten rasgos, posición, condiciones de medición y etiqueta del tratamiento. Si se distribuyen al azar en entrenamiento y prueba, el modelo puede reconocer identidad en lugar de estado hídrico. Define primero el objetivo: predecir una ventana futura de la misma planta, o generalizar a una planta que nunca fue observada. Para este último objetivo utiliza grupos completos (GroupKFold, GroupShuffleSplit, o StratifiedGroupKFold si es viable), registra cuántas unidades independientes hay y comprueba que ambas clases existan en los subconjuntos. El preprocesamiento se ajusta dentro de cada fold, mediante Pipeline. Las características derivadas de toda la sesión pueden producir fuga incluso si se ha separado por planta; calcula transformaciones que estén disponibles en el momento de predicción.

**Ejemplo 15.** Con 30 plantas y 20 ventanas por planta, tienes 600 registros pero solo 30 unidades para comparar entre plantas. Reservar seis plantas produce 120 ventanas de prueba si todas tienen 20 registros. No equivale a evaluar 120 plantas nuevas. En una validación cruzada, el resultado agregado por ventanas puede dar más peso a plantas con más registros; para un objetivo por planta define agregación y métricas por planta antes de analizar. Los resultados de un clasificador no prueban por sí mismos que la señal provenga de un mecanismo fisiológico específico.

![Evaluación por ventanas frente a unidades experimentales](figuras/08-grupos.png)

## 16. Implementación reproducible y selección del modelo

El flujo adecuado comienza por una tabla de entradas, etiquetas, grupos y unidades. Se separa el test antes de transformar datos. Dentro de entrenamiento se construye un Pipeline con imputación si corresponde, transformación de características, escalado y LogisticRegression. Selecciona hiperparámetros de acuerdo con un criterio previamente fijado, usando validación cruzada que respete grupos o tiempo. En un problema donde importa la probabilidad, una puntuación de validación como `neg_log_loss` puede ser más adecuada que exactitud. Para evaluar decisiones, conserva probabilidades y selecciona umbral en validación según los costos. Finalmente ajusta el modelo en entrenamiento con hiperparámetros fijos y reporta el rendimiento de test una vez. Si la estimación de rendimiento se usa para elegir entre muchas arquitecturas, considera validación cruzada anidada; el test no debe convertirse en otro fold de búsqueda.

No uses información de la variable objetivo en normalización, selección de características o construcción de grupos. Si el objetivo depende del tratamiento asignado, etiqueta las plantas según protocolo, no según el mismo indicador acústico que quieres validar. Guarda también el orden de las características, parámetros de preprocesamiento y clases de salida: `predict_proba` usa el orden de `classes_` y no todas las etiquetas están codificadas 0/1. La reproducibilidad de una simulación no sustituye la representatividad del diseño experimental.

## 17. Conexión con redes neuronales y modelos GLM

La regresión logística es un modelo lineal generalizado con distribución Bernoulli y enlace canónico logit. La variable sistemática es una combinación lineal; la media condicional se obtiene mediante el enlace inverso. En una red neuronal, la última capa puede producir logits a partir de características aprendidas. La pérdida continúa siendo BCE o entropía cruzada softmax, pero las capas anteriores introducen no convexidad. El gradiente $p-y$ se propaga mediante la regla de la cadena, igual que en la clase 10. Una función de activación sigmoide no hace que una capa sea un clasificador calibrado por sí sola: la pérdida, los datos y las hipótesis de entrenamiento importan. En problemas de conteo utilizaremos otras familias y enlaces; la logística no sirve para predecir directamente número de pulsos sin definir una etiqueta binaria.

**Ejemplo 16.** Un clasificador de tres estados recibe un vector de cuatro características aprendidas. Con softmax, la última capa contiene $3(4+1)=15$ parámetros si no se fija referencia. Al sumar el mismo vector a los tres conjuntos de pesos y la misma constante a los interceptos, las probabilidades no cambian. Un modelo con referencia tiene 10 parámetros libres. Si las cuatro características son producidas por una red, las ecuaciones de gradiente de la última capa siguen siendo las mismas, pero la convexidad conjunta ya no se deduce de la Hessiana logística.

## 18. Laboratorios y proyecto integrador

A. Calcula sigmoide, derivada y BCE estable; verifica valores extremos y simula la derivación desde Bayes. B. Implementa gradiente y Newton con penalización; verifica gradiente por diferencias centrales y contrasta con Scikit-learn. Investiga separación completa. C. Compara fronteras lineales y cuadráticas utilizando un problema radial. D. Implementa softmax multiclase con logits estables, gradiente y descenso, y comprueba su invariancia. E. Simula un cambio de prevalencia y analiza calibración, AUC, Brier y costos. F. Simula ventanas agrupadas por unidad y compara la evaluación por ventanas y por grupos. Los resultados están almacenados en el notebook de laboratorio; cambia un parámetro a la vez y documenta el efecto observado.

Proyecto: construye un detector de estados físicos en datos sintéticos con al menos 40 unidades independientes y dos clases, generando características de señal y una variable de ruido común. Declara cómo simulas la etiqueta y qué información está disponible en aplicación. Compara una regresión logística lineal con una de base cuadrática usando validación cruzada por unidad; elige regularización dentro de entrenamiento, fija un umbral por costos y evalúa en unidades reservadas. Entrega código reproducible, matriz de confusión, ROC y PR, Brier y log-loss, curva de confiabilidad con recuentos, y discusión de errores. Analiza al menos un cambio de prevalencia o ruido. No presentes el experimento sintético como datos reales. Describe qué mediciones y controles serían necesarios para evaluar el modelo con plantas u otros sistemas reales. Rúbrica adicional: diseño sin fuga 5, derivación y código 5, evaluación 5, interpretación física y límites 5.

## 19. Formulario y errores frecuentes

Logit $=\ln(p/(1-p))$; sigmoide $=(1+e^{-z})^{-1}$; derivada $=p(1-p)$. BCE estable $=\operatorname{softplus}(-(2y-1)z)$. Gradiente medio $=A^T(p-y)/n$; Hessiano medio $=A^TRA/n$. Ridge agrega $\lambda D\theta$ y $\lambda D$ respectivamente. Para softmax, usa logsumexp y gradiente $P-T$. Umbral de costo $=C_{FP}/(C_{FP}+C_{FN})$. Corrección de prior: diferencia de logits de prevalencias. Las fórmulas de la información usan pérdida suma, no promedio. Verifica la convención antes de comparar programas.

Errores a evitar: confundir odds con probabilidad; confundir convexidad con existencia de MLE; interpretar un coeficiente como causal; evaluar probabilidades con exactitud solamente; optimizar el umbral en test; usar un particionado de ventanas para inferir generalización a nuevas unidades; asumir calibración universal; tratar `C` como $\lambda$; calcular logaritmos de probabilidades redondeadas; aplicar softmax a etiquetas simultáneas. En un informe científico, especifica la distribución de los datos y el nivel de independencia, la población objetivo, el modelo y el procedimiento de selección.

## 20. Cierre y autoevaluación

Explica sin código: ¿por qué el Hessiano es semidefinido positivo? ¿Cómo se produce una frontera circular con un modelo lineal en parámetros? ¿Qué ocurre con los pesos si la separación es completa? ¿Por qué aumentar el número de ventanas no garantiza generalización? ¿Por qué dos modelos con la misma AUC pueden tener distinto Brier? Resuelve los diez ejercicios antes de consultar las soluciones. La evaluación sobre 20 mide derivación, cálculo e interpretación. Las notas deben registrarse únicamente cuando completes la evaluación. La siguiente clase abordará clasificadores generativos (Naive Bayes, LDA y QDA) y sus supuestos, retomando la derivación bayesiana del apartado 3.

**Lecturas:** [referencias](referencias.md). **Prácticas:** [laboratorio](laboratorio.ipynb), [ejercicios](ejercicios.ipynb), [soluciones](soluciones.ipynb), [evaluación](evaluacion.md).
