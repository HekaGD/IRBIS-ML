# Clase 22 · Regresión polinomial, funciones de base y regularización

Módulo II — Machine Learning clásico · Unidad 6 — Regresión

## 0. Ruta de aprendizaje

Tiempo orientativo: 12–14 horas. Dedica cuatro horas a las deducciones, cuatro a los laboratorios, dos a los problemas y el resto a la evaluación y el proyecto. Antes de comenzar, recupera la clase 08 (SVD), la 12 (optimización proximal), la 17 (MLE/MAP), la 19 (regresión bayesiana) y la 21 (regresión lineal). Ahora uniremos esos resultados en un algoritmo que puede describir curvas no lineales sin convertir el ajuste en una persecución del ruido.

Al terminar debes poder construir matrices de características, elegir su complejidad, deducir Ridge y Lasso, verificar sus soluciones y seleccionar hiperparámetros sin contaminar una prueba. En particular, debes distinguir una predicción interpolada de una extrapolación y un coeficiente seleccionado de una conclusión causal. Usaremos la notación $n$ para observaciones, $p$ para características sin intercepto, $d$ para grado y $\lambda$ para regularización cuadrática. Adoptaremos una convención explícita de pérdida; otras bibliotecas pueden multiplicarla por una constante.

## 1. Del modelo lineal a una ley curvada

La regresión lineal de la clase 21 no exige que $f(x)$ sea una recta. Exige que sea lineal en los parámetros desconocidos. Una función de base transforma entradas antes de ajustar los pesos. Es posible conocer por física parte de la forma funcional, por ejemplo desplazamiento de una partícula bajo aceleración constante, pero no sus parámetros. En otros casos se elige una familia flexible para aproximar una relación desconocida dentro de un intervalo experimental.

$$ y_i=f(x_i)+\varepsilon_i,\quad f_w(x)=b+\sum_{j=1}^p w_j\phi_j(x). $$

El vector $\phi(x)$ es una representación determinista de la entrada. Si los centros o anchos de las funciones de base también se entrenan, el problema deja de ser lineal respecto a todos los parámetros. Mantenerlos fijos permite resolver un problema convexo en los pesos. Esta es una idea puente hacia kernels y redes neuronales: una capa de características fija seguida de una combinación lineal ya produce modelos muy expresivos.

**Ejemplo 1 — Movimiento con aceleración.** Si $s(t)=s_0+v_0t+gt^2/2$, el vector de base es $(t,t^2/2)$, y el intercepto representa $s_0$. Para $s_0=0.1$ m, $v_0=0.4$ m/s, $g=9.8$ m/s², a $t=2$ s se obtiene $s=20.5$ m. La pendiente de una recta en $t$ no sería una buena estimación de $g$. En cambio, el coeficiente de $t^2/2$ tiene unidades de aceleración y puede interpretarse directamente cuando el modelo físico es válido.

## 2. Polinomios, interacciones y matriz de diseño

En una dimensión, $\phi_j(x)=x^j$ para $j=1,\ldots,d$. Agregamos una columna de unos para el intercepto. La matriz $\Phi$ de forma $n\times(d+1)$ es una matriz de Vandermonde. Cada fila corresponde a una observación; cada columna a una potencia. En varias dimensiones se admiten monomios $x_1^{a_1}\cdots x_m^{a_m}$ con $\sum a_i\leq d$. El número de monomios incluyendo la constante es $\binom{m+d}{d}$: se cuenta el número de soluciones no negativas de $a_1+\cdots+a_m+a_{m+1}=d$, donde el último exponente es holgura. Por ello, incluso grados moderados pueden aumentar mucho la dimensión.

**Ejemplo 2 — Dos sensores.** Para dos entradas $u,v$ y grado dos, la base es $(1,u,v,u^2,uv,v^2)$. Si $u=2,v=3$, la fila es $(1,2,3,4,6,9)$. Un término $uv$ permite que el efecto marginal de $u$ dependa de $v$: $\partial f/\partial u=w_u+2w_{u^2}u+w_{uv}v$. No debemos confundir una interacción estadística con una interacción física demostrada. Si hay 10 variables y grado 4, aparecen $\binom{14}{4}=1001$ columnas; con 100 observaciones no se pueden identificar 1001 parámetros mediante mínimos cuadrados ordinarios.

Una vez construida la matriz, la solución OLS es $\hat\theta=\Phi^+y$. Si $\Phi$ tiene rango completo, equivale a resolver las ecuaciones normales. No uses la inversa explícita: la condición de $\Phi^T\Phi$ es el cuadrado de la condición de $\Phi$. En el laboratorio se usará `lstsq` y la SVD. Evita duplicar el intercepto: `PolynomialFeatures(include_bias=False)` con un estimador que ya ajusta intercepto.

## 3. Otras funciones de base

Los monomios son globales: cambiar un peso modifica la función en todo el dominio. Para fenómenos localizados podemos usar bases radiales gaussianas $\phi_j(x)=\exp[-(x-c_j)^2/(2h^2)]$, con centros $c_j$ y ancho $h>0$. Centros muy separados dejan zonas sin cobertura; anchos grandes hacen columnas similares y mal condicionadas. Anchos pequeños pueden interpolar ruido. Una base radial puede aproximar picos espectrales, pero su ancho no representa necesariamente la anchura física de un pico si se ha elegido solo por rendimiento predictivo.

Las bases de Fourier $\sin(k\omega x)$ y $\cos(k\omega x)$ son adecuadas para periodicidad conocida. Las bases de Chebyshev son útiles sobre $[-1,1]$: $T_0=1$, $T_1=x$, $T_{j+1}=2xT_j-T_{j-1}$. Su magnitud no supera uno dentro de ese intervalo, lo que reduce problemas de escala respecto a potencias de una variable grande. La ortogonalidad teórica bajo peso $1/\sqrt{1-x^2}$ no implica ortogonalidad exacta en cualquier muestra.

**Ejemplo 3 — Pulso localizado.** Con centro $c=2$ s y ancho $h=0.5$ s, la activación a $x=2.5$ s es $e^{-1/2}=0.60653$. Con dos bases y pesos 3 y 1, la señal predicha combina ambas formas. Si el objetivo es recuperar el tiempo de llegada desconocido, fijar el centro a 2 s puede ser insuficiente: entonces se requiere optimización no lineal o una malla de centros. La selección de centros a partir de datos debe hacerse dentro del entrenamiento.

![Bases polinomial, Chebyshev y radial sobre el mismo dominio](figuras/01-bases.png)

## 4. Condicionamiento, escala e identificabilidad

Si se miden tiempos entre 100 y 110 s, $t^{10}$ es enormemente mayor que $t$. Las columnas tienen escalas muy diferentes y pueden ser casi dependientes. Centrar y escalar la entrada antes de elevarla a potencias reduce esta disparidad. No soluciona por sí solo toda colinealidad. Cambiar a bases ortogonales puede ayudar aún más. Bajo un cambio invertible de base, el conjunto de funciones representables por OLS es el mismo; las coordenadas de los pesos no lo son. Ridge y Lasso dependen de esas coordenadas y, por tanto, el cambio de base modifica el prior o penalización implícita.

**Ejemplo 4 — Unidades.** Para una elongación en m, un término $w x^2$ tiene coeficiente en unidades de la respuesta por m². Si usamos cm, $x_{cm}=100x_m$, el coeficiente se divide entre $10^4$. Penalizar numéricamente ambos coeficientes con el mismo $\lambda$ no expresa la misma creencia física. La estandarización permite comparar efectos por una desviación estándar, pero debe ajustarse solo a datos de entrenamiento. Cuando se conocen escalas físicas previas es preferible especificarlas conscientemente.

Un coeficiente enorme no necesariamente implica una señal grande; dos términos grandes pueden cancelarse dentro del dominio. La cancelación produce sensibilidad al redondeo y a perturbaciones. El laboratorio compara condiciones de las matrices, no solo la pérdida. Una predicción aceptable en el dominio observado no prueba que los coeficientes representen parámetros físicos individuales.

## 5. Subajuste, sobreajuste y riesgo esperado

El error de entrenamiento mide ajuste a observaciones disponibles. El error de generalización mide comportamiento sobre nuevas observaciones generadas según el objetivo de aplicación. Si ampliamos bases anidadas, el RSS mínimo de entrenamiento no puede aumentar: el modelo nuevo puede reproducir al anterior poniendo los pesos adicionales a cero. Pero eso no garantiza un descenso del error futuro. Un grado bajo que no captura curvatura genera subajuste; un grado alto que reproduce fluctuaciones accidentales genera sobreajuste. Esta distinción no depende solo de la cantidad de parámetros: también depende de la distribución de entradas, ruido, regularización y tamaño de muestra.

**Ejemplo 5 — Interpolación engañosa.** Con tres observaciones en posiciones distintas, existe un único polinomio de grado a lo sumo dos que pasa por ellas. Si $x=(-1,0,1)$ e $y=(1,0.3,1)$, obtenemos $f(x)=0.3+0.7x^2$. Si la función real era $x^2$, la observación central tenía ruido de 0.3; el polinomio interpolador interpreta esa fluctuación como señal. En $x=2$ predice 3.1 en vez de 4. El error de entrenamiento cero no aporta una garantía de extrapolación.

![Ajustes de distintos grados a observaciones de una función periódica ruidosa](figuras/02-ajustes.png)

![Curvas de error de entrenamiento y generalización por grado](figuras/03-generalizacion.png)

En una investigación, la curva de prueba debe reservarse para la evaluación final; las curvas de laboratorio anteriores comparan contra una función sintética conocida para estudiar el fenómeno, no para seleccionar un modelo real usando un test. En aplicaciones reales las etiquetas de prueba permanecen ocultas durante el desarrollo.

## 6. Descomposición sesgo–varianza

Sea $Y=f(x)+\varepsilon$ con $E\varepsilon=0$, $\operatorname{Var}(\varepsilon)=\sigma^2$ y ruido futuro independiente del conjunto de entrenamiento $D$. Para $\hat f_D(x)$, define $m(x)=E_D\hat f_D(x)$. Al sumar y restar $m(x)$ y expandir el cuadrado, los términos cruzados se anulan porque $E_D(\hat f_D-m)=0$ y el ruido futuro tiene media cero. Así:

$$ E_{D,Y}(Y-\hat f_D(x))^2=\sigma^2+[m(x)-f(x)]^2+E_D[(\hat f_D(x)-m(x))^2]. $$

El primer término es ruido irreducible condicionado a la entrada, el segundo es sesgo cuadrático y el tercero es varianza del procedimiento. Si el ruido es heterocedástico, sustituye $\sigma^2$ por $\sigma^2(x)$. La identidad es puntual; se puede promediar sobre una distribución objetivo de entradas. Una única realización no permite identificar por separado sesgo y varianza; en simulación se conocen la verdad y las repeticiones, pero con datos reales se necesitan aproximaciones y supuestos.

**Ejemplo 6 — Comparación de predictores.** Si en un punto $f=2$, el modelo A tiene media 1.8 y varianza 0.03, y B tiene media 2.0 y varianza 0.10, sus errores de estimación son $0.04+0.03=0.07$ y $0+0.10=0.10$. Con ruido futuro de varianza 0.25, los riesgos predictivos son 0.32 y 0.35. Un poco de sesgo puede reducir el riesgo global. No hay un modelo óptimo para todas las funciones y todos los diseños.

![Sesgo cuadrático y varianza de modelos polinomiales, estimados con experimentos repetidos](figuras/04-sesgo-varianza.png)

## 7. Ridge: deducción y convención de escala

Trabajamos con características centradas $X$ y respuesta centrada $y_c=y-\bar y$; el intercepto se recupera como $b=\bar y-\bar x^Tw$. Nuestra convención para Ridge es:

$$ J_2(w)=\frac{1}{2n}\|y_c-Xw\|_2^2+\frac{\lambda}{2}\|w\|_2^2. $$

Derivando, $\nabla J_2=X^T(Xw-y_c)/n+\lambda w$. Al igualar a cero:

$$ (X^TX+n\lambda I)\hat w=X^Ty_c. $$

El Hessiano $X^TX/n+\lambda I$ tiene autovalores $s_j^2/n+\lambda$ y es definido positivo para $\lambda>0$, incluso si el diseño es de rango deficiente. Por ello el mínimo es único. Para $\lambda=0$ se recupera OLS si hay rango completo; de otro modo se debe elegir una solución, por ejemplo la de norma mínima. Una alternativa numéricamente estable consiste en ajustar por `lstsq` el sistema aumentado con filas $\sqrt{n\lambda}I$ y respuestas cero. Esta formulación no penaliza el intercepto.

Scikit-learn `Ridge(alpha=A)` minimiza RSS más $A\|w\|^2$, por tanto $A=n\lambda$. No confundas este `alpha` con el de Lasso. Comparar valores de hiperparámetro entre bibliotecas sin verificar la definición puede producir conclusiones falsas.

**Ejemplo 7 — Dos direcciones.** Supongamos $X^TX/n=\operatorname{diag}(4,0.01)$ y $X^Ty_c/n=(8,0.02)^T$. OLS produce $(2,2)$. Con $\lambda=0.1$, Ridge produce $(8/4.1,0.02/0.11)=(1.95122,0.18182)$. La dirección débil se contrae mucho más que la dirección bien medida. Esto explica por qué Ridge ayuda frente a colinealidad, pero también por qué puede sesgar una señal verdadera situada en una dirección de baja varianza.

## 8. Filtro espectral de Ridge

Para una SVD reducida $X=U\operatorname{diag}(s)V^T$, la solución es

$$ \hat w_\lambda=\sum_j\frac{s_j}{s_j^2+n\lambda}(u_j^Ty_c)v_j. $$

En OLS el factor es $1/s_j$ para $s_j>0$. Si $s_j$ es pequeño, amplifica el ruido. Ridge lo reemplaza por un factor acotado; la contribución de la predicción en el espacio columna se multiplica por $s_j^2/(s_j^2+n\lambda)$. El número efectivo de grados de libertad de la parte centrada es la traza del operador de suavizado, $\sum_j s_j^2/(s_j^2+n\lambda)$; se añade uno si ajustamos intercepto. No es un número de parámetros enteros y depende del diseño y de la penalización.

**Ejemplo 8 — Filtrado.** Si $s=(10,1,0.1)$ y $n\lambda=1$, los multiplicadores sobre la predicción son $(100/101,1/2,0.01/1.01)$, aproximadamente $(0.9901,0.5,0.0099)$. El grado efectivo centrado vale 1.5. Una señal que realmente requiere la tercera dirección perderá parte de su amplitud; si allí solo hay ruido, la contracción puede beneficiar al modelo.

![Factores espectrales y trayectorias de pesos Ridge](figuras/05-ridge.png)

## 9. Sesgo y covarianza de Ridge; interpretación MAP

Bajo el modelo $y=Xw_*+\varepsilon$ con diseño fijo centrado y ruido independiente de varianza $\sigma^2$, define $A=X^TX+n\lambda I$. Entonces $E\hat w=A^{-1}X^TXw_*$, y el sesgo es $-n\lambda A^{-1}w_*$. La covarianza es $\sigma^2 A^{-1}X^TX A^{-1}$. Para una dirección singular, la varianza es $\sigma^2s_j^2/(s_j^2+n\lambda)^2$. La varianza disminuye respecto a OLS en las direcciones identificadas, a cambio de sesgo. Los intervalos clásicos de OLS no son automáticamente válidos para pesos penalizados ni para un modelo elegido mediante validación.

Si la verosimilitud es gaussiana con ruido $\sigma^2$ y los pesos tienen prior independiente normal $N(0,\tau^2)$, minimizar la negativa del log posterior equivale a minimizar $\|y-Xw\|^2/(2\sigma^2)+\|w\|^2/(2\tau^2)$. Al multiplicar por $\sigma^2/n$ se obtiene $\lambda=\sigma^2/(n\tau^2)$. El prior del intercepto puede ser difuso e independiente. Esta equivalencia no transforma por sí sola Ridge en una inferencia bayesiana completa; MAP no entrega intervalos de posterior ni integra la incertidumbre sobre $\lambda$.

**Ejemplo 9 — Prior físico.** Con $n=20$, $\sigma=0.2$ y $\tau=0.5$, resulta $\lambda=0.04/(20\cdot0.25)=0.008$. Si se duplica $n$ manteniendo ambos parámetros probabilísticos, $\lambda$ se reduce a 0.004 bajo nuestra convención de pérdida promedio. La influencia del prior sobre el ajuste cambia con la información acumulada.

## 10. Lasso: penalización L1 y condiciones óptimas

La penalización L1 puede producir pesos exactamente cero. Definimos

$$ J_1(w)=\frac{1}{2n}\|y_c-Xw\|^2+\alpha\sum_j|w_j|. $$

La función es convexa, pero no diferenciable en cero. Del cálculo de subgradientes, $\partial |w_j|=\{1\}$ si $w_j>0$, $\{-1\}$ si $w_j<0$, y el intervalo $[-1,1]$ si $w_j=0$. Si $r=y_c-Xw$, las condiciones KKT son $X_j^Tr/n=\alpha\operatorname{sign}(w_j)$ para pesos no nulos, y $|X_j^Tr/n|\leq\alpha$ para pesos nulos. Son suficientes por convexidad. En particular, todos los pesos son cero si $\alpha\geq\|X^Ty_c/n\|_\infty$. El intercepto queda como la media de las respuestas. La norma L1 no hace estrictamente convexa la pérdida en todas las direcciones; con columnas duplicadas pueden existir múltiples vectores óptimos.

**Ejemplo 10 — Umbral exacto.** Para columnas ortonormales en el sentido $X^TX/n=I$, sea $z=X^Ty_c/n=(2,-0.4,0.1)$. El problema se separa en tres minimizaciones $(w_j-z_j)^2/2+\alpha|w_j|$. Con $\alpha=0.5$, los pesos son $(1.5,0,0)$. En cambio, Ridge con $\lambda=0.5$ da $(1.3333,-0.2667,0.0667)$: pequeños, pero no nulos. El umbral suave es $S(z,a)=\operatorname{sign}(z)\max(|z|-a,0)$; se deduce resolviendo los dos semiejes y comprobando el subgradiente en cero.

![Trayectorias Lasso y comparación de pesos con Ridge](figuras/06-lasso.png)

## 11. Descenso por coordenadas y métodos proximales

Con características arbitrarias, fija los pesos salvo $w_j$ y define $r_{-j}=y_c-\sum_{k\ne j}X_kw_k$. La parte cuadrática relevante es $a_jw_j^2/2-z_jw_j$ con $a_j=\|X_j\|^2/n$ y $z_j=X_j^Tr_{-j}/n$. La actualización exacta es $w_j=S(z_j,\alpha)/a_j$ para columnas de norma positiva. Se puede actualizar el residual sin recalcular toda la predicción: añade la contribución anterior y sustrae la nueva. Repite barridos hasta que los cambios y el residuo KKT sean pequeños. No basta con detenerse por un número arbitrario de iteraciones sin evaluar optimalidad.

También es posible usar el método proximal de la clase 12. El paso es $w^{k+1}=S(w^k-\eta X^T(Xw^k-y_c)/n,\eta\alpha)$ aplicado coordenada a coordenada. Con $0<\eta\leq n/s_{max}^2$ se obtiene una elección segura. El objetivo es convexo y la convergencia al valor óptimo no prueba que la solución sea única si el diseño es degenerado. La implementación del laboratorio comprueba condiciones KKT y contrasta con `Lasso`.

**Ejemplo 11 — Actualización de una columna.** Si $a_j=2$, $z_j=-1.1$ y $\alpha=0.3$, resulta $w_j=(-1.1+0.3)/2=-0.4$. Si $z_j=-0.2$, el nuevo peso es cero. La escala de la columna determina la contracción, motivo por el cual estandarizar es habitual.

## 12. Geometría, Elastic Net y selección

La restricción $\|w\|_2\leq t$ define una esfera; la restricción $\|w\|_1\leq t$ define un politopo con vértices sobre los ejes. Las curvas de pérdida cuadrática pueden tocar los vértices de la región L1, favoreciendo soluciones dispersas. La equivalencia entre formulaciones restringida y penalizada se obtiene por multiplicadores bajo condiciones convexas; no hay una relación universal uno a uno entre radios y multiplicadores.

Elastic Net combina las penalizaciones:

$$ J_{EN}=\frac{\|y_c-Xw\|^2}{2n}+a\left[\eta\|w\|_1+\frac{1-\eta}{2}\|w\|^2\right],\quad 0\leq\eta\leq1. $$

Es la convención de `ElasticNet(alpha=a,l1_ratio=eta)`. La parte L2 promueve estabilidad frente a grupos de variables correlacionadas y asegura unicidad si $a(1-\eta)>0$. Una L1 pura puede escoger arbitrariamente una de dos características casi equivalentes. Un peso cero no demuestra que una variable carezca de efecto; refleja una elección bajo una muestra, una escala, un conjunto de competidores y un hiperparámetro. Para evaluar estabilidad, vuelve a ajustar sobre unidades experimentales remuestreadas, manteniendo el protocolo completo de selección.

**Ejemplo 12 — Columnas duplicadas.** Con dos columnas idénticas, el predictor depende de $s=w_1+w_2$. Para $s>0$, todas las parejas no negativas con esa suma tienen penalización L1 igual a $s$. Elastic Net añade una penalización proporcional a $w_1^2+w_2^2$, mínima en $w_1=w_2=s/2$. Así se rompe la degeneración sin fingir que dos efectos físicos separados sean identificables.

## 13. Validación cruzada sin fuga de información

Separa primero un conjunto de prueba cuyo objetivo sea el uso real: nuevas observaciones, nuevas plantas o un período futuro. En el conjunto de desarrollo, divide en $K$ folds. En cada iteración ajusta toda la transformación (escalado, expansión, selección y modelo) usando únicamente los $K-1$ folds de entrenamiento y calcula la pérdida en el fold restante. La media de esas pérdidas estima el rendimiento del procedimiento bajo ese esquema de partición. Si los tamaños son distintos, el promedio de errores por observación y el promedio por fold pueden diferir; define cuál representa tu objetivo.

Un `Pipeline` permite que `GridSearchCV` replique el preprocesamiento dentro de cada fold. Se selecciona el hiperparámetro que minimiza el error de validación (o maximiza el score con el signo correcto), se reajusta sobre el desarrollo completo y se evalúa una vez en prueba. El valor de validación del mejor candidato tiene optimismo por selección. Si no hay una prueba independiente, la validación anidada utiliza folds externos para evaluar la regla de selección y folds internos para elegir los hiperparámetros. Los scores de folds no son independientes; no uses su desviación estándar dividida por la raíz de K como intervalo de confianza exacto.

**Ejemplo 13 — Grado y regularización.** Un grid de grados $(1,3,5)$ y valores Ridge `alpha` $(0.01,1,100)$ contiene nueve candidatos. Con cinco folds se ejecutan 45 ajustes más el reajuste final. Si el error medio de validación del grado 3 es 0.15 y el del 5 es 0.151, no conviene atribuir importancia física a esa diferencia minúscula. Puede preferirse el modelo sencillo con una regla preestablecida de tolerancia. El test no interviene en esa decisión.

![Superficie de error de validación y ajuste final sobre prueba independiente](figuras/07-validacion.png)

## 14. Particiones según el diseño físico

Si registramos 20 ventanas acústicas por planta, las filas comparten humedad, ruido y respuesta biológica. Una división aleatoria por filas puede ser adecuada si se busca predecir nuevas ventanas de las mismas plantas calibradas; no si se busca una predicción en una planta desconocida. En ese caso usa `GroupKFold` y una prueba por grupos completos. Si el tiempo induce deriva, utiliza particiones temporales que respeten el orden y, si hay ventanas solapadas, introduce separación temporal entre bloques. No selecciones retrospectivamente la partición que arroja el menor error.

La fuga incluye normalizar usando todo el conjunto, elegir frecuencias por correlación con todas las etiquetas o interpolar una señal antes de dividir ventanas que comparten muestras. Incluso un procedimiento no supervisado como PCA puede transmitir información de la distribución de prueba. El preprocesamiento debe ajustarse sobre entrenamiento, y las transformaciones posteriores solo aplicar los parámetros ya estimados.

**Ejemplo 14 — Unidad experimental.** Con 30 plantas y 20 ventanas por planta, una prueba de 9 plantas contiene 180 filas, pero representa nueve unidades biológicas. Si se ajusta por ventanas de las 21 plantas restantes, `GroupKFold(5)` produce conjuntos de validación con plantas distintas del entrenamiento. Una métrica por planta da el mismo peso a cada unidad; una métrica por ventana da más peso a las plantas más muestreadas si el diseño está desbalanceado. Especifica cuál corresponde al problema.

## 15. Extrapolación, restricciones y base física

Las potencias de grado alto crecen rápidamente fuera del intervalo de calibración; una buena validación interpolativa no garantiza una predicción externa. Para datos de enfriamiento, una suma de funciones de base puede ajustarse muy bien entre 0 y 5 minutos y producir temperaturas crecientes después. Si se conoce el modelo de Newton y el objetivo es extrapolar, conviene una base compatible con él o una parametrización que respete el límite ambiental. Ridge no impone monotonía, positividad ni conservación por sí solo. Restricciones físicas requieren una parametrización o una optimización con restricciones explícitas.

**Ejemplo 15 — Enfriamiento.** Supón $T(t)=20+60e^{-0.4t}$, en °C con tiempo en minutos. A $t=10$, $T=21.099$ °C. El polinomio de Taylor de segundo orden alrededor de 0 predice $20+60(1-4+8)=320$ °C. No es un error de redondeo: es uso de una aproximación local fuera de su dominio. Un modelo regularizado que aprende pesos sin conocer la asíntota también puede extrapolar mal. La base física $\{1,e^{-0.4t}\}$ evita esa forma de divergencia si la tasa está correctamente especificada.

![Extrapolación térmica: bases flexibles y base compatible con la física](figuras/08-fisica.png)

## 16. Selección y diagnóstico del modelo

No selecciones únicamente por R² de entrenamiento. Reporta RMSE y MAE con unidades, distribución de residuos, rango de entradas, número de unidades independientes, y valores de hiperparámetro. Un RMSE bajo puede ocultar errores sistemáticos en un rango físico relevante. Inspecciona curvas de aprendizaje y validación; si ambas pérdidas son altas, revisa las características y supuestos. Si la de entrenamiento es baja pero la de validación alta, considera regularización, más datos independientes o una base menos flexible. Si ambas son bajas y los residuos tienen estructura, puede existir una desviación sistemática pequeña pero científicamente importante.

Cuando el objetivo sea estimar parámetros físicos, evalúa sesgo e identificabilidad y no solamente rendimiento predictivo. Un modelo polinomial flexible puede absorber el efecto de una variable omitida; un modelo con regularización puede ocultar un término débil verdadero. Valida las conclusiones con nuevas condiciones experimentales. Distingue un modelo descriptivo de una teoría física y registra las limitaciones antes de ver resultados de prueba.

**Ejemplo 16 — Comparación justa.** Si un modelo predice temperatura con RMSE 0.35 °C y otro con 0.32 °C, con un instrumento de resolución 0.1 °C, la mejora de 0.03 °C puede ser útil o irrelevante dependiendo del uso. Debe evaluarse la incertidumbre de la diferencia por unidades independientes, el costo de implementar el modelo y su estabilidad. No se debe concluir automáticamente que la mejora numérica identifica un mecanismo térmico.

## 17. Implementación reproducible

En Python, para un polinomio regularizado usa `Pipeline` con `PolynomialFeatures(include_bias=False)`, `StandardScaler` y `Ridge` o `Lasso`. Es posible escalar primero las entradas para controlar sus magnitudes y volver a escalar las características expandidas para equilibrar la penalización. Para predicciones en unidades originales, utiliza el pipeline completo. Si extraes coeficientes estandarizados, conviértelos correctamente antes de interpretarlos. En un polinomio, cambiar la escala de entrada mezcla los términos al reexpandir la base; no se puede simplemente dividir todos los pesos por la misma desviación estándar.

Guarda la semilla, el tipo de split, parámetros del pipeline y versiones de bibliotecas. La comparación del laboratorio utiliza una malla fija y semillas explícitas. Los notebooks son autocontenidos: los datos son sintéticos y no necesitan descargas. Un experimento repetido no debería depender de ejecutar una celda de una clase previa. Las figuras son resultados de estas celdas y pueden regenerarse ejecutando el laboratorio.

## 18. Conexión con kernels y modelos modernos

Ridge en una representación $\phi$ fija se puede expresar en función de productos internos. Si $X$ tiene muchas columnas, la identidad $(X^TX+aI)^{-1}X^T=X^T(XX^T+aI)^{-1}$ se comprueba multiplicando por $X^TX+aI$ y usando asociatividad. La predicción en una entrada nueva depende de $\phi(x)^T\phi(x_i)$. Esta identidad será la base de regresión kernelizada. Por ahora no confundas una característica radial explícita con un kernel implícito: el primero transforma a un vector finito, el segundo especifica directamente productos internos en un espacio de características.

L2 también aparece como decaimiento de pesos en redes neuronales, aunque en optimizadores adaptativos penalización L2 y weight decay desacoplado no siempre coinciden (clase 12). L1 aparece en selección de variables y representaciones dispersas. En modelos no convexos la interpretación geométrica y las garantías de unicidad de Ridge lineal no se trasladan automáticamente. Lo que permanece es el principio de controlar complejidad frente a información disponible.

## 19. Laboratorios y proyecto integrador

Abre el [laboratorio](laboratorio.ipynb), ejecuta en orden y reproduce todas las aserciones. Práctica A: comparar bases y condicionamiento. B: modelos de distintos grados y descomposición empírica sesgo–varianza. C: deducir el filtro Ridge y contrastarlo con Scikit-learn. D: implementar Lasso por coordenadas y verificar KKT. E: seleccionar grado y regularización con validación cruzada sin fuga y comparar particiones por grupos. F: calibrar una señal térmica y evaluar extrapolación. Las figuras se incluyen en la teoría para que puedas estudiarlas sin ejecutar Python; para analizar qué sucede al cambiar parámetros debes trabajar en el notebook.

Proyecto: genera un conjunto sintético de calibración térmica con al menos 15 unidades independientes y varias observaciones por unidad. Define el objetivo (nueva unidad o nuevo tiempo). Compara una base física, una base polinomial y una radial; ajusta por grupos, selecciona hiperparámetros dentro de desarrollo y reserva prueba. Informa métricas, curvas y residuales, explica el dominio de validez y los límites de la interpretación. Si cambias el objetivo a pronóstico futuro, usa un diseño temporal; no uses los resultados de prueba del primer objetivo como información de selección. Entrega un notebook ejecutable y un informe de dos páginas. Rúbrica adicional en [evaluación](evaluacion.md). No sustituyas observaciones reales de una investigación por datos de este ejercicio.

## 20. Formulario matemático

- Base polinomial: $f(x)=b+\sum_j w_jx^j$; número de monomios $\binom{m+d}{d}$ incluyendo constante.
- Ridge: $\hat w=(X^TX+n\lambda I)^{-1}X^Ty_c$; implementa con resolución de sistema, no inversión explícita.
- Filtro de predicción Ridge: $s_j^2/(s_j^2+n\lambda)$; grados efectivos $1+\sum_j s_j^2/(s_j^2+n\lambda)$ con intercepto.
- Lasso: $S(z,a)=\operatorname{sign}(z)\max(|z|-a,0)$; actualización $S(z_j,\alpha)/a_j$.
- Riesgo cuadrático: ruido + sesgo² + varianza, bajo ruido futuro independiente y de media cero.
- Prior normal: $\lambda=\sigma^2/(n\tau^2)$ bajo nuestra convención; `Ridge(alpha=n*lambda)`.
- Elastic Net: `alpha` multiplica L1 y L2 con mezcla `l1_ratio`.
- Validación: transforma y ajusta dentro de cada fold; separa prueba antes de elegir modelos.

## 21. Errores frecuentes y preguntas de comprobación

¿Un grado 10 es siempre mejor que uno de grado 3? No: aumenta expresividad, pero puede aumentar la varianza. ¿Un peso cero en Lasso prueba ausencia de efecto? No: es una solución condicionada al modelo, escala y penalización. ¿Un Ridge con todos los pesos cero es posible? En general los pesos tienden a cero cuando la penalización crece, pero una penalización finita no induce ceros salvo circunstancias específicas. ¿La estandarización elimina toda colinealidad? No: altera escalas, pero no cambia dependencias lineales exactas entre columnas. ¿El MSE de prueba se usa para escoger el mejor grado? No: convertiría la prueba en validación. ¿Podemos aplicar la misma regularización en una base de monomios y una de Chebyshev? Podemos hacerlo numéricamente, pero cambia la penalización funcional. ¿Un error pequeño en interpolación asegura extrapolación? No: se necesita información del dominio o restricciones físicas adicionales.

## 22. Cierre y evaluación

Resuelve primero los [diez ejercicios](ejercicios.ipynb) sin mirar las [soluciones](soluciones.ipynb). Después realiza la [evaluación sobre 20](evaluacion.md). Registra tu nota personal en progreso solo cuando hayas resuelto la evaluación. Consulta las [referencias](referencias.md) para ampliar las demostraciones. La siguiente clase inicia la Unidad 7 con regresión logística y clasificación probabilística, donde reutilizaremos funciones de base, regularización y validación, sustituyendo la pérdida cuadrática por la verosimilitud Bernoulli.
