# Clase 24 — Clasificación generativa, Naive Bayes, LDA y QDA

**Módulo II · Unidad 7: Clasificación · 12–14 horas orientativas.**

## 0. Ruta de aprendizaje

La clase anterior dedujo la regresión logística directamente como modelo de la probabilidad de clase condicionada a una medición. Hoy invertimos el punto de vista: primero describiremos cómo se producen las mediciones en cada estado físico y luego utilizaremos Bayes para identificar el estado más plausible. Esta idea permite combinar información previa, ruido de los instrumentos y geometría de las distribuciones. Repasa las clases 13 (Bayes), 15 (covarianza), 17 (verosimilitud), 20 (entropía cruzada) y 23 (logística). Las lecturas principales son Bishop, §§4.2.1–4.2.3, y Bhatia, §9.9. La comparación de estimadores, la regularización de covarianzas y los experimentos físicos son desarrollos didácticos complementarios. Al terminar deberás poder deducir los discriminantes, implementarlos con álgebra lineal estable, interpretar sus supuestos y validar un clasificador sin confundir observaciones con unidades experimentales.

## 1. Modelo generativo frente a discriminativo

Sea $C\in\{1,\ldots,K\}$ el estado real, $X\in\mathbb R^d$ el vector medido y $\pi_k=P(C=k)$. El modelo generativo representa la conjunta $p(x,k)=\pi_k p(x\mid k)$. Es generativo porque, una vez estimado, podemos muestrear un estado y después una observación condicionada a ese estado. Un modelo discriminativo representa directamente $P(C=k\mid X=x)$ o una regla de decisión. No todos los modelos generativos son capaces de producir datos realistas fuera del soporte estudiado; el nombre describe una factorización, no una garantía física.

Bayes proporciona

$$P(C=k\mid x)=\frac{\pi_k f_k(x)}{\sum_{j=1}^K\pi_j f_j(x)}.$$

La densidad marginal del dato aparece en el denominador. Para clasificar con pérdida 0–1 basta maximizar el numerador; para asignar probabilidades necesitamos normalizar. En el caso continuo $f_k(x)$ tiene unidades de densidad, no es la probabilidad de obtener exactamente $x$. Las unidades se cancelan al tomar cocientes. Si todas las clases asignan densidad cero a la observación, el posterior no está definido por este modelo; una salida segura puede ser abstenerse y revisar el soporte. En la práctica las normales asignan densidad positiva a todo vector finito, pero eso no prueba que el dato pertenezca al dominio de entrenamiento.

**Ejemplo 1.** Una fuente A produce el 20 % de los pulsos y B el 80 %. En una región del espacio de mediciones, las densidades son 0.3 y 0.05 por unidad. Las cantidades ponderadas son 0.06 y 0.04. La posterior de A es 0.6, no 0.3 ni 0.2. Es indispensable distinguir la frecuencia de la fuente de la distribución de sus señales.

![Densidades y posterior con dos prevalencias](figuras/01-bayes.png)

## 2. Riesgo bayesiano y discriminantes logarítmicos

Si decidir $a$ cuando el estado es $k$ cuesta $L(a,k)$, el riesgo condicional es $R(a\mid x)=\sum_k L(a,k)P(k\mid x)$. La regla que minimiza el riesgo esperado elige el mínimo para cada $x$. La demostración consiste en escribir la esperanza total de la pérdida como la integral del riesgo condicional contra $p(x)$; cualquier elección no óptima en un conjunto de probabilidad positiva aumenta esa integral. Con costos unitarios por error, el riesgo de elegir $a$ es $1-P(a\mid x)$ y se recupera la regla MAP de clases, distinta de MAP de parámetros.

Definimos $g_k(x)=\log\pi_k+\log f_k(x)$. El logaritmo conserva el orden y convierte productos de densidades en sumas. La posterior es softmax de los discriminantes. Si $m=\max g_j$, evaluamos $g_k-m$ antes de exponenciar: todos los exponentes son no positivos y al menos uno es cero. Esta operación evita desbordamientos sin alterar la normalización. Una densidad diminuta en dimensión alta no es por sí sola evidencia de anomalía; hay que comparar densidades o usar un criterio calibrado de rechazo.

**Ejemplo 2.** Con discriminantes −1000 y −1002, exponenciar directamente puede producir dos ceros en precisión doble. Restar −1000 da 0 y −2, por lo que la posterior de la primera clase es $1/(1+e^{-2})\approx0.880797$. El resultado es invariante ante sumar una constante común.

## 3. Aprender una distribución por clase

Con etiquetas observadas, la log-verosimilitud conjunta se descompone en una suma de términos por clase. Si $n_k$ observaciones pertenecen a la clase $k$, el término de las prevalencias es $\sum_k n_k\log\pi_k$. Introduciendo un multiplicador para la restricción $\sum_k\pi_k=1$, resulta $n_k/\pi_k=\lambda$ para clases observadas. Al sumar se obtiene $\lambda=n$ y $\hat\pi_k=n_k/n$. En clases ausentes, el máximo queda en la frontera y no podemos estimar su densidad a partir de esos datos. No se debe confundir el prior empírico con la prevalencia de operación si se equilibró artificialmente la muestra.

La estimación de $f_k$ depende de la naturaleza de las características. Una amplitud con signo puede modelarse inicialmente por una normal, un conteo por Poisson o multinomial según el protocolo, un indicador de alarma por Bernoulli. Las frecuencias de una señal y las energías son magnitudes no negativas; una normal puede ser una aproximación útil si su masa negativa es despreciable, pero no es una ley universal. Examina histogramas por clase, cuantiles y residuos antes de imponer una familia. La normalidad conjunta es más fuerte que la normalidad marginal de cada coordenada.

**Ejemplo 3.** Una colección contiene 30 pulsos de A y 70 de B porque se programó un muestreo estratificado. El laboratorio real tiene solo 5 % de A. Si las densidades condicionadas no cambian, se puede mantener el ajuste de las densidades y utilizar 0.05 y 0.95 como priors operativos. No es correcto interpretar el 30 % de la colección como frecuencia real sin examinar cómo se obtuvo.

## 4. Naive Bayes: hipótesis de independencia condicional

La hipótesis ingenua es

$$f_k(x)=\prod_{j=1}^d f_{kj}(x_j).$$

No exige que las características sean independientes en la población mezclada. Una causa común, el estado $C$, puede inducir dependencia marginal aun cuando cada clase sea un producto. Tampoco basta que todas las correlaciones dentro de clase sean cero: salvo familias especiales, eso no implica independencia mutua. Se exige una factorización de la distribución completa. Esta simplificación reduce el número de parámetros y permite estimar un modelo incluso con pocos datos por clase. Su error puede ser aceptable en clasificación aunque la posterior no esté calibrada. El criterio de Bayes depende del orden de discriminantes; una aproximación puede preservar el orden sin preservar sus diferencias.

**Ejemplo 4.** Dos alarmas son exactamente la misma lectura duplicada. Si $P(A=1\mid C=1)=0.9$, $P(A=1\mid C=0)=0.1$ y los priors son iguales, una alarma positiva tiene posterior 0.9. Tratar ambas copias como independientes produce odds $9^2=81$ y posterior $81/82\approx0.9878$. La segunda copia no añadió información. Las ventanas solapadas de una señal son un ejemplo de cómo pueden aparecer redundancias menos evidentes.

![Duplicar una característica cambia la confianza sin aportar evidencia](figuras/02-redundancia.png)

## 5. Bernoulli Naive Bayes y suavizado

Para indicadores $x_j\in\{0,1\}$, escribimos $P(x_j\mid k)=\theta_{kj}^{x_j}(1-\theta_{kj})^{1-x_j}$. La log-verosimilitud de una coordenada es $s\log\theta+(n_k-s)\log(1-\theta)$. Al derivar e igualar a cero se obtiene $\hat\theta=s/n_k$; la segunda derivada es negativa en el interior y los casos de cero y todos los éxitos son máximos de frontera. El problema aparece cuando una observación nueva contiene un evento no observado en entrenamiento: su probabilidad se vuelve cero y elimina toda una clase. El suavizado aditivo usa $\tilde\theta=(s+\alpha)/(n_k+2\alpha)$, con $\alpha>0$. Coincide con la media posterior Beta simétrica (Clase 19), no generalmente con su modo. $\alpha=1$ es el suavizado de Laplace. Con muchos datos la influencia disminuye; en clases pequeñas puede ser importante.

**Ejemplo 5.** En cinco registros de una clase no aparece una alarma de alta frecuencia. La estimación MLE es cero; Laplace da $1/7$. Para un registro con la alarma activada, la clase deja de ser descartada automáticamente. Esto no demuestra que la alarma sea físicamente posible: si una restricción exacta la prohíbe, un cero estructural debe respetarse en el modelo.

## 6. Multinomial, categórico y conteos

Para un vector de conteos $x=(x_1,\ldots,x_d)$ con total fijo $N$, la multinomial condicionada a la clase es

$$f_k(x)=\frac{N!}{\prod_j x_j!}\prod_j\theta_{kj}^{x_j},\qquad \sum_j\theta_{kj}=1.$$

El factor combinatorio es común a las clases para una observación, por lo que se cancela en la decisión. Con conteos acumulados $T_{kj}$, la estimación suavizada es $(T_{kj}+\alpha)/(\sum_j T_{kj}+d\alpha)$. Las coordenadas no son independientes cuando se fija el total: la suma impone dependencia; el nombre multinomial Naive Bayes hace referencia a un modelo de ensayos categóricos condicionados a clase. Si cada canal cuenta eventos físicos independientes con exposición $t$, es más natural una Poisson por canal con media $r_{kj}t$. Esa log-densidad incluye $-r_{kj}t$ y el término $x_j\log(r_{kj}t)$, no solo la proporción de pulsos.

**Ejemplo 6.** Una fuente tiene conteos acumulados (30,10,0). Con Laplace obtenemos (31,11,1)/43. Para el vector (2,1,0), el término de discriminante dependiente de la fuente es $2\log(31/43)+\log(11/43)$. En un espectro real la resolución, el tiempo muerto y el fondo pueden violar el supuesto de ensayos idénticos; no basta con que los valores sean enteros. En el laboratorio A se comparan ambas variantes de conteo e indicadores.

![Probabilidades estimadas antes y después de suavizar](figuras/03-suavizado.png)

## 7. Gaussian Naive Bayes (GNB)

Si cada característica continua es normal dentro de clase, con media $\mu_{kj}$ y varianza $v_{kj}$, el discriminante es

$$g_k(x)=\log\pi_k-\frac12\sum_j\left[\log(2\pi v_{kj})+\frac{(x_j-\mu_{kj})^2}{v_{kj}}\right].$$

La media y la varianza MLE son la media muestral y la suma de cuadrados centrados dividida por $n_k$. Derivar respecto a la media anula la suma de residuos; respecto a la varianza se obtiene $-n_k/(2v)+S/(2v^2)=0$. Con $S=0$ la densidad no tiene máximo finito dentro de $v>0$; se necesita información adicional o un piso de varianza. GNB es una QDA con covarianzas diagonales, siempre que se utilicen las mismas estimaciones y priors. Si las varianzas son iguales entre clases también se cancelan términos cuadráticos y aparece un discriminante lineal diagonal. `GaussianNB` utiliza un pequeño término de estabilización que conviene documentar al comparar implementaciones.

**Ejemplo 7.** Dos clases de media 0, con desviaciones estándar 1 y 2, y priors iguales. Para $x=0$, la razón de densidades es 2 a favor de la clase estrecha. Para $x=3$, la razón estrecha/ancha es $2e^{-27/8}$, aproximadamente 0.0684. La amplitud absoluta importa aun sin diferencia entre medias. Un modelo lineal de una sola característica no puede representar simultáneamente las dos colas.

## 8. Gaussianas multivariadas y geometría

Recuperamos la densidad de la Clase 15:

$$f_k(x)=(2\pi)^{-d/2}|\Sigma_k|^{-1/2}\exp\left[-\frac12(x-\mu_k)^T\Sigma_k^{-1}(x-\mu_k)\right].$$

La covarianza debe ser simétrica y definida positiva para representar una densidad sobre todo $\mathbb R^d$. La forma cuadrática es el cuadrado de la distancia de Mahalanobis. Si $\Sigma=LL^T$, entonces $(x-\mu)^T\Sigma^{-1}(x-\mu)=\|L^{-1}(x-\mu)\|^2$. No es necesario invertir explícitamente la matriz: basta resolver el sistema triangular. El logaritmo del determinante es $2\sum_i\log L_{ii}$. Las direcciones de alta varianza permiten desviaciones mayores y las de baja varianza penalizan más. El término de volumen $\log|\Sigma|$ evita favorecer indiscriminadamente las distribuciones anchas, que tendrían pequeñas distancias normalizadas en regiones extensas.

**Ejemplo 8.** Con covarianza diagonal (4,1), los vectores (2,0) y (0,1) tienen distancia de Mahalanobis 1 respecto al origen. La distancia euclídea sería 2 y 1. En calibración de dos sensores con unidades diferentes, utilizar distancias euclídeas sin escala puede ser físicamente engañoso.

## 9. LDA: derivación del discriminante lineal

Supongamos $\Sigma_k=\Sigma$ para todas las clases. Sustituyendo en el discriminante logarítmico y expandiendo,

$$g_k(x)=-\frac12 x^T\Sigma^{-1}x+x^T\Sigma^{-1}\mu_k-\frac12\mu_k^T\Sigma^{-1}\mu_k+\log\pi_k+c,$$

con $c$ común. Los términos comunes se cancelan en el posterior softmax, por lo que

$$\delta_k(x)=x^T\Sigma^{-1}\mu_k-\frac12\mu_k^T\Sigma^{-1}\mu_k+\log\pi_k.$$

La igualdad de dos discriminantes define un hiperplano, salvo casos degenerados. Para dos clases etiquetadas 0 y 1, la diferencia $\delta_1-\delta_0$ es el logit de la posterior. El vector normal es $w=\Sigma^{-1}(\mu_1-\mu_0)$ y el intercepto contiene la diferencia de normas de las medias y el logaritmo del cociente de priors. Con covarianza común, LDA y logística representan la misma familia de fronteras, pero aprenden parámetros de maneras distintas. LDA estima la conjunta; logística maximiza la verosimilitud condicional. Si el supuesto generativo es correcto y hay pocos datos, la estimación generativa puede aprovechar esa estructura. Si no es correcto, la logística puede resultar más adecuada. Ninguna ventaja es universal.

**Ejemplo 9.** Medias (0,0) y (2,1), covarianza diag(4,1) y priors iguales. Resulta $w=(0.5,1)$ y $b=-1$. La frontera es $0.5x_1+x_2=1$. El punto (2,1) tiene logit 1 y posterior 0.7311 de la clase 1. Si la prevalencia de clase 1 baja a 0.1, el intercepto disminuye en $\log9$ y la frontera se desplaza paralelamente.

![LDA y logística sobre gaussianas con covarianza común](figuras/04-lineal.png)

## 10. Estimación de la covarianza compartida

Para cada clase calculamos $S_k=\sum_{i:C_i=k}(x_i-\hat\mu_k)(x_i-\hat\mu_k)^T$. La matriz MLE común es $\hat\Sigma=\sum_k S_k/n$. Se deduce al maximizar $-n\log|\Sigma|/2-\operatorname{tr}(\Sigma^{-1}\sum_kS_k)/2$; derivando respecto a la precisión $A=\Sigma^{-1}$ obtenemos $nA^{-1}=\sum_k S_k$. La concavidad de logdet en matrices positivas garantiza el máximo cuando la solución es positiva definida. La estimación insesgada clásica, bajo muestras independientes con covarianza común, divide por $n-K$. El rango de la suma de matrices centradas no supera $n-K$, de modo que con $d>n-K$ será singular. El escalado de los estimadores afecta las probabilidades y, con priors desiguales, también la frontera. Por ello especificaremos si usamos MLE o la estimación insesgada; no son intercambiables al comparar software.

## 11. Fisher: proyección discriminante

Para dos clases, sea $S_W$ una matriz de dispersión intraclase positiva definida y $v=\mu_1-\mu_0$. Buscamos maximizar $J(a)=(a^Tv)^2/(a^TS_Wa)$. Introducimos $u=S_W^{1/2}a$ y $b=S_W^{-1/2}v$; entonces $J(a)=(u^Tb)^2/(u^Tu)\le b^Tb$ por Cauchy–Schwarz. La igualdad exige $u$ paralelo a $b$, es decir, $a\propto S_W^{-1}v$. La dirección coincide con LDA de dos clases si $S_W$ es proporcional a la covarianza agrupada. Fisher es un criterio de separación proyectiva, no una posterior por sí mismo. Para varias clases se usa $S_B=\sum_kn_k(\mu_k-\mu)(\mu_k-\mu)^T$, de rango a lo sumo $K-1$, y se buscan autovectores generalizados de $S_Ba=\lambda S_Wa$. No todos los métodos con nombre LDA estiman el mismo objeto: clasificación y reducción de dimensión están relacionadas pero son tareas diferentes.

**Ejemplo 10.** Para $S_W=\mathrm{diag}(9,1)$ y diferencia (3,1), Fisher da dirección (1/3,1). La diferencia de medias más grande en el primer canal no justifica darle mayor peso: allí la dispersión también es mayor. Proyectar ortogonalmente a esta dirección descarta información relevante en el modelo de covarianza común.

![Proyección Fisher y dispersión intraclase](figuras/05-fisher.png)

## 12. QDA: covarianza distinta por clase

Cuando las covarianzas difieren, no podemos cancelar la parte cuadrática. El discriminante es

$$\delta_k(x)=\log\pi_k-\frac12\log|\Sigma_k|-\frac12(x-\mu_k)^T\Sigma_k^{-1}(x-\mu_k).$$

Para dos clases, la diferencia contiene el término $x^T(\Sigma_0^{-1}-\Sigma_1^{-1})x/2$, el término lineal $x^T(\Sigma_1^{-1}\mu_1-\Sigma_0^{-1}\mu_0)$ y una constante de medias, volúmenes y priors. En dos dimensiones una frontera puede ser una elipse, hipérbola, parábola o conjunto degenerado. No tiene por qué ser cerrada. Si se igualan las matrices reaparece LDA. Las estimaciones de covarianzas por clase usan $S_k/n_k$ en MLE y $S_k/(n_k-1)$ en la variante insesgada. El rango máximo es $n_k-1$; una clase minoritaria puede limitar todo el ajuste.

**Ejemplo 11.** Dos gaussianas centradas con $\Sigma_0=I$ y $\Sigma_1=4I$ en dos dimensiones, priors iguales. El logit de clase 1 es $-\log4+3\|x\|^2/8$. La igualdad de posteriores ocurre cuando $\|x\|^2=8\log4/3\approx3.6968$. Dentro del círculo se favorece la clase estrecha y fuera la ancha. LDA con medias iguales no puede distinguir por amplitud radial. El laboratorio C compara esta situación con GNB y logística.

![Comparación de fronteras LDA, QDA y GNB en un problema heterocedástico](figuras/06-cuadratica.png)

## 13. Regularización de covarianza y complejidad

Cada matriz simétrica de dimensión $d$ contiene $d(d+1)/2$ parámetros libres. LDA requiere $Kd+d(d+1)/2+K-1$ parámetros de media, covarianza y prevalencia; QDA requiere $Kd+Kd(d+1)/2+K-1$; GNB requiere $2Kd+K-1$. Más flexibilidad significa más incertidumbre de estimación. La covarianza empírica puede tener autovalores diminutos, amplificando el ruido mediante la precisión. Una regularización posible es $\Sigma_{k,\gamma}=(1-\gamma)\hat\Sigma_k+\gamma\tau_k I$, con $\tau_k=\operatorname{tr}(\hat\Sigma_k)/d>0$ y $0<\gamma\le1$. Para cualquier vector no nulo, la forma cuadrática es estrictamente positiva por el término isotrópico. Sus autovalores son $(1-\gamma)s_i+\gamma\tau_k$. También podemos contraer hacia la covarianza agrupada o hacia una matriz diagonal. Son modelos distintos; conviene estandarizar características usando solo entrenamiento antes de regularizar hacia la identidad, porque las unidades determinan el significado de isotropía.

**Ejemplo 12.** Si $d=20$, $K=3$ y solo hay 12 registros de una clase, QDA estima 630 parámetros de covarianza para el conjunto de clases y la matriz de esa clase tiene rango a lo sumo 11. Con contracción positiva se puede factorizar, pero la matriz no pasa a estar bien identificada por los datos. Regularizar aporta un supuesto; no genera observaciones. Selecciona $\gamma$ en validación, no mirando repetidamente la prueba.

![Contracción de covarianzas y rendimiento en dimensión alta](figuras/07-regularizacion.png)

## 14. Comparación con regresión logística

La regresión logística requiere $d+1$ parámetros en el caso binario, y no impone normalidad de $X$. LDA estima además covarianzas y medias, pero bajo una familia correcta utiliza la estructura conjunta. QDA admite curvatura, y su logit puede representarse con regresión logística sobre todas las características cuadráticas, aunque el entrenamiento sea diferente. GNB diagonal no modela términos cruzados $x_ix_j$. Si la clasificación depende principalmente de la correlación entre canales, ni siquiera una GNB con varianzas de clase distintas podrá capturar la diferencia cuando las marginales sean iguales. Imagina un sensor que registra dos modos de vibración y el estado cambia de oscilación en fase a antifase: los histogramas de cada canal podrían ser idénticos, pero su distribución conjunta distingue los estados. Esto motiva medir covarianzas o introducir un producto entre características. El laboratorio C incluye este caso de correlaciones opuestas.

## 15. Priors de operación, costos y calibración

Si únicamente cambia $P(C)$ y $f_k(x)$ permanece estable, se corrige el discriminante con $\log\pi_k^{nuevo}-\log\pi_k^{anterior}$. Para dos clases, el costo de una falsa alarma $C_{FP}$ y de una omisión $C_{FN}$ determina el umbral $C_{FP}/(C_{FP}+C_{FN})$ sobre la posterior de clase positiva. Un modelo que ordena perfectamente las observaciones puede ser mal calibrado; mide log-loss y Brier además de exactitud, sensibilidad, especificidad y AUC. El Brier binario es la media de $(p-y)^2$. La entropía cruzada penaliza mucho las probabilidades casi nulas asignadas al resultado verdadero. Las métricas requieren un conjunto de prueba independiente y representativo del dominio de uso. Una curva de calibración con pocos registros por intervalo tiene ruido, y con datos agrupados no basta calcular incertidumbre binomial por ventana.

**Ejemplo 13.** Si omitir un evento cuesta nueve veces más que una falsa alarma, el umbral es 0.1. Un registro con posterior 0.2 debe activar la alarma aunque MAP con pérdidas iguales diga clase negativa. El modelo y la política de acción son componentes separados. En un laboratorio puede haber además un costo de repetir una medición; entonces es razonable una tercera acción, abstenerse o repetir, calculando su riesgo condicional.

## 16. Diseño experimental y validación por grupos

Una matriz de características debe conservar identificadores de adquisición y de unidad física para organizar la validación, no necesariamente para usarlos como predictores. Si una planta tiene veinte ventanas, separar al azar las ventanas permite que sus rasgos individuales estén presentes a ambos lados de la partición. Esto estima rendimiento sobre ventanas nuevas de plantas conocidas, no sobre nuevas plantas. Para generalizar a plantas no vistas, separa las unidades completas, mantén los tratamientos representados y realiza el escalado, selección de características y ajuste de regularización dentro de cada fold. Si hay pocas unidades, reporta también la variabilidad entre grupos y no interpretes miles de ventanas como miles de réplicas independientes. El laboratorio F utiliza `StratifiedGroupKFold` y características que pueden identificar una unidad. Los datos son sintéticos y no constituyen resultados de un estudio agrícola.

![Validación por ventanas frente a validación por unidades](figuras/08-grupos.png)

**Ejemplo 14.** Un experimento tiene veinte plantas por tratamiento y diez ventanas por planta. El conjunto tiene 400 filas, pero el número de unidades experimentales es 40 si el tratamiento se asigna por planta. Para estimar desempeño en plantas nuevas, un fold no debe compartir ningún identificador con su entrenamiento. Una separación temporal puede ser necesaria si el despliegue pretende predecir días futuros; los dos objetivos no son idénticos.

## 17. Implementación numérica reproducible

Para ajustar clasificadores gaussianos se recomienda un procedimiento explícito: ordenar clases, contar observaciones, estimar medias, centrar por clase, construir covarianzas y aplicar la regularización elegida. Comprueba que la matriz sea simétrica y que su factorización de Cholesky exista. Para calcular la posterior, resuelve un sistema triangular para cada observación, calcula logdet, agrega el prior y usa `scipy.special.logsumexp`. Con covarianza común puede precomputarse un vector de pesos por clase y el costo de predicción se reduce a un producto matricial. Con QDA el costo de la forma cuadrática por clase es del orden de $d^2$ por observación, y el ajuste de factorizaciones densas es del orden de $Kd^3$. GNB tiene costo aproximadamente $Kd$ por observación. Si $d$ es grande, considera la memoria de las matrices y no conviertas representaciones dispersas de conteo a densas sin necesidad.

En el notebook compararemos nuestras estimaciones MLE con `LinearDiscriminantAnalysis(solver='lsqr')` para covarianza común empírica y con `QuadraticDiscriminantAnalysis` usando la convención insesgada. Para GNB se explicita `var_smoothing`. Las probabilidades deben sumar uno y ser finitas. Un test importante es comparar los discriminantes contra `scipy.stats.multivariate_normal.logpdf` para matrices pequeñas. En aplicaciones reales, un dato ausente no debe rellenarse con cero por conveniencia: bajo un modelo gaussiano se puede marginalizar a las coordenadas observadas y ajustar el discriminante correspondiente, si el mecanismo de ausencia no aporta información sobre la clase. Si aporta información, el modelo debe representarlo.

**Ejemplo 15.** En dos dimensiones con $\Sigma=\begin{pmatrix}1&0.8\\0.8&1\end{pmatrix}$, el determinante es 0.36. Para $x-\mu=(1,-1)$, la forma cuadrática es 10; para (1,1) es $2/1.8\approx1.1111$. El primer desplazamiento es mucho menos típico. Computar solamente varianzas marginales asignaría la misma distancia 2 a ambos.

## 18. Diagnóstico físico y selección de modelo

Un buen clasificador requiere más que maximizar exactitud. Antes de ajustar, establece el objetivo físico, identifica las unidades independientes, verifica las condiciones de medición y define una referencia de costo. Después, estima la distribución de cada característica por clase y examina diagramas conjuntos. Si las elipses de dispersión son aproximadamente iguales, LDA es un candidato interpretable. Si las covarianzas difieren y hay suficientes unidades, QDA puede ser mejor. Si la dimensión es muy alta y las interacciones son débiles, GNB puede ser un buen punto de partida. Si los conteos tienen un total fijo, utiliza multinomial y verifica si la tasa total contiene información adicional. Compara siempre con logística y un clasificador trivial basado en priors. Examina errores por condición experimental, curvas de calibración y estabilidad de coeficientes. Un modelo generativo mal ajustado puede atribuir densidad positiva a estados imposibles y una posterior alta a datos lejos de ambas clases; una prueba de distribución marginal o una regla de abstención puede complementar la predicción.

**Ejemplo 16.** Supón que los dos canales de una adquisición tienen medias cero y covarianzas con correlación +0.8 en una clase y −0.8 en otra. Las marginales son normales estándar idénticas. GNB con priors iguales devuelve 0.5 para todo punto en el límite poblacional. En QDA, para (1,1), la distancia cuadrática es 1.111 en la clase positiva y 10 en la negativa, con determinantes iguales. El logit es 4.444 y la posterior es 0.9884. El producto $x_1x_2$ representa la interacción que faltaba. La exactitud real sigue limitada por el solapamiento de las distribuciones.

## 19. Laboratorios y proyecto integrador

Abre [el laboratorio](laboratorio.ipynb) y ejecuta los apartados A–F. A estudia priors, suavizado y dependencia; B compara LDA, logística y Fisher; C verifica QDA y GNB cuando cambian las covarianzas; D prueba regularización en dimensión alta con selección en validación; E implementa conteos y calibración de costos; F estudia generalización agrupada. Las figuras de esta teoría se exportan de esos experimentos. Después resuelve [los ejercicios](ejercicios.ipynb) sin consultar [las soluciones](soluciones.ipynb). La [evaluación](evaluacion.md) es sobre veinte puntos. Consulta [las referencias](referencias.md) para lecturas directas.

Proyecto adicional: genera dos estados de un sistema de vibración con tres características, incluyendo dos canales correlacionados y una característica de conteo. Simula al menos 30 unidades, con varias observaciones por unidad y ruido compartido. Declara las distribuciones verdaderas y las tasas, separa grupos antes de ajustar, compara una logística, GNB, LDA y QDA regularizada. Incluye una referencia trivial de prevalencia; reporta matriz de confusión, AUC cuando ambos estados estén presentes, Brier y log-loss, además de una figura de covarianzas estimadas por clase. Explica qué modelo falló por su hipótesis y qué cambiarías para datos físicos reales. No uses los datos de prueba para escoger hiperparámetros. Guarda semillas, parámetros, versiones y una descripción de la unidad experimental. El informe debe distinguir resultados observados en la simulación de conclusiones generales.

## 20. Formulario y errores frecuentes

- Bayes: $P(k\mid x)\propto\pi_k f_k(x)$; discriminante $g_k=\log\pi_k+\log f_k(x)$.
- Naive Bayes: producto condicionado a clase; Bernoulli suavizada $(s+\alpha)/(n_k+2\alpha)$; multinomial suavizada $(T_j+\alpha)/(\sum_lT_l+d\alpha)$.
- LDA: $\delta_k=x^T\Sigma^{-1}\mu_k-\mu_k^T\Sigma^{-1}\mu_k/2+\log\pi_k$; QDA añade covarianza propia, logdet y forma cuadrática completa.
- Fisher: dirección proporcional a $S_W^{-1}(\mu_1-\mu_0)$; contracción: $(1-\gamma)\hat\Sigma+\gamma\tau I$.

Errores que debes reconocer: confundir likelihood de una clase con posterior; usar la independencia marginal como hipótesis ingenua; convertir frecuencias observadas en certezas; ignorar logdet en QDA; invertir matrices singulares; estimar la covarianza antes de separar prueba; usar correlación cero como prueba general de independencia; ajustar el umbral con datos de prueba; elegir QDA por complejidad sin comprobar tamaño muestral; y confundir desempeño por ventanas con desempeño por unidades. Si puedes deducir la diferencia LDA/QDA desde la misma normal multivariada y explicar cuándo falla GNB, has comprendido el núcleo de esta clase. En la próxima avanzaremos hacia vecinos más próximos y geometría de clasificación antes de los métodos de margen.
