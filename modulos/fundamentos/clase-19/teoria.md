# Clase 19 — Inferencia bayesiana

## 0. Ruta de aprendizaje

**Módulo I · Unidad 5 · Probabilidad, estadística e inferencia.** Tiempo sugerido: 12–14 horas (5 de teoría, 3 de laboratorio, 3 de problemas y 1–3 de evaluación y lectura). Requisitos: Bayes (clase 13), distribuciones (14–15), convergencia (16), estimación (17) e intervalos (18).

El objetivo no es memorizar una lista de priors. Al finalizar debes poder construir un modelo probabilístico, justificar sus supuestos, obtener una posterior analítica o numérica, distinguir intervalos de credibilidad de intervalos predictivos, comparar modelos sin confundir ajuste y evidencia, y diagnosticar una cadena de Monte Carlo. En física, estos pasos aparecen al calibrar un instrumento, inferir una constante o reconstruir un estado que no se observa directamente.

Lee primero §§1–8, realiza A y B; continúa §§9–15 y realiza C–E; termina con §§16–21 y laboratorio F. Resuelve el cuaderno de ejercicios antes de consultar las soluciones. Fuentes: Casella y Berger §§7.2.3, 9.2.4; Deisenroth et al. §§6.6, 9.3; Bishop §§2.1, 2.3.6, 3.3, 11.2–11.3; Murphy cap. 3 y 12. Las aplicaciones físicas y las simulaciones son ampliaciones didácticas, no resultados experimentales reales.

## 1. Del experimento a un modelo generativo

En la clase 17 aprendimos a estimar un parámetro fijo. Un estimador puntual puede ser insuficiente: dos calibraciones pueden producir el mismo valor de gravedad pero incertidumbres muy distintas. Ahora representaremos el conocimiento sobre un parámetro desconocido $\theta$ mediante una distribución. No significa que la gravedad cambie al repetir un cálculo; representa la incertidumbre bajo el modelo. También existen parámetros realmente variables entre unidades, por ejemplo tasas de emisión acústica de distintas plantas. Es importante separar ambos casos.

Un modelo generativo especifica cómo se producirían las observaciones si conociéramos los parámetros: primero $\theta\sim\pi(\theta)$, después $D\mid\theta\sim p(D\mid\theta)$. Su distribución conjunta es $p(D,\theta)=p(D\mid\theta)\pi(\theta)$. El prior debe formularse antes de reutilizar los datos para actualizarlo, o bien modelarse explícitamente su origen. El dominio físico (positividad de una tasa, límites de una fracción, dimensionalidad) debe respetarse desde el inicio.

**Ejemplo 1.** Un sensor entrega una lectura $Y=g+\epsilon$ de la aceleración gravitatoria, con $\epsilon\sim N(0,0.2^2)$ en m/s². Si una calibración previa independiente sugiere $g\sim N(9.8,0.1^2)$, el prior tiene unidades de densidad inversas a g, y la verosimilitud como función de g no es automáticamente una distribución de g. En cambio, como función de y para g fijo integra uno. La incertidumbre instrumental es 0.2 y la previa es 0.1; no se deben sumar sus desviaciones estándar directamente.

## 2. Teorema de Bayes para parámetros continuos

A partir de la regla del producto de la clase 13,

$$p(D,\theta)=p(D\mid\theta)\pi(\theta)=\pi(\theta\mid D)p(D).$$

Marginalizamos respecto del parámetro y obtenemos

$$Z(D)=p(D)=\int_\Theta p(D\mid\vartheta)\pi(\vartheta)\,d\vartheta,$$

$$\boxed{\pi(\theta\mid D)=\frac{p(D\mid\theta)\pi(\theta)}{Z(D)}}.$$

La integral es sobre el dominio admisible. Para un parámetro discreto se reemplaza por una suma. La fórmula requiere $0<Z(D)<\infty$ (en el caso continuo se interpreta usando densidades). El numerador es la posterior no normalizada; Z es la evidencia o verosimilitud marginal. Dividir por Z garantiza que la integral de la posterior sea uno. El símbolo de proporcionalidad en $\pi(\theta\mid D)\propto L(\theta)\pi(\theta)$ omite únicamente factores independientes de $\theta$. No se pueden omitir esos factores al comparar modelos.

Con datos condicionalmente independientes, $L(\theta)=\prod_i p(x_i\mid\theta)$. Si el sensor tiene ruido común, esta expresión no es válida sin condicionar también en la fuente de ruido o usar la conjunta correcta. Para evitar subdesbordamiento calculamos logaritmos: $\log\tilde\pi=\log L+\log\pi$. En una malla, con celdas de ancho h, podemos normalizar usando $\log Z_h=\operatorname{logsumexp}(\log\tilde\pi_i)+\log h$. En una malla no uniforme necesitamos pesos de cuadratura. Una posterior calculada correctamente no convierte un modelo equivocado en uno verdadero.

**Ejemplo 2.** Dos hipótesis sobre el estado de un material tienen probabilidades previas 0.8 y 0.2. La probabilidad de una alarma es 0.1 en estado normal y 0.9 en estado alterado. La evidencia de la alarma es $0.8(0.1)+0.2(0.9)=0.26$. La posterior de alteración es $0.18/0.26=0.6923$. La evidencia es la probabilidad de observar la alarma antes de medirla, no la probabilidad de que el estado alterado sea correcto.

## 3. Elección y comprobación del prior

Un prior informativo usa información externa: calibraciones, límites físicos o experimentos independientes. Un prior débilmente informativo restringe valores implausibles sin fijar un rango demasiado estrecho. Una distribución uniforme no expresa ignorancia invariante: depende de la coordenada. Un prior impropio puede producir una posterior propia, pero su constante arbitraria impide utilizarlo directamente en factores de Bayes. Un prior que asigna densidad cero en una región excluye esa región para siempre, incluso cuando los datos favorecen valores allí.

Para una transformación monótona $\eta=g(\theta)$, la densidad cambia según $\pi_\eta(\eta)=\pi_\theta(g^{-1}(\eta))|d g^{-1}/d\eta|$. La probabilidad de eventos sí es invariante; el modo de una densidad no necesariamente lo es. Para una tasa positiva, elegir prior normal en el logaritmo induce lognormal en la tasa. La escala del prior debe interpretarse físicamente, no solo como un número de regularización. Un análisis de sensibilidad compara resultados bajo elecciones justificables. Una comprobación predictiva previa simula parámetros del prior y datos del modelo: si produce temperaturas imposibles con frecuencia considerable, conviene revisar el modelo antes de ver los datos.

**Ejemplo 3.** Si $R\sim U(1,4)$ s⁻¹, entonces $T=1/R$ tiene soporte de 0.25 a 1 s y densidad $1/(3t^2)$. La probabilidad de $R>2$ es $2/3$; en la otra escala, $P(T<0.5)=\int_{0.25}^{0.5}(3t^2)^{-1}dt=2/3$. Poner una uniforme en T daría 1/3. El cambio de parametrización no autoriza elegir una nueva uniforme.

## 4. Conjugación Beta–Bernoulli

Una familia es conjugada si la posterior pertenece a la misma familia que el prior. Considera $n$ ensayos Bernoulli independientes, con $k$ éxitos. La densidad previa es

$$\pi(p)=\frac{p^{a-1}(1-p)^{b-1}}{B(a,b)},\quad a,b>0,\quad 0<p<1.$$

Multiplicamos por la verosimilitud del conteo $\binom nk p^k(1-p)^{n-k}$, agrupamos exponentes y reconocemos una Beta. Como la integral de su núcleo es $B(a+k,b+n-k)$, se obtiene exactamente

$$p\mid D\sim\operatorname{Beta}(a+k,b+n-k).$$

La media posterior es $(a+k)/(a+b+n)$, la varianza es $AB/[(A+B)^2(A+B+1)]$ para $A=a+k,B=b+n-k$. Para A y B mayores que uno, el modo es $(A-1)/(A+B-2)$; si no se cumple esa condición, hay que examinar las fronteras y posibles modos múltiples. La media es un promedio ponderado entre la media previa y la frecuencia observada, con peso previo $a+b$. Interpretar a y b como pseudoconteos es útil algebraicamente, pero no equivale a afirmar que se realizaron esos ensayos.

**Ejemplo 4.** Un detector registra 7 éxitos de 10 pruebas. Prior Beta(2,2). Posterior Beta(9,5), media $9/14=0.6429$, modo $8/12=0.6667$, MLE 0.7. La desviación posterior es $\sqrt{45/(196\cdot15)}=0.1237$. Si llegan 3 éxitos en 5 nuevos ensayos condicionalmente independientes, la posterior pasa a Beta(12,7). Esta es exactamente la posterior usando los 15 datos de una vez. El orden no altera el resultado bajo el supuesto de una probabilidad constante.

![Actualización beta y distribuciones predictivas](figuras/01-beta.png)

La figura del laboratorio A contrasta priors de distintas concentraciones y muestra cómo su influencia disminuye al acumular observaciones compatibles.

## 5. Predicción posterior y Beta–binomial

Predecir no significa reemplazar p por su media en cualquier fórmula. Para una futura observación $Y$ condicionalmente independiente de D dado el parámetro,

$$p(y\mid D)=\int p(y\mid\theta)\pi(\theta\mid D)d\theta.$$

Para una futura Bernoulli, la probabilidad de éxito es $E[p\mid D]$. Para m futuras Bernoulli con el mismo p desconocido, el conteo K tiene distribución Beta–binomial. Demostración: multiplicamos su PMF binomial por la Beta posterior e integramos,

$$P(K=j\mid D)=\binom mj\frac{B(A+j,B+m-j)}{B(A,B)}.$$

Por esperanza total, $E[K\mid D]=mA/(A+B)$. Por varianza total,

$$\operatorname{Var}(K\mid D)=m\mu(1-\mu)+m(m-1)\operatorname{Var}(p\mid D).$$

En efecto, $E[mp(1-p)]=m\mu(1-\mu)-m\operatorname{Var}(p)$, y la varianza de la media condicional es $m^2\operatorname{Var}(p)$. Los ensayos son independientes dado p, pero no marginalmente: su covarianza es la varianza posterior de p. Se conecta con las causas comunes de la clase 15.

**Ejemplo 5.** Con posterior Beta(9,5), dos futuras alarmas positivas tienen probabilidad $E[p^2]=9\cdot10/(14\cdot15)=0.4286$, superior a $(9/14)^2=0.4133$. Para 20 ensayos futuros, la varianza es $20(9/14)(5/14)+20\cdot19\cdot45/(196\cdot15)=10.4082$, mientras que el plug-in binomial arroja 4.5918. La diferencia no es ruido adicional del instrumento: proviene de no conocer p.

## 6. Conjugación Gamma–Poisson y Gamma–exponencial

Usaremos Gamma con **tasa** b, no escala: $\pi(r)=b^a r^{a-1}e^{-br}/\Gamma(a)$ para r positivo. La media es a/b y la varianza a/b². SciPy requiere `scale=1/b`. Si $N_i\mid r\sim\operatorname{Poisson}(rT_i)$ para ventanas no superpuestas de duraciones conocidas, la verosimilitud es proporcional a $r^{\sum N_i}\exp(-r\sum T_i)$. El posterior es

$$r\mid D\sim\operatorname{Gamma}(a+\textstyle\sum N_i,b+\textstyle\sum T_i).$$

La tasa previa b tiene unidades de tiempo cuando r se mide en s⁻¹, y a es adimensional. Para tiempos de espera exponenciales completos $t_i$, la verosimilitud es $r^n e^{-r\sum t_i}$, por lo que el posterior usa $a+n,b+\sum t_i$. Con censura derecha no informativa a tiempo c, la contribución es $P(T>c)=e^{-rc}$, no $re^{-rc}$; solo los eventos observados incrementan la forma. Tiempo muerto, cambios de intensidad o pulsos correlacionados pueden invalidar el Poisson homogéneo.

**Ejemplo 6.** Una fuente tiene prior Gamma(2,1 s). Se observan 12 pulsos en 4 s; posterior Gamma(14,5 s), media 2.8 s⁻¹, varianza 0.56 s⁻², modo 2.6 s⁻¹. Para una ventana futura de 2 s, el conteo esperado es 5.6 y su varianza 7.84. Derivación: $E[N]=TE[r]$, $\operatorname{Var}(N)=TE[r]+T^2\operatorname{Var}(r)$. La PMF predictiva es

$$P(N=j\mid D)=\frac{\Gamma(A+j)}{\Gamma(A)j!}\left(\frac{B}{B+T}\right)^A\left(\frac{T}{B+T}\right)^j.$$

Se obtiene integrando la Poisson contra la Gamma. Corresponde a una binomial negativa; en SciPy `nbinom(A, B/(B+T))` cuenta fallos antes de A éxitos (extensión a A real positivo). La predictiva incorpora incertidumbre de tasa y fluctuaciones de conteo.

![Tasa posterior y conteo predictivo](figuras/02-gamma.png)

## 7. Modelo normal con varianza conocida

Sean $x_i\mid\mu\sim N(\mu,\sigma^2)$ independientes y $\mu\sim N(m_0,s_0^2)$. Introducimos precisiones $\tau_0=1/s_0^2$, $\tau_x=1/\sigma^2$. Al completar cuadrados en el exponente,

$$-2\log\tilde\pi(\mu)=\tau_0(\mu-m_0)^2+\tau_x\sum_i(x_i-\mu)^2+C$$

$$=(\tau_0+n\tau_x)\mu^2-2(\tau_0m_0+n\tau_x\bar x)\mu+C'.$$

Por tanto $s_n^2=(\tau_0+n\tau_x)^{-1}$ y $m_n=s_n^2(\tau_0m_0+n\tau_x\bar x)$. El coeficiente de $\bar x$ es la fracción de precisión total aportada por los datos. Para observaciones independientes con varianzas distintas se sustituye $n\tau_x$ por $\sum_i\sigma_i^{-2}$ y $n\tau_x\bar x$ por $\sum_i x_i/\sigma_i^2$. No se usa esta fórmula diagonal si las lecturas están correlacionadas.

**Ejemplo 7.** Retomemos el sensor del ejemplo 1. Cuatro lecturas tienen media 10.0 m/s², desviación conocida 0.2. La precisión de los datos es $4/0.04=100$ y la previa $1/0.01=100$. Posterior normal de media 9.9 y varianza 0.005. La desviación posterior es 0.07071 m/s². Para una lectura futura independiente, la varianza predictiva es 0.045 y su desviación 0.21213. Un intervalo central del 95 % para el parámetro es aproximadamente 9.7614–10.0386, para la lectura futura 9.4842–10.3158. Si presentáramos el intervalo del parámetro como intervalo de mediciones, subestimaríamos la dispersión observacional.

![Normal posterior frente a predictiva](figuras/03-normal.png)

## 8. Media y varianza desconocidas: normal–inversa Gamma

Una opción conjugada conjunta es $v=\sigma^2\sim\operatorname{InvGamma}(a_0,b_0)$, con densidad proporcional a $v^{-a_0-1}e^{-b_0/v}$, y $\mu\mid v\sim N(m_0,v/\kappa_0)$. Los hiperparámetros $a_0,b_0,\kappa_0$ son positivos. Es importante no confundir b con la tasa de una Gamma sobre v: corresponde a la tasa de la Gamma sobre $1/v$. La densidad conjunta incluye el factor $v^{-1/2}$ de la normal condicional.

Para n lecturas normales, usamos $\sum(x_i-\mu)^2=\sum(x_i-\bar x)^2+n(\bar x-\mu)^2$. Al sumar la contribución previa y completar cuadrados,

$$\kappa_n=\kappa_0+n,\quad m_n=(\kappa_0m_0+n\bar x)/\kappa_n,$$

$$a_n=a_0+n/2,\quad b_n=b_0+\tfrac12\sum_i(x_i-\bar x)^2+\frac{\kappa_0 n}{2\kappa_n}(\bar x-m_0)^2.$$

La posterior es de la misma forma: $v\mid D\sim\operatorname{InvGamma}(a_n,b_n)$ y $\mu\mid v,D\sim N(m_n,v/\kappa_n)$. Al integrar v usando la identidad Gamma $\int_0^\infty v^{-c-1}e^{-d/v}dv=\Gamma(c)/d^c$, la marginal de $\mu$ es Student de $2a_n$ grados de libertad, localización $m_n$ y escala $\sqrt{b_n/(a_n\kappa_n)}$. Para una futura lectura la escala es $\sqrt{b_n(1+1/\kappa_n)/a_n}$. Estas escalas no son desviaciones estándar; se multiplican por $\sqrt{\nu/(\nu-2)}$ si $\nu>2$. La incertidumbre sobre la varianza genera colas más pesadas.

**Ejemplo 8.** Lecturas 19, 20, 21 °C y prior $m_0=20,\kappa_0=1,a_0=2,b_0=1$ °C². Entonces $\kappa_n=4,m_n=20,a_n=3.5,b_n=2$. La marginal de la media tiene 7 grados de libertad y escala $\sqrt{2/14}=0.3780$ °C; la predictiva tiene escala $\sqrt{2(1.25)/3.5}=0.8452$ °C. Los intervalos se obtienen con cuantiles de Student, no con 1.96 por defecto. Para pocas lecturas la incertidumbre previa sobre v importa considerablemente.

## 9. Decisión bayesiana e intervalos de credibilidad

Una posterior es una distribución completa, no un estimador. Para decidir una acción a, minimizamos el riesgo posterior $E[\ell(\theta,a)\mid D]$. Bajo pérdida cuadrática, escribimos $\theta-a=(\theta-m)+(m-a)$, donde m es la media posterior. El término cruzado tiene esperanza cero. Resulta $R(a)=\operatorname{Var}(\theta\mid D)+(m-a)^2$, mínimo único en m si existe segundo momento. Para pérdida absoluta y distribución continua, la derivada del riesgo es $2F(a)-1$ cuando es diferenciable: una mediana minimiza el riesgo. MAP es el modo de densidad; no es el minimizador general de pérdida cuadrática ni es invariante a cambios de coordenadas.

Un conjunto creíble C de nivel $1-\alpha$ satisface $\int_C\pi(\theta\mid D)d\theta=1-\alpha$ para una posterior continua; para una discreta puede ser necesario aceptar cobertura posterior al menos nominal. Un intervalo de colas iguales se construye con cuantiles $\alpha/2$ y $1-\alpha/2$. La región de máxima densidad posterior (HPD) contiene los puntos con densidad superior a un umbral fijado por su masa. Para una densidad unimodal regular es un intervalo; para una posterior multimodal puede ser una unión disjunta. Si los extremos son interiores e iguales en densidad, el intervalo unimodal HPD tiene longitud mínima: si uno tuviera menor densidad que el otro, transferir un pequeño trozo de masa hacia el extremo de densidad mayor reduciría la longitud. No confundir máxima densidad con mayor masa de un punto.

**Ejemplo 9.** Para Gamma(2,1), la cola inferior de un intervalo central del 95 % debe contener 0.025 de masa; el cuantil inferior es aproximadamente 0.242. El superior es 5.572. La densidad es asimétrica y su modo es 1, así que el intervalo HPD no coincide necesariamente con este intervalo central. En el laboratorio C se calcula un intervalo mínimo mediante minimización de $F^{-1}(u+0.95)-F^{-1}(u)$ en $0\leq u\leq0.05$. La solución permite extremos en frontera.

## 10. Credibilidad y confianza: dos afirmaciones distintas

En el enfoque frecuentista, $\theta$ permanece fijo y el intervalo varía con los datos. En el bayesiano, dado D, el intervalo ya es fijo y la probabilidad se calcula sobre la posterior de $\theta$. Un intervalo bayesiano del 95 % no tiene garantizada cobertura frecuentista del 95 % para cada valor fijo del parámetro. Sin embargo, si la distribución conjunta prior–likelihood describe realmente la generación de experimentos, la cobertura integrada sí es nominal: por esperanza iterada, $P(\theta\in C(D))=E_D[P(\theta\in C(D)\mid D)]=0.95$. Esta identidad no implica cobertura condicional uniforme en $\theta$.

**Ejemplo 10.** Sean n=4, $\sigma=1$, prior $N(0,0.2^2)$, valor verdadero fijo $\mu=1$. La posterior tiene precisión 29, media $4\bar x/29$, desviación $1/\sqrt{29}=0.1857$. Incluso cuando $\bar x\approx1$, su intervalo central es aproximadamente $0.138\pm0.364$. No contiene el valor 1. El prior estrecho e incompatible domina. Esto no viola Bayes: el modelo previo había asignado probabilidad muy pequeña a valores como 1. El laboratorio estima la cobertura sobre distintos valores fijos y, separadamente, cuando las medias se generan del prior.

![Credibilidad, HPD y cobertura](figuras/04-credibilidad.png)

## 11. Predicción: incertidumbre paramétrica y observacional

De las leyes de esperanza y varianza total de clase 15,

$$E[Y_*\mid D]=E_{\theta\mid D}[E(Y_*\mid\theta,D)],$$

$$\operatorname{Var}(Y_*\mid D)=E_{\theta\mid D}[\operatorname{Var}(Y_*\mid\theta,D)]+\operatorname{Var}_{\theta\mid D}(E[Y_*\mid\theta,D]).$$

El primer término describe fluctuación residual del modelo, a menudo llamada aleatoria o aleatórica; el segundo refleja incertidumbre sobre parámetros, a menudo llamada epistémica. La separación depende del modelo y no captura automáticamente errores de especificación. La predicción debe condicionar en información disponible para el nuevo caso: predecir otra ventana de la misma planta no equivale a predecir una planta nueva. La posterior predictiva integra parámetros, no solamente el mejor valor. Si una función es no lineal, en general $E[f(\theta)]\ne f(E[\theta])$. Por Jensen, la primera es mayor o igual para funciones convexas integrables.

La incertidumbre de Monte Carlo al aproximar esta integral es un tercer concepto: es error numérico de integración y se puede reducir con más muestras adecuadas, sin obtener nuevas mediciones. No se debe confundir con la incertidumbre física de la distribución objetivo.

## 12. Regresión lineal bayesiana: deducción matricial

Sea $y=Xw+\epsilon$ con $X\in\mathbb R^{n\times d}$, $\epsilon\sim N(0,R)$ independiente de $w\sim N(m_0,S_0)$; R y $S_0$ simétricas definidas positivas conocidas. La negativa del doble logaritmo posterior, salvo constantes, es

$$(y-Xw)^TR^{-1}(y-Xw)+(w-m_0)^TS_0^{-1}(w-m_0).$$

Expandimos y agrupamos: $w^TAw-2b^Tw+C$, con $A=S_0^{-1}+X^TR^{-1}X$, $b=S_0^{-1}m_0+X^TR^{-1}y$. A es definida positiva porque para cualquier vector no nulo z el primer sumando de $z^TAz$ es positivo y el segundo no negativo. Al completar cuadrados queda $(w-A^{-1}b)^TA(w-A^{-1}b)+C'$. Por consiguiente,

$$S_n=A^{-1},\qquad m_n=A^{-1}b,\qquad w\mid D\sim N(m_n,S_n).$$

Para una nueva fila de diseño $x_*^T$ y ruido independiente de varianza $r_*$, la predicción del campo verdadero es normal con media $x_*^Tm_n$ y varianza $x_*^TS_nx_*$. Una nueva medición agrega $r_*$. Para múltiples predicciones, la covarianza conjunta de la señal es $X_* S_n X_*^T$, no una diagonal por defecto. Implementar con Cholesky y sistemas lineales evita formar inversas explícitas innecesarias. Si el prior es isotrópico centrado y R es $\sigma^2 I$, la media MAP coincide con Ridge con coeficiente $\sigma^2/s_0^2$ en la suma de cuadrados no normalizada.

**Ejemplo 11.** Modelo de Hooke $F=kx+\epsilon$, con k previo $N(20,4)$ N/m, ruido de fuerza de varianza 0.04 N², datos x=0.1, 0.2 m, F=2.1, 4.1 N. Precisión posterior $1/4+(0.01+0.04)/0.04=1.5$ (m/N)². Término lineal $20/4+(0.21+0.82)/0.04=30.75$. Media posterior k=20.5 N/m, varianza $2/3$. Para x=0.3 m, media 6.15 N y varianza de nueva lectura $0.09(2/3)+0.04=0.10$ N². La posterior normal aproxima bien una rigidez positiva aquí; si admite valores negativos relevantes debe modificarse el prior.

![Regresión bayesiana y extrapolación](figuras/05-regresion.png)

## 13. Actualización secuencial y fusión de sensores

Si D1 y D2 son independientes condicionalmente en w, aplicar Bayes dos veces produce $\pi(w\mid D_1,D_2)\propto p(D_2\mid w)p(D_1\mid w)\pi(w)$. La demostración es sustituir la primera posterior en el segundo numerador. Las constantes se eliminan al normalizar. Si hay dependencia, se necesita $p(D_2\mid w,D_1)$, no la marginal. Para observación lineal $y=Hw+\epsilon$, se puede expresar la actualización sin invertir la precisión completa:

$$G=S_0H^T(HS_0H^T+R)^{-1},\quad m_n=m_0+G(y-Hm_0),\quad S_n=S_0-GHS_0.$$

Estas expresiones se derivan del condicionamiento gaussiano de la clase 15: la covarianza cruzada de w e y es $S_0H^T$, y la covarianza de y es $HS_0H^T+R$. Son la actualización de medición del filtro de Kalman (sin dinámica temporal en esta clase). La posterior puede actuar como prior para otra medición independiente. Para un sistema dinámico, primero es necesario propagar su distribución bajo las ecuaciones del movimiento y ruido de proceso; no es suficiente reutilizar el último estado.

**Ejemplo 12.** Dos lecturas de una magnitud fija tienen matriz de ruido $R=\begin{pmatrix}1&0.8\\0.8&1\end{pmatrix}$. Con prior $N(0,1)$, H=(1,1)^T, y=(1,1)^T, la precisión de datos es $2/1.8=1.1111$, por tanto la varianza posterior es $1/2.1111=0.4737$ y media 0.5263. Si se ignora correlación se obtiene varianza 1/3 y media 2/3. La segunda lectura no equivale a otra fuente independiente de información. El laboratorio D verifica ambas expresiones matriciales con ruido correlacionado.

## 14. Evidencia, factores de Bayes y comparación de modelos

Supongamos modelos discretos $M_j$ con probabilidades previas $P(M_j)$. Cada modelo tiene parámetros y un prior propio. Entonces $P(M_j\mid D)\propto p(D\mid M_j)P(M_j)$, donde

$$p(D\mid M_j)=\int p(D\mid\theta_j,M_j)\pi(\theta_j\mid M_j)d\theta_j.$$

El factor de Bayes entre modelos 1 y 0 es $B_{10}=p(D\mid M_1)/p(D\mid M_0)$. Multiplica las odds previas para dar odds posteriores. A diferencia del MLE, promedia el ajuste sobre la masa previa. Un modelo flexible puede tener máximo muy alto pero un volumen pequeño de parámetros que predicen los datos; la evidencia puede penalizar esa concentración. Depende de los priors y del conjunto de modelos comparados, no es una verdad universal. Usar densidades con la misma medida para D es esencial; comparar conteos y secuencias ordenadas sin los factores combinatorios correspondientes es incorrecto.

En regresión gaussiana, marginalizar w da $y\sim N(Xm_0,R+XS_0X^T)$. Así calculamos $\log Z=-\tfrac12[n\log(2\pi)+\log\det C+(y-Xm_0)^TC^{-1}(y-Xm_0)]$, donde $C=R+XS_0X^T$. Para C SPD, Cholesky permite calcular $\log\det C=2\sum_i\log L_{ii}$; resolver triangularmente evita errores de inversión. Esta cantidad no es la pérdida en los parámetros MAP. La validación predictiva en datos retenidos mide otro criterio y sigue siendo útil.

**Ejemplo 13.** Se observan 8 éxitos en 10 ensayos. M0 fija p=0.5; M1 usa p uniforme. Para el conteo, $Z_0=\binom{10}{8}/2^{10}=45/1024$ y $Z_1=1/11$ (integración Beta). Entonces $B_{10}=1024/(495)=2.0687$; con odds previas uno, $P(M_1\mid D)=0.6741$. No es el valor p de un contraste frecuentista. Con un prior concentrado en otro valor, el factor sería diferente.

![Evidencia y sensibilidad al prior](figuras/06-evidencia.png)

## 15. Modelos jerárquicos y comprobaciones predictivas

Una tasa común para todas las plantas puede ser demasiado rígida, y una tasa completamente independiente por planta puede desperdiciar información. Un modelo jerárquico representa variación entre unidades: $r_j\mid a,b\sim\operatorname{Gamma}(a,b)$ y $N_{ji}\mid r_j\sim\operatorname{Poisson}(T_{ji}r_j)$. Si a,b conocidos, la posterior de cada tasa es Gamma, con media que combina su conteo y la media poblacional. Si a,b desconocidos, asignamos hiperpriors y los inferimos junto con tasas; la posterior ya no necesariamente es conjugada en todos los bloques. Fijarlos tras estimarlos de los mismos datos es Bayes empírico y no propaga toda su incertidumbre.

Las comprobaciones predictivas posteriores simulan $\theta^{(s)}\sim\pi(\theta\mid D)$ y $D^{rep,(s)}\sim p(\cdot\mid\theta^{(s)})$. Se comparan resúmenes relevantes: dispersión, ceros, colas, autocorrelación y patrones por unidad. Una discrepancia sugiere que el modelo no reproduce cierta propiedad. El ajuste de un resumen no prueba que todo el modelo sea válido. Las probabilidades predictivas posteriores de discrepancias no son valores p uniformes clásicos, pues usan D para ajustar y para comparar. Para evaluar predicción externa, separar por unidad experimental, no al azar por ventanas de una misma unidad, cuando el objetivo es generalizar a plantas nuevas.

**Ejemplo 14.** Dos plantas tienen exposiciones de 1 y 10 s, con 0 y 30 pulsos, prior Gamma(2,1 s) para cada tasa. Sus medias posteriores son 1 y $32/11=2.9091$ s⁻¹, mientras que los MLE son 0 y 3. La contracción es más fuerte en la planta con menos exposición. Con datos reales, el hiperprior debe representar el rango de tasas plausible; la clasificación de estado hídrico necesita además etiquetas y validación independiente. Los números ilustran un método, no un resultado biológico.

## 16. Integración numérica, mallas y Monte Carlo

Cuando la conjugación falla, una malla unidimensional permite representar la posterior. Evalúa log densidades, normaliza con logsumexp y pesos, calcula esperanza como suma ponderada. Controla el dominio y resolución: ampliar el dominio y reducir paso deben estabilizar las cantidades relevantes. En d dimensiones una malla de m puntos por dimensión requiere $m^d$ evaluaciones; de ahí la necesidad de métodos de muestreo. Si disponemos de muestras independientes de la posterior, el estimador de $E[f(\theta)\mid D]$ es el promedio de f. Por LGN converge si es integrable; por TCL, con varianza finita, su error estándar es aproximadamente $s_f/\sqrt N$. Para MCMC las muestras son correlacionadas y requieren un análisis diferente.

En muestreo de importancia, tomamos $x_i\sim q$, con q positiva donde la integranda no es cero, y estimamos $\int f\pi$ por promedio de $f(x_i)\pi(x_i)/q(x_i)$. Si solo conocemos la posterior no normalizada, usamos pesos autonormalizados $\sum w_i f_i/\sum w_i$; es consistente bajo condiciones de integrabilidad, pero generalmente sesgado a tamaño finito. Si q no cubre las colas, los pesos se concentran y la precisión puede colapsar. La cantidad $(\sum w)^2/\sum w^2$ resume degeneración de pesos; no es el ESS de autocorrelación de una cadena. No confiar solo en ella si regiones enteras quedan sin explorar.

## 17. Cadenas de Markov y Metropolis–Hastings

Una cadena de Markov tiene transición que depende únicamente del estado actual. Si su núcleo es P y la distribución objetivo $\pi$ satisface $\int\pi(x)P(x,dy)dx=\pi(y)dy$, entonces es estacionaria. Una condición suficiente es balance detallado $\pi(x)P(x,dy)=\pi(y)P(y,dx)$; integrar ambos lados respecto de x prueba invariancia. La estacionariedad no garantiza convergencia desde cualquier punto: se necesitan condiciones de irreducibilidad, recurrencia apropiada y aperiodicidad. Los teoremas generales de ergodicidad se enuncian, no se demuestran aquí.

Metropolis–Hastings propone $y\sim q(y\mid x)$ y acepta con

$$a(x,y)=\min\left(1,\frac{\tilde\pi(y)q(x\mid y)}{\tilde\pi(x)q(y\mid x)}\right).$$

Si rechaza, repite el estado x. Demostración de balance detallado para transiciones fuera de la diagonal: $\pi(x)q(y\mid x)a(x,y)=\min[\pi(x)q(y\mid x),\pi(y)q(x\mid y)]$, simétrica bajo intercambio de x,y. Los rechazos generan una masa en la diagonal, que satisface balance trivialmente. Con propuesta normal de caminata aleatoria simétrica, el cociente q cancela; la evidencia también. En código se compara $\log U$ con $\min(0,\log\tilde\pi(y)-\log\tilde\pi(x))$. Es indispensable conservar los estados repetidos; conservar solo aceptados altera la distribución de ocupación.

**Ejemplo 15.** Objetivo $N(0,1)$, propuesta normal simétrica. Desde x=1 proponemos y=2: $\log r=-(4-1)/2=-1.5$, probabilidad de aceptación $e^{-1.5}=0.2231$. Si U=0.3, se rechaza y el nuevo estado sigue siendo 1. Si U=0.1, se acepta 2. Desde x=2 hacia y=1 siempre se acepta. No es optimización: debe visitar también regiones de menor densidad para reproducir la distribución completa.

![Trazas y autocorrelación MCMC](figuras/07-mcmc.png)

## 18. Gibbs, diagnósticos y error de Monte Carlo

Gibbs actualiza cada componente usando su condicional completa dados los otros componentes. Para un bloque, si el estado anterior tiene ley conjunta, la parte no actualizada conserva su marginal y el nuevo bloque se muestrea de su condicional correcta; el producto reconstruye la conjunta. Una sucesión de núcleos invariantes conserva invariancia. No siempre es posible muestrear esas condicionales, ni garantiza mezcla rápida si hay alta correlación o modos aislados. En modelos normales conjugados se puede muestrear directamente: Gibbs es innecesario pero ilustra el algoritmo.

Un diagnóstico básico usa varias cadenas desde estados dispersos, gráficos de trazas, autocorrelación y comparación de medias y cuantiles. El R-hat clásico compara varianza entre cadenas B y dentro W: $\hat V=(n-1)W/n+B/n$, $\hat R=\sqrt{\hat V/W}$ con $B=n\operatorname{Var}(\bar x_j)$ para cadenas de longitud n. Valores cercanos a uno son necesarios en muchos casos, pero no suficientes; variantes modernas rank-normalized split R-hat y ESS de colas son preferibles para análisis de investigación. El laboratorio calcula una versión dividida sencilla y un ESS aproximado por autocorrelación. Para una cadena estacionaria y CLT aplicable, $\operatorname{Var}(\bar f)\approx \sigma_f^2\tau/N$, donde $\tau=1+2\sum_{h\geq1}\rho_h$, y $N_{eff}=N/\tau$. Se aproxima la suma con pares positivos iniciales; estimarla con una cadena corta puede ser inestable. El MCSE de la media es $s_f/\sqrt{N_{eff}}$. Una tasa de aceptación alta puede indicar pasos diminutos, no eficiencia. Una baja puede indicar demasiados rechazos. No existe una aceptación óptima universal. El calentamiento se descarta según el procedimiento, no es prueba de convergencia; el adelgazamiento por defecto desperdicia información.

## 19. Aplicación no conjugada: constante de enfriamiento

Usamos $T(t)=T_a+A e^{-kt}$, con $T_a,A$ conocidos, k positivo y ruido normal independiente de desviación conocida. Parametrizamos $u=\log(k/k_{ref})$ para que el argumento sea adimensional, con $k_{ref}=1$ s⁻¹. Si $u\sim N(m,s^2)$, la posterior sobre u tiene log núcleo

$$\ell(u)=-\frac{(u-m)^2}{2s^2}-\frac1{2\sigma^2}\sum_i[T_i-T_a-Ae^{-k_{ref}e^u t_i}]^2.$$

No es cuadrática en u, así que la posterior no es normal exacta. Si en cambio se especifica un prior sobre k y se muestrea u, debe añadirse el Jacobiano $\log|dk/du|=\log k$. Aquí se especificó el prior en u directamente, por tanto no se añade otra vez. El laboratorio F compara cuadratura fina y Metropolis, luego simula temperaturas futuras. Mantener conocidos A y $T_a$ es una simplificación: si son inciertos deben incluirse, y si hay ruido autocorrelacionado se usa la verosimilitud conjunta.

**Ejemplo 16.** Para $T_a=20$ °C, A=30 °C, t=10 s y k=0.1 s⁻¹, la temperatura esperada es $20+30e^{-1}=31.0364$ °C. Si k aumenta a 0.12, cae a 29.0358 °C. El gradiente $-At e^{-kt}$ cuantifica sensibilidad: muy cerca de t=0 hay poca información sobre k. En una posterior amplia, promediar curvas de temperatura no equivale a evaluar en la media de k. La figura compara la banda de credibilidad del campo con la banda predictiva de futuras lecturas.

![Inferencia no lineal y predicción térmica](figuras/08-enfriamiento.png)

## 20. Laboratorios y proyecto integrador

El cuaderno `laboratorio.ipynb` contiene seis prácticas ejecutadas: A Beta–Bernoulli y predicción de alarmas; B Gamma–Poisson y tasas; C normal conjugada, credibilidad y cobertura; D regresión física y evidencia; E Metropolis y Gibbs; F enfriamiento no lineal y comparación con cuadratura. Las ocho figuras de esta teoría se extraen de sus salidas. Las semillas permiten reproducir los experimentos; pequeñas diferencias numéricas pueden aparecer entre versiones de bibliotecas. Ningún dato simulado constituye evidencia experimental de un fenómeno real.

Proyecto: diseña un modelo de conteos acústicos por planta con exposiciones desiguales y dos grupos de tratamiento. Declara el mecanismo de generación, el prior justificado, la unidad independiente y el objetivo predictivo (misma planta o nueva). Simula tasas heterogéneas y compara una tasa común con tasas individuales de prior Gamma conocido. Obtén medias e intervalos creíbles, distribución de conteo futuro y comprobaciones predictivas de dispersión y ceros. Realiza un análisis de sensibilidad a tres priors y evalúa predicciones en plantas retenidas. Explica limitaciones: sensores, tiempo muerto, dependencia, ausencia de datos reales y la diferencia entre asociación y causalidad. No utilices el estado verdadero simulado para elegir un prior y luego presentes la evaluación como independiente.

## 21. Formulario y errores frecuentes

| Concepto | Resultado |
|---|---|
| Posterior | $\pi(\theta\mid D)\propto L(\theta)\pi(\theta)$ |
| Evidencia | $Z=\int L(\theta)\pi(\theta)d\theta$ |
| Beta–Bernoulli | $(a,b)\to(a+k,b+n-k)$ |
| Gamma–Poisson (tasa) | $(a,b)\to(a+\sum N_i,b+\sum T_i)$ |
| Normal conocida | $s_n^{-2}=s_0^{-2}+n/\sigma^2$ |
| Regresión bayesiana | $S_n^{-1}=S_0^{-1}+X^TR^{-1}X$ |
| Predictiva | $p(y_*\mid D)=E_{\theta\mid D}[p(y_*\mid\theta)]$ |
| Odds posteriores | odds previas por factor de Bayes |
| MH simétrico | aceptación $\min(1,\tilde\pi(y)/\tilde\pi(x))$ |
| Error de Monte Carlo | $s/\sqrt{N_{eff}}$ (bajo CLT de la cadena) |

Errores a evitar: invertir el condicional en Bayes; contar dos veces los datos; omitir factores al calcular evidencia; interpretar un intervalo creíble como cobertura frecuentista uniforme; confundir tasa con escala; ignorar covarianzas; tratar MAP como media; omitir Jacobianos; confundir dispersión posterior y MCSE; eliminar rechazos de MCMC; inferir convergencia solo por R-hat o aceptación; suponer que un modelo predictivo preciso identifica automáticamente parámetros físicos.

## 22. Glosario y cierre

**Prior:** distribución anterior a los datos analizados. **Posterior:** distribución condicional a observaciones. **Conjugación:** cierre de una familia bajo actualización. **Evidencia:** densidad marginal de los datos. **Credibilidad:** masa posterior de un conjunto. **HPD:** región de mayor densidad para una masa fijada. **Predictiva posterior:** distribución de datos futuros integrada respecto de parámetros. **Hiperprior:** distribución sobre hiperparámetros de otra distribución. **MCMC:** métodos de Monte Carlo mediante cadenas de Markov. **ESS:** tamaño efectivo para una cantidad estimada. **MCSE:** error estándar de Monte Carlo, no incertidumbre del fenómeno.

Antes de avanzar, explica por qué dos sensores correlacionados no aportan dos observaciones independientes; calcula una Beta posterior a mano; distingue media, modo y predicción; demuestra balance detallado; y justifica un prior en unidades físicas. Completa los diez ejercicios y la evaluación sobre 20. La Clase 20 desarrollará entropía, información mutua, divergencia KL y su relación con verosimilitud, inferencia y aprendizaje.
