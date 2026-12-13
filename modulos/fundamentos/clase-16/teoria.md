# Clase 16. Ley de los grandes números y teorema central del límite

**IRBIS ML — Módulo I · Unidad 5 · Edición universitaria ilustrada**

## 0. Ruta de aprendizaje

Tiempo orientativo: 12–14 horas (5 de teoría, 2 de demostraciones y problemas a mano, 4 de laboratorio y 1–3 de evaluación). Lee primero §§5.5.1–5.5.4 de Casella y Berger (pp. 189–199 impresas), luego las pp. 204–208 de Ahn y §6.4 de Deisenroth et al. La exposición reconstruye las demostraciones con notación propia; los experimentos físicos, las extensiones sobre autocorrelación, Berry–Esseen y muestreo agrupado son complementos didácticos, no transcripciones.

Al finalizar podrás distinguir población, muestra y distribución muestral; demostrar la ley débil bajo varianza finita; explicar qué significa casi seguramente; deducir el TCL mediante funciones características y mediante funciones generadoras cuando existen; estimar errores de Monte Carlo; identificar cuándo una aproximación normal falla; y decidir cuál es la unidad independiente de un experimento físico. Las clases 14 y 15 proporcionan las herramientas de esperanza, varianza y covarianza. La clase 17 desarrollará formalmente la estimación de parámetros.

## 1. Del fenómeno aleatorio a la regularidad estadística

Un detector mide una tensión eléctrica muchas veces. Si el sistema está en equilibrio, cabe modelar cada lectura como $X_i=\theta+\varepsilon_i$, donde $\theta$ es la tensión verdadera y $\varepsilon_i$ representa errores. Incluso un detector ideal puede observar fluctuaciones físicas reales; no toda dispersión es un defecto instrumental. Si el ruido tiene media cero e independencia entre adquisiciones, la media de muchas lecturas tiene menos dispersión que una sola lectura. ¿Qué sucede si el error tiene una componente común de calibración? ¿O si la población tiene colas tan pesadas que no existe su esperanza? Estas preguntas son tan importantes como saber aplicar una fórmula.

La ley de los grandes números (LGN) y el teorema central del límite (TCL) responden preguntas distintas. La primera determina a qué valor se aproxima una media. El segundo describe la forma de las fluctuaciones alrededor de ese valor después de una normalización adecuada. No afirman que cada observación se aproxime a la media, ni que la población original se transforme en una normal. Si cada lectura tiene incertidumbre de 2 mV, adquirir más lecturas no mejora automáticamente la precisión de una lectura individual. Lo que puede mejorar es nuestra estimación de una magnitud común.

**Ejemplo 1.** Si $X_i$ es Bernoulli con $p=0.2$, cada dato es cero o uno. En cien repeticiones podemos obtener 23 éxitos, por lo que la media es 0.23. En mil repeticiones podemos obtener 192 éxitos, media 0.192. Ninguna observación individual es igual a 0.2. La regularidad aparece al agregar y no exige una trayectoria monótona hacia el valor verdadero.

## 2. Muestras, estadísticos y distribuciones muestrales

Una muestra aleatoria iid de tamaño $n$ es el vector $(X_1,\ldots,X_n)$ de variables independientes e idénticamente distribuidas. La independencia implica factorización de la distribución conjunta; que dos variables tengan la misma distribución no implica independencia. Las minúsculas $x_i$ representan valores observados. Un estadístico es una función de la muestra que no contiene parámetros desconocidos, como

$$\bar X_n=\frac1n\sum_{i=1}^n X_i,\qquad S_n^2=\frac{1}{n-1}\sum_{i=1}^n(X_i-\bar X_n)^2.$$

Antes de adquirir datos, ambos son variables aleatorias; después de una adquisición obtenemos números concretos. La distribución muestral de $\bar X_n$ describe qué medias aparecerían si repitiésemos el experimento completo. Un histograma de los $n$ valores individuales no estima esa distribución. Para ilustrarla por simulación necesitamos $R$ experimentos independientes de tamaño $n$, calculando una media por experimento. En NumPy una matriz de dimensiones $(R,n)$ permite calcular esas medias con `mean(axis=1)`. El eje cero contiene repeticiones, no tiempos.

**Ejemplo 2.** Para $X_i\sim\operatorname{Poisson}(4)$, la suma de $n$ conteos independientes sigue $\operatorname{Poisson}(4n)$. La media puede tomar múltiplos de $1/n$, tiene esperanza 4 y varianza $4/n$. No es exactamente normal para ningún $n$ finito, aunque el TCL permita aproximarla.

## 3. Media, varianza y error estándar

Si $E[X_i]=\mu$ y $\operatorname{Var}(X_i)=\sigma^2$, la linealidad de la esperanza da

$$E[\bar X_n]=\frac1n\sum_i E[X_i]=\mu.$$

No se requiere independencia para este resultado. Para la varianza sí importa la dependencia:

$$\operatorname{Var}(\bar X_n)=\frac{1}{n^2}\left(\sum_i\operatorname{Var}(X_i)+2\sum_{i<j}\operatorname{Cov}(X_i,X_j)\right).$$

Bajo independencia los términos cruzados desaparecen y obtenemos $\sigma^2/n$. La desviación estándar de la media, denominada error estándar, es $\sigma/\sqrt n$. Conserva las unidades físicas de $X$. El término error no significa que conocemos la diferencia concreta entre estimación y valor verdadero; describe dispersión entre repeticiones. Cuando no conocemos $\sigma$, podemos sustituirla por $S_n$ en condiciones apropiadas, que justificaremos más adelante. No confundas `std(x, ddof=1)` (dispersión de datos) con `std(x, ddof=1)/sqrt(n)` (error estándar estimado iid).

**Ejemplo 3.** Un sensor tiene desviación estándar 0.8 K. Con 16 lecturas independientes el error estándar es 0.2 K. Para reducirlo a 0.1 K se requieren 64 lecturas, cuatro veces más. En general, dividir el error estándar por diez exige cien veces más observaciones. Si hay sesgo, aumentar el tamaño no corrige el desplazamiento de la media.

![Distribución muestral de medias normales con tamaños diferentes y error estándar](figuras/01-media.png)

*Figura 1. Las distribuciones muestrales se estrechan, mientras su centro permanece fijo. La pendiente de la recta en escala logarítmica es −1/2.*

## 4. Desigualdades de Markov y Chebyshev

**Teorema de Markov.** Si $Y\geq0$ casi seguramente y $a>0$, entonces $P(Y\geq a)\leq E[Y]/a$ (la cota es informativa si la esperanza es finita). Demostración: para cada resultado, $Y\geq a\,\mathbf1_{\{Y\geq a\}}$. Tomar esperanzas conserva el orden, por tanto $E[Y]\geq aP(Y\geq a)$. Dividir por $a$ completa la prueba.

**Teorema de Chebyshev.** Para $X$ de media $\mu$ y varianza finita $\sigma^2$, aplica Markov a $Y=(X-\mu)^2$ y $a=\epsilon^2$:

$$P(|X-\mu|\geq\epsilon)\leq\frac{\sigma^2}{\epsilon^2}.$$

La cota puede ser mayor que uno, por lo que siempre puede reemplazarse por el mínimo con uno. Es una garantía conservadora válida para distribuciones no gaussianas y no requiere simetría. No se debe interpretar como probabilidad exacta.

**Ejemplo 4.** Para un error de media cero y desviación 0.4 V, la probabilidad de que una lectura se aleje al menos 1.2 V está acotada por $0.16/1.44=1/9$. Si realmente fuera gaussiana, la probabilidad bilateral sería $2\Phi(-3)\approx0.00270$. La gran diferencia refleja que Chebyshev usa menos información. La normalidad no se deduce de la cota.

## 5. Modos de convergencia

Consideremos variables $Y_n$ definidas en un mismo espacio probabilístico y una variable $Y$. La convergencia puntual casi segura significa que el conjunto de resultados donde $Y_n(\omega)\to Y(\omega)$ tiene probabilidad uno. Un conjunto de probabilidad cero puede no estar vacío. Convergencia en probabilidad significa que para cada $\epsilon>0$, $P(|Y_n-Y|\geq\epsilon)\to0$. Convergencia en media cuadrática (L2) significa $E[(Y_n-Y)^2]\to0$. Finalmente $Y_n\Rightarrow Y$ (convergencia en distribución) significa que $F_{Y_n}(t)\to F_Y(t)$ en todos los puntos de continuidad de $F_Y$.

L2 implica convergencia en probabilidad por Markov aplicado a la diferencia cuadrática. Casi segura implica en probabilidad: los indicadores de $|Y_n-Y|\geq\epsilon$ convergen casi seguramente a cero y están acotados por uno; el teorema de convergencia dominada permite intercambiar límite y esperanza. En probabilidad implica en distribución. Para probarlo, fija $t$ de continuidad y $\delta>0$. Si $Y_n\le t$ y $|Y_n-Y|<\delta$, entonces $Y\le t+\delta$. De manera análoga, $Y\le t-\delta$ junto a una diferencia pequeña implica $Y_n\le t$. Se obtienen

$$F_Y(t-\delta)-P(|Y_n-Y|\ge\delta)\le F_{Y_n}(t)\le F_Y(t+\delta)+P(|Y_n-Y|\ge\delta).$$

Primero hacemos tender $n$ a infinito y después $\delta$ a cero. La continuidad en $t$ encierra el límite entre dos cantidades iguales. Si el límite es constante $c$, convergencia en distribución sí implica en probabilidad: basta usar la CDF en $c-\epsilon$ y $c+\epsilon/2$, que son puntos de continuidad y controlan ambas colas. Para límites no constantes no vale en general.

**Ejemplo 5.** Si $Z$ es normal estándar y $Y_n=(-1)^n Z$, todas las variables tienen la misma distribución que $Z$, de modo que convergen en distribución a $Z$. Sin embargo, para los índices impares la diferencia respecto a $Z$ es $-2Z$; su probabilidad de superar 1 en valor absoluto no tiende a cero. Tampoco convergen casi seguramente. Otro ejemplo: $Y_n=n$ con probabilidad $1/n^2$ y cero en caso contrario. Converge en probabilidad a cero, pero $E[Y_n^2]=1$ siempre, así que no converge en L2. Estos contraejemplos impiden invertir sin hipótesis las flechas entre tipos de convergencia.

## 6. Ley débil de los grandes números

**Teorema.** Si $X_1,X_2,\ldots$ son iid, $E[X_i]=\mu$ y $\operatorname{Var}(X_i)=\sigma^2<\infty$, entonces $\bar X_n\to\mu$ en probabilidad. La prueba utiliza el resultado de la sección 3 y Chebyshev:

$$E[(\bar X_n-\mu)^2]=\frac{\sigma^2}{n}\longrightarrow 0.$$

Por lo tanto hay convergencia en L2 y, para cada $\epsilon>0$,

$$P(|\bar X_n-\mu|\geq\epsilon)\leq \frac{\sigma^2}{n\epsilon^2}\longrightarrow0.$$

Esta versión incluso funciona con variables incorreladas que comparten media y varianza finita. La LGN iid tiene versiones más generales con momento absoluto de orden uno finito. Nuestra demostración elemental exige segundo momento finito; no confundir hipótesis suficientes de una prueba con condiciones necesarias del teorema general.

**Ejemplo 6.** Un contador tiene $\mu=5$ y $\sigma^2=5$. ¿Cuántas ventanas independientes garantizan por Chebyshev que la media esté a menos de 0.5 del verdadero valor con probabilidad al menos 0.95? Imponemos $5/(n(0.5)^2)\le0.05$, de donde $n\ge400$. Es una garantía, no el tamaño mínimo exacto. Con una Poisson conocida, la probabilidad puede evaluarse exactamente mediante la distribución de la suma; en el laboratorio B contrastamos esa probabilidad con la cota.

![Trayectorias de medias acumuladas y probabilidades de desviación](figuras/02-lgn.png)

*Figura 2. Una realización puede apartarse temporalmente de la media verdadera; la concentración es una afirmación probabilística. Las cotas no son probabilidades exactas.*

## 7. Ley fuerte y consistencia

**Teorema (ley fuerte, enunciado general iid).** Si $E|X_1|<\infty$, entonces $P(\lim_{n\to\infty}\bar X_n=\mu)=1$. Casella y Berger enuncian una versión con varianza finita en §5.5.2. No demostraremos aquí la versión general. Sí podemos demostrar un caso con cuarto momento finito, que incluye distribuciones normales, Poisson y Bernoulli.

Sea $Z_i=X_i-\mu$, $m_4=E[Z_i^4]<\infty$. Al expandir $(\sum Z_i)^4$, los términos con índices que aparecen una sola vez tienen esperanza cero por independencia y centrado. Quedan $n$ términos de cuarto orden y $6\binom n2$ términos con dos índices al cuadrado. Así

$$E[(\bar X_n-\mu)^4]=\frac{nm_4+3n(n-1)\sigma^4}{n^4}=O(n^{-2}).$$

Markov implica que $\sum_n P(|\bar X_n-\mu|\ge\epsilon)<\infty$. El primer lema de Borel–Cantelli dice que, si la suma de probabilidades de eventos $A_n$ es finita, la probabilidad de que ocurran infinitas veces es cero. Prueba: $P(\cup_{n\ge m} A_n)\le\sum_{n\ge m}P(A_n)\to0$; los conjuntos disminuyen al evento de ocurrencia infinitamente frecuente. Aplicamos el lema a cada $\epsilon=1/k$ para $k\in\mathbb N$. La unión numerable de los conjuntos excepcionales tiene probabilidad cero. Fuera de ella, para cualquier tolerancia positiva podemos elegir $1/k$ menor que dicha tolerancia; desde cierto índice la diferencia es menor que $1/k$. Hemos probado convergencia casi segura en este caso.

En estadística un estimador $T_n$ es consistente si converge en probabilidad al parámetro estimado. La media es consistente para $\mu$, y el estimador de segundo momento $n^{-1}\sum X_i^2$ lo es para $E[X^2]$ cuando este existe por LGN. Como $S_n^2=\frac{n}{n-1}(n^{-1}\sum X_i^2-\bar X_n^2)$, la continuidad de las operaciones implica consistencia de la varianza. No se exige cuarto momento para esa conclusión si se aplica la LGN general. Consistencia es asintótica, insesgadez es una propiedad de esperanza para cada tamaño; no son sinónimos.

## 8. Teorema central del límite: enunciado y escala

Para una muestra iid con media $\mu$ y $0<\sigma^2<\infty$, el TCL clásico establece

$$Z_n=\frac{\sum_{i=1}^n(X_i-\mu)}{\sigma\sqrt n}=\frac{\sqrt n(\bar X_n-\mu)}{\sigma}\Rightarrow\mathcal N(0,1).$$

La media se concentra alrededor de $\mu$ por LGN, pero la diferencia multiplicada por $\sqrt n$ mantiene fluctuaciones de orden uno. La suma original tiene media $n\mu$ y varianza $n\sigma^2$; el factor $\sqrt n$ hace que su versión centrada tenga varianza unitaria. Si $\sigma=0$, las variables son constantes casi seguramente y esta normalización no está definida. Si son gaussianas, la distribución de la media es exactamente normal para todo $n$ por cierre bajo suma independiente; en el resto de casos es un límite, no igualdad exacta.

**Ejemplo 7.** Un tiempo de espera exponencial tiene tasa 2 s⁻¹, media 0.5 s y desviación 0.5 s. Para $n=100$, la media tiene desviación 0.05 s. El TCL aproxima $P(0.4<\bar X<0.6)$ por $\Phi(2)-\Phi(-2)=0.9545$. La distribución exacta de la suma es Gamma de forma 100 y tasa 2; se puede comparar usando SciPy. No se está afirmando que el tiempo de espera individual sea normal.

## 9. Demostración del TCL mediante funciones características

Esta es una ampliación del tratamiento de Casella y Berger (§5.5.3). El libro ofrece una prueba mediante función generadora de momentos bajo existencia en un entorno de cero y enuncia el teorema más general. Una función característica $\varphi_Y(t)=E[e^{itY}]$ existe siempre porque $|e^{itY}|=1$. Sea $Y=(X-\mu)/\sigma$. Entonces $E[Y]=0$, $E[Y^2]=1$. Usando Taylor,

$$e^{iu}=1+iu-\frac{u^2}{2}+u^2r(u),\qquad r(u)\to0\quad(u\to0).$$

El resto $r$ es acotado sobre los reales: cerca de cero por continuidad y lejos de cero por dividir los términos acotados o lineales por $u^2$. Para $u=tY$, el resto esperado es $t^2 E[Y^2r(tY)]$. Como $E[Y^2]<\infty$ y $r$ está acotado, convergencia dominada da $E[Y^2r(tY)]\to0$. Resulta

$$\varphi_Y(t)=1-\frac{t^2}{2}+o(t^2).$$

Por independencia, la característica de $Z_n$ es el producto de las características de $Y_i/\sqrt n$:

$$\varphi_{Z_n}(t)=\left[\varphi_Y\left(\frac{t}{\sqrt n}\right)\right]^n=\left[1-\frac{t^2}{2n}+o(n^{-1})\right]^n\longrightarrow e^{-t^2/2}.$$

El último paso es la identidad exponencial, que también vale para números complejos suficientemente cerca de uno (se usa la expansión local del logaritmo). La función límite es la característica de la normal estándar, continua en cero. Por el teorema de continuidad de Lévy se deduce convergencia en distribución. El teorema de Lévy se utiliza aquí sin demostrarlo; es un resultado de teoría de probabilidad que conecta convergencia de características con convergencia débil de medidas. No es correcto omitir ese paso y concluir directamente convergencia puntual de variables aleatorias.

## 10. Demostración alternativa mediante momentos

Si la función generadora de momentos $M_Y(t)=E[e^{tY}]$ existe para $t$ en un intervalo abierto alrededor de cero, se puede diferenciar bajo la esperanza (la existencia bilateral permite dominación local). Entonces $M_Y(0)=1$, $M_Y'(0)=0$ y $M_Y''(0)=1$. Taylor da $M_Y(t)=1+t^2/2+o(t^2)$. La independencia implica

$$M_{Z_n}(t)=[M_Y(t/\sqrt n)]^n\to e^{t^2/2}.$$

El teorema de continuidad de funciones generadoras, enunciado sin prueba, permite concluir el TCL para este caso. La existencia de esta función en un entorno de cero es una condición adicional, no necesaria para el TCL clásico. Por ejemplo, una lognormal tiene varianza finita pero su función generadora diverge para $t>0$; la prueba con características sigue siendo aplicable. Las funciones generadoras no deben confundirse con densidades, ni con funciones características. El factor $i$ de la característica cambia el signo del término cuadrático; ambos límites identifican la misma normal.

## 11. Velocidad de aproximación y colas

El TCL no ofrece por sí solo un tamaño universal a partir del cual la aproximación es buena. Con tercer momento absoluto central finito, la desigualdad de Berry–Esseen (enunciada como ampliación, sin prueba) acota

$$\sup_t|P(Z_n\le t)-\Phi(t)|\le C\frac{E|X-\mu|^3}{\sigma^3\sqrt n},$$

con una constante universal; por ejemplo, se puede usar conservadoramente $C=0.56$ en el caso iid. Esta es una cota de error absoluto de CDF, no de error relativo de eventos raros. Una diferencia de 0.001 puede ser enorme si la probabilidad buscada es 0.00001. Para Bernoulli con $p$ cercano a cero, el tercer momento normalizado crece aproximadamente como $1/\sqrt p$; un tamaño de 30 es insuficiente para eventos muy raros. La asimetría, las colas y la resolución requerida determinan la calidad de una aproximación.

**Ejemplo 8.** Con $X\sim\operatorname{Exp}(1)$, la suma de $n$ observaciones es Gamma de forma $n$ y escala 1. Por tanto $Z_n$ tiene CDF exacta $F_\Gamma(n+\sqrt n\,z)$ para argumentos positivos. Podemos calcular la máxima diferencia en una malla de $z$ frente a $\Phi(z)$ sin introducir error Monte Carlo. En el laboratorio C comparamos ese diagnóstico con histogramas. Una distribución simétrica puede tener colas muy diferentes de la normal; la asimetría por sí sola no es un criterio suficiente.

![Histogramas de sumas estandarizadas exponenciales con normal límite](figuras/03-tcl.png)

*Figura 3. La distribución de sumas estandarizadas exponenciales cambia de forma hacia la normal, sin que cambie la población exponencial de origen.*

![Error de aproximación de CDF para exponencial y Bernoulli rara](figuras/04-aproximacion.png)

*Figura 4. La convergencia depende de la distribución original. La distancia se evalúa mediante CDF exactas, no comparando alturas de histogramas.*

## 12. Aproximación normal a la binomial y corrección de continuidad

Para $K\sim\operatorname{Binomial}(n,p)$, la suma de Bernoulli independientes, $E[K]=np$ y $\operatorname{Var}(K)=np(1-p)$. El TCL sugiere aproximar su CDF con una normal de esos parámetros. Como la binomial es discreta, el evento $K\le k$ incluye todo el escalón de masa en $k$. Para aproximarlo mediante una integral continua se desplaza el límite a $k+0.5$. Para $a\le K\le b$, usamos los límites $a-0.5$ y $b+0.5$. La corrección no garantiza precisión cuando las masas se concentran en muy pocos valores; siempre es preferible el cálculo exacto si está disponible y es estable.

**Ejemplo 9.** Con $n=100$ y $p=0.2$, $E[K]=20$, $\sigma_K=4$. La probabilidad $P(K\le15)$ se aproxima por $\Phi((15.5-20)/4)=\Phi(-1.125)\approx0.1303$; sin corrección, $\Phi(-1.25)\approx0.1056$. El laboratorio contrasta las dos aproximaciones con `scipy.stats.binom.cdf`. Si un detector genera falsos pulsos con $p=0.001$ y solo se observan 30 ventanas, el conteo está casi siempre en cero, por lo que una normal resulta especialmente inadecuada.

## 13. Cauchy, colas pesadas y ausencia de concentración

Una distribución Cauchy estándar tiene densidad $f(x)=1/[\pi(1+x^2)]$. No posee esperanza ordinaria: las integrales de las partes positiva y negativa divergen. Su simetría no autoriza asignarle media cero usando cancelación de infinitos. Su característica es $e^{-|t|}$ (resultado conocido, aquí enunciado). La característica de la media iid de Cauchy es $[e^{-|t|/n}]^n=e^{-|t|}$, por lo que la media tiene exactamente la misma distribución para cualquier tamaño. Así $P(|\bar X_n|>1)=1/2$ para todo $n$. No se cumplen ni LGN clásica hacia la media ni TCL normal.

Una Student con tres grados de libertad sí tiene varianza finita (igual a 3 en la escala estándar), pero no tercer momento absoluto finito. El TCL clásico aplica, aunque Berry–Esseen en la forma citada no. En física se observan pulsos impulsivos, errores de conexión o ruido no gaussiano; no hay motivo para declarar Cauchy sin validar el mecanismo. El ejemplo ilustra una limitación, no un modelo universal. Una mediana puede ser un estimador robusto de posición incluso cuando la media no existe. Se estudiarán sus propiedades en la unidad de inferencia.

**Ejemplo 10.** Si $X$ es Cauchy con ubicación 10, el promedio de 1000 lecturas independientes aún es Cauchy con ubicación 10 y escala 1. El intervalo de cuantiles centrales del 50 % permanece $[9,11]$. No se vuelve estrecho. Para una normal estándar centrada en 10, la media de 1000 tiene desviación $1/\sqrt{1000}\approx0.03162$ y su rango intercuartílico es aproximadamente 0.04266, frente a 2 de la Cauchy.

![Medias de Cauchy y Student de cola pesada](figuras/05-colas.png)

*Figura 5. Los cuantiles describen dispersión sin exigir varianza finita. El rango intercuartílico de medias Cauchy no disminuye.*

## 14. Dependencia temporal y tamaño muestral efectivo

En una serie estacionaria de segundo orden, $\gamma_h=\operatorname{Cov}(X_t,X_{t+h})$ y $\rho_h=\gamma_h/\gamma_0$. Agrupando las parejas de índices según su separación, hay $n-h$ pares para cada retardo positivo $h$, de modo que

$$\operatorname{Var}(\bar X_n)=\frac{\gamma_0}{n}\left[1+2\sum_{h=1}^{n-1}(1-h/n)\rho_h\right].$$

Define el factor entre corchetes como $\tau_n$ y $n_{\rm eff}=n/\tau_n$ si $\tau_n>0$. El tamaño efectivo expresa la equivalencia en varianza respecto a lecturas independientes de la misma varianza marginal, no el número real de datos ni una garantía de normalidad. Si las correlaciones son absolutamente sumables, $\operatorname{Var}(\bar X_n)\to0$ bajo media constante y la misma prueba de Chebyshev da convergencia en probabilidad. Para el TCL dependiente se requieren hipótesis adicionales; la fórmula de varianza no basta.

**Ejemplo 11.** Un AR(1) estacionario cumple $X_t=\phi X_{t-1}+\sqrt{1-\phi^2}\,Z_t$, con $|\phi|<1$, $Z_t$ normales estándar independientes del pasado y $X_0$ normal estándar independiente. Su varianza marginal es 1 y $\rho_h=\phi^h$. Para $\phi=0.9$ y $n$ grande, $\tau_n\to1+2\phi/(1-\phi)=19$. Con mil datos, el tamaño efectivo es aproximadamente 53, no 1000 (la expresión finita proporciona el valor más preciso). La desviación de la media es aproximadamente $\sqrt{19/1000}=0.138$, frente a 0.0316 si se ignorara la correlación. La serie es gaussiana porque las observaciones son combinaciones lineales de normales, por lo que su media es exactamente normal incluso con dependencia; cambia su varianza, no su forma.

## 15. Ruido común, sesgo y pseudorreplicación

Considera el modelo $X_{ji}=\theta+B_j+\varepsilon_{ji}$ con $j=1,\ldots,m$ unidades físicas independientes y $i=1,\ldots,k$ ventanas por unidad. Los efectos $B_j$ tienen media cero, varianza $\sigma_B^2$; los errores tienen media cero, varianza $\sigma_\varepsilon^2$, y los dos conjuntos son independientes. Dentro de cada unidad se comparte $B_j$. La media global es $\theta+m^{-1}\sum B_j+(mk)^{-1}\sum\varepsilon_{ji}$, por lo que

$$\operatorname{Var}(\bar X)=\frac{\sigma_B^2}{m}+\frac{\sigma_\varepsilon^2}{mk}.$$

Con una sola unidad, aumentar $k$ no elimina el efecto común. El límite de varianza es $\sigma_B^2$. Si el error de calibración fuera un sesgo fijo $b$, en vez de aleatorio de media cero, la LGN llevaría a $\theta+b$, no a $\theta$. El MSE de la media respecto al objetivo físico es la suma de varianza y sesgo al cuadrado.

**Ejemplo 12.** Para $\sigma_B=2$, $\sigma_\varepsilon=1$ y $m=10,k=20$, la varianza de la media es $4/10+1/200=0.405$. El cálculo ingenuo iid daría $(4+1)/200=0.025$, subestimando el error estándar por un factor de aproximadamente 4.02. Con 20 unidades y 10 ventanas cada una, la cantidad de registros sigue siendo 200, pero la varianza baja a 0.205. El diseño importa tanto como el volumen de datos.

En un estudio de emisiones acústicas de plantas, las ventanas de la misma planta pueden compartir condiciones de estrés, montaje, calibración y ruido. La planta o la sesión independiente, según el diseño, puede ser la unidad experimental; las ventanas son mediciones anidadas. Separar ventanas al azar entre entrenamiento y prueba puede introducir fuga de información. Una división por planta o sesión permite evaluar generalización a unidades nuevas. Esto es una guía de diseño para datos sintéticos y futuros experimentos, no una afirmación sobre datos reales del estudiante.

![Autocorrelación y efecto del agrupamiento sobre el error estándar](figuras/06-dependencia.png)

*Figura 6. El error estándar calculado con covarianzas puede ser considerablemente mayor que el supuesto iid. Con efectos comunes se obtiene un piso de incertidumbre al aumentar solo las ventanas.*

## 16. Integración Monte Carlo y riesgo esperado

Sea $I=\int_0^1 f(x)\,dx$. Si $U_i$ son iid uniformes en $[0,1]$, entonces $E[f(U_i)]=I$. El estimador Monte Carlo $\hat I_n=n^{-1}\sum f(U_i)$ es insesgado si la esperanza existe, consistente por LGN y asintóticamente normal si la varianza es finita y positiva. Su RMSE es $\sqrt{\operatorname{Var}(f(U))/n}$, no el error de discretización de una cuadratura determinista. En un intervalo $[a,b]$ hay que multiplicar la media por $b-a$. La estimación de una integral de varias dimensiones mantiene el exponente $n^{-1/2}$ bajo esas condiciones, aunque la constante de varianza puede crecer y el costo de evaluar $f$ también.

**Ejemplo 13.** Para $I=\int_0^1 x^2dx=1/3$, tenemos $E[U^4]=1/5$, por lo tanto $\operatorname{Var}(U^2)=1/5-1/9=4/45$. Con $n=10000$, el RMSE es $\sqrt{4/(45\cdot10000)}\approx0.002981$. La aproximación normal permite estimar una incertidumbre de Monte Carlo; no garantiza que una realización esté a menos de ese valor. Una técnica de reducción de varianza es el muestreo antitético: usar $U$ y $1-U$ como pareja. La media por pareja $Y=(U^2+(1-U)^2)/2=U^2-U+1/2$ conserva esperanza $1/3$. Al elevar al cuadrado e integrar se obtiene $E[Y^2]=7/60$ y varianza $1/180$. Con $m$ parejas el error cuadrático esperado es $1/(180m)$; con el mismo presupuesto de $2m$ evaluaciones iid sería $4/(90m)$, ocho veces mayor. La independencia debe contarse entre parejas, no entre sus dos miembros.

En ML el riesgo poblacional de un predictor fijo es $R(f)=E[\ell(f(X),Y)]$. Su estimador empírico es el promedio de pérdidas. Si las observaciones de prueba son iid e independientes del ajuste, la LGN justifica aproximar el riesgo por la media de prueba, y el TCL describe sus fluctuaciones cuando tienen varianza finita. Si se selecciona el modelo usando esa misma prueba, la independencia del predictor respecto al conjunto ya no se sostiene. Para generalización uniforme sobre familias de modelos se necesitan otros resultados, no solo LGN puntual. El mismo criterio vale para promediar gradientes estocásticos de minibatches de una función fija, como se discutió en Clase 11.

![Error de Monte Carlo y reducción de varianza antitética](figuras/07-montecarlo.png)

*Figura 7. Las curvas comparan el RMSE bajo presupuestos iguales de evaluación. El exponente es el mismo, pero el muestreo antitético reduce la constante de varianza.*

## 17. Teorema de Slutsky, varianza desconocida y método delta

Si $A_n\Rightarrow A$ y $B_n\to b$ en probabilidad, el teorema de Slutsky (enunciado, §5.5.3 de Casella y Berger) permite afirmar $A_n+B_n\Rightarrow A+b$, $A_nB_n\Rightarrow Ab$ y $A_n/B_n\Rightarrow A/b$ si $b\ne0$. No hace falta independencia entre $A_n$ y $B_n$. Usando consistencia de $S_n$ bajo iid y varianza finita positiva, $\sigma/S_n\to1$ en probabilidad (podemos definir el cociente de modo arbitrario cuando $S_n=0$, cuya probabilidad tiende a cero). Se obtiene

$$\frac{\sqrt n(\bar X_n-\mu)}{S_n}=\frac{\sqrt n(\bar X_n-\mu)}{\sigma}\frac{\sigma}{S_n}\Rightarrow\mathcal N(0,1).$$

Para muestras normales, el estadístico anterior sigue exactamente una Student de $n-1$ grados de libertad; la demostración mediante chi-cuadrado e independencia de media y varianza se estudiará al abordar inferencia. No es exactamente Student para cualquier distribución. El método delta utiliza Taylor para aproximar la distribución de una transformación suave. Si $\sqrt n(T_n-\theta)\Rightarrow\mathcal N(0,v)$ y $g$ es diferenciable en $\theta$, entonces

$$\sqrt n(g(T_n)-g(\theta))\Rightarrow\mathcal N(0,[g'(\theta)]^2v).$$

Prueba: el supuesto implica $T_n\to\theta$ en probabilidad (la sucesión normalizada es acotada en probabilidad). Por diferenciabilidad $g(T_n)-g(\theta)=g'(\theta)(T_n-\theta)+r(T_n)(T_n-\theta)$ con $r(T_n)\to0$ en probabilidad. Multiplicar por $\sqrt n$ deja un término principal que converge en distribución y un resto que converge a cero en probabilidad por Slutsky. Si la derivada es cero, el límite de esta escala es degenerado; pueden ser necesarios términos de segundo orden, como explica Casella y Berger en §5.5.4. No se debe dividir por una varianza asintótica nula.

**Ejemplo 14.** La aceleración gravitatoria puede estimarse con un péndulo ideal de longitud conocida $\ell=1$ m a través de $g(T)=4\pi^2\ell/T^2$. Para mediciones iid del período con media $\mu_T=2$ s y desviación $0.04$ s, $g(2)=\pi^2\approx9.8696$ m/s². La derivada $g'(2)=-8\pi^2\ell/2^3=-\pi^2$ tiene unidades de m/s³. Con $n=64$, la desviación aproximada de $g(\bar T)$ es $\pi^2(0.04)/8\approx0.04935$ m/s². La función no lineal introduce un posible sesgo finito. Con períodos físicamente positivos y acotados lejos de cero, Taylor es válido localmente y el laboratorio usa una distribución uniforme positiva que reproduce esa media y varianza. El método delta no incluye incertidumbre de longitud, amplitud finita ni errores de cronometraje comunes; se necesitaría un modelo adicional.

![Distribución de la gravedad estimada y aproximación delta](figuras/08-delta.png)

*Figura 8. La transformación del período medio introduce asimetría finita, que disminuye con el tamaño de la muestra.*

## 18. TCL multivariado y conexión con la Clase 15

Para vectores iid $X_i\in\mathbb R^d$ de media $\mu$ y matriz de covarianza finita $\Sigma$, se tiene $\sqrt n(\bar X_n-\mu)\Rightarrow\mathcal N_d(0,\Sigma)$. Se demuestra aplicando el TCL escalar a cada combinación lineal $a^TX_i$. Su varianza es $a^T\Sigma a$. Si es cero, la proyección es constante casi seguramente y su límite es degenerado. El criterio de Cramér–Wold (se enuncia sin prueba) afirma que la convergencia en distribución de todas las proyecciones lineales a las correspondientes proyecciones de un vector límite implica convergencia conjunta. Si $\Sigma$ es singular, la gaussiana límite está soportada en un subespacio y no posee densidad usual en todo $\mathbb R^d$. No es necesario exigir invertibilidad para el teorema.

Para un mapa vectorial diferenciable $g:\mathbb R^d\to\mathbb R^q$, la expansión lineal de la Clase 09 y Slutsky dan el método delta multivariado: la covarianza asintótica de $\sqrt n(g(\bar X_n)-g(\mu))$ es $J_g\Sigma J_g^T$. Es la justificación asintótica de la propagación de incertidumbre estudiada en Clase 15. Una matriz de covarianza empírica estimada de observaciones independientes sirve para construir esta aproximación; con series dependientes se requiere la covarianza de largo plazo. Es importante distinguir la covarianza de una observación y la covarianza de su media.

**Ejemplo 15.** Para estimar la resistencia $R=V/I$ con mediciones conjuntas de media $(10\text{ V},2\text{ A})$, matriz $\Sigma=\begin{pmatrix}0.04&0.006\\0.006&0.01\end{pmatrix}$ (entradas en unidades correspondientes) y $n=100$, el gradiente es $(1/I,-V/I^2)=(0.5,-2.5)$. La varianza asintótica de la resistencia media transformada es $(0.25\cdot0.04+6.25\cdot0.01-2.5\cdot0.006)/100=0.000575$ Ω². Su desviación es aproximadamente 0.02398 Ω. Omitir la covarianza produce 0.02693 Ω. La diferencia no es redondeo sino efecto físico de la dependencia entre sensores.

## 19. Diseño experimental y tamaños de muestra

Para especificar una precisión antes de medir se debe distinguir una garantía sin hipótesis de normalidad, una aproximación basada en el TCL y un modelo gaussiano exacto. Si deseamos $P(|\bar X-\mu|\ge d)\le\alpha$, Chebyshev proporciona $n\ge\sigma^2/(\alpha d^2)$ para iid. Si la aproximación normal es válida, basta aproximadamente $n\ge(z_{1-\alpha/2}\sigma/d)^2$, donde $z_q=\Phi^{-1}(q)$. Se redondea al entero superior. Con varianza desconocida es necesario usar información piloto o una estimación conservadora. El tamaño calculado no corrige sesgo, deriva ni pseudorreplicación.

**Ejemplo 16.** Para una precisión de 0.1 K, desviación 0.5 K y error bilateral 5 %, Chebyshev pide 500 lecturas independientes. La aproximación normal pide $\lceil(1.96\times0.5/0.1)^2\rceil=97$. Si las lecturas tienen autocorrelación AR(1) de 0.8, el factor asintótico es 9, así que se necesitarían cerca de 873 lecturas para una precisión normal comparable; debe comprobarse el factor finito. Un diseño con adquisiciones más separadas puede ser más eficiente. Si además hay un error sistemático de calibración de 0.15 K, ninguno de estos tamaños garantiza la precisión respecto a la temperatura verdadera.

Antes de aplicar el TCL a datos reales, identificar el mecanismo de muestreo, unidades independientes y estacionariedad; representar histogramas, gráficos de cuantiles y series temporales; estimar correlaciones y contrastar las hipótesis físicas; calcular errores estándar bajo modelos plausibles; y comunicar qué hipótesis se han usado. No uses una prueba de normalidad de las observaciones como sustituto de esta revisión: el TCL puede aplicar a muestras no normales, y una población gaussiana puede presentar fuerte dependencia.

## 20. Laboratorios y proyecto integrador

El notebook de laboratorio contiene seis experimentos independientes, con semillas fijas y comprobaciones numéricas. El laboratorio A utiliza medias normales exactas y estudia error estándar. B genera trayectorias Poisson y compara probabilidades de desviación con Chebyshev. C compara histogramas estandarizados y CDF exactas de exponenciales y Bernoulli rara. D explora Cauchy y Student, usando cuantiles en lugar de una varianza inexistente. E compara ruido AR(1) y mediciones agrupadas. F calcula una integral por Monte Carlo, compara muestreo antitético y aplica el método delta al péndulo.

Proyecto: diseñar un experimento sintético de adquisición de una señal con error de calibración compartido. Selecciona dos configuraciones con igual presupuesto de ventanas y distinto número de unidades independientes. Deriva la varianza verdadera, simula al menos 2000 repeticiones, compara el RMSE y describe cómo dividirías los datos de entrenamiento y prueba. Incluye una figura con ejes y unidades, el modelo probabilístico y sus limitaciones. No elijas la configuración después de mirar el conjunto de prueba; usa el valor verdadero solamente para evaluación de la simulación. En una investigación real no se dispone de ese valor y se requieren calibraciones y controles independientes.

## 21. Formulario y errores frecuentes

| Concepto | Resultado | Hipótesis esencial |
|---|---|---|
| Error estándar de la media | $\sigma/\sqrt n$ | iid, varianza finita |
| Markov | $P(Y\ge a)\le E[Y]/a$ | $Y\ge0$, $a>0$ |
| Chebyshev | $P(|X-\mu|\ge d)\le\sigma^2/d^2$ | segundo momento finito |
| LGN débil | $\bar X_n\to\mu$ en probabilidad | iid e integrabilidad; prueba elemental con varianza finita |
| LGN fuerte | $\bar X_n\to\mu$ casi seguramente | iid e integrabilidad |
| TCL | $\sqrt n(\bar X_n-\mu)/\sigma\Rightarrow N(0,1)$ | iid, varianza finita positiva |
| Autocorrelación | $\tau_n=1+2\sum_{h=1}^{n-1}(1-h/n)\rho_h$ | estacionariedad de segundo orden |
| Agrupamiento | $\sigma_B^2/m+\sigma_\varepsilon^2/(mk)$ | modelo aditivo independiente entre unidades |
| Método delta | $\operatorname{Var}(g(\bar X_n))\approx g'(\mu)^2\sigma^2/n$ | aproximación local; para varianza requiere control de momentos |

Evita afirmar que la LGN promete mejoría en cada muestra; confundir $n$ con número de repeticiones Monte Carlo; usar $n-1$ en la normalización del TCL en lugar de $n$; interpretar la desviación individual como error estándar; asumir normalidad exacta con $n=30$; confundir tamaño efectivo con cantidad de ventanas; usar la media de Cauchy como si fuera un parámetro existente; y extrapolar el método delta lejos de una región suave. La convergencia en distribución no implica por sí sola convergencia de momentos: por ejemplo, una variable que toma $n$ con probabilidad $1/n$ y cero en otro caso converge en probabilidad a cero, pero su esperanza es siempre 1. Por eso las aproximaciones de varianza requieren integrabilidad adicional.

## 22. Glosario y cierre

- *Sampling distribution*: distribución muestral.
- *Standard error*: error estándar de un estadístico.
- *Weak/strong law of large numbers*: ley débil/fuerte de los grandes números.
- *Almost surely*: casi seguramente, fuera de un conjunto nulo.
- *Convergence in distribution*: convergencia de CDF en puntos de continuidad.
- *Central limit theorem*: teorema central del límite.
- *Characteristic function*: función característica.
- *Continuity correction*: corrección de continuidad para datos discretos.
- *Effective sample size*: tamaño muestral efectivo.
- *Pseudoreplication*: pseudorreplicación, tratar submuestras dependientes como unidades independientes.
- *Delta method*: método delta, aproximación asintótica por diferenciación.

Practica los diez ejercicios antes de abrir las soluciones y realiza la evaluación sobre 20 puntos. El registro de avance distingue material disponible de aprendizaje completado. En la Clase 17 usaremos la LGN y el TCL para estudiar estimadores, sesgo, eficiencia, máxima verosimilitud y MAP. Las referencias contienen las secciones exactas y los límites de las ampliaciones.
