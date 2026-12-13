# Clase 18 · Intervalos de confianza y contrastes de hipótesis

**Módulo I · Unidad 5 — Probabilidad, estadística e inferencia** | Prerrequisitos: clases 13–17. Duración sugerida: 12–14 h (5 h teoría, 3 h problemas, 4 h laboratorio, 2 h evaluación). Fuentes principales: Casella y Berger, capítulos 8–9; Ahn, capítulos 6–9. Las aplicaciones físicas y simulaciones son elaboraciones didácticas originales.

## 0. Ruta de estudio

Al terminar podrás construir intervalos de confianza desde cantidades pivotales, derivar pruebas de hipótesis, calcular su potencia y justificar el tamaño de muestra. Debes distinguir incertidumbre de un parámetro, dispersión de observaciones y error de predicción. Podrás escoger entre pruebas de una muestra, pareadas e independientes, reconocer las consecuencias de probar muchas hipótesis y decidir si la unidad experimental realmente es independiente. Lee primero los apartados 1–7 y resuelve los ejemplos 1–5 a mano. Ejecuta los laboratorios A–B; continúa con 8–15 y C–D; termina con 16–21 y E–F. No consultes soluciones hasta intentar los ejercicios.

## 1. De una estimación a una afirmación científica

En la Clase 17 estimamos parámetros por máxima verosimilitud y discutimos el riesgo de estimadores. Una estimación puntual de gravedad de 9.82 m/s² no permite afirmar por sí sola que existe una discrepancia con un valor de referencia de 9.81 m/s². Hace falta un modelo de la incertidumbre y una pregunta científica: ¿el sensor está calibrado?, ¿el efecto supera una tolerancia relevante?, ¿la diferencia es compatible con fluctuaciones de medición? Las preguntas determinan el diseño del experimento, no al revés.

Representaremos la muestra por $X=(X_1,\ldots,X_n)$ y la distribución por $P_\theta$. En inferencia frecuentista el parámetro verdadero $\theta$ es fijo y desconocido, mientras los datos y los estadísticos son variables aleatorias antes de medir. Un supuesto de normalidad no es una propiedad de la unidad física: es una hipótesis sobre el mecanismo de errores. Distingue ruido aleatorio de sesgo de calibración, resolución instrumental, deriva y diferencias entre unidades. Aumentar $n$ puede reducir la primera contribución sin corregir las otras.

**Ejemplo 1.** Un termómetro produce lecturas $X_i=T+b+\epsilon_i$, con ruido centrado independiente de desviación 0.2 °C y sesgo desconocido $b$. Para $n=100$, la media tiene error estándar 0.02 °C, pero su esperanza es $T+b$. Si $b=0.3$ °C, un intervalo estadístico estrecho para $T+b$ no es un intervalo válido para $T$. Necesitamos calibración independiente. Precisión y exactitud no son sinónimos.

## 2. Intervalos de confianza y cobertura

Un procedimiento de estimación por intervalos define funciones $L(X)$ y $U(X)$ y el conjunto $C(X)=[L(X),U(X)]$. Su cobertura en $\theta$ es

$$c(\theta)=P_\theta(L(X)\le\theta\le U(X)).$$

El coeficiente de confianza es el ínfimo de esa cobertura sobre el espacio paramétrico; para un procedimiento de nivel $1-\alpha$ exigimos $c(\theta)\ge 1-\alpha$ para todo parámetro admisible. En procedimientos exactos continuos la cobertura puede ser constante. En procedimientos discretos suele oscilar por encima del nivel. Un intervalo de confianza observado no asigna una probabilidad frecuentista al parámetro fijo. El 95 % describe la frecuencia de cobertura del procedimiento en repeticiones del mismo diseño. Un intervalo de credibilidad bayesiano, en cambio, se calcula respecto a una distribución posterior y se estudiará en la Clase 19.

La longitud del intervalo es otra variable aleatoria. Un procedimiento que siempre devuelve toda la recta tiene cobertura 1 pero es poco informativo. Buscamos cobertura controlada y longitud razonable sin seleccionar el procedimiento retrospectivamente para producir un resultado favorable.

![Intervalos repetidos y cobertura](figuras/01-cobertura.png)

*Figura 1. Laboratorio A: intervalos de muestras normales independientes. Los intervalos que no contienen la media verdadera forman parte del comportamiento esperado, incluso cuando el método es correcto.*

## 3. Cantidades pivotales y confianza para la media

Una cantidad pivotal $Q(X,\theta)$ tiene distribución que no depende de los parámetros desconocidos. Si $a,b$ son cuantiles tales que $P_\theta(a\le Q\le b)=1-\alpha$, podemos invertir las desigualdades para construir un conjunto de confianza. No se requiere que el pivote sea un estadístico (puede depender de $\theta$).

Supongamos $X_i\overset{iid}{\sim}N(\mu,\sigma^2)$ con $\sigma$ conocida. La media satisface $\bar X\sim N(\mu,\sigma^2/n)$ por cierre de la familia normal bajo combinaciones lineales independientes. Por tanto $Z=(\bar X-\mu)/(\sigma/\sqrt n)\sim N(0,1)$. Escribe $z_q=\Phi^{-1}(q)$. La simetría implica $P(-z_{1-\alpha/2}\le Z\le z_{1-\alpha/2})=1-\alpha$. Multiplicando por $\sigma/\sqrt n$ y aislando $\mu$ obtenemos

$$C(X)=\left[\bar X-z_{1-\alpha/2}\frac{\sigma}{\sqrt n},\;\bar X+z_{1-\alpha/2}\frac{\sigma}{\sqrt n}\right].$$

La demostración es exacta para cualquier $n$ bajo normalidad. Con datos no normales y varianza finita puede utilizarse aproximadamente para muestras suficientemente grandes mediante el TCL, pero la velocidad de convergencia depende de la distribución. La amplitud decrece como $n^{-1/2}$; reducir a la mitad el margen exige cuatro veces más observaciones independientes.

**Ejemplo 2.** Si $n=25$, $\bar X=9.82$ y $\sigma=0.10$ m/s², el error estándar es 0.02 m/s² y el intervalo del 95 % es $9.82\pm1.959964(0.02)=[9.7808,9.8592]$ m/s². El valor 9.81 es compatible con los datos según este procedimiento, pero no queda demostrado que sea exactamente el verdadero. Para un margen máximo de 0.01 con la misma desviación, $n\ge(1.959964\cdot0.10/0.01)^2=384.15$, de modo que se requieren 385 observaciones independientes.

## 4. Student, chi-cuadrado y geometría de una muestra normal

Ahora $\sigma$ es desconocida. Sea $S^2=\sum_i(X_i-\bar X)^2/(n-1)$, con $n\ge2$. Para demostrar las distribuciones muestrales, define $Z_i=(X_i-\mu)/\sigma$. El vector $Z$ es normal estándar de dimensión $n$. Elige una matriz ortogonal $Q$ cuya primera fila sea $\mathbf1^T/\sqrt n$. Por invariancia de la densidad $\exp(-\|z\|^2/2)/(2\pi)^{n/2}$ bajo rotaciones, las coordenadas de $W=QZ$ son normales estándar independientes. La primera es $W_1=\sqrt n(\bar X-\mu)/\sigma$. Las restantes corresponden a la proyección sobre el complemento ortogonal de $\mathbf1$, de dimensión $n-1$. Por Pitágoras,

$$V=\frac{(n-1)S^2}{\sigma^2}=\sum_{j=2}^n W_j^2\sim\chi^2_{n-1},\qquad W_1\perp V.$$

La distribución Student se define como el cociente $T=W_1/\sqrt{V/(n-1)}$. En consecuencia $T=(\bar X-\mu)/(S/\sqrt n)\sim t_{n-1}$. La independencia entre media y varianza es una propiedad especial de muestras normales; no se deduce simplemente de que ambas cantidades tengan correlación cero. La Student tiene colas más pesadas porque el denominador también fluctúa. Al aumentar los grados de libertad, $V/(n-1)\to1$ en probabilidad y Slutsky implica $T\Rightarrow N(0,1)$.

Invirtiendo el pivote resulta $\bar X\pm t_{n-1,1-\alpha/2}S/\sqrt n$. Para la varianza, si $q_l=\chi^2_{n-1,\alpha/2}$ y $q_u=\chi^2_{n-1,1-\alpha/2}$, el pivote positivo satisface $q_l\le(n-1)S^2/\sigma^2\le q_u$. Al invertir las desigualdades se invierte el orden de los cuantiles:

$$C_{\sigma^2}=\left[\frac{(n-1)S^2}{q_u},\frac{(n-1)S^2}{q_l}\right].$$

Para la desviación estándar toma raíz de los dos extremos. El intervalo no es simétrico; el procedimiento chi-cuadrado es particularmente sensible a desviaciones de la normalidad. No lo uses automáticamente para distribuciones con colas pesadas.

**Ejemplo 3.** Para $n=10$, $\bar X=20.4$ °C y $S=0.6$ °C, $t_{9,.975}=2.262157$. El margen es 0.4292 °C y el intervalo es $[19.9708,20.8292]$. El intervalo de varianza tiene extremos $3.24/19.0228$ y $3.24/2.7004$, aproximadamente $[0.1703,1.1998]$ °C². Usar 1.96 con $S$ produciría una cobertura menor del 95 % para esta muestra pequeña.

![Comparación de densidades Student y normal y cobertura](figuras/02-student.png)

*Figura 2. Laboratorio A: las colas de Student compensan la incertidumbre de estimar la desviación estándar. Se compara cobertura exacta y aproximación normal con S.*

## 5. Proporciones: Wald, Wilson y exactitud discreta

Si $K\sim\mathrm{Bin}(n,p)$, el estimador $\hat p=K/n$ tiene varianza $p(1-p)/n$. El intervalo de Wald reemplaza $p$ por $\hat p$ en el error estándar: $\hat p\pm z\sqrt{\hat p(1-\hat p)/n}$. Cerca de 0 y 1 o con pocas observaciones puede tener cobertura muy mala, producir límites fuera de la región admisible o colapsar en un punto. Recortar los límites a $[0,1]$ no arregla su cobertura.

Wilson invierte la prueba score aproximada, que usa la varianza evaluada en el parámetro hipotético. La desigualdad $n(\hat p-p)^2\le z^2 p(1-p)$ es equivalente a $(n+z^2)p^2-(2n\hat p+z^2)p+n\hat p^2\le0$. Aplicando la fórmula cuadrática y simplificando,

$$C_W=\frac{\hat p+z^2/(2n)\;\pm\;z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}}{1+z^2/n}.$$

El intervalo Clopper–Pearson invierte colas binomiales exactas. Sus límites son cuantiles Beta: para $0<k<n$, $L=B^{-1}_{k,n-k+1}(\alpha/2)$ y $U=B^{-1}_{k+1,n-k}(1-\alpha/2)$. Si $k=0$, $L=0$; si $k=n$, $U=1$. El origen de estas expresiones es la identidad entre la cola binomial $P_p(K\ge k)$ y la CDF Beta de parámetros $k,n-k+1$; puede probarse diferenciando la suma binomial en $p$, donde los términos intermedios se cancelan, y usando el valor cero en $p=0$. Cada cola tiene probabilidad de no cobertura a lo sumo $\alpha/2$; la unión tiene probabilidad a lo sumo $\alpha$. La discreción explica el carácter conservador. Wilson es aproximado y puede quedar por debajo del nivel nominal.

**Ejemplo 4.** En 20 pulsos de prueba no se detecta ninguna falsa alarma. Wald entrega $[0,0]$. Wilson da $[0,0.1611]$ y Clopper–Pearson bilateral $[0,1-0.025^{1/20}]=[0,0.1684]$. No observar falsos positivos no demuestra que la tasa sea cero. Si se fija previamente un límite unilateral del 95 %, se obtiene $U=1-0.05^{1/20}=0.1391$.

![Cobertura binomial exacta](figuras/03-proporciones.png)

*Figura 3. Laboratorio B: la cobertura se calcula sumando masas binomiales, no mediante aproximaciones de Monte Carlo. Las oscilaciones surgen de la discreción.*

## 6. Predicción frente a estimación; propagación física

Un intervalo para $\mu$ no es un intervalo para una nueva observación. Si $X_{nuevo}$ es independiente de la muestra normal, $X_{nuevo}-\bar X\sim N(0,\sigma^2(1+1/n))$ y es independiente de $S^2$ por la independencia normal demostrada antes y la independencia de la nueva lectura. Dividiendo por $S\sqrt{1+1/n}$ resulta un pivote Student de $n-1$ grados de libertad. El intervalo predictivo exacto es $\bar X\pm t_{n-1,1-\alpha/2}S\sqrt{1+1/n}$. Su dispersión no desaparece aunque se conozca casi perfectamente la media. No confundirlo con un intervalo de tolerancia para cubrir una fracción de la población.

**Ejemplo 5.** Con los datos del ejemplo 3, el margen predictivo es $2.262157\cdot0.6\sqrt{1.1}=1.4236$ °C, mucho mayor que 0.4292. Si la cantidad física de interés es $g=4\pi^2\ell/T^2$ y la longitud es conocida, un intervalo positivo para $T$ se transforma invirtiendo sus extremos debido a que $g(T)$ es decreciente. Si $\ell$ también es incierta, este procedimiento ya no es suficiente: se requiere un intervalo conjunto, propagación delta con covarianzas o una simulación de incertidumbre bien justificada.

## 7. Formulación de contrastes, errores y nivel

Una hipótesis estadística restringe el espacio de distribuciones. Separamos $H_0:\theta\in\Theta_0$ de $H_1:\theta\in\Theta_1$ disjuntos. Una hipótesis simple especifica una distribución completa; una compuesta admite varios parámetros (incluidos parámetros de molestia). Una prueba es una función $\phi(X)\in[0,1]$: para una prueba no aleatorizada vale 1 al rechazar y 0 en otro caso. Su función de potencia es $\pi(\theta)=E_\theta[\phi(X)]$. Usamos $\beta(\theta)=1-\pi(\theta)$ bajo la alternativa para la probabilidad de error tipo II; Casella y Berger usan $\beta$ para la función de potencia, por lo que hay que revisar la convención al leer.

El error tipo I es rechazar cuando $H_0$ es verdadera. El tamaño de una prueba es $\sup_{\theta\in\Theta_0}\pi(\theta)$; una prueba de nivel $\alpha$ tiene tamaño a lo sumo $\alpha$. El error tipo II es no rechazar cuando una alternativa concreta es verdadera. No rechazar no prueba la hipótesis nula. La potencia no es un único número sin especificar una alternativa, un tamaño muestral y un diseño. En un experimento confirmatorio se fija previamente $\alpha$ y la dirección de la alternativa; elegir la dirección después de observar el signo altera el nivel.

**Ejemplo 6.** Sea $K\sim\mathrm{Bin}(10,p)$, con $H_0:p\le0.5$ y $H_1:p>0.5$. Rechaza si $K\ge9$. La probabilidad de rechazo es creciente en $p$ (acopla cada ensayo mediante $1\{U_i\le p\}$ con uniformes comunes), por lo que el tamaño ocurre en $p=.5$: $(10+1)/1024=0.010742$. Si $p=.8$, la potencia es $10(.8)^9(.2)+(.8)^{10}=0.37581$. Es una prueba conservadora y poco potente para esa alternativa. Incluir $K=8$ elevaría el tamaño a $56/1024=0.05469$, superior a 5 %. Una prueba aleatorizada en $K=8$ puede alcanzar exactamente el nivel, aunque en práctica suele preferirse la regla determinista.

## 8. Valor p y dualidad entre contrastes e intervalos

El valor p es, para una familia anidada de regiones de rechazo, el menor nivel al que el dato observado sería rechazado. En una prueba unilateral superior de estadístico $T$, puede construirse como $p(X)=\sup_{\theta\in\Theta_0}P_\theta(T\ge T(X))$. En el caso simple continuo, la transformación integral de probabilidad da $P_{H_0}(p\le u)=u$ para $0\le u\le1$. En casos discretos o compuestos, un valor p válido es superuniforme: la probabilidad es a lo sumo $u$. No es la probabilidad de que $H_0$ sea verdadera ni la probabilidad de que el resultado sea casual. Tampoco mide por sí mismo el tamaño del efecto.

Para $H_0:\mu=\mu_0$ normal con desviación conocida, el estadístico $Z_0=(\bar X-\mu_0)/(\sigma/\sqrt n)$ permite una prueba bilateral de nivel $\alpha$ si $|Z_0|>z_{1-\alpha/2}$; $p=2\Phi(-|Z_0|)$. Invertir la aceptación para cada $\mu_0$ produce exactamente el intervalo Z anterior. En general define $C(X)=\{\theta_0:X\notin R(\theta_0)\}$. Entonces $P_\theta(\theta\in C(X))=1-P_\theta(X\in R(\theta))\ge1-\alpha$. Esta es la demostración de la dualidad; no significa que dos procedimientos arbitrarios con el mismo nivel deban coincidir.

**Ejemplo 7.** Un sensor mide media 10.12, con desviación conocida 0.20 y 25 lecturas independientes. Respecto a $\mu_0=10$, $Z_0=3$ y $p=0.00270$. El intervalo del 95 % es $[10.0416,10.1984]$. Se rechaza igualdad, pero si la tolerancia técnica es 0.25, la diferencia podría ser pequeña en términos prácticos. La pregunta de equivalencia se formula aparte.

## 9. Pruebas Z, t y de varianza

La prueba t de una muestra sustituye $\sigma$ por $S$ y usa $t_{n-1}$. Es exacta bajo normalidad i.i.d. y se aproxima a la prueba Z con datos regulares numerosos. Para $H_1:\mu>\mu_0$ usa la cola superior, para $H_1:\mu<\mu_0$ la inferior, para la alternativa bilateral utiliza ambas colas. La prueba de varianza utiliza $V_0=(n-1)S^2/\sigma_0^2$ y la distribución chi-cuadrado; como esta no es simétrica, una regla bilateral de colas iguales rechaza fuera de $[q_l,q_u]$. El valor p de colas iguales es $\min(1,2\min(F(V_0),1-F(V_0)))$. Las pruebas de proporciones pueden emplear el binomial exacto; una aproximación normal necesita números esperados de éxitos y fracasos suficientemente grandes.

**Ejemplo 8.** Para $n=10$, $\bar X=20.4$, $S=.6$ frente a $\mu_0=20$, $t=2.1082$, grados de libertad 9, $p\approx0.064$. Al 5 % no se rechaza. El intervalo del ejemplo 3 contiene 20. No podemos concluir igualdad; es posible que la muestra no tenga potencia suficiente. Para contrastar $\sigma_0=.3$, $V_0=36$ con 9 grados de libertad: la cola superior es muy pequeña y se rechaza el modelo de dispersión nominal con una prueba bilateral.

## 10. Dos muestras independientes y diseño pareado

Si las muestras normales son independientes y las varianzas poblacionales conocidas, la diferencia de medias tiene varianza $\sigma_1^2/n_1+\sigma_2^2/n_2$. Cuando las varianzas son desconocidas no es necesario suponerlas iguales. Welch emplea $SE=\sqrt{a+b}$ con $a=S_1^2/n_1$, $b=S_2^2/n_2$ y grados de libertad aproximados

$$\nu=\frac{(a+b)^2}{a^2/(n_1-1)+b^2/(n_2-1)}.$$

Se obtiene igualando los dos primeros momentos de la suma de estimadores escalados chi-cuadrado con los de una chi-cuadrado escalada: $E[\hat V]=v_1+v_2$ y $\operatorname{Var}(\hat V)=2v_1^2/(n_1-1)+2v_2^2/(n_2-1)$. Para una variable $c\chi^2_\nu$, la razón de varianza a media cuadrática es $2/\nu$. Sustituir los $v_i$ desconocidos por $a,b$ produce la fórmula. El estadístico no tiene en general distribución t exacta; la aproximación suele ser útil. Si hay varianza común normal y muestras independientes, el estimador agrupado $S_p^2=((n_1-1)S_1^2+(n_2-1)S_2^2)/(n_1+n_2-2)$ produce una t exacta con $n_1+n_2-2$ grados de libertad. No conviene escoger el método según un test de varianza preliminar sin considerar sus efectos sobre el nivel.

En un diseño pareado las mediciones $X_i,Y_i$ corresponden a la misma unidad. Define $D_i=Y_i-X_i$; $\operatorname{Var}(D)=\sigma_Y^2+\sigma_X^2-2\operatorname{Cov}(X,Y)$. La prueba t se realiza sobre las diferencias, suponiendo pares independientes y diferencias aproximadamente normales. El número de unidades es el número de pares, no el número de lecturas individuales. Un emparejamiento positivo puede reducir enormemente la incertidumbre de una diferencia; tratar esas mediciones como independientes desperdicia información.

**Ejemplo 9.** Dos sensores independientes con $n_1=12,n_2=18$, medias 5.4 y 5.0 y desviaciones .4 y .8: diferencia .4, $SE=\sqrt{.16/12+.64/18}=.2211$, $\nu\approx26.4$, $t\approx1.81$. El intervalo de Welch es aproximadamente $[-.054,.854]$. Para un diseño diferente de 12 pares con media de diferencias .4 y desviación de diferencias .25, el error estándar es .0722, $t=5.543$, el intervalo de Student es $[.241,.559]$. Las conclusiones se refieren a diseños diferentes, no a dos formas intercambiables de analizar un mismo conjunto.

![Diseño independiente y pareado](figuras/04-pareado.png)

*Figura 4. Laboratorio C: el efecto común a cada unidad desaparece al restar mediciones pareadas; se compara el error estándar correcto con el que ignora el emparejamiento.*

## 11. Lema de Neyman–Pearson y razón de verosimilitudes

Sean $H_0:f=f_0$ y $H_1:f=f_1$ simples, con densidades respecto a una medida común. La prueba $\phi^*$ rechaza donde $f_1>c f_0$, no rechaza donde $f_1<c f_0$ y puede aleatorizar en la igualdad, eligiendo $c$ para obtener tamaño $\alpha$. Para cualquier otra prueba $\phi$ de nivel $\alpha$, $(\phi^*-\phi)(f_1-cf_0)\ge0$ punto a punto. Integrando, $E_1\phi^*-E_1\phi\ge c(E_0\phi^*-E_0\phi)\ge0$. Así $\phi^*$ tiene máxima potencia frente a esa alternativa simple. La demostración no garantiza una prueba uniformemente más potente para toda alternativa compuesta; puede existir si una misma región es óptima para todas las alternativas, como en ciertas familias de razón monótona.

Para hipótesis compuestas, la razón de verosimilitudes generalizada es $\Lambda(x)=\sup_{\Theta_0}L(\theta;x)/\sup_{\Theta}L(\theta;x)$, entre 0 y 1. Valores pequeños indican que la restricción empeora el ajuste. Bajo condiciones regulares y muestras grandes, $-2\log\Lambda\Rightarrow\chi^2_d$ (teorema de Wilks, enunciado sin prueba), donde $d$ es la diferencia de dimensiones. No es una distribución exacta universal: parámetros en frontera, no identificabilidad y muestras pequeñas pueden invalidarla. Para una media normal con $\sigma$ conocida, expandir la suma de cuadrados alrededor de $\bar x$ da exactamente $-2\log\Lambda=n(\bar x-\mu_0)^2/\sigma^2=Z_0^2$, por lo que la distribución chi-cuadrado de un grado de libertad es exacta en ese caso.

**Ejemplo 10.** Para una sola lectura normal de varianza unitaria, $H_0:\mu=0$, $H_1:\mu=1$, la razón $f_1/f_0=\exp(x-1/2)$ crece en $x$. Al 5 % se rechaza si $x>1.64485$. La potencia en 1 es $1-\Phi(.64485)\approx.2595$. Una prueba bilateral de igual tamaño dedica parte del error a la cola inferior y pierde potencia para esta alternativa específica.

## 12. Potencia y tamaño muestral

Para una prueba Z bilateral con $\mu=\mu_0+\delta$, la distribución de $Z_0$ es $N(d,1)$ con $d=\sqrt n\delta/\sigma$. Si $c=z_{1-\alpha/2}$, la potencia exacta es

$$\pi(\delta)=\Phi(-c-d)+1-\Phi(c-d).$$

Para una prueba unilateral superior $\pi(\delta)=1-\Phi(z_{1-\alpha}-d)$. Imponiendo $\pi\ge1-\beta$ a una diferencia positiva preestablecida, se obtiene $\sqrt n\delta/\sigma\ge z_{1-\alpha}+z_{1-\beta}$ y por tanto $n\ge[\sigma(z_{1-\alpha}+z_{1-\beta})/\delta]^2$. Para la bilateral, sustituir $z_{1-\alpha}$ por $z_{1-\alpha/2}$ proporciona una planificación conservadora (garantiza la potencia por la cola favorable); la potencia exacta incluye ambas. Para t con varianza desconocida se utiliza t no central y búsqueda numérica. En diseños de dos grupos balanceados, el error estándar es $\sigma\sqrt{2/n}$ donde $n$ es el tamaño *por grupo*. Deben incluirse pérdidas, variabilidad entre unidades, costos y un margen por incertidumbre en la desviación estimada.

**Ejemplo 11.** Detectar una diferencia de 0.2 °C con $\sigma=.5$ °C, nivel bilateral .05 y potencia .8: $n\ge[(1.96+.8416)\cdot.5/.2]^2=49.06$, luego 50 lecturas independientes si la desviación es conocida y se usa una muestra. Para dos grupos de igual tamaño y desviación común conocida hacen falta al menos 99 por grupo con la fórmula conservadora. Si las lecturas están correlacionadas, estas cifras no se aplican directamente.

![Curvas de potencia y errores](figuras/05-potencia.png)

*Figura 5. Laboratorio D: potencia bilateral exacta para diferentes tamaños y densidades del estadístico bajo hipótesis nula y alternativa.*

## 13. Magnitud del efecto, equivalencia y relevancia física

El tamaño del efecto debe informarse en unidades del fenómeno y, si aporta valor, en unidades estandarizadas: por ejemplo $d=(\bar X_1-\bar X_2)/S_p$ para dos grupos, bajo una escala común interpretable. No hay umbrales universales de importancia física para $d$. Un sensor puede tener un sesgo de solo 0.01 °C y, con 100 000 mediciones independientes, producir un valor p minúsculo. Una estimación de gran magnitud con intervalo muy ancho puede no ser significativa pero seguir siendo científicamente importante. Los intervalos permiten valorar ambos aspectos.

Para probar equivalencia con margen preespecificado $\Delta>0$, planteamos $H_0:\delta\le-\Delta\;\text{o}\;\delta\ge\Delta$ frente a $H_1:-\Delta<\delta<\Delta$. El método TOST realiza dos pruebas unilaterales de nivel $\alpha$ y exige rechazar ambas. Bajo cualquier punto de la nula al menos una hipótesis componente es verdadera, de modo que la probabilidad de rechazar ambas no supera $\alpha$. Con pivotes simétricos, equivale a que el intervalo bilateral de nivel $1-2\alpha$ quede estrictamente dentro de los márgenes. El margen debe establecerse por razones físicas y de medición antes de observar datos.

**Ejemplo 12.** Para una diferencia estimada .03 y error estándar .04 (normal conocida), el intervalo bilateral del 90 % es $[-.0358,.0958]$. Con margen .10, TOST al 5 % declara equivalencia; con margen .05 no. El valor p bilateral para igualdad es .4533. No rechazar igualdad y demostrar equivalencia son afirmaciones distintas, con hipótesis distintas.

## 14. Múltiples contrastes y análisis exploratorio

Si se prueban $m$ hipótesis nulas verdaderas independientes al nivel $\alpha$, la probabilidad de al menos un falso rechazo (FWER) es $1-(1-\alpha)^m$. Con 20 pruebas al 5 %, vale aproximadamente .6415. Aun sin independencia, la desigualdad de la unión da $P(\bigcup_j R_j)\le\sum_j P(R_j)$. Bonferroni utiliza $\alpha/m$ por prueba y controla FWER para cualquier dependencia. Holm ordena valores p y compara sucesivamente $p_{(i)}$ con $\alpha/(m-i+1)$, deteniéndose ante el primer no rechazo. Para ver su control, si se rechaza alguna nula verdadera, se rechaza la primera verdadera en ese orden: en ese paso quedan al menos $m_0$ nulas verdaderas, así que su p es a lo sumo $\alpha/m_0$. La unión sobre las verdaderas da probabilidad a lo sumo $\alpha$.

La tasa de falsos descubrimientos (FDR) es $E[V/\max(R,1)]$, con $V$ falsos rechazos y $R$ rechazos totales. Benjamini–Hochberg controla FDR bajo independencia y ciertas dependencias positivas; no es equivalente a controlar FWER. Se enuncia aquí sin demostración. Para análisis exploratorios de muchas bandas espectrales puede ser útil, pero debe declararse qué familia de pruebas se considera y validar los hallazgos en datos independientes. No repetir pruebas cada vez que llegan datos hasta conseguir significación sin un diseño secuencial que controle error.

**Ejemplo 13.** Para p-valores ordenados .003,.012,.021,.2,.7, Holm al .05 compara .003 con .01, .012 con .0125, .021 con .01667; rechaza las dos primeras y se detiene. Bonferroni rechaza solo la primera. No se interpreta cada p ajustado como una probabilidad posterior de falsedad.

![Probabilidad de falso positivo familiar](figuras/06-multiples.png)

*Figura 6. Laboratorio E: comparación de probabilidades de al menos un falso rechazo y métodos de ajuste.*

## 15. Dependencia, pseudorreplicación y unidad experimental

Las pruebas anteriores suponen muestras independientes, o una estructura de dependencia explicitada. Considera $Y_{ij}=\mu+B_i+\epsilon_{ij}$, donde $i=1,\ldots,G$ representa plantas o adquisiciones independientes, $j=1,\ldots,m$ ventanas por unidad, $B_i$ es un efecto compartido centrado de varianza $\tau^2$ y $\epsilon_{ij}$ es ruido independiente centrado de varianza $\sigma^2$. Suponemos independencia entre todas las unidades y entre efectos y residuos. La media global puede escribirse $\bar Y=\mu+G^{-1}\sum_i B_i+(Gm)^{-1}\sum_{ij}\epsilon_{ij}$. Por independencia,

$$\operatorname{Var}(\bar Y)=\frac{\tau^2}{G}+\frac{\sigma^2}{Gm}.$$

La correlación intraclase es $\rho=\tau^2/(\tau^2+\sigma^2)$. Dividir la varianza correcta por la varianza ingenua $(\tau^2+\sigma^2)/(Gm)$ da $1+(m-1)\rho$, el efecto de diseño. El tamaño efectivo para la media es $Gm/[1+(m-1)\rho]$. El número efectivo no reemplaza automáticamente los grados de libertad de una prueba: con grupos balanceados e independientes, analizar las $G$ medias de grupo normales permite una prueba t con $G-1$ grados de libertad. En diseños complejos se necesitan modelos jerárquicos, errores estándar agrupados o métodos de remuestreo por unidad con sus supuestos. Si una intervención se aplica por planta, la planta es la unidad de asignación y no cada ventana acústica. Si varias plantas comparten bandeja o cámara y el tratamiento se asigna por bandeja, puede ser la bandeja la unidad relevante.

**Ejemplo 14.** Diez plantas, 20 ventanas por planta, $\tau^2=4$, $\sigma^2=1$. La varianza correcta de la media es .405 y la ingenua .025. El factor de error estándar es $\sqrt{16.2}=4.025$. El tamaño efectivo equivale a 12.35 observaciones independientes con varianza marginal 5. Analizar las 10 medias por planta, bajo el modelo normal, da inferencia exacta; usar 199 grados de libertad no la da. Una comparación de dos condiciones de riego debe asignarse o emparejarse a nivel de las unidades reales, evitando que ventanas de una misma unidad aparezcan en entrenamiento y prueba.

![Pseudorreplicación y cobertura](figuras/07-dependencia.png)

*Figura 7. Laboratorio F: falsas alarmas e intervalos con análisis ingenuo de ventanas frente a análisis de unidades independientes. Los datos son sintéticos, no evidencia de que plantas reales emitan señales detectables.*

## 16. Robustez, remuestreo y pruebas de permutación

Si la normalidad es dudosa, comprueba histogramas y gráficos Q–Q de la unidad de análisis y considera el modelo físico. Una prueba de normalidad no certifica normalidad cuando no rechaza. Los métodos t pueden ser razonablemente robustos a ciertas desviaciones con muestras suficientes, pero valores atípicos, asimetría fuerte o colas muy pesadas pueden alterar la inferencia. La elección de transformación (por ejemplo logaritmo de una energía positiva) cambia el parámetro: una diferencia de medias logarítmicas corresponde a una razón de medias geométricas, no a una diferencia aritmética.

Bootstrap no paramétrico: para datos i.i.d., remuestrea con reemplazo $n$ observaciones de la distribución empírica y calcula $\hat\theta^*$ en cada réplica. La desviación de las réplicas aproxima el error estándar y los cuantiles pueden formar un intervalo percentil. Este intervalo no es exacto en general, puede fallar con parámetros de frontera, muestras pequeñas, estadísticas no regulares o dependencia. Si las unidades independientes son plantas, remuestrea plantas completas, no ventanas. El número de réplicas controla error de Monte Carlo, no crea nuevas observaciones.

Una prueba de permutación de dos grupos permuta las etiquetas bajo intercambiabilidad bajo la nula (o según un diseño aleatorizado válido bajo una nula aguda de ausencia de efecto). Si todas las asignaciones son igualmente probables, el rango del estadístico observado entre ellas da un valor p exacto o conservador con empates. La permutación irrestricta no es una prueba exacta de igualdad de medias cuando las distribuciones difieren en varianza o forma. En Monte Carlo con $B$ permutaciones aleatorias, incluir la observación mediante $(1+r)/(B+1)$ evita el valor cero y da una prueba válida bajo intercambiabilidad y el esquema de muestreo correspondiente.

**Ejemplo 15.** Para 4 unidades por grupo, existen $\binom84=70$ asignaciones. Si solo 2 asignaciones producen una diferencia absoluta al menos tan grande como la observada, el valor p bilateral exacto es $2/70=.02857$. No se deben permutar 80 ventanas como si fueran unidades si la asignación se hizo a 8 plantas.

![Remuestreo de diferencias entre unidades](figuras/08-remuestreo.png)

*Figura 8. Laboratorio F: distribución exacta por permutación de etiquetas de unidades independientes y diferencia observada.*

## 17. Conexión con Machine Learning

Los conjuntos de entrenamiento y validación se utilizan para seleccionar parámetros e hiperparámetros; las métricas finales deben evaluarse en datos independientes. Un intervalo para la pérdida media en test puede obtenerse mediante TCL o bootstrap si las pérdidas son i.i.d. y tienen los momentos necesarios, condicionando al modelo ya entrenado. No captura necesariamente la variación debida al entrenamiento con otra muestra. Para comparar dos modelos sobre las mismas observaciones de prueba, usa diferencias pareadas de pérdidas; no trates sus métricas como independientes. Si las observaciones provienen de las mismas unidades, agrupa antes de estimar el error. Para múltiples modelos seleccionados por su rendimiento en test, la selección altera la interpretación de los intervalos y p-valores; reserva test externo y registra el protocolo.

**Ejemplo 16.** Las diferencias de error cuadrático de dos modelos sobre 100 ejemplos independientes tienen media .04 y desviación .20. El intervalo t del 95 % es aproximadamente $[.0003,.0797]$. Si las 100 observaciones fueran diez ventanas de cada una de diez unidades, esta inferencia podría ser engañosa. Además, una mejora media .04 debe compararse con costos, incertidumbre experimental y tolerancias; no basta con que el intervalo excluya cero.

## 18. Diagnóstico y elección del procedimiento

| Pregunta | Método inicial | Condición principal |
|---|---|---|
| Media de una población | Z o t | Z exacta si normal y sigma conocida; t exacta si normal i.i.d. |
| Dispersión de un sensor | Chi-cuadrado | Normalidad i.i.d. |
| Tasa de alarma binaria | Binomial exacto, Wilson | Ensayos independientes con probabilidad común |
| Diferencia de medias | Welch | Grupos independientes; aproximación normal/t |
| Cambio antes-después | t pareada | Pares independientes, diferencias normales para exactitud |
| Equivalencia técnica | TOST | Margen preestablecido y modelo válido |
| Muchas características | Holm / Bonferroni | Valores p marginales válidos |
| Ventanas correlacionadas | Medias por unidad, modelo agrupado | Estructura de asignación y dependencia correcta |

Antes de calcular, especifica hipótesis, estimando, unidad experimental, efectos relevantes, nivel, dirección y política de valores faltantes. Después informa tamaños de muestra por unidad, estimación en unidades físicas, intervalo, estadístico, grados de libertad, valor p, supuestos y limitaciones. Un resultado de simulación verifica el comportamiento bajo un modelo, no demuestra que ese modelo describa un experimento real. En particular no uses los números de esta clase como evidencia de una tesis.

## 19. Laboratorios y proyecto integrador

Abre [Laboratorio](laboratorio.ipynb). Seis bloques: A, cobertura normal y Student; B, cobertura discreta; C, comparación de mediciones independientes y pareadas; D, potencia y equivalencia; E, contrastes múltiples; F, dependencia y permutación. Todas las figuras de esta teoría proceden de las celdas ejecutadas. Usa semillas fijas al reproducir y cambia después las semillas para estudiar variabilidad. Las afirmaciones numéricas tienen tolerancias Monte Carlo, no igualdad exacta. Para el proyecto, simula dos condiciones físicas con 12 unidades por grupo, 20 registros por unidad, un efecto verdadero conocido y dos fuentes de ruido. Compara t ingenua con Welch sobre medias por unidad, construye intervalos, estima potencia variando el número de unidades y documenta cuándo no son aplicables las hipótesis. Especifica un efecto mínimo de interés en unidades físicas y discute diseño alternativo. No atribuyas parámetros simulados a plantas reales. Entrega código, resultados, gráficas y una página de interpretación.

## 20. Formulario y errores frecuentes

- $SE(\bar X)=\sigma/\sqrt n$ con independencia; usa la matriz de covarianza completa cuando hay dependencia.
- Intervalo t: $\bar X\pm t_{n-1,1-\alpha/2}S/\sqrt n$.
- Nivel: supremo de probabilidad de falso rechazo bajo la nula; potencia: probabilidad de rechazo bajo una alternativa concreta.
- Wilson invierte score; Clopper–Pearson invierte colas binomiales. Wald falla en fronteras.
- Welch no exige varianzas iguales; pareado trabaja con diferencias, no con grupos artificialmente independientes.
- TOST exige que ambos contrastes unilaterales rechacen; no confundir con no significación.
- Una p pequeña no garantiza relevancia; una p grande no demuestra igualdad. Un intervalo estrecho no corrige un sesgo de calibración.
- No confundir nivel de confianza con probabilidad posterior ni error estándar con desviación individual. No confundir potencia con porcentaje de acierto de un clasificador.

## 21. Cierre, glosario y evaluación

Cobertura (*coverage*), cantidad pivotal (*pivot*), región de rechazo (*rejection region*), potencia (*power*), error estándar (*standard error*), tamaño del efecto (*effect size*), contraste pareado (*paired test*), equivalencia (*equivalence*), unidad experimental (*experimental unit*), pseudorreplicación (*pseudoreplication*), control de error familiar (*family-wise error rate*).

Resuelve [Ejercicios](ejercicios.ipynb) y después revisa [Soluciones](soluciones.ipynb). Completa la [Evaluación](evaluacion.md) sobre 20 puntos, registra tu calificación real en el progreso y vuelve a las demostraciones si no puedes justificar los supuestos. Las referencias y lecturas se detallan en [Referencias](referencias.md). La próxima clase desarrolla inferencia bayesiana: posteriores, intervalos de credibilidad y predicción posterior, aclarando su diferencia con los intervalos de confianza de esta clase.
