# Clase 15 — Distribuciones multivariadas, esperanza y covarianza

**IRBIS ML · Módulo I · Unidad 5 · Edición universitaria ilustrada**

## 0. Ruta de aprendizaje

Tiempo sugerido: 12–14 horas (5 de teoría y demostraciones, 4 de laboratorio, 3 de ejercicios y evaluación, 1–2 de proyecto). Prerrequisitos: clases 05–08 (espacios, proyecciones, autovalores y Cholesky), 09 (Jacobianos), 13–14 (probabilidad, masa, densidad y momentos). Al terminar podrás construir una ley conjunta, marginalizar, condicionar, obtener momentos y covarianzas, interpretar una elipse de incertidumbre y fusionar mediciones correlacionadas. Podrás detectar cuándo una hipótesis de independencia no se justifica y cuándo un modelo gaussiano ofrece una aproximación útil.

Lee Deisenroth, Faisal y Ong, §§6.2–6.5, especialmente §§6.4–6.5; Casella y Berger, cap. 4, §§4.1–4.6; Ahn, cap. 5. Las demostraciones y ejemplos que siguen son reconstrucciones y ampliaciones didácticas, no transcripciones. Los experimentos son sintéticos. Trabaja primero la teoría, después el [laboratorio](laboratorio.ipynb), los [ejercicios](ejercicios.ipynb) y finalmente la [evaluación](evaluacion.md). Consulta las [soluciones](soluciones.ipynb) solo después de intentar resolverlos.

## 1. ¿Por qué estudiar varias variables juntas?

Hasta ahora modelábamos una magnitud, por ejemplo el número de pulsos por segundo de un detector. En un experimento real observamos simultáneamente amplitud, frecuencia, temperatura, humedad y energía. Cada variable puede tener una distribución bien conocida por separado, pero eso no especifica cómo varían juntas. Dos sensores pueden medir exactamente la misma temperatura, compartir un error de calibración o responder a un ruido ambiental común. En ML, una fila de la matriz de datos suele contener varias características de una sola observación. No es correcto identificar el número de filas con el número de observaciones independientes si provienen de la misma planta o de un mismo intervalo experimental.

Sea $(\Omega,\mathcal F,P)$ un espacio de probabilidad. Un vector aleatorio $X=(X_1,\ldots,X_d)^T$ es una aplicación medible de $\Omega$ a $\mathbb R^d$. Para cada conjunto boreliano $B$, su distribución asigna $P_X(B)=P(X\in B)$. Usaremos mayúsculas para variables aleatorias y minúsculas para sus realizaciones; $X$ es columna, mientras que la matriz de observaciones del laboratorio tendrá una fila por realización. El espacio de estados no es necesariamente todo $\mathbb R^d$: puede estar restringido por conservación de masa, positividad, geometría o la construcción del sensor. En casos singulares, una ley puede concentrarse en una recta y no tener densidad respecto al área del plano.

**Ejemplo 1.** Una partícula tiene posición medida $X$ y velocidad medida $V$. Aunque se conozcan sus marginales normales, dos ensambles con covarianzas opuestas producen distintas distribuciones de $X+\Delta t V$. En un ensamble las partículas se alejan del origen; en el otro se acercan, en promedio condicional. La correlación posición–velocidad contiene información dinámica ausente de cada histograma por separado. Recordaremos este ejemplo en el estudio de propagación de incertidumbre.

## 2. Distribuciones conjuntas discretas

Para dos variables discretas definimos $p_{XY}(x,y)=P(X=x,Y=y)$. Sus propiedades son no negatividad y $\sum_x\sum_y p_{XY}(x,y)=1$. Toda probabilidad de un evento se obtiene sumando las celdas pertinentes. La función de distribución conjunta $F_{XY}(x,y)=P(X\le x,Y\le y)$ permite recuperar las probabilidades rectangulares por inclusión–exclusión:

$$P(a<X\le b,c<Y\le d)=F(b,d)-F(a,d)-F(b,c)+F(a,c).$$

La demostración es directa: el rectángulo inferior izquierdo hasta $(b,d)$ contiene el rectángulo de interés, dos franjas que debemos sustraer y una intersección sustraída dos veces que debemos reincorporar. Esta propiedad es válida también para distribuciones continuas y mixtas.

**Ejemplo 2.** Dos detectores entregan bits de alarma. Considera la siguiente distribución exacta, no una tabla observada:

| X \\ Y | 0 | 1 | Marginal X |
|---|---:|---:|---:|
| 0 | 0.60 | 0.10 | 0.70 |
| 1 | 0.05 | 0.25 | 0.30 |
| Marginal Y | 0.65 | 0.35 | 1 |

La probabilidad de alguna alarma es $1-0.60=0.40$; la de dos alarmas es 0.25; la de una sola es $0.10+0.05=0.15$. Si se conoce $X=1$, la probabilidad de $Y=1$ será $0.25/0.30=5/6$. No es igual a la marginal 0.35. Esta discrepancia no identifica por sí misma un mecanismo causal: ambos detectores pueden reaccionar a una fuente común.

![Tabla conjunta, marginales y condicionamiento de los dos detectores](figuras/01-tabla-conjunta.png)

*Figura 15.1. Las marginales se obtienen sumando filas o columnas. El gráfico derecho compara la probabilidad condicional con la marginal; datos del ejemplo 2.*

## 3. Densidades conjuntas continuas y soporte

Si la distribución es absolutamente continua con respecto al área, hay una densidad $f_{XY}\ge0$ con integral total 1. Para una región $D\subset\mathbb R^2$,

$$P((X,Y)\in D)=\iint_D f_{XY}(x,y)\,dx\,dy.$$

Una densidad no es una probabilidad; sus unidades son las inversas del producto de las unidades de las variables. Una densidad mayor que uno es posible si el soporte es suficientemente pequeño. La CDF conjunta se obtiene integrando hasta $(x,y)$; en puntos de suavidad, su derivada mixta devuelve la densidad. Primero dibuja el soporte: el límite superior de la integral interna puede depender de la otra variable. No asumas que las integrales son independientes solo porque se pueden escribir en orden iterado.

**Ejemplo 3.** Sea $f(x,y)=c$ para $0<y<x<1$ y cero fuera. La normalización exige $1=c\int_0^1\int_0^x dy\,dx=c/2$, así que $c=2$. Se pide $P(Y<1/2)$. Separa en $x<1/2$ (todo el intervalo de $y$ sirve) y $x>1/2$ (solo hasta $1/2$). Así,

$$P(Y<1/2)=2\int_0^{1/2}x\,dx+2\int_{1/2}^1(1/2)\,dx=3/4.$$

Este modelo es uniforme sobre un triángulo, no sobre el cuadrado. Representa, por ejemplo, dos tiempos ordenados y normalizados por la duración de la adquisición. La restricción $Y<X$ induce dependencia geométrica aun cuando la densidad sea constante.

![Soporte triangular y densidades marginales](figuras/02-soporte.png)

*Figura 15.2. Simulación uniforme sobre el triángulo mediante el máximo y mínimo de dos uniformes independientes, con marginales analíticas.*

## 4. Marginalización y condicionamiento

Marginalizar significa integrar o sumar las variables que no observamos o que no son relevantes para una pregunta concreta:

$$f_X(x)=\int f_{XY}(x,y)dy,\qquad f_Y(y)=\int f_{XY}(x,y)dx.$$

La ley condicional es $f_{Y|X}(y|x)=f_{XY}(x,y)/f_X(x)$ para $f_X(x)>0$. En el caso discreto se reemplazan densidades por masas y las integrales por sumas. En un modelo continuo el evento $X=x$ normalmente tiene probabilidad cero; la expresión de densidades es una versión de la distribución condicional, no una división por $P(X=x)$. Se define casi en todas partes y se interpreta como el límite de información en intervalos estrechos cuando las condiciones de regularidad lo permiten. Al integrar la condicional respecto a $y$ obtenemos uno. Invirtiendo el producto obtenemos la versión de Bayes en densidades, siempre que el denominador sea positivo.

**Ejemplo 4.** En el triángulo anterior, $f_X(x)=2x$ para $0<x<1$, $f_Y(y)=2(1-y)$ para $0<y<1$. Si se observa $X=x$, entonces $f_{Y|X}(y|x)=1/x$ para $0<y<x$. Por tanto $E[Y|X=x]=x/2$ y $\operatorname{Var}(Y|X=x)=x^2/12$. Para $x=0.8$, la media condicional es 0.4 y la desviación estándar $0.8/\sqrt{12}\approx0.231$. Sin observar $X$, la media de $Y$ es $\int_0^1 2y(1-y)dy=1/3$. No confundas la marginal con una sección de la densidad conjunta: la primera integra y la segunda fija un valor y renormaliza.

## 5. Independencia, independencia condicional y soporte

$X$ e $Y$ son independientes cuando $P(X\in A,Y\in B)=P(X\in A)P(Y\in B)$ para todos los conjuntos medibles. Si existen densidades, equivale a la factorización $f_{XY}(x,y)=f_X(x)f_Y(y)$ casi en todas partes. Con independencia, conocer $X$ no cambia la distribución de $Y$. Para más de dos variables se requiere factorización de la ley conjunta completa; independencia por pares no basta (Clase 13). La independencia condicional dada una tercera variable $Z$ se expresa $f_{XY|Z}=f_{X|Z}f_{Y|Z}$ casi en todas partes. Marginalizar una causa compartida puede destruir esta factorización.

**Ejemplo 5.** Sean $Z,\epsilon_1,\epsilon_2$ mutuamente independientes, de media cero, con varianzas 4, 1 y 1. Dos sensores dan $X=Z+\epsilon_1$, $Y=Z+\epsilon_2$. Dados $Z=z$ los sensores son independientes; marginalmente no: si ambos se mueven con el ambiente $Z$, sus respuestas comparten fluctuaciones. La covarianza será $4$, con varianzas individuales $5$ y correlación $0.8$. En un experimento acústico, $Z$ podría representar una perturbación ambiental no registrada. Las mediciones repetidas de la misma planta pueden requerir un modelo jerárquico, no simplemente multiplicar probabilidades marginales. Este ejemplo es un modelo didáctico, no un resultado experimental de plantas reales.

## 6. Esperanza de funciones y momentos conjuntos

La esperanza de una función integrable $g$ puede calcularse sin encontrar la distribución de $g(X,Y)$:

$$E[g(X,Y)]=\iint g(x,y) f_{XY}(x,y)dxdy.$$

En el caso discreto usamos una suma doble. Esta regla resulta de integrar respecto de la distribución inducida; puede probarse primero para indicadores, extenderse por linealidad a funciones simples y por convergencia monótona a funciones no negativas. Para funciones con signo se exige integrabilidad. La linealidad de la integral implica $E[aX+bY+c]=aE[X]+bE[Y]+c$ incluso si las variables son dependientes. En cambio $E[XY]=E[X]E[Y]$ requiere condiciones adicionales (independencia es suficiente si son integrables). Los momentos conjuntos $E[X^pY^q]$ describen dependencia más allá de los momentos marginales.

**Ejemplo 6.** Para los detectores binarios de la figura 15.1, $E[X]=0.30$, $E[Y]=0.35$ y $E[XY]=0.25$. Como $X^2=X$ y $Y^2=Y$, las varianzas son $0.30(0.70)=0.21$ y $0.35(0.65)=0.2275$. La covarianza vale $0.25-0.105=0.145$; la correlación es $0.145/\sqrt{0.21\cdot0.2275}\approx0.66339$. La covarianza positiva significa que el producto de las desviaciones respecto a las medias tiende a ser positivo, no que todas las parejas de desviaciones tengan el mismo signo.

## 7. Covarianza y correlación: demostraciones

Para variables de segundo momento finito,

$$\operatorname{Cov}(X,Y)=E[(X-\mu_X)(Y-\mu_Y)]=E[XY]-\mu_X\mu_Y.$$

La segunda igualdad resulta de expandir el producto y aplicar linealidad. Por el mismo razonamiento Cov es simétrica y bilineal: $\operatorname{Cov}(aX+bY,Z)=a\operatorname{Cov}(X,Z)+b\operatorname{Cov}(Y,Z)$. En particular,

$$\operatorname{Var}(aX+bY)=a^2\sigma_X^2+b^2\sigma_Y^2+2ab\operatorname{Cov}(X,Y).$$

La correlación de Pearson $\rho=\operatorname{Cov}(X,Y)/(\sigma_X\sigma_Y)$ existe cuando ambas desviaciones son positivas. Para demostrar $|\rho|\le1$, considera la esperanza de un cuadrado: $E[(U-tV)^2]\ge0$ para $U=X-\mu_X$ y $V=Y-\mu_Y$. La cuadrática $E[U^2]-2tE[UV]+t^2E[V^2]$ tiene mínimo en $t=E[UV]/E[V^2]$. Sustituyendo, $E[UV]^2\le E[U^2]E[V^2]$. Es la desigualdad de Cauchy–Schwarz en el espacio $L^2$ (variables de segundo momento finito, identificadas cuando coinciden casi seguramente). Hay igualdad si y solo si $U=tV$ casi seguramente, para varianzas no nulas. Así, $|\rho|=1$ corresponde a dependencia lineal afín perfecta. La covarianza tiene unidades producto; la correlación es adimensional. Cambiar el signo de una escala invierte el signo de la correlación, y sumar constantes no la cambia.

## 8. Correlación cero no significa independencia

Si $X,Y$ independientes y de segundo momento finito, entonces $E[XY]=E[X]E[Y]$ y Cov es cero. El recíproco no se cumple. La covarianza mide una clase específica de asociación lineal; no detecta toda forma de relación no lineal. Tampoco una correlación alta prueba causalidad. Las variables pueden responder ambas a un tercero, o el procedimiento de selección de datos puede inducir relaciones inexistentes en la población original.

**Ejemplo 7.** Sea $X\sim U(-1,1)$, $Y=X^2$. Entonces $E[X]=0$, $E[Y]=1/3$, $E[XY]=E[X^3]=0$ por simetría, y Cov = 0. Sin embargo, $Y$ queda completamente determinado por $X$. Además, $E[Y^2]=1/5$ y $\operatorname{Var}(Y)=1/5-1/9=4/45$. Para verificar dependencia usando eventos, considera $A=\{|X|<1/2\}$ y $B=\{Y<1/4\}$. Son el mismo evento de probabilidad 1/2. Por tanto $P(A\cap B)=1/2\ne P(A)P(B)=1/4$. Esta distribución conjunta está concentrada en una parábola, no admite una densidad bidimensional ordinaria. El ejemplo se relaciona con una energía proporcional al cuadrado de una velocidad: ausencia de correlación lineal no elimina la ley física.

![Comparación entre dependencia lineal, independencia y dependencia cuadrática](figuras/03-correlacion.png)

*Figura 15.3. Una nube sin tendencia lineal puede ser independiente o estar determinada por una relación no lineal. Las correlaciones del gráfico son estimaciones de muestra, no igualdades exactas.*

## 9. Esperanza condicional y predicción de error cuadrático mínimo

Sea $m(X)=E[Y|X]$, con $Y$ de segundo momento finito. En el caso con densidades, $m(x)=\int y f_{Y|X}(y|x)dy$. En general la esperanza condicional se caracteriza como variable medible respecto de la información de $X$ tal que $E[1_A m(X)]=E[1_A Y]$ para todos los eventos $A$ determinados por $X$. En particular $E[Y-m(X)|X]=0$ y $E[(Y-m(X))h(X)]=0$ para funciones de segundo momento finito.

**Teorema (predictor óptimo bajo pérdida cuadrática).** Para cualquier predictor $h(X)$ cuadrado-integrable,

$$E[(Y-h(X))^2]=E[(Y-m(X))^2]+E[(m(X)-h(X))^2].$$

**Demostración.** Escribe $Y-h=(Y-m)+(m-h)$. Al elevar al cuadrado el término cruzado es $2E[(Y-m)(m-h)]$. Condicionando en $X$, el segundo factor queda fijo y la esperanza condicional del primero es cero; por tanto el término cruzado desaparece. El último sumando es no negativo y se anula cuando $h=m$ casi seguramente. Así $m$ es el predictor óptimo, único salvo conjuntos de probabilidad cero. Es exactamente la estructura de una proyección ortogonal de la Clase 06, ahora en un espacio de funciones aleatorias. La pérdida irreducible depende de la información disponible, no de la potencia del modelo. Si agregamos una medición informativa, la esperanza condicional puede cambiar y el riesgo óptimo no puede aumentar.

**Ejemplo 8.** En el triángulo $Y|X=x\sim U(0,x)$. La mejor predicción de $Y$ observando $X$ es $X/2$. El MSE óptimo vale $E[X^2/12]=(1/2)/12=1/24$, porque $E[X^2]=\int_0^1 2x^3dx=1/2$. Sin observar $X$, la mejor constante es $E[Y]=1/3$ con MSE $\operatorname{Var}(Y)=1/18$. La disminución es $1/18-1/24=1/72$. Esta ganancia cuantifica el valor de observar $X$ según una pérdida concreta.

## 10. Leyes de esperanza y varianza total

Supón que existen las esperanzas pertinentes. La ley de esperanza total afirma $E[Y]=E[E[Y|X]]$. Con densidades, sustituye la condicional y marginal: $\int(\int y f_{Y|X}(y|x)dy)f_X(x)dx=\iint y f_{XY}(x,y)dydx=E[Y]$. Para la varianza total, escribe $Y-E[Y]=(Y-m(X))+(m(X)-E[Y])$. La propiedad de ortogonalidad demostrada antes anula el término cruzado. En consecuencia,

$$\operatorname{Var}(Y)=E[\operatorname{Var}(Y|X)]+\operatorname{Var}(E[Y|X]).$$

El primer término es la dispersión promedio dentro de los grupos, el segundo la dispersión entre las medias de los grupos. Para vectores se obtiene de manera análoga la ley de covarianza total:

$$\Sigma_Y=E[\operatorname{Cov}(Y|X)]+\operatorname{Cov}(E[Y|X]).$$

La demostración aplica la misma descomposición vectorial y la expectativa del producto exterior; los términos cruzados se anulan condicionando. La covarianza total de dos sensores escalar también se descompone como $E[\operatorname{Cov}(Y,W|X)]+\operatorname{Cov}(E[Y|X],E[W|X])$.

**Ejemplo 9.** Un detector de conteos tiene tasa aleatoria $\Lambda=1$ o 5 con probabilidad 1/2. Dada la tasa, $N|\Lambda\sim\operatorname{Poisson}(\Lambda)$. La esperanza total es $E[N]=3$. Como la varianza condicional es $\Lambda$, su media es 3; la varianza de la tasa es $[(1-3)^2+(5-3)^2]/2=4$. Entonces $\operatorname{Var}(N)=7$, no 3. Esta sobredispersión no se resuelve simplemente aumentando la muestra: revela que el modelo homogéneo podría ser insuficiente. En el laboratorio se compara también la covarianza de dos conteos condicionalmente independientes que comparten $\Lambda$, igual a 4.

![Mezcla de tasas y descomposición de varianza](figuras/04-varianza-total.png)

*Figura 15.4. Una causa común genera sobredispersión y covarianza marginal positiva; las dos nubes de puntos se desplazan con la tasa.*

## 11. Vector de medias y matriz de covarianza

Para $X\in\mathbb R^d$, $\mu=E[X]$ y

$$\Sigma=E[(X-\mu)(X-\mu)^T]=E[XX^T]-\mu\mu^T.$$

Sus entradas son $\Sigma_{ij}=\operatorname{Cov}(X_i,X_j)$. La diagonal contiene varianzas, y la matriz es simétrica porque cada producto exterior es simétrico. Para todo $v\in\mathbb R^d$,

$$v^T\Sigma v=E[(v^T(X-\mu))^2]=\operatorname{Var}(v^TX)\ge0.$$

Por tanto $\Sigma$ es semidefinida positiva (PSD). Si existe una relación lineal determinista $v^T X=c$ casi seguramente con $v\ne0$, entonces la varianza en esa dirección es cero y la matriz es singular. Recíprocamente, por la identidad anterior, todo vector no nulo en su núcleo determina una combinación de varianza cero, es decir, constante casi seguramente. La matriz es definida positiva (SPD) si y solo si ninguna combinación lineal no trivial es constante. Esta propiedad nos permite detectar características redundantes, por ejemplo cuando una columna es exactamente la suma de otras dos. Una correlación de pares menor que uno no garantiza una matriz completa invertible: puede existir una dependencia lineal entre tres o más variables.

La matriz de correlación $R=D^{-1}\Sigma D^{-1}$, con $D=\operatorname{diag}(\sigma_i)$ positiva, posee diagonal unitaria y también es PSD. No cualquier tabla simétrica con diagonal 1 y entradas entre -1 y 1 es una matriz de correlación válida: sus autovalores deben ser no negativos.

**Ejemplo 10.** Considera $X=(U,V,U+V)^T$, con $U,V$ centradas, independientes y de varianza 1. Entonces

$$\Sigma=\begin{pmatrix}1&0&1\\0&1&1\\1&1&2\end{pmatrix}.$$

El vector $(1,1,-1)^T$ pertenece al núcleo; los autovalores son 0, 1 y 3. Aunque las correlaciones individuales no son ±1, el tercer canal no aporta una nueva dimensión lineal. Para PCA o una inversión de covarianza será necesario tratar el rango, no forzar una inversa inexistente.

## 12. Covarianza de muestra y corrección de Bessel

Para $n$ observaciones $x_i\in\mathbb R^d$, define $\bar x=\frac1n\sum_i x_i$ y $Z$ como matriz de filas $(x_i-\bar x)^T$. La covarianza descriptiva es $Z^TZ/n$. Si las observaciones son i.i.d. con segundo momento finito, el estimador insesgado de la covarianza poblacional es $S=Z^TZ/(n-1)$, $n>1$.

**Demostración.** Escribe $x_i-\bar x=(x_i-\mu)-(\bar x-\mu)$. Sumando productos exteriores se obtiene

$$\sum_i(x_i-\bar x)(x_i-\bar x)^T=\sum_i(x_i-\mu)(x_i-\mu)^T-n(\bar x-\mu)(\bar x-\mu)^T.$$

Por independencia, $\operatorname{Cov}(\bar X)=\Sigma/n$. Tomando esperanza, el primer sumando es $n\Sigma$ y el segundo $\Sigma$. Dividir por $n-1$ da $E[S]=\Sigma$. Si la muestra es dependiente, el segundo término se modifica; dividir por $n-1$ no corrige automáticamente correlaciones temporales. La covarianza de muestra tiene rango máximo $\min(d,n-1)$, pues las filas centradas suman cero. En alta dimensión con pocas muestras se necesita regularización o reducción dimensional para estimar una inversa.

En NumPy, con filas como observaciones, utiliza `np.cov(X, rowvar=False, ddof=1)` o `Z.T @ Z / (len(X)-1)`. La orientación por defecto de `np.cov` puede dar una matriz de tamaño equivocado si no se indica `rowvar=False`. No calcules la covarianza de entrenamiento mezclando observaciones de validación o prueba; ajustar escalas y componentes principales con el conjunto completo causa fuga de datos.

## 13. Transformaciones afines y propagación exacta

Sea $Y=AX+b$, donde $A\in\mathbb R^{m\times d}$ y $b\in\mathbb R^m$ son deterministas. Por linealidad, $\mu_Y=A\mu_X+b$. Restando su media, $Y-\mu_Y=A(X-\mu_X)$. El producto exterior es $A(X-\mu_X)(X-\mu_X)^T A^T$. Al tomar esperanza,

$$\Sigma_Y=A\Sigma_XA^T,\qquad \operatorname{Cov}(X,Y)=\Sigma_X A^T.$$

Estas identidades son exactas para cualquier distribución con segundo momento finito, no solo gaussianas. Para una transformación no lineal $g$, la aproximación de Taylor $g(X)\approx g(\mu)+J(X-\mu)$ conduce a $\Sigma_{g(X)}\approx J\Sigma_XJ^T$, pero puede fallar con ruido grande o curvatura elevada (Clase 09). Si la transformación depende de parámetros aleatorios, debe incorporarse su incertidumbre en el vector de entradas o emplearse un modelo condicional.

**Ejemplo 11.** Una posición y velocidad iniciales tienen $\Sigma=\left(\begin{smallmatrix}0.04&-0.015\\-0.015&0.01\end{smallmatrix}\right)$ en unidades SI. En movimiento libre, $x(t)=x_0+t v_0$. Su varianza es $0.04-0.03t+0.01t^2$ en $\mathrm{m^2}$ (con $t$ en segundos). Derivando respecto a $t$ resulta $-0.03+0.02t=0$ en $t=1.5\,\mathrm s$. Allí la varianza mínima es $0.0175\,\mathrm{m^2}$, y la desviación $0.13229\,\mathrm m$. El término cruzado tiene interpretación física: posiciones mayores se asocian a velocidades menores; el ensamble se enfoca temporalmente. Con independencia supuesta erróneamente, la predicción sería $0.0625\,\mathrm{m^2}$, más de tres veces superior. No es un efecto de mejorar el sensor sino de la dinámica y la correlación inicial.

![Evolución temporal de la incertidumbre de posición](figuras/05-propagacion.png)

*Figura 15.5. Evolución exacta de la desviación estándar y nube del ensamble antes y después de la propagación lineal. La curva sin covarianza no representa el ensamble simulado.*

## 14. Transformación de densidades multivariadas

Si $Y=g(X)$ es biyectiva y diferenciable con inversa diferenciable sobre los soportes correspondientes, el cambio de variables da

$$f_Y(y)=f_X(g^{-1}(y))\left|\det J_{g^{-1}}(y)\right|.$$

La demostración consiste en escribir $P(Y\in B)=P(X\in g^{-1}(B))$ y aplicar el cambio de variables a la integral. El determinante representa la escala local de volumen, como vimos en las clases de álgebra lineal. En una transformación afín cuadrada invertible, el factor es $1/|\det A|$. Si la transformación es no inyectiva, deben sumarse contribuciones de ramas inversas donde sea válido; una transformación rectangular no admite esta fórmula directamente y puede producir una distribución singular.

**Ejemplo 12.** Dos componentes de velocidad independientes gaussianas $V_x,V_y\sim\mathcal N(0,s^2)$ tienen densidad $f(v_x,v_y)=\frac1{2\pi s^2}\exp[-(v_x^2+v_y^2)/(2s^2)]$. En polares $v_x=r\cos\theta$, $v_y=r\sin\theta$ con $r>0$ y $0\le\theta<2\pi$, el Jacobiano tiene determinante $r$. Por tanto $f_{R,\Theta}(r,\theta)=r e^{-r^2/(2s^2)}/(2\pi s^2)$. La marginal de $R$ es $r e^{-r^2/(2s^2)}/s^2$ (Rayleigh), y el ángulo es uniforme e independiente del radio. Para $E=mR^2/2$, la densidad es exponencial de tasa $1/(ms^2)$; la media es $ms^2$. Si $s^2=k_BT/m$ para una distribución clásica de Maxwell en dos dimensiones, se obtiene $E[E]=k_BT$. En tres dimensiones sería $3k_BT/2$. El factor radial de volumen es indispensable: usar solo la exponencial gaussiana como densidad del radio omite la multiplicidad de direcciones.

## 15. Distribución gaussiana multivariada y demostración de normalización

Una definición que incluye casos degenerados: $X=\mu+LZ$, con $Z\sim\mathcal N(0,I_r)$ de componentes independientes y $LL^T=\Sigma$. Para $\Sigma$ definida positiva de dimensión $d$, se puede escoger $L$ cuadrada invertible (Cholesky). La densidad de $Z$ es producto de $d$ normales estándar y su integral vale 1. Aplicando el cambio de variables de la sección anterior, $z=L^{-1}(x-\mu)$ y $|\det L|=\sqrt{\det\Sigma}$. Además $z^Tz=(x-\mu)^T\Sigma^{-1}(x-\mu)$. Así obtenemos

$$f_X(x)=\frac{\exp[-\frac12(x-\mu)^T\Sigma^{-1}(x-\mu)]}{(2\pi)^{d/2}\sqrt{\det\Sigma}}.$$

La normalización queda demostrada, no requiere integrar directamente una exponencial con términos cruzados. Como $E[Z]=0$, Cov$(Z)=I$, las identidades afines prueban $E[X]=\mu$, Cov$(X)=\Sigma$. Una definición equivalente de gaussianidad conjunta es que toda combinación lineal $a^TX$ tenga distribución normal (posiblemente degenerada). En particular una transformación afín de un vector gaussiano sigue siendo gaussiana, y cada subvector obtenido seleccionando coordenadas tiene la media y submatriz de covarianza correspondientes. Una covarianza singular no permite usar la densidad escrita arriba, aunque sí puede representar una ley normal degenerada.

**Ejemplo 13.** Para $\mu=(0,0)^T$ y $\Sigma=\left(\begin{smallmatrix}4&1.2\\1.2&1\end{smallmatrix}\right)$, el determinante es 2.56, la correlación es $1.2/(2\cdot1)=0.6$. El valor de densidad en la media es $1/(2\pi\sqrt{2.56})\approx0.09947$. Observa que sus marginales son $\mathcal N(0,4)$ y $\mathcal N(0,1)$, independientemente del valor de covarianza admisible. Si la correlación cambia, se modifica la forma conjunta, pero no los dos histogramas marginales. En el laboratorio usaremos Cholesky para generar una nube gaussiana sin invocar directamente el generador multivariado.

![Contornos gaussianos para correlaciones negativas, nulas y positivas](figuras/06-gaussianas.png)

*Figura 15.6. Las marginales son las mismas en los tres casos; las elipses cambian de orientación y excentricidad. Los contornos representan el 95 % de probabilidad conjunta bajo normalidad.*

## 16. Geometría de la covarianza y distancia de Mahalanobis

Diagonaliza $\Sigma=Q\Lambda Q^T$ con $Q^TQ=I$. Las curvas de densidad constante satisfacen

$$D_M^2=(x-\mu)^T\Sigma^{-1}(x-\mu)=\sum_i \frac{[q_i^T(x-\mu)]^2}{\lambda_i}=c.$$

En dos dimensiones son elipses de semiejes $\sqrt{c\lambda_i}$ en direcciones $q_i$. Así las direcciones de mayor varianza corresponden a semiejes largos. El blanqueamiento $Z=\Lambda^{-1/2}Q^T(X-\mu)$ tiene covarianza identidad; también puede usarse Cholesky mediante resolución triangular. En una gaussiana SPD, $D_M^2=Z^TZ\sim\chi^2_d$, suma de $d$ cuadrados normales estándar independientes. Por ello se usa $c=F^{-1}_{\chi^2_d}(p)$ para una región de probabilidad $p$. Para $d=2$ la CDF es $1-e^{-c/2}$ (chi-cuadrado de dos grados de libertad es exponencial de tasa 1/2), y el nivel 95 % corresponde a $c=-2\log(0.05)=5.99146$. El contorno $c=1$ encierra solo $1-e^{-1/2}\approx39.35\%$, no el 68 % univariado. No confundas estas regiones de probabilidad de una observación con intervalos de confianza de un parámetro estimado (Clase 18).

**Ejemplo 14.** Si $\Sigma=\left(\begin{smallmatrix}1&0.8\\0.8&1\end{smallmatrix}\right)$, los autovalores son 1.8 y 0.2, con ejes $(1,1)/\sqrt2$ y $(1,-1)/\sqrt2$. Para $p=0.95$, los semiejes miden $\sqrt{5.99146\cdot1.8}=3.283$ y $\sqrt{5.99146\cdot0.2}=1.095$. Los puntos $(2,2)$ y $(2,-2)$ tienen la misma distancia euclidiana $\sqrt8$, pero distancias cuadradas de Mahalanobis $8/1.8=4.444$ y $8/0.2=40$. El segundo contradice fuertemente el patrón de asociación esperado aunque sus coordenadas marginales no parezcan extremas. Es una herramienta para detectar anomalías multivariadas, siempre que se valide la ley usada para calibrar el umbral.

## 17. Condicionamiento de gaussianas: complemento de Schur

Particiona un vector conjuntamente gaussiano $(X,Y)$, con medias $(\mu_x,\mu_y)$ y covarianza por bloques $\Sigma_{xx},\Sigma_{xy},\Sigma_{yx},\Sigma_{yy}$. Si $\Sigma_{yy}$ es invertible, define $B=\Sigma_{xy}\Sigma_{yy}^{-1}$ y $R=X-\mu_x-B(Y-\mu_y)$. La covarianza cruzada $\operatorname{Cov}(R,Y)=\Sigma_{xy}-B\Sigma_{yy}=0$. Como $(R,Y)$ es una transformación afín de una gaussiana, es conjuntamente gaussiana. Una gaussiana con covarianza por bloques diagonal factoriza (la inversa y determinante también se separan; en el caso degenerado se puede justificar con funciones características). Luego $R$ e $Y$ son independientes. Aplicando las reglas afines al residuo,

$$E[X|Y=y]=\mu_x+B(y-\mu_y),$$

$$\Sigma_{x|y}=\Sigma_{xx}-\Sigma_{xy}\Sigma_{yy}^{-1}\Sigma_{yx}.$$

Esta matriz es el complemento de Schur. Es PSD por ser una covarianza; la reducción $\Sigma_{xy}\Sigma_{yy}^{-1}\Sigma_{yx}$ también es PSD. En el caso SPD, el complemento es SPD. En una gaussiana la covarianza condicional no depende del valor observado $y$, aunque su media sí. Para distribuciones generales esta propiedad no se cumple: el triángulo de la sección 4 tiene varianza condicional $x^2/12$.

**Ejemplo 15.** En la gaussiana del ejemplo 13, si $Y=1.5$, $X|Y=1.5\sim\mathcal N(1.8,2.56)$, pues $B=1.2/1=1.2$ y $4-1.44=2.56$. La desviación baja de 2 a 1.6. Si $Y$ fuese cero, la media condicional coincidiría con la marginal pero la varianza seguiría reducida. La reducción de incertidumbre procede de observar una variable informativa, no de cambiar artificialmente el ruido de los datos. Usa `np.linalg.solve` en vez de construir una inversa explícita.

![Densidad conjunta, marginal y densidad condicional normal](figuras/07-condicional.png)

*Figura 15.7. Una sección horizontal de la densidad conjunta se renormaliza para producir la condicional. Se compara con la marginal de X y se muestra la recta de esperanza condicional.*

## 18. Fusión de mediciones correlacionadas

Supón que $y_i=\theta+\epsilon_i$, donde el valor físico desconocido $\theta$ es fijo y el ruido tiene media cero y covarianza SPD $C$. Queremos un estimador lineal $\hat\theta=w^Ty$ insesgado: $E[\hat\theta]=\theta$ para todo $\theta$ exige $\mathbf1^Tw=1$. Su varianza es $w^TCw$. Con el método de Lagrange de la Clase 12, el gradiente de $\frac12 w^TCw-\nu(\mathbf1^Tw-1)$ da $Cw=\nu\mathbf1$. La restricción determina $\nu=(\mathbf1^TC^{-1}\mathbf1)^{-1}$. Por convexidad fuerte, el único minimizador es

$$w_* =\frac{C^{-1}\mathbf1}{\mathbf1^TC^{-1}\mathbf1},\qquad \operatorname{Var}(\hat\theta)=\frac1{\mathbf1^TC^{-1}\mathbf1}.$$

La misma expresión surge de minimizar $(y-\theta\mathbf1)^TC^{-1}(y-\theta\mathbf1)$; es el estimador de mínimos cuadrados generalizados. Si los errores son gaussianos con covarianza conocida, coincide con máxima verosimilitud (se estudiará en la Clase 17). No necesitamos normalidad para la optimalidad entre estimadores lineales insesgados. Pesos negativos son posibles y no son automáticamente un error; pueden cancelar parte de un ruido común. Requieren un modelo de covarianza bien calibrado. Si hay sesgos de sensor, el criterio de insesgadez deja de ser válido y primero hay que modelarlos.

**Ejemplo 16.** Sea $C=\left(\begin{smallmatrix}4&1.8\\1.8&1\end{smallmatrix}\right)$ en unidades cuadradas. El determinante es 0.76, positivo. Para $w=(a,1-a)$, la varianza es $4a^2+1.0(1-a)^2+3.6a(1-a)=1+1.6a+1.4a^2$. Su mínimo está en $a=-4/7$, $1-a=11/7$. Varianza óptima $1-0.64/1.4=0.542857$. Promediar ambos da varianza 2.15; los pesos de precisión ignorando covarianza son $(0.2,0.8)$, cuya varianza real es 1.376, no 0.8 como predeciría el modelo diagonal. El sensor más ruidoso puede contribuir negativamente para cancelar la componente compartida. En un sistema real estima $C$ con datos independientes de calibración y valida las predicciones de incertidumbre. Si el objetivo exige pesos no negativos, se trata de otro problema restringido y el mínimo puede estar en la frontera.

![Fusión de sensores correlacionados y varianzas observadas](figuras/08-fusion.png)

*Figura 15.8. La predicción de varianza bajo independencia puede ser demasiado optimista; la fusión óptima usa la covarianza completa.*

## 19. Modelos de mezcla, independencia y validez experimental

Una mezcla finita tiene densidad $p(x)=\sum_k\pi_k f_k(x)$, con $\pi_k\ge0$, $\sum_k\pi_k=1$. Puede generarse escogiendo primero una clase latente $Z$ y después una realización condicional a esa clase. La media es $\mu=\sum_k\pi_k\mu_k$. La ley de covarianza total produce $\Sigma=\sum_k\pi_k[\Sigma_k+(\mu_k-\mu)(\mu_k-\mu)^T]$. La primera parte representa variación interna, la segunda separación entre grupos. Una mezcla de gaussianas no es en general gaussiana: los contornos pueden ser multimodales y los momentos primero y segundo no describen completamente la distribución. Esta es la idea inicial de modelos de mezcla que estudiaremos después en aprendizaje no supervisado.

En una adquisición acústica con múltiples plantas, distingue nivel de planta, sesión, ventana y pulso. Una posible representación es $X_{ij}=\mu+U_i+\epsilon_{ij}$, donde $U_i$ es el efecto de la planta y $\epsilon_{ij}$ el ruido de ventana. Si las componentes son independientes y centradas, dos ventanas de la misma planta comparten covarianza $\operatorname{Var}(U_i)$; ventanas de plantas independientes no tienen esa componente. La ley de varianza total explica por qué el número de ventanas no reemplaza el número de plantas. En ML, divide entrenamiento y prueba por grupos (por ejemplo, plantas) cuando el objetivo es generalizar a nuevas plantas. No afirmes que el modelo sea gaussiano solo por conveniencia: estudia gráficos de dispersión, colas, asimetrías, estructura temporal y residuos. Si faltan momentos, la covarianza ni siquiera existe; no todo ruido se describe por una desviación estándar.

## 20. Conexión con PCA, regresión y aprendizaje probabilístico

La Clase 08 mostró que para una matriz centrada $Z=U\Sigma_sV^T$, la covarianza muestral es $Z^TZ/(n-1)=V\Sigma_s^2V^T/(n-1)$. PCA selecciona direcciones que maximizan $v^TSv$ sujeto a norma unitaria, o sea, la varianza de una proyección. Esto no garantiza que la dirección de mayor varianza sea la más predictiva de una etiqueta. Una señal débil puede contener la información relevante para clasificar un estado físico. Además, cuando las características tienen escalas físicas diferentes, estandarizar cambia la geometría: PCA sobre correlación y sobre covarianza responde preguntas distintas.

En regresión, $E[Y|X]$ es el predictor ideal bajo pérdida cuadrática, pero un modelo paramétrico puede aproximarlo solo dentro de una familia. La regresión lineal busca la mejor función afín, no necesariamente la esperanza condicional completa. Para gaussianas conjuntas, sí coinciden: el complemento de Schur ofrece el error condicional irreducible. El clasificador gaussiano modela distribuciones condicionales por clase; al aplicar Bayes aparecen términos de log-determinante y distancia de Mahalanobis. Si las clases comparten covarianza, los términos cuadráticos en el vector de características se cancelan en la diferencia de log-posteriores, dando una frontera afín; si no, aparece una frontera cuadrática. Este es un puente a LDA/QDA y la clasificación probabilística futura. En todos los casos, el modelo y sus hipótesis deben validarse sobre datos que no se hayan usado para ajustar parámetros.

## 21. Laboratorios y proyecto integrador

Las ocho figuras que acompañan esta teoría proceden de seis prácticas del [laboratorio](laboratorio.ipynb), con semillas fijas y controles numéricos. Las gráficas se incluyen como imágenes estáticas también en esta página para que se vean en GitHub Pages sin ejecutar Python. El paquete trae además un explorador HTML autónomo de una gaussiana bivariada: ábrelo en el navegador desde la carpeta extraída para variar correlación, desviaciones y valor condicionado. No se requiere JavaScript de terceros. La integración interactiva en el sitio depende del tema de Jupyter Book; las figuras estáticas no dependen de ella.

Proyecto sugerido: simula 20 sesiones de dos sensores de una magnitud constante, con un ruido común por sesión más ruido independiente de cada canal. Define una covarianza positiva, deduce las leyes condicionales, genera 100 ventanas por sesión, estima la covarianza con las sesiones de entrenamiento y reserva las últimas cinco para comprobar el MSE y la cobertura de un intervalo predictivo gaussiano. Compara el promedio simple, el promedio ponderado ignorando correlación y la fusión que utiliza la covarianza completa. Explica por qué las ventanas de la misma sesión no son independientes, qué parámetros se estiman y qué distribución se ha supuesto. Presenta tabla de resultados, figuras, unidades, semillas y limitaciones. No uses los datos reservados para elegir el mejor peso. La cobertura observada con pocas sesiones tiene incertidumbre; no interpretes un porcentaje aislado como prueba concluyente. Opcional: repite con ruido no gaussiano y compara la calibración de los intervalos. El proyecto evalúa razonamiento físico, no solo rendimiento computacional.

## 22. Formulario, glosario y errores frecuentes

| Concepto | Expresión o criterio |
|---|---|
| Marginal | $f_X(x)=\int f_{XY}(x,y)dy$ |
| Condicional | $f_{Y|X}=f_{XY}/f_X$ donde $f_X>0$ |
| Independencia | $f_{XY}=f_X f_Y$ casi en todas partes |
| Covarianza | $E[XY]-E[X]E[Y]$ |
| Correlación | Cov dividida por $\sigma_X\sigma_Y$ |
| Varianza total | $E[\operatorname{Var}(Y|X)]+\operatorname{Var}(E[Y|X])$ |
| Covarianza de muestra | $Z^TZ/(n-1)$ para estimación insesgada i.i.d. |
| Transformación afín | $\mu_Y=A\mu+b$, $\Sigma_Y=A\Sigma A^T$ |
| Distancia de Mahalanobis | $D_M^2=(x-\mu)^T\Sigma^{-1}(x-\mu)$ |
| Gaussiana condicional | $\mu_{x|y}=\mu_x+B(y-\mu_y)$, $\Sigma_{x|y}=\Sigma_{xx}-B\Sigma_{yx}$ |
| Fusión lineal insesgada | $w=C^{-1}\mathbf1/(\mathbf1^TC^{-1}\mathbf1)$ |

Glosario: joint distribution = distribución conjunta; marginalization = marginalización; conditional expectation = esperanza condicional; covariance = covarianza; correlation = correlación; whitening = blanqueamiento; positive semidefinite = semidefinida positiva; Schur complement = complemento de Schur; generalized least squares = mínimos cuadrados generalizados; latent variable = variable latente; multivariate normal = normal multivariada.

Errores frecuentes: interpretar densidades como probabilidades; integrar fuera del soporte; confundir correlación con independencia; tratar marginales normales como garantía de gaussianidad conjunta (por ejemplo, $Y=S X$ con $S$ un signo independiente simétrico y $X$ normal); asumir que toda matriz simétrica de correlaciones es PSD; usar inversas en lugar de resolver sistemas; interpretar una elipse de radio de Mahalanobis uno como región del 68 % en dos dimensiones; ignorar términos cruzados al propagar errores; estimar covarianza con datos de prueba; confundir un buen ajuste con evidencia causal. Como autoevaluación, explica cada error con un contraejemplo de la clase. Después intenta los diez ejercicios y la evaluación de 20 puntos. El material disponible no equivale a una clase aprobada.

La siguiente clase estudiará la ley de los grandes números y el teorema central del límite: por qué las medias muestrales se estabilizan y cuándo una aproximación normal se justifica. Consulta las [referencias](referencias.md) para profundizar.
