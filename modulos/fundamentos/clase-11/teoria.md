# Clase 11 · Optimización matemática y descenso del gradiente

**IRBIS ML | Módulo I | Unidad 4: Cálculo y optimización | Edición universitaria extendida**

## 0. Ruta de estudio

En la Clase 09 aprendimos a construir derivadas y en la Clase 10 a propagarlas por grafos computacionales. Falta responder la pregunta que convierte estos cálculos en aprendizaje: ¿cómo utilizamos las derivadas para seleccionar los parámetros de un modelo? La optimización no es una propiedad exclusiva de las redes neuronales. En física se minimizan energías, acciones en contextos específicos, errores experimentales y funcionales. El significado de un mínimo depende de qué cantidad se minimiza y de qué variables son admisibles.

Lecturas principales: Deisenroth, Faisal y Ong, *Mathematics for Machine Learning*, §7.1 (pp. 227–232), comienzo de §7.3 (pp. 236–238) y §7.4; Zhang et al., *Dive into Deep Learning*, §§12.2–12.6 (pp. 474–515 aproximadamente); Prince, *Understanding Deep Learning*, §§6.1–6.3 (pp. 77–88). Consultar [Referencias](referencias.md). Las demostraciones ampliadas, cálculos físicos, ejercicios y experimentos son desarrollos didácticos propios; no son transcripciones de los libros.

Duración sugerida: 12–14 horas, distribuidas en teoría (4 h), cálculo a mano (2 h), laboratorios (4 h), ejercicios y evaluación (2 h) y proyecto opcional (2 h). Prerrequisitos: álgebra lineal, autovalores, normas, Taylor, gradientes, Hessianos y regla de la cadena. Al terminar podrás reconocer problemas convexos, elegir un paso de aprendizaje, demostrar convergencia de GD en cuadráticas, implementar búsqueda lineal y Newton, derivar SGD y Momentum, identificar problemas de condicionamiento y distinguir optimización de generalización.

## 1. Del modelo físico al problema de optimización

Sea un modelo $f_\theta(x)$ con parámetros $\theta\in\mathbb R^d$. En un experimento registramos pares $(x_i,y_i)$ para $i=1,\ldots,N$. Una pérdida individual mide la discrepancia entre la predicción y la observación, y una función objetivo agrega pérdidas. Usaremos la convención de promedio:

$$F(\theta)=\frac1N\sum_{i=1}^N \ell(f_\theta(x_i),y_i).$$

Buscamos $\theta^*\in\arg\min_{\theta\in D} F(\theta)$. El símbolo argmin denota el conjunto de puntos que alcanzan el mínimo; min denota el valor de la función. No confundas el vector de parámetros con la pérdida. En esta clase el dominio será principalmente $D=\mathbb R^d$; las restricciones se estudian en la siguiente.

El problema físico no es necesariamente una regresión. Para un resorte con elongación $q$, energía potencial $U(q)=kq^2/2-fq$, la configuración de equilibrio es un punto estacionario de $U$. Para $k>0$ es un mínimo global. En cambio, ajustar $k$ a partir de pares de fuerza y elongación significa minimizar otra función, cuyos argumentos son parámetros físicos y no coordenadas. Se puede encontrar el mínimo de esa pérdida sin garantizar que la ley de Hooke represente todos los fenómenos observados. No todos los sistemas físicos minimizan la energía en su evolución temporal: un sistema conservativo ideal mantiene su energía, mientras que un sistema disipativo puede relajarse a un equilibrio.

**Ejemplo resuelto 1.** Un resorte de $k=20\,\mathrm{N/m}$ sometido a $f=4\,\mathrm N$ tiene $U(q)=10q^2-4q$ en joules. Derivando $U'=20q-4$, el punto estacionario es $q^*=0.2\,\mathrm m$. Como $U''=20>0$, es estable. Completando el cuadrado, $U=10(q-0.2)^2-0.4$; el mínimo vale $-0.4\,\mathrm J$ respecto a la referencia elegida. Este resultado no depende de la posición inicial; la trayectoria de un algoritmo sí depende de ella. Si el resorte está fuera de su régimen elástico, el modelo ya no es fiable aunque el cálculo sea exacto.

En ML diferenciamos tres errores. El error de optimización es $F(\theta_t)-\inf F$; el error de estimación refleja que solo tenemos una muestra finita; el error de aproximación aparece si la familia de modelos no contiene el fenómeno real. Reducir el primero no elimina automáticamente los demás. Un entrenamiento que converge perfectamente puede ajustar ruido, una hipótesis equivocada o parámetros no identificables.

## 2. Existencia, mínimos locales y estacionariedad

Un mínimo global satisface $F(x^*)\le F(x)$ para todo $x$ admisible. Un mínimo local satisface esa desigualdad en alguna bola alrededor de $x^*$. Es estricto si es menor que en los otros puntos de la bola. La existencia no se deduce de que la función sea diferenciable: $F(x)=e^{-x}$ tiene ínfimo cero, pero no lo alcanza en $\mathbb R$. La continuidad sobre un conjunto compacto no vacío garantiza que se alcance un mínimo (teorema de Weierstrass). En un dominio no compacto como $\mathbb R^d$, una función continua coerciva, es decir $F(x)\to+\infty$ al crecer $\|x\|$, también alcanza un mínimo: basta restringirse a una bola que contenga un subnivel no vacío y fuera de la cual la función sea mayor que un valor conocido.

**Condición necesaria de primer orden.** Supongamos que $x^*$ es un mínimo local interior y $F$ es diferenciable. Para cualquier dirección $v$, la función $g(t)=F(x^*+tv)$ tiene un mínimo local en $t=0$. Sus derivadas laterales coinciden y su derivada en cero es nula. Por la regla de la cadena $g'(0)=\nabla F(x^*)^Tv=0$. Como vale para todo $v$, en particular para $v=\nabla F(x^*)$, obtenemos $\|\nabla F(x^*)\|^2=0$.

La recíproca no es general. Con $F(x)=x^3$, $F'(0)=0$, pero cerca de cero hay valores de ambos signos. Con $F(x,y)=x^2-y^2$, el origen es estacionario y es un punto silla. Si $F$ es dos veces diferenciable, en un mínimo interior $v^THv\ge0$ para toda dirección por el criterio unidimensional de segunda derivada. Si $H(x^*)\succ0$ y $F$ es $C^2$, Taylor proporciona $F(x^*+h)-F(x^*)\ge c\|h\|^2$ para $h$ suficientemente pequeño y alguna $c>0$, por lo que el mínimo es local estricto. Un Hessiano semidefinido no decide por sí solo: $x^4$ y $-x^4$ tienen segunda derivada nula en cero y comportamientos opuestos.

**Ejemplo resuelto 2.** $F(x,y)=x^4-2x^2+y^2$. Las ecuaciones estacionarias son $4x(x^2-1)=0$ y $2y=0$. Los puntos son $(-1,0),(0,0),(1,0)$. El Hessiano es $\operatorname{diag}(12x^2-4,2)$. En $x=\pm1$ sus autovalores son $8,2$, en cero son $-4,2$. Los primeros son mínimos globales porque $F=(x^2-1)^2+y^2-1$; el origen es silla. Si el algoritmo comienza exactamente en el origen, no se mueve aunque no haya alcanzado un mínimo.

## 3. Convexidad: conjuntos y funciones

Un conjunto $D$ es convexo si $tx+(1-t)y\in D$ para cualesquiera $x,y\in D$ y $t\in[0,1]$. Una función $F:D\to\mathbb R$ es convexa si

$$F((1-t)x+ty)\le (1-t)F(x)+tF(y).$$

La gráfica queda por debajo de las cuerdas que unen pares de puntos. Convexidad estricta exige desigualdad estricta para $x\ne y$ y $0<t<1$. No exige que exista un mínimo, pero si existe, es único: dos minimizadores distintos darían en su punto medio un valor estrictamente menor.

**Demostración: mínimo local implica global.** Si un mínimo local $x^*$ no fuera global, existiría $y$ con $F(y)<F(x^*)$. Para $t>0$ arbitrariamente pequeño, $z=(1-t)x^*+ty$ es admisible, está arbitrariamente cerca de $x^*$ y satisface $F(z)\le (1-t)F(x^*)+tF(y)<F(x^*)$, contradicción. La convexidad del dominio importa; no basta mirar el signo de una derivada en una región desconectada.

Una suma de funciones convexas con coeficientes no negativos es convexa porque al aplicar la desigualdad a cada término y sumarlas se obtiene la misma desigualdad para la suma. La composición con un mapa afín también preserva convexidad: $A((1-t)x+ty)+b=(1-t)(Ax+b)+t(Ay+b)$. Esta observación explica por qué las pérdidas cuadráticas con modelos lineales suelen ser convexas y por qué no se hereda automáticamente esta propiedad al sustituir una red neuronal no lineal.

## 4. Criterio de primer y segundo orden

Para una función diferenciable en un conjunto convexo abierto, la condición de soporte

$$F(y)\ge F(x)+\nabla F(x)^T(y-x)$$

es equivalente a convexidad. Si $F$ es convexa, escribe $x+t(y-x)$ en la definición, resta $F(x)$, divide por $t>0$ y pasa al límite $t\downarrow0$ para obtener la desigualdad. En sentido inverso, toma $z=(1-t)x+ty$ y aplica la condición a los pares $(z,x)$ y $(z,y)$. Multiplica por $1-t$ y $t$ respectivamente y suma; los términos lineales se cancelan porque $(1-t)(x-z)+t(y-z)=0$. Queda exactamente la desigualdad de convexidad.

Si $F$ es $C^2$ sobre un dominio convexo abierto, es convexa si y solo si $H(x)\succeq0$ en todo el dominio. Para demostrarlo, restringe a cualquier segmento $g(t)=F(x+tv)$; $g''(t)=v^TH(x+tv)v$. Si $H\succeq0$, la derivada de $g$ es no decreciente, por lo que $g$ es convexa en cada segmento. En sentido inverso, convexidad de $g$ implica $g(t+h)+g(t-h)-2g(t)\ge0$. Dividiendo por $h^2$ y tomando el límite se obtiene $g''(t)\ge0$ para cada dirección. Si $\nabla F(x^*)=0$ y $F$ es convexa, el criterio de soporte demuestra directamente la optimalidad global.

**Ejemplo resuelto 3.** $F(x,y)=3x^2+2xy+2y^2-4x-2y$. El Hessiano $H=\begin{pmatrix}6&2\\2&4\end{pmatrix}$ tiene determinante $20$ y traza $10$. Sus autovalores son $5\pm\sqrt5>0$. Resolviendo $H(x,y)^T=(4,2)^T$ obtenemos $x=0.6,y=0.2$. Por la definición de Hessiano y el criterio demostrado, el mínimo global es único; su valor es $-(4\cdot0.6+2\cdot0.2)/2=-1.4$. No es necesario recurrir a una gráfica para demostrar optimalidad.

## 5. Convexidad fuerte y suavidad

Con $\mu>0$, una función diferenciable es $\mu$-fuertemente convexa (en norma euclidiana) si

$$F(y)\ge F(x)+\nabla F(x)^T(y-x)+\frac\mu2\|y-x\|^2.$$

Equivale a convexidad de $F(x)-\mu\|x\|^2/2$. Para funciones $C^2$, equivale a $H(x)\succeq\mu I$. Es una condición cuantitativa: no solo hay curvatura positiva, sino una cota inferior uniforme. $x^4$ es estrictamente convexa pero no fuertemente convexa en toda $\mathbb R$ porque $F''(0)=0$. Si el mínimo existe, tomando $x=x^*$ en la desigualdad obtenemos $F(y)-F(x^*)\ge\mu\|y-x^*\|^2/2$. Esto permite convertir una cota de error de objetivo en una cota de distancia a la solución.

Un gradiente $L$-Lipschitz satisface $\|\nabla F(y)-\nabla F(x)\|\le L\|y-x\|$. Para $C^2$ en dominio convexo, una cota uniforme $\|H(x)\|_2\le L$ es suficiente, por integrar el Hessiano a lo largo del segmento. Para una cuadrática convexa $F(x)=x^THx/2-b^Tx+c$, con $H=H^T\succ0$, podemos elegir $\mu=\lambda_{\min}(H)$ y $L=\lambda_{\max}(H)$. La relación $\kappa=L/\mu$ mide la anisotropía de la curvatura. Una función puede ser fuertemente convexa y no tener gradiente globalmente Lipschitz, como $x^4+x^2$; también puede tener gradiente Lipschitz sin ser convexa, como $\cos x$.

**Demostración del lema de descenso.** Por el teorema fundamental del cálculo,

$$F(x+s)-F(x)=\int_0^1 \nabla F(x+ts)^T s\,dt.$$

Sustraemos $\nabla F(x)^Ts$, aplicamos Cauchy–Schwarz y Lipschitz al integrando, y acotamos por $\int_0^1 Lt\|s\|^2dt=L\|s\|^2/2$. Por tanto,

$$F(x+s)\le F(x)+\nabla F(x)^Ts+\frac L2\|s\|^2.$$

No se utilizó convexidad; este resultado es válido para funciones no convexas con gradiente Lipschitz, siempre que el segmento esté en el dominio. Es una cota global del resto de la aproximación de primer orden, no una igualdad general. En optimización permite escoger pasos que garantizan descenso.

## 6. Descenso del gradiente: deducción y algoritmo

La Clase 09 demostró que el gradiente señala la dirección de máximo incremento local con norma euclidiana fija. Para minimizar, elegimos la dirección opuesta. El modelo local $m(s)=F(x)+g^Ts+\|s\|^2/(2\eta)$, con $g=\nabla F(x)$ y $\eta>0$, es cuadrático fuertemente convexo en $s$. Su gradiente es $g+s/\eta$; el minimizador es $s=-\eta g$. Esta interpretación introduce la regla

$$x_{t+1}=x_t-\eta_t\nabla F(x_t).$$

El tamaño $\eta_t$ se denomina tasa de aprendizaje o paso. El gradiente tiene unidades de objetivo dividido por las del parámetro: cuando los parámetros tienen unidades distintas, una actualización euclidiana directa depende de la elección de unidades. Se recomienda adimensionalizar o establecer escalas de referencia y documentarlas. Una tasa no es un porcentaje de error ni una constante universal. El algoritmo necesita inicialización, una regla de parada y comprobaciones de finitud.

Pseudocódigo: inicializa $x_0$; para cada iteración evalúa $g_t$; si su norma satisface la tolerancia de estacionariedad termina; elige un paso; actualiza $x$; registra pérdida, norma del gradiente, paso y costo. No detengas solo porque el objetivo cambió poco: una tasa diminuta puede producir ese efecto lejos de la solución. En un problema no convexo, una norma de gradiente pequeña tampoco garantiza que se trate de un mínimo global. Mantén un presupuesto máximo de evaluaciones.

**Ejemplo resuelto 4.** $F(x)=2(x-3)^2$, $F'=4(x-3)$, $x_0=0$, $\eta=0.1$. Entonces $g_0=-12$, $x_1=1.2$, $F(x_1)=6.48$; $g_1=-7.2$, $x_2=1.92$, $F(x_2)=2.3328$. El error se multiplica por $1-4\eta=0.6$. La expresión exacta es $x_t=3-3(0.6)^t$. Comprueba que si $\eta=0.25$, se llega al mínimo en un paso; si $\eta=0.4$, el error cambia de signo y disminuye; si $\eta=0.5$, oscila indefinidamente; si $\eta=0.6$, diverge salvo que empiece en el mínimo.

## 7. Garantía de descenso y estacionariedad

Sustituyendo $s=-\eta g$ en el lema de descenso,

$$F(x-\eta g)\le F(x)-\eta\left(1-\frac{L\eta}{2}\right)\|g\|^2.$$

Para $0<\eta<2/L$, el coeficiente es positivo y existe descenso estricto si $g\ne0$. Para $\eta=1/L$, se obtiene $F(x_{t+1})\le F(x_t)-\|g_t\|^2/(2L)$. Si $F$ está acotada inferiormente por $F_{\inf}$, sumando desde $t=0$ hasta $T-1$:

$$\sum_{t=0}^{T-1}\|g_t\|^2\le 2L(F(x_0)-F_{\inf}).$$

En consecuencia $\min_{0\le t<T}\|g_t\|^2\le 2L(F(x_0)-F_{\inf})/T$. Al dejar $T\to\infty$, la serie de términos no negativos está acotada, de modo que $\|g_t\|\to0$. Esto no demuestra que los iterados converjan a un mínimo global ni siquiera que el vector $x_t$ converja sin hipótesis adicionales. El tipo de resultado que se obtiene importa: en problemas no convexos la estacionariedad es una meta más modesta que la optimalidad.

## 8. Tasas de convergencia en problemas convexos

Si $F$ es convexa y $L$-suave y existe un minimizador $x^*$, el GD con paso $1/L$ satisface una cota de objetivo $O(1/T)$. En efecto, convexidad da $F(x_t)-F(x^*)\le g_t^T(x_t-x^*)$. Combinándola con el lema de descenso:

$$F(x_{t+1})-F(x^*)\le g_t^T(x_t-x^*)-\frac{\|g_t\|^2}{2L}.$$

Al expandir $\|x_{t+1}-x^*\|^2=\|x_t-x^*\|^2-2g_t^T(x_t-x^*)/L+\|g_t\|^2/L^2$, vemos que el lado derecho es $L/2$ por la diferencia de las dos distancias cuadráticas. Sumando y usando que el objetivo decrece,

$$F(x_T)-F(x^*)\le \frac{L\|x_0-x^*\|^2}{2T}.$$

Si además hay convexidad fuerte, su desigualdad con $y=x^*$ implica

$$F(x)-F(x^*)\le g^T(x-x^*)-\frac\mu2\|x-x^*\|^2\le \frac{\|g\|^2}{2\mu}.$$

La última cota se obtiene maximizando la cuadrática en $x-x^*$, o completando el cuadrado. Combinando con el lema para $\eta=1/L$ resulta $F(x_{t+1})-F^*\le(1-\mu/L)(F(x_t)-F^*)$. Iterando se obtiene una cota geométrica. Se denomina convergencia lineal por la reducción proporcional del error, no porque la curva del error sea una recta en ejes normales. En una gráfica semilogarítmica de error, una reducción geométrica aparece aproximadamente lineal.

## 9. Convergencia espectral exacta para cuadráticas

Sea $F(x)=x^THx/2-b^Tx+c$ con $H=H^T\succ0$. Entonces $x^*=H^{-1}b$ (en código se resuelve el sistema, no se forma la inversa). Restando $x^*$ de la iteración GD,

$$e_{t+1}=(I-\eta H)e_t,\qquad e_t=x_t-x^*.$$

Con el teorema espectral de la Clase 07, $H=Q\Lambda Q^T$ y $Q^TQ=I$. En las coordenadas $z_t=Q^Te_t$, cada componente evoluciona de forma independiente: $z_{i,t}=(1-\eta\lambda_i)^t z_{i,0}$. Hay convergencia desde cualquier inicialización si y solo si $|1-\eta\lambda_i|<1$ para todo $i$, equivalente a $0<\eta<2/L$. Si alguna componente inicial es cero, un modo inestable podría no excitarse; la garantía desde cualquier inicio no depende de esa coincidencia.

La norma del operador de iteración es $\rho(\eta)=\max_i |1-\eta\lambda_i|$. Como la función del autovalor es convexa y el espectro está entre $\mu$ y $L$, su máximo está en un extremo. Para minimizar la peor contracción igualamos los dos extremos con signo opuesto: $1-\eta\mu=\eta L-1$. De aquí

$$\eta_* =\frac{2}{L+\mu},\qquad \rho_* =\frac{L-\mu}{L+\mu}=\frac{\kappa-1}{\kappa+1}.$$

La pérdida relativa al óptimo es $\tfrac12 e_t^TH e_t=\tfrac12\sum_i\lambda_i z_{i,t}^2$, así que decrece a lo sumo por el factor $\rho_*^2$ por iteración. Cuando $\kappa=1$, todos los autovalores coinciden y un paso de tamaño $1/L$ resuelve el problema. Cuando $\kappa\gg1$, $\rho_*\approx1-2/\kappa$, y muchas iteraciones son necesarias. La fórmula óptima corresponde a una cuadrática SPD con paso fijo y criterio peor caso; no se debe aplicar sin más a una red neuronal.

**Ejemplo resuelto 5.** $H=\operatorname{diag}(1,100)$, $b=0$, $x_0=(1,1)^T$. Con $\eta=0.01$, el segundo modo desaparece tras un paso y el primero queda en $0.99^t$. Con $\eta_*=2/101\approx0.019802$, los factores son $99/101$ y $-99/101$; el modo rígido alterna de signo. Tras 100 pasos la norma del error con paso óptimo es $\sqrt2(99/101)^{100}\approx0.1914$, y la pérdida es $50.5(99/101)^{200}\approx0.925$. Con $\eta=0.021$, el segundo factor es $-1.1$; no converge. Comprueba estos números con el laboratorio A.

## 10. Condicionamiento y precondicionamiento

En el ejemplo anterior las curvas de nivel son elipses muy alargadas. El gradiente apunta principalmente hacia el eje de mayor curvatura; un paso grande produce zigzag, y uno pequeño apenas avanza en el eje suave. La mala escala puede deberse a unidades, redundancia de características o dinámica física real. Una transformación $x=Pz$ con $P$ invertible cambia el problema a $\tilde F(z)=F(Pz)$, cuyo gradiente es $P^T\nabla F(Pz)$ y Hessiano es $P^THP$ para una cuadrática. GD en $z$ equivale en $x$ a $x_{t+1}=x_t-\eta PP^Tg_t$.

Para un precondicionador SPD $B$, la dirección $p=-Bg$ es de descenso si $g\ne0$ porque $g^Tp=-g^TBg<0$. Elegir $B\approx H^{-1}$ puede igualar las escalas. Una opción económica es $B=\operatorname{diag}(H)^{-1}$ si sus diagonales son positivas. No elimina acoplamientos entre variables: una matriz casi singular debida a columnas muy correlacionadas puede seguir mal condicionada tras normalización. El paso de aprendizaje debe ajustarse en las nuevas coordenadas. Si usamos una matriz de escalas derivada de datos, se debe calcular solo con entrenamiento.

**Ejemplo resuelto 6.** Para $F(x,y)=(x^2+100y^2)/2$, elige $P=\operatorname{diag}(1,0.1)$. Entonces $\tilde F(z)=(z_1^2+z_2^2)/2$, y un paso unitario llega al origen. En variables originales $PP^T=\operatorname{diag}(1,0.01)$, por lo que $x-PP^THx=0$. En aplicaciones donde la curvatura varía, esta solución exacta no se mantiene; el precondicionador puede requerir actualización.

## 11. Búsqueda lineal exacta y Armijo

Elegida una dirección $p$ con $g^Tp<0$, se minimiza o se reduce $\phi(\alpha)=F(x+\alpha p)$ para $\alpha>0$. Para una cuadrática SPD, la expansión exacta $\phi(\alpha)=F(x)+\alpha g^Tp+\alpha^2p^THp/2$ da $\alpha_*=-g^Tp/(p^THp)$. Con $p=-g$, resulta

$$\alpha_*=\frac{g^Tg}{g^THg}.$$

Es positiva para $g\ne0$. El nuevo gradiente es ortogonal al antiguo porque $g_{t+1}=g_t-\alpha_*Hg_t$, y su producto con $g_t$ es cero. Eso no implica que las posiciones sucesivas sean ortogonales ni que el método termine rápidamente en dimensiones altas. La búsqueda exacta puede ser más cara que un paso fijo y, en una pérdida estocástica, el objetivo a lo largo de la línea depende de la muestra.

**Ejemplo resuelto 7.** $H=\operatorname{diag}(1,4)$, $x=(2,1)$, $b=0$. $g=(2,4)$, $g^Tg=20$, $g^THg=68$, de modo que $\alpha_*=5/17$. El nuevo vector es $(24/17,-3/17)$, con gradiente $(24/17,-12/17)$; su producto con $(2,4)$ vale cero. La pérdida inicial $4$ baja a $F(x_1)=(576+36)/(2\cdot289)=306/289\approx1.0588$.

En funciones generales es habitual la búsqueda hacia atrás (*backtracking*). El criterio de Armijo exige una reducción suficiente:

$$F(x+\alpha p)\le F(x)+c\alpha g^Tp,\quad 0<c<1.$$

Se empieza con un paso $\alpha_0>0$ y se reduce por un factor $\tau\in(0,1)$ hasta satisfacer la desigualdad. Si $F$ es diferenciable y $g^Tp<0$, Taylor de primer orden implica $F(x+\alpha p)-F(x)=\alpha g^Tp+o(\alpha)$. Para $\alpha$ suficientemente pequeño, el resto es menor que $(1-c)\alpha(-g^Tp)$, demostrando que el procedimiento termina en aritmética exacta si el segmento pequeño es admisible. Con Lipschitz se obtiene la condición suficiente $\alpha\le 2(1-c)(-g^Tp)/(L\|p\|^2)$. En código es esencial poner un número máximo de intentos, tratar NaN e infinitos y reportar un fallo si el paso no produce avance representable.

## 12. Newton: de Taylor al sistema lineal

Si conocemos $H=\nabla^2F(x)$, Taylor de segundo orden sugiere $m(s)=F(x)+g^Ts+s^THs/2$. Si $H\succ0$, este modelo tiene único mínimo donde $g+Hs=0$. El paso de Newton se obtiene resolviendo

$$Hs_N=-g,\qquad x_{t+1}=x_t+s_N.$$

Es una dirección de descenso porque $g^Ts_N=-g^TH^{-1}g<0$. Para una cuadrática SPD el modelo local es exacto, por lo que Newton llega al mínimo en una sola iteración, sin importar el condicionamiento matemático; en aritmética finita resolver el sistema puede ser sensible. En una función general, la aproximación de segundo orden solo es fiable localmente. La Hessiana puede ser indefinida o singular. Newton sin control busca raíces de $g=0$, incluidas sillas y máximos. No se debe confundir el método para resolver $F(x)=0$ con el método para optimizar $F$, que resuelve $\nabla F(x)=0$.

**Demostración de convergencia cuadrática local.** Supongamos $\nabla F(x^*)=0$, $H(x)\succeq\mu I$ en una bola alrededor de $x^*$, y Hessiano $M$-Lipschitz allí. Con $e=x-x^*$, la identidad $g(x)=\int_0^1 H(x^*+te)e\,dt$ se obtiene por el teorema fundamental del cálculo. Por tanto,

$$e_+=H(x)^{-1}\int_0^1 [H(x)-H(x^*+te)]e\,dt.$$

Acotando $\|H^{-1}\|\le1/\mu$ y la diferencia de Hessianos por $M(1-t)\|e\|$, llegamos a $\|e_+\|\le (M/(2\mu))\|e\|^2$. Si el punto inicial está suficientemente cerca de modo que el factor por $\|e\|$ es menor que uno y los pasos permanecen en la bola, la distancia disminuye cuadráticamente. Esta es una garantía local con hipótesis explícitas, no una promesa de convergencia global.

**Ejemplo resuelto 8.** Minimiza $F(x)=x^4/4+x^2/2-x$. $g=x^3+x-1$, $H=3x^2+1>0$. Desde cero, $x_1=1$, $x_2=1-(1+1-1)/4=0.75$, $x_3=0.75-(0.421875+0.75-1)/2.6875\approx0.68605$. El mínimo está cerca de $0.68233$. El criterio global de convexidad demuestra unicidad; los últimos pasos decrecen rápidamente. Si se elige un ejemplo con curvatura negativa, esa garantía ya no aplica.

## 13. Newton amortiguado y verificación de pasos

En problemas no convexos podemos modificar el Hessiano $H+\lambda I$ con $\lambda>\max(0,-\lambda_{\min}(H))$, de modo que sea definido positivo. Otra opción es usar $p=-g$ cuando el sistema no admite una dirección fiable. Aplicar Armijo a una dirección de descenso combina curvatura local y reducción del objetivo. No es lo mismo añadir $\lambda I$ al sistema de Newton que sumar una penalización $\lambda\|x\|^2/2$ al objetivo: lo primero modifica el paso, lo segundo modifica también el gradiente y el problema a resolver.

Computacionalmente formar y almacenar un Hessiano denso cuesta $O(d^2)$ espacio y resolver un sistema general denso típicamente cuesta $O(d^3)$ operaciones, sin contar la evaluación de derivadas. Para modelos con millones de parámetros no es práctico. En cambio, GD requiere una evaluación de gradiente y actualizaciones vectoriales; AD de la Clase 10 calcula gradientes de pérdidas escalares eficientemente. Existen métodos que usan productos Hessiano-vector sin materializar toda la matriz; se introducirán más adelante.

**Ejemplo resuelto 9.** Para $F(x)=(x^2-1)^2$, $g=4x(x^2-1)$ y $H=12x^2-4$. Desde $x=0.2$, $g=-0.768$, $H=-3.52$, el paso de Newton es $-g/H=-0.21818$, que apunta hacia cero. $F(0.2)=0.9216$ y $F(-0.01818)\approx0.99934$, por tanto la pérdida aumenta. Un paso de GD de $0.1$ lleva a $0.2768$ y reduce el objetivo; un Newton regularizado con $H+4.52=1$ propone $p=0.768$, que Armijo puede aceptar o acortar. Esto ilustra por qué el método no debe usar ciegamente una Hessiana indefinida.

## 14. Aplicación: equilibrio mecánico y relajación

Para una red lineal de resortes anclados con matriz de rigidez SPD $K$ y fuerzas externas $f$, la energía potencial total es

$$U(q)=\frac12 q^TKq-f^Tq.$$

Derivando, $\nabla U=Kq-f$, $\nabla^2U=K$. Su mínimo es el equilibrio estático $Kq=f$. Una iteración GD $q_{t+1}=q_t-\eta(Kq_t-f)$ puede verse como discretización explícita de una relajación sobreamortiguada $\dot q=-\gamma(Kq-f)$ con $\eta=\gamma\Delta t$. En esa ecuación, $dU/dt=\nabla U^T\dot q=-\gamma\|\nabla U\|^2\le0$. No representa un sistema inercial conservativo $M\ddot q+Kq=f$; el descenso artificial introduce una dinámica distinta para encontrar el equilibrio. Si se usan unidades SI, la movilidad $\gamma$ tiene unidades de velocidad por fuerza y el paso $\eta$ de desplazamiento por fuerza.

**Ejemplo resuelto 10.** Dos grados de libertad, $K=\begin{pmatrix}6&-2\\-2&4\end{pmatrix}\,\mathrm{N/m}$ y $f=(4,0)^T\,\mathrm N$. La segunda ecuación da $q_2=q_1/2$; la primera $5q_1=4$. Así $q^*=(0.8,0.4)^T\,\mathrm m$ y $U^*=-f^Tq^*/2=-1.6\,\mathrm J$. Los autovalores son $5\pm\sqrt5\,\mathrm{N/m}$. Con $\eta=0.2\,\mathrm{m/N}$ desde $q=0$, el primer desplazamiento es $(0.8,0)$ y $U=-1.28\,\mathrm J$. El siguiente gradiente es $(0.8,-1.6)$, y el nuevo vector $(0.64,0.32)$. La secuencia oscila en una dirección propia y converge al equilibrio. El laboratorio C compara la relajación, la solución directa y Newton.

Si la estructura no está anclada, puede haber modos rígidos y $K$ semidefinida. Cuando $f$ es ortogonal al núcleo existen múltiples mínimos que difieren por movimientos rígidos. Si $f$ tiene componente en el núcleo, la energía es no acotada inferiormente a lo largo de esa dirección, y no existe equilibrio en el modelo. Este caso conecta con rango–nulidad y pseudoinversa; no se arregla aumentando el número de iteraciones.

## 15. Regresión lineal como problema cuadrático

Usamos $F(w)=\|Xw-y\|^2/(2N)$. El factor $1/2$ simplifica derivadas. En clases previas también usamos MSE sin ese factor; los minimizadores coinciden pero los gradientes y Hessianos se multiplican por dos, y el paso estable cambia. Con $r=Xw-y$, $dF=r^TXdw/N$, de donde

$$g=\frac{X^Tr}{N},\qquad H=\frac{X^TX}{N}.$$

El Hessiano es semidefinido porque $v^THv=\|Xv\|^2/N$. Es definido positivo si y solo si las columnas de $X$ son independientes. La ecuación de estacionariedad es $X^TXw=X^Ty$. No es necesario formar las ecuaciones normales para obtener la referencia numérica: `numpy.linalg.lstsq` usa métodos adecuados al problema. Si $X$ tiene rango completo, $\kappa_2(H)=\kappa_2(X)^2$. Una correlación alta entre columnas perjudica la optimización y la identificabilidad.

Si $X$ es deficiente en rango, los minimizadores forman una familia $w^*+\ker X$. GD no cambia la componente de $w_t$ en $\ker X$, porque $g_t$ pertenece a $\operatorname{im}(X^T)=(\ker X)^\perp$. Desde cero permanece en ese subespacio, y con paso estable respecto a los autovalores positivos converge al minimizador de mínima norma $X^+y$. Desde una inicialización con componente nula no cero, converge a otro minimizador si las demás hipótesis se cumplen. No significa que la mínima norma sea la verdadera solución física; corresponde a una elección entre parámetros indistinguibles.

**Ejemplo resuelto 11.** Usa $X=(1,2,3)^T$, $y=(2.1,3.9,6.1)^T$. El mínimo $w^*=\sum x_i y_i/\sum x_i^2=(2.1+7.8+18.3)/14=28.2/14\approx2.014286$. $H=14/3$, por lo que $\eta=3/14$ da el mínimo en un paso desde cualquier $w_0$. Si $w_0=0$ y $\eta=0.1$, $g_0=-9.4$ y $w_1=0.94$. El residuo no será exactamente cero porque el modelo no puede pasar por las tres observaciones simultáneamente. Para obtener incertidumbre del estimador necesitamos hipótesis estadísticas sobre el ruido, no basta la pérdida.

## 16. Descenso estocástico del gradiente

Sea $F(w)=N^{-1}\sum_i F_i(w)$ y $g_i=\nabla F_i(w)$. Si $I$ es uniforme sobre $1,\ldots,N$ e independiente de la historia condicionalmente al iterado actual, entonces $\mathbb E[g_I\mid w]=N^{-1}\sum_i g_i=g$. Una actualización SGD usa $w_{t+1}=w_t-\eta_t g_{I_t}(w_t)$. El gradiente aleatorio es insesgado, pero una realización individual puede apuntar en dirección poco favorable para el objetivo completo. Una pérdida individual decreciente no garantiza que disminuya la pérdida promedio.

En un minibatch de tamaño $B$ muestreado de manera iid con reemplazo, $\hat g=B^{-1}\sum_{j=1}^B g_{I_j}$, y $\operatorname{Cov}(\hat g\mid w)=C/B$, con $C=N^{-1}\sum_i(g_i-g)(g_i-g)^T$. La demostración expande la covarianza de la suma; los términos cruzados son cero por independencia y centrado. Sin reemplazo, para una muestra uniforme de tamaño $B\le N$ en un punto fijo, la covarianza es $(N-B)/(B(N-1))C$ si $N>1$: al tomar toda la población se anula. Barajar por épocas sin reemplazo no produce necesariamente una estimación condicionalmente insesgada en cada paso, porque el iterado depende de las muestras previas. Los resultados teóricos iid deben distinguirse del entrenamiento por épocas.

**Ejemplo resuelto 12.** En un punto dado tres gradientes escalares son $-2,1,4$. La media es $1$; su varianza es $(9+0+9)/3=6$. Para un lote iid de cuatro muestras, la varianza es $6/4=1.5$ aunque la media siga siendo uno. Para dos muestras sin reemplazo, es $(3-2)/(2(3-1))6=1.5$. En ambos casos no hay garantía de que el gradiente estimado sea positivo. Con $\eta=0.1$, una muestra con gradiente $-2$ mueve el parámetro en sentido positivo, opuesto a la dirección de descenso promedio. El laboratorio D estima estas propiedades con gradientes vectoriales de un modelo físico.

## 17. Paso estocástico, ruido y convergencia en esperanza

Supongamos gradiente $L$-Lipschitz, estimador condicionalmente insesgado y $\mathbb E\|\hat g-g\|^2\le\sigma^2/B$. Aplicamos el lema de descenso a $s=-\eta\hat g$ y tomamos esperanza condicional:

$$\mathbb E[F(w_+)|w]\le F(w)-\eta\left(1-\frac{L\eta}{2}\right)\|g\|^2+\frac{L\eta^2\sigma^2}{2B}.$$

Para $\eta\le1/L$ y convexidad fuerte, podemos sustituir $\|g\|^2\ge2\mu(F-F^*)$ y obtener

$$\mathbb E[F(w_+)-F^*|w]\le(1-\eta\mu)(F(w)-F^*)+\frac{L\eta^2\sigma^2}{2B}.$$

Iterando la desigualdad y sumando una serie geométrica, la cota asintótica es $L\eta\sigma^2/(2\mu B)$. Esta es una cota, no una igualdad ni un suelo inevitable en problemas donde el ruido desaparece cerca del óptimo. Con paso fijo y ruido no nulo, es frecuente observar una fluctuación persistente alrededor de un óptimo. Reducir el paso o aumentar el lote disminuye esa contribución; aumentar lote también incrementa el costo por actualización. Los teoremas clásicos de aproximación estocástica usan secuencias tales que $\sum_t\eta_t=\infty$ y $\sum_t\eta_t^2<\infty$ junto con hipótesis adicionales de estabilidad y ruido. Las dos condiciones por sí solas no aseguran convergencia universal.

Un modelo escalar ilustrativo es $e_{t+1}=(1-\eta\lambda)e_t-\eta\xi_t$, con ruido iid centrado de varianza $s^2/B$ e independiente del estado. Si $0<\eta<2/\lambda$, la esperanza del error decae geométricamente. Para la varianza, $V_{t+1}=(1-\eta\lambda)^2 V_t+\eta^2s^2/B$, y en régimen estacionario $V_\infty=\eta s^2/[B\lambda(2-\eta\lambda)]$. Esta expresión exacta depende del modelo aditivo; en SGD real el ruido puede depender del parámetro. El laboratorio D compara la fórmula con Monte Carlo y separa la variación entre pasos de la variación entre semillas.

## 18. Épocas, lotes y presupuestos comparables

Una iteración es una actualización de parámetros; una época suele ser una pasada por los datos de entrenamiento. Con $N=800$ y minibatches de 40 observaciones, una época comprende 20 actualizaciones (si se recorren sin reemplazo). Con SGD iid, es más preciso hablar de $N$ evaluaciones de gradientes individuales como una época equivalente, pues puede haber observaciones repetidas. Comparar optimizadores después de 100 iteraciones cuando uno usa todo el conjunto y otro solo una muestra no es una comparación equitativa. Registraremos ejemplos procesados, evaluaciones de pérdida y gradiente, iteraciones y cuando sea útil el tiempo medido en la misma máquina.

Las pérdidas deben normalizarse de manera coherente. Un lote de 32 con gradiente sumado es 32 veces su gradiente promedio; las tasas de aprendizaje no son intercambiables. Tampoco es obligatorio multiplicar la tasa proporcionalmente al tamaño del lote: una regla empírica puede fallar fuera del régimen estudiado. Si el último lote es menor, utiliza su tamaño real para el promedio. Para reportar pérdida de época, pondera por el número de muestras si los tamaños difieren, o evalúa el objetivo completo al final. No evalúes continuamente el conjunto de prueba para elegir el mejor paso; usa entrenamiento y validación.

## 19. Momentum: memoria y dinámica discreta

Deisenroth describe Momentum mediante el incremento de posición. Usaremos la convención no normalizada:

$$v_{t+1}=\beta v_t+g_t,\qquad x_{t+1}=x_t-\eta v_{t+1},\quad 0\le\beta<1.$$

Con paso constante equivale a $x_{t+1}=x_t-\eta g_t+\beta(x_t-x_{t-1})$. Prince también utiliza una convención de promedio móvil con $(1-\beta)g_t$ en la actualización. Para $\beta$ fijo e inicialización cero, ambas se relacionan reescalando $v$ y la tasa de aprendizaje: la tasa en la versión normalizada debe ser $\eta/(1-\beta)$ para reproducir la no normalizada. No compares hiperparámetros sin comprobar la convención. Expandiendo la recurrencia $v_{t+1}=\sum_{j=0}^t\beta^{t-j}g_j$ si $v_0=0$. Gradientes en direcciones persistentes se acumulan, mientras que direcciones alternantes pueden cancelarse parcialmente.

Para una cuadrática SPD, cada modo propio de error satisface

$$e_{t+1}^{(i)}=(1+\beta-\eta\lambda_i)e_t^{(i)}-\beta e_{t-1}^{(i)}.$$

Buscando soluciones $r^t$, surge el polinomio $r^2-(1+\beta-\eta\lambda_i)r+\beta=0$. La estabilidad exige que ambas raíces estén dentro del disco unidad. Para $0\le\beta<1$, esto equivale a $0<\eta\lambda_i<2(1+\beta)$. Justificación: si las raíces son complejas conjugadas, su módulo es $\sqrt\beta<1$; si son reales, su producto es $\beta<1$, y $p(1)=\eta\lambda_i>0$, $p(-1)=2(1+\beta)-\eta\lambda_i>0$ excluyen una raíz fuera o en el borde sin que la otra también lo esté, lo cual contradiría el producto. La necesidad se obtiene factorizando $p(\pm1)$ con raíces dentro del disco. En el borde aparece una raíz $1$ o $-1$. La estabilidad asintótica no significa descenso monótono en cada iteración.

Para una cuadrática SPD con espectro en $[\mu,L]$, los parámetros clásicos de heavy-ball son

$$\eta=\frac{4}{(\sqrt L+\sqrt\mu)^2},\qquad \beta=\left(\frac{\sqrt L-\sqrt\mu}{\sqrt L+\sqrt\mu}\right)^2.$$

Con $q=(\sqrt L-\sqrt\mu)/(\sqrt L+\sqrt\mu)$, el coeficiente $1+\beta-\eta\lambda$ varía de $2q$ a $-2q$, por lo que las raíces interiores tienen módulo $q$ y las extremas son dobles $\pm q$. Una raíz doble puede producir un prefactor $t$ en el error, así que no se afirma una cota pura $q^t$ sin prefactor. El resultado corresponde a cuadráticas SPD y al régimen asintótico; no prueba optimalidad global para objetivos generales.

**Ejemplo resuelto 13.** Para $\mu=1$, $L=100$, se obtiene $\eta=4/121\approx0.03306$, $\beta=81/121\approx0.66942$, y radio espectral $9/11\approx0.81818$. El paso supera $2/L=0.02$, límite de GD simple, pero cumple el límite de estabilidad de Momentum $2(1+\beta)/L\approx0.03339$. Puede haber sobrepasos iniciales de pérdida. Para comprobarlo, usa $x_0=(1,1)$, $v_0=0$: $x_1=(117/121,-279/121)$ y la segunda coordenada aumenta en valor absoluto. Con las iteraciones posteriores se amortigua. La analogía física con inercia es útil, pero no es una integración exacta del movimiento de una partícula real.

## 20. Optimización no lineal: calibrar el enfriamiento

Considera $T(t)=T_a+A e^{-kt}$, con $T_a$ conocido, $A>0$ y $k>0$. Usamos segundos y grados Celsius para diferencias de temperatura. Para garantizar positividad podemos parametrizar $A=A_0e^a$ y $k=k_0e^b$ con escalas positivas de referencia $A_0,k_0$. Los parámetros $a,b$ son adimensionales. Con $r_i=T_a+A_0e^a e^{-k_0e^b t_i}-y_i$, la pérdida $F=\sum r_i^2/(2N)$ tiene Jacobiano de residuos

$$J_{i1}=A e^{-kt_i},\qquad J_{i2}=-Akt_i e^{-kt_i}.$$

Por regla de la cadena $g=J^Tr/N$ y $H=(J^TJ+\sum_i r_i\nabla^2r_i)/N$. La primera parte es semidefinida positiva; la segunda puede hacer el Hessiano indefinido. Gauss–Newton conserva la primera parte; si $J$ tiene rango completo propone una dirección de descenso resolviendo $(J^TJ)s=-J^Tr$. Es una aproximación más justificada cerca de residuos pequeños o cuando el segundo término es despreciable. No confundir con Newton exacto. Usaremos `lstsq(J,-r)` para calcular ese paso sin elevar al cuadrado el condicionamiento. Se aplica Armijo, y si la dirección no es de descenso se utiliza GD. El método generalizado se retomará en la Clase 12.

**Ejemplo resuelto 14.** Con $T_a=20$, $A_0=40$, $k_0=0.04$, $a=b=0$, a $t=25$ s la predicción es $20+40/e\approx34.7152$ °C. Si la medición es 35 °C, $r\approx-0.2848$. Las derivadas son $14.7152$ y $-14.7152$. Para una sola observación, $g=rJ^T\approx(-4.191,4.191)$; una pequeña actualización de GD incrementa $a$ y reduce $b$, ambas elevando la predicción. Con una sola observación no se pueden identificar independientemente dos parámetros; $J$ tiene rango a lo sumo uno. Recoger mediciones en tiempos distintos aporta direcciones diferentes y puede mejorar identificabilidad. En el laboratorio F se utiliza entrenamiento para ajustar y prueba independiente solo para evaluación final.

## 21. Diagnósticos y selección de métodos

Un método de optimización debe acompañarse de diagnósticos. Primero comprueba el gradiente con diferencias finitas en varios puntos no estacionarios. Luego inspecciona el valor de pérdida inicial, los órdenes de magnitud de las componentes de gradiente y la escala de cada variable. Registra curvas de pérdida y de norma del gradiente, y en problemas de referencia el error de parámetros y los residuos físicos. Evalúa finitud de los parámetros, detén divergencias y utiliza un presupuesto explícito. Una curva oscilante puede indicar una tasa excesiva, o ser normal en Momentum o SGD; analiza magnitud, tendencia y repetibilidad. En un sistema determinista convexo con Lipschitz conocido, un incremento de pérdida con paso menor que $2/L$ señala una implementación errónea, redondeo o una hipótesis que no se cumple.

Un buen criterio de parada combina tolerancia absoluta y relativa para el gradiente (en coordenadas escaladas), cambio de objetivo y límite de iteraciones. En SGD la norma del gradiente del último lote no es buena medida del gradiente completo; conviene usar una evaluación completa ocasional o un criterio de validación. En pérdida no convexa pueden existir múltiples mínimos; varias inicializaciones y comprobaciones físicas ayudan a interpretar resultados. No se deben elegir métodos usando la prueba final. Si existe una solución exacta, resuélvela como referencia; no tiene sentido usar GD como sustituto universal de un sistema pequeño que se puede resolver de forma directa. En problemas muy grandes GD y SGD aprovechan que los gradientes se pueden calcular por lotes y evitan almacenar un Hessiano denso.

| Método | Información | Ventaja | Limitación |
|---|---|---|---|
| GD fijo | Gradiente completo | Sencillo, garantías con hipótesis | Sensible al paso y a la escala |
| GD + Armijo | Gradiente y objetivo | Descenso suficiente | Evaluaciones extra |
| Newton | Gradiente y Hessiano | Convergencia local rápida | Costo, curvatura indefinida |
| SGD/minibatch | Gradiente estimado | Costo por paso menor | Ruido y ajuste de tasas |
| Momentum | Gradiente y memoria | Mitiga mala escala en ciertos casos | Sobrepasos y dos hiperparámetros |
| Gauss–Newton | Residuos y Jacobiano | Aprovecha estructura de mínimos cuadrados | Rango, no linealidad, residuos grandes |

## 22. Laboratorios y proyecto integrador

Abre [Laboratorio](laboratorio.ipynb). Contiene seis prácticas ejecutables: (A) espectro y tasas de aprendizaje; (B) búsqueda lineal y Newton en una función no cuadrática; (C) energía potencial y equilibrio mecánico; (D) SGD, varianza de minibatch y presupuestos de cómputo; (E) Momentum y condicionamiento; (F) calibración no lineal con gradientes y Gauss–Newton. Las figuras son resultados generados por Python y las semillas fijas permiten reproducir los experimentos. Las mediciones son sintéticas; no deben presentarse como resultados de laboratorio real.

Proyecto: diseña un experimento virtual para estimar dos constantes de rigidez de un sistema mecánico con cargas independientes, o dos parámetros térmicos de una curva de enfriamiento. Especifica unidades, escalas, condiciones iniciales, modelo de ruido, cantidad de mediciones y conjunto de evaluación independiente. Deriva el gradiente, compruébalo con diferencias finitas y compara dos optimizadores con un presupuesto comparable. Incluye gráficas de pérdida y error de parámetros, explica si existe identificabilidad local y discute cómo variaría el experimento si el ruido fuese correlacionado o si faltase un sensor. No uses los valores verdaderos simulados para seleccionar la tasa o regularización; solo para evaluación posterior. Entrega un notebook reproducible y un breve análisis con limitaciones. Para practicar, realiza primero [Ejercicios](ejercicios.ipynb), luego consulta [Soluciones](soluciones.ipynb) y [Evaluación](evaluacion.md).

## 23. Formulario y glosario

| Concepto | Expresión |
|---|---|
| Convexidad diferenciable | $F(y)\ge F(x)+g(x)^T(y-x)$ |
| Convexidad fuerte | $H\succeq\mu I$ para $C^2$ |
| Suavidad | $\|g(y)-g(x)\|\le L\|y-x\|$ |
| GD | $x_+=x-\eta g$ |
| Paso cuadrático óptimo fijo | $2/(L+\mu)$ |
| Búsqueda exacta cuadrática | $g^Tg/(g^THg)$ |
| Newton | $Hs=-g$ |
| SGD | $\hat g=B^{-1}\sum_jg_{I_j}$ |
| Momentum no normalizado | $v_+=\beta v+g$, $x_+=x-\eta v_+$ |
| Mínimos cuadrados | $g=X^T(Xw-y)/N$ |
| Gauss–Newton | $s=\arg\min_s\|Js+r\|^2$ |

Términos: *objective function* (función objetivo), *loss* (pérdida), *learning rate* (tasa de aprendizaje), *stationary point* (punto estacionario), *strong convexity* (convexidad fuerte), *smoothness* (suavidad), *condition number* (número de condición), *line search* (búsqueda lineal), *backtracking* (reducción hacia atrás), *minibatch* (minilote), *momentum* (memoria de gradientes), *epoch* (época), *preconditioning* (precondicionamiento), *damping* (amortiguación), *convergence rate* (tasa de convergencia).

Errores frecuentes: confundir un gradiente nulo con un mínimo global; utilizar un Hessiano positivo en un solo punto para afirmar convexidad global; aplicar una tasa calculada para una pérdida promedio a una suma; comparar SGD con GD sin contar ejemplos procesados; invertir una matriz en lugar de resolver un sistema; ignorar el ruido al interpretar un residuo pequeño; atribuir significado físico a un iterado de GD sin definir una dinámica; creer que Momentum siempre disminuye el objetivo; usar la prueba para escoger hiperparámetros. Si detectas alguno, vuelve a la demostración correspondiente antes de continuar.

La próxima clase abordará optimización avanzada, restricciones, multiplicadores de Lagrange, KKT y métodos adaptativos. El objetivo de esta clase es que antes de usar esos métodos puedas justificar matemáticamente los principios de los optimizadores básicos.
