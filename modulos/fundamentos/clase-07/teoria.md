# Clase 07 · Autovalores, autovectores y diagonalización

**IRBIS ML — Módulo I, Unidad 3. Edición universitaria extendida.** Tiempo sugerido: 12–14 horas (tres sesiones de 4 horas, más hasta 2 horas de evaluación). Requisitos: clases 03, 05 y 06; sistemas lineales, núcleo, bases, productos internos, ortogonalidad y cambio de base. Trabajaremos con matrices reales y, donde se indique, su extensión compleja. Las cantidades mecánicas se expresan en SI; los ejemplos de datos y operadores adimensionales se identifican expresamente.

## 0. Ruta de estudio y resultados esperados

Una matriz transforma muchos vectores de manera complicada, pero algunas direcciones conservan su recta al ser transformadas. Encontrarlas es la idea central de esta clase. En física, esas direcciones pueden representar patrones de desplazamientos que oscilan sin mezclarse; en estadística, direcciones en las que fluctúan más los datos; en optimización, direcciones de curvatura de una función. No toda matriz posee suficientes direcciones de este tipo. Aprenderemos cuándo sí, por qué, y qué hacer cuando no ocurre.

| Sesión | Horas | Meta |
|---|---:|---|
| A | 4 | Determinante, ecuación característica, multiplicidades, semejanza y diagonalización |
| B | 4 | Teorema espectral, cociente de Rayleigh, estabilidad, modos normales |
| C | 4–6 | Operadores discretos, PCA, métodos numéricos, laboratorios, problemas y evaluación |

Al finalizar podrás obtener autovalores y autoespacios a mano, justificar la diagonalizabilidad sobre un cuerpo dado, demostrar el teorema espectral real, calcular frecuencias y modos de sistemas acoplados, distinguir autovalores físicos de artefactos numéricos, y verificar resultados mediante residuos, ortogonalidad y reconstrucción. Lectura central: Deisenroth, Faisal y Ong, *Mathematics for Machine Learning* (MML), §§4.1–4.2 y 4.4, pp. 99–112 y 115–119, paginación impresa del borrador 2024-01-15; §10.2, pp. 320–324 para la conexión con PCA. Calin, *Deep Learning Methods of Mathematical Physics*, §§2.10 y 4.1, pp. 91–94 y 154–155, para el puente hacia operadores diferenciales y oscilaciones. Las demostraciones, experimentos discretos y ejemplos multimasa de esta clase son desarrollos didácticos propios. Consulta [referencias](referencias.md) para los límites de las lecturas.

## 1. Del cambio de base a las direcciones características

En la Clase 06 representamos una aplicación lineal $T:V\to V$ por una matriz $A$ en una base determinada. Si $P$ contiene las columnas de otra base, la nueva representación es $P^{-1}AP$. El operador no ha cambiado: cambian las coordenadas. Nuestro objetivo será elegir una base que haga desaparecer el acoplamiento entre componentes. En el mejor caso, la matriz se vuelve diagonal y el efecto sobre cada coordenada se reduce a multiplicar por un número.

Por ejemplo, para $A=\begin{pmatrix}3&1\\1&3\end{pmatrix}$ y $x=(1,0)^T$, obtenemos $(3,1)^T$: el resultado no es paralelo a $x$. Para $v=(1,1)^T$, en cambio, $Av=(4,4)^T=4v$. Para $w=(1,-1)^T$, $Aw=2w$. Estas dos direcciones forman una base. Si $x=cv+dw$, entonces $Ax=4cv+2dw$; no se generan componentes cruzadas. El acoplamiento que parecía inherente a la representación cartesiana desaparece al elegir la base adecuada.

Observa que no estamos afirmando que todo movimiento físico sea una transformación lineal. La aproximación armónica se obtiene cerca de un equilibrio cuando el potencial es diferenciable y las perturbaciones suficientemente pequeñas. En un problema no lineal, una matriz jacobiana describe la respuesta local, no necesariamente la dinámica completa. En este módulo empezamos por el caso lineal, donde las afirmaciones pueden demostrarse exactamente.

Una segunda precaución: una matriz que multiplica coordenadas de posición por aceleraciones tiene unidades diferentes de una matriz que actúa sobre variables adimensionales. El espectro es invariante por semejanza, pero cambia si se multiplica el operador por una constante. Si cambias el tiempo de segundos a milisegundos, debes transformar coherentemente los coeficientes dinámicos; no compares números sin sus unidades.

## 2. Determinante, traza y ecuación característica

Para una matriz cuadrada $A=(a_{ij})\in\mathbb F^{n\times n}$, con $\mathbb F=\mathbb R$ o $\mathbb C$, el determinante puede definirse por

$$\det A=\sum_{\sigma\in S_n}\operatorname{sgn}(\sigma)\prod_{i=1}^n a_{i,\sigma(i)}.$$

La suma recorre las permutaciones de las columnas. En dimensión dos se reduce a $a_{11}a_{22}-a_{12}a_{21}$. Esta definición da una función multilineal y alternante en las columnas, normalizada por $\det I=1$. Si dos columnas coinciden, intercambiarlas cambia el signo pero no la matriz, por lo que el determinante es cero. Por multilinealidad, también se anula cuando una columna es combinación de otras. Recíprocamente, si las columnas son independientes, la matriz es invertible y $\det(A)\det(A^{-1})=1$. La equivalencia con rango completo conecta directamente con la Clase 05.

Las operaciones de eliminación permiten calcularlo sin sumar $n!$ términos: permutar dos filas cambia el signo, multiplicar una fila por $c$ multiplica el determinante por $c$, sumar a una fila un múltiplo de otra lo conserva. En una matriz triangular únicamente la permutación identidad aporta al producto; el determinante es el producto de las entradas diagonales. Por tanto, una eliminación con pivoteo puede calcularlo registrando permutaciones y factores. Para matrices grandes, calcular un determinante mediante expansión de cofactores es ineficiente; en coma flotante incluso un valor diminuto puede deberse a la escala y no a una singularidad real. El laboratorio usará normas y residuos para las comprobaciones numéricas.

La traza se define por $\operatorname{tr}A=\sum_i a_{ii}$. Para $A,B$ cuadradas del mismo tamaño, $\operatorname{tr}(AB)=\sum_{ij}a_{ij}b_{ji}=\operatorname{tr}(BA)$ al intercambiar los índices. De aquí se deduce que $\operatorname{tr}(P^{-1}AP)=\operatorname{tr}(APP^{-1})=\operatorname{tr}A$.

Adoptaremos la convención mónica

$$p_A(\lambda)=\det(\lambda I-A).$$

MML utiliza $\det(A-\lambda I)$, que difiere por $(-1)^n$; ambas tienen las mismas raíces y multiplicidades. Para dimensión dos, expandimos:

$$\begin{aligned}
p_A(\lambda)&=(\lambda-a)(\lambda-d)-bc\\
&=\lambda^2-(a+d)\lambda+(ad-bc).
\end{aligned}$$

La traza y el determinante son los coeficientes de este polinomio. En dimensión general, el término $\lambda^n$ solo puede provenir del producto de las diagonales; el de grado $n-1$ se obtiene seleccionando exactamente un $-a_{ii}$ y $n-1$ factores $\lambda$ (una permutación no identidad mueve por lo menos dos índices). Resulta $p_A(\lambda)=\lambda^n-\operatorname{tr}(A)\lambda^{n-1}+\cdots+(-1)^n\det A$. Sobre $\mathbb C$ se factoriza como $\prod_{i=1}^n(\lambda-\lambda_i)$, contando raíces repetidas. Igualando coeficientes:

$$\sum_i\lambda_i=\operatorname{tr}A,\qquad \prod_i\lambda_i=\det A.$$

Estas identidades también valen para matrices defectivas. Son comprobaciones útiles, no sustitutos de la verificación de cada autovector.

## 3. Definiciones y criterio de existencia

Un **autovalor** (valor propio, eigenvalue) de $A$ es un escalar $\lambda\in\mathbb F$ tal que existe $v\in\mathbb F^n\setminus\{0\}$ con

$$Av=\lambda v.$$

El vector $v$ es un autovector o vector propio. Exigimos $v\ne0$ porque el cero satisface la igualdad para cualquier $\lambda$ y no selecciona ninguna dirección. Un autovalor sí puede ser cero: entonces $v$ está en el núcleo de $A$. Para $\lambda\ne0$ real, la recta generada por $v$ se conserva; el signo distingue inversión de orientación y el módulo mide el factor de escala. Si $\lambda=0$, la recta colapsa al origen.

**Proposición.** Las siguientes condiciones son equivalentes: existe un autovector de $\lambda$; $\ker(A-\lambda I)$ contiene un vector no nulo; $\operatorname{rank}(A-\lambda I)<n$; $p_A(\lambda)=0$.

**Demostración.** Restar $\lambda v$ de ambos miembros transforma la primera ecuación en $(A-\lambda I)v=0$. El teorema rango–nulidad de la Clase 05 establece que el núcleo tiene dimensión positiva exactamente cuando el rango es menor que $n$. Esto equivale a no invertibilidad de la matriz cuadrada, es decir, determinante cero. La diferencia de signo en la definición de $p_A$ no afecta a su anulación. Esto prueba ambas direcciones.

El **autoespacio** $E_\lambda=\ker(A-\lambda I)$ sí incluye el cero y es un subespacio. Si $u,v\in E_\lambda$, entonces $A(au+bv)=\lambda(au+bv)$. Los autovectores son los elementos no nulos de ese espacio. Normalizar un autovector a longitud uno es una convención, no una propiedad física obligatoria. Si $Av=\lambda v$, también $A(cv)=\lambda(cv)$ para $c\ne0$. En un autoespacio de dimensión mayor que uno, hay además libertad para escoger distintas bases.

El **espectro** es el conjunto de autovalores, y el radio espectral es $\rho(A)=\max_i|\lambda_i|$ (considerando el espectro complejo). No confundas este máximo con una norma matricial arbitraria; ambas cantidades coinciden en casos particulares, por ejemplo para la norma inducida euclidiana de una matriz real simétrica.

## 4. Ejemplo resuelto 1: cálculo exacto para una matriz simétrica

Sea $A=\begin{pmatrix}4&2\\2&1\end{pmatrix}$. Primero calculamos traza $5$, determinante $4-4=0$, y polinomio $\lambda^2-5\lambda=\lambda(\lambda-5)$. Los valores propios son $0$ y $5$. Para $\lambda=0$, $4x+2y=0$, luego $y=-2x$ y $E_0=\operatorname{span}\{(1,-2)^T\}$. Para $\lambda=5$,

$$ (A-5I)v=\begin{pmatrix}-1&2\\2&-4\end{pmatrix}\binom{x}{y}=0,$$

por lo que $x=2y$ y $E_5=\operatorname{span}\{(2,1)^T\}$. Normalizamos dividiendo ambos vectores por $\sqrt5$. Su producto interno es $2-2=0$. Para un vector arbitrario $x$, las coordenadas en esta base son productos internos. En particular, $(3,4)^T$ tiene coordenadas $10/\sqrt5$ y $-5/\sqrt5$ respectivamente en el orden $5,0$. Tras aplicar $A$, la componente en $E_0$ desaparece y la primera se multiplica por cinco; obtenemos $(20,10)^T$. Comprueba mediante multiplicación directa.

Esta matriz representa cinco veces un proyector ortogonal de rango uno. El hecho de que el autovalor cero sea exacto no significa que la matriz sea nula; significa que ciertas entradas no son observables por este operador. En regresión, el mismo fenómeno aparece cuando hay características redundantes.

## 5. Multiplicidades algebraica y geométrica

La multiplicidad algebraica $m_a(\lambda)$ es el orden de la raíz del polinomio característico. La geométrica es $m_g(\lambda)=\dim E_\lambda$. Se cumple $1\le m_g\le m_a$ para todo autovalor en el cuerpo considerado. Demostraremos el límite superior sin suponer que la matriz sea diagonalizable.

Toma una base $v_1,\ldots,v_r$ de $E_\lambda$ y extiéndela a una base de $\mathbb F^n$. En esas coordenadas, las primeras $r$ columnas de la matriz son $\lambda e_j$. Por tanto la matriz tiene forma por bloques

$$B=\begin{pmatrix}\lambda I_r&C\\0&D\end{pmatrix}.$$

El determinante de $tI-B$ es el producto de los determinantes de los bloques diagonales; se obtiene, por ejemplo, de la fórmula de permutaciones pues toda contribución no nula asigna las últimas filas a las últimas columnas. Así $p_B(t)=(t-\lambda)^r\det(tI-D)$. Como $B=P^{-1}AP$, la multiplicatividad del determinante da $p_B=p_A$. Luego $m_a(\lambda)\ge r=m_g(\lambda)$. El límite inferior sigue de la definición de autovalor. No hay aquí ninguna hipótesis de simetría.

**Ejemplo resuelto 2 (dos matrices con el mismo espectro).** Compara

$$A=2I_2,\qquad J=\begin{pmatrix}2&1\\0&2\end{pmatrix}.$$

Ambas tienen polinomio $(\lambda-2)^2$. Para $A$, $A-2I=0$ y $E_2=\mathbb R^2$: multiplicidad geométrica dos. Para $J$, $(J-2I)(x,y)^T=(y,0)^T$, luego $E_2=\operatorname{span}\{e_1\}$: multiplicidad geométrica uno. El espectro por sí solo no describe todas las propiedades dinámicas. La segunda matriz es defectiva y no admite una base de autovectores. Su potencia tiene un término adicional que estudiaremos más adelante en esta clase. Repetición de raíces no implica automáticamente que falten autovectores.

## 6. Independencia de autoespacios distintos

**Teorema.** Si $v_i$ es un autovector de $\lambda_i$ y los $\lambda_i$ son dos a dos distintos, los $v_i$ son linealmente independientes. Más generalmente, la suma de los autoespacios de autovalores distintos es directa.

**Demostración.** Sea $\sum_i w_i=0$ con $w_i\in E_{\lambda_i}$. Fijamos un índice $j$ y aplicamos a la igualdad el operador polinómico $\prod_{i\ne j}(A-\lambda_i I)$. En cada término distinto de $j$ aparece un factor que lo anula; todos los factores conmutan porque son polinomios en $A$. Queda

$$\left(\prod_{i\ne j}(\lambda_j-\lambda_i)\right)w_j=0.$$

El coeficiente es no nulo, de modo que $w_j=0$. Como $j$ era arbitrario, todos los términos son cero. Para la afirmación sobre autovectores, toma $w_i=c_i v_i$; como $v_i\ne0$, se obtiene $c_i=0$. Este razonamiento prueba tanto independencia como unicidad de la descomposición por autoespacios.

Una consecuencia útil: si una matriz $n\times n$ posee $n$ autovalores distintos en $\mathbb F$, es diagonalizable sobre $\mathbb F$. No es una condición necesaria: la identidad tiene un solo autovalor y es diagonal. Un estudiante que verifica solamente las raíces distintas puede descartar matrices que sí admiten una base propia; siempre es el número total de direcciones independientes el que importa.

## 7. Semejanza y criterio de diagonalización

Sean $A$ y $B=P^{-1}AP$, $P$ invertible. Se cumple

$$\lambda I-B=P^{-1}(\lambda I-A)P,$$

luego $p_B(\lambda)=p_A(\lambda)$. Además, si $Av=\lambda v$, entonces $B(P^{-1}v)=\lambda(P^{-1}v)$ y viceversa. Por ello se preservan multiplicidades y dimensiones de autoespacios. Las coordenadas de un autovector cambian; la dirección como objeto del espacio abstracto no. Esto explica por qué las frecuencias de un sistema mecánico no dependen de las coordenadas escogidas si se transforma el modelo completo.

**Teorema.** Una matriz es diagonalizable sobre $\mathbb F$ si y solo si posee una base de autovectores sobre $\mathbb F$.

Si las columnas de $P$ son los autovectores $v_i$ de una base y $D=\operatorname{diag}(\lambda_1,\ldots,\lambda_n)$, entonces comparar columna por columna da $AP=PD$. Como $P$ es invertible, $P^{-1}AP=D$. Recíprocamente, si $P^{-1}AP=D$, multiplicamos por $P$ y leemos las columnas de $AP=PD$. Cada columna no nula de $P$ es un autovector, y la invertibilidad garantiza independencia. En términos de multiplicidades, si $p_A$ se descompone en factores lineales sobre el cuerpo, la diagonalización existe exactamente cuando $m_g(\lambda)=m_a(\lambda)$ para todos los valores propios: por la suma directa, la dimensión total de los autoespacios es la suma de las multiplicidades geométricas; debe ser $n$, que también es la suma de las algebraicas. Si el polinomio no se descompone, no hay diagonalización sobre ese cuerpo, aunque podría existir sobre otro.

En una base no ortonormal no podemos sustituir $P^{-1}$ por $P^T$. Las coordenadas se obtienen resolviendo $Pc=x$. La forma numérica aconsejable es `np.linalg.solve(P, x)`. Calcular la inversa explícita para multiplicarla por cada nuevo vector rara vez es necesario. Más adelante veremos que una base propia ortonormal cambia radicalmente esta situación.

## 8. Ejemplo resuelto 3: diagonalización no ortogonal y potencias

Considera $A=\begin{pmatrix}3&1\\0&2\end{pmatrix}$. Por ser triangular, sus valores propios son $3$ y $2$. Para $3$, la segunda ecuación de $(A-3I)v=0$ da $y=0$, por lo que $v_1=(1,0)^T$. Para $2$, la primera ecuación es $x+y=0$; elige $v_2=(-1,1)^T$. Con

$$P=\begin{pmatrix}1&-1\\0&1\end{pmatrix},\quad P^{-1}=\begin{pmatrix}1&1\\0&1\end{pmatrix},\quad D=\begin{pmatrix}3&0\\0&2\end{pmatrix},$$

se verifica $AP=PD$. Para cualquier entero $k\ge1$,

$$A^k=(PDP^{-1})^k=PD^kP^{-1}=\begin{pmatrix}3^k&3^k-2^k\\0&2^k\end{pmatrix}.$$

La cancelación de factores $P^{-1}P=I$ justifica la identidad por inducción. Por ejemplo, para $k=3$ resulta $\begin{pmatrix}27&19\\0&8\end{pmatrix}$. Si $A$ es invertible, la fórmula también vale para enteros negativos, con los autovalores recíprocos. La potencia cero se define como identidad aun cuando haya autovalores cero. Las potencias ilustran una diferencia esencial: una matriz no diagonal inicialmente puede describir evolución independiente de las coordenadas propias. Pero en una computadora el condicionamiento de $P$ importa y no conviene construir una diagonalización mal condicionada solo para calcular una potencia pequeña.

## 9. Matrices reales con espectro complejo y matrices defectivas

**Ejemplo resuelto 4 (rotación).** La matriz $R=\begin{pmatrix}0&-1\\1&0\end{pmatrix}$ gira vectores reales $90^\circ$. Su polinomio es $\lambda^2+1$: no posee valores propios reales, coherente con que ninguna recta real no nula se conserva. Sobre $\mathbb C$, tiene $\lambda=i$ con $v=(1,-i)^T$ y $\lambda=-i$ con $\bar v=(1,i)^T$. Los vectores son independientes, así que es diagonalizable sobre $\mathbb C$. Una matriz real tiene raíces no reales por pares conjugados porque al conjugar $Av=\lambda v$ se obtiene $A\bar v=\bar\lambda\bar v$. En el espacio complejo el producto interno correcto usa la transpuesta conjugada $v^*w$, no simplemente $v^Tw$.

**Ejemplo resuelto 5 (bloque defectivo).** Para $J=2I+N$ del ejemplo 2, $N=\begin{pmatrix}0&1\\0&0\end{pmatrix}$ y $N^2=0$. Como $2I$ y $N$ conmutan, el binomio se reduce, para $k\ge1$, a $J^k=2^k I+k2^{k-1}N$. El término proporcional a $k$ no se obtiene si suponemos erróneamente $J$ semejante a $2I$. Más aún, $e^{tJ}=e^{2t}(I+tN)$ por la serie de Taylor. Esta estructura explica por qué matrices con espectro idéntico pueden tener respuestas temporales distintas. La forma normal de Jordan general queda fuera del alcance actual; tampoco es el método de elección para cómputo numérico en presencia de ruido. La forma de Schur permite una representación triangular estable sin exigir una base propia bien condicionada; la retomaremos como contexto de métodos avanzados.

Un caso especialmente instructivo es $J_1=I+N$. Aunque todos sus autovalores valen uno, $J_1^k=I+kN$ crece linealmente en la dirección correspondiente. Por eso la afirmación «radio espectral menor o igual que uno implica evolución acotada» es falsa sin condiciones adicionales. Con radio estrictamente menor que uno, en dimensión finita las potencias tienden a cero; el argumento general puede darse mediante bloques de Jordan, que no necesitamos demostrar aquí. Para matrices diagonalizables basta observar que cada $\lambda_i^k$ tiende a cero.

## 10. Matrices simétricas y teorema espectral

Una matriz real simétrica satisface $A^T=A$. Demostraremos el teorema espectral real sin presuponer la existencia de autovalores reales. Considera la función $q(x)=x^TAx$ sobre la esfera unitaria de $\mathbb R^n$. Es continua y la esfera compacta, así que alcanza su máximo en algún $u$ de norma uno. Para cada $w\perp u$ toma la trayectoria de esfera $x(t)=(u+tw)/\sqrt{1+t^2\|w\|^2}$. La función $q(x(t))$ tiene un extremo en cero. Derivando,

$$0=\left.\frac{d}{dt}\frac{u^TAu+2t w^TAu+t^2w^TAw}{1+t^2\|w\|^2}\right|_{t=0}=2w^TAu.$$

Como esto es cierto para todo $w\in u^\perp$, el vector $Au$ es ortogonal a $u^\perp$ y por tanto $Au=\lambda u$, con $\lambda=u^TAu$ real. El complemento ortogonal es invariante: si $z\perp u$, entonces $u^TAz=(Au)^Tz=\lambda u^Tz=0$. La restricción a ese complemento es simétrica respecto al producto interno inducido. Por inducción en la dimensión (el caso $n=1$ es inmediato), la restricción tiene una base ortonormal de autovectores. Añadiendo $u$ obtenemos una base ortonormal de todo el espacio. Si $Q$ contiene sus columnas,

$$Q^TQ=QQ^T=I,\qquad A=Q\Lambda Q^T.$$

Esta es una demostración completa en dimensión finita. Su recíproco también vale: una factorización de esa forma con $Q$ real ortogonal y $\Lambda$ real diagonal implica $A^T=A$. Para una matriz simétrica, autovectores de valores distintos son ortogonales directamente: $\lambda u^Tv=(Au)^Tv=u^TAv=\mu u^Tv$. Si $\lambda\ne\mu$, $u^Tv=0$. Para un valor repetido, cualquier base ortonormal de su autoespacio sirve. En el caso complejo, las matrices hermíticas ($A^*=A$) admiten una descomposición unitaria análoga; no basta que sean simétricas bajo transpuesta ordinaria.

Como $Q$ conserva la norma euclidiana, $\kappa_2(Q)=1$. Esta ventaja es tanto matemática como numérica: cambiar a la base propia no amplifica errores por el cambio de coordenadas. Esto no significa que cada autovector individual sea estable ante cualquier perturbación; si dos valores propios casi coinciden, una pequeña perturbación puede rotar mucho las direcciones correspondientes, como veremos en el laboratorio. Es más fiable examinar el autoespacio conjunto cuando existe degeneración o casi degeneración.

## 11. Formas cuadráticas, positividad y cociente de Rayleigh

Para $A$ simétrica y $x=Qc$, tenemos $x^TAx=\sum_i\lambda_i c_i^2$. Por definición, $A$ es definida positiva si $x^TAx>0$ para todo $x\ne0$, semidefinida positiva si $x^TAx\ge0$. La expresión anterior muestra que la primera condición equivale a $\lambda_i>0$ para todo $i$ y la segunda a $\lambda_i\ge0$. La necesidad se ve tomando $x=v_i$; la suficiencia se deduce de que los cuadrados no son negativos y algún coeficiente es no nulo. También se clasifican las matrices negativas e indefinidas por los signos del espectro. Esta clasificación se utilizará en optimización para estudiar la curvatura de funciones dos veces diferenciables.

El cociente de Rayleigh de una matriz simétrica se define para $x\ne0$:

$$\mathcal R_A(x)=\frac{x^TAx}{x^Tx}=\frac{\sum_i\lambda_i c_i^2}{\sum_i c_i^2}.$$

La segunda expresión es una media ponderada de los autovalores, con pesos no negativos que suman uno. Así $\lambda_{\min}\le\mathcal R_A(x)\le\lambda_{\max}$. Los extremos se alcanzan en los autoespacios correspondientes. La igualdad en el extremo máximo exige que todos los coeficientes asociados a autovalores estrictamente menores sean cero. No es necesario usar cálculo diferencial para demostrar esta propiedad una vez conocido el teorema espectral.

**Ejemplo resuelto 6.** Para $A=\begin{pmatrix}3&1\\1&3\end{pmatrix}$, $\lambda_{\min}=2$, $\lambda_{\max}=4$. Con $x=(2,1)^T$, $Ax=(7,5)^T$ y $x^TAx=19$, $x^Tx=5$. El cociente es $3.8$ y se encuentra en el intervalo previsto. La curva $x^TAx=1$ es una elipse: sus semiejes en las direcciones propias miden $1/2$ y $1/\sqrt2$. El autovalor mayor corresponde al semieje más corto, porque la forma crece más rápidamente en esa dirección. No confundas este resultado con la elipse de covarianza $x^TC^{-1}x=1$, cuyos semiejes crecen con $\sqrt{\lambda_i(C)}$ si $C$ es definida positiva.

En ML, si la pérdida cerca de un mínimo se aproxima por $L(\theta_*+\delta)=L(\theta_*)+\frac12\delta^TH\delta$, las direcciones de $H$ con autovalores grandes son direcciones de gran curvatura. Si $H$ es simétrica definida positiva, el descenso de gradiente exacto para esa cuadrática cumple $\delta_{k+1}=(I-\eta H)\delta_k$. Cada coordenada propia se multiplica por $1-\eta\lambda_i$. Para converger desde cualquier punto es necesario y suficiente que $|1-\eta\lambda_i|<1$ para todos, esto es $0<\eta<2/\lambda_{\max}$. Derivamos esta regla solo para una cuadrática fija y definida positiva, no para toda red neuronal; el Hessiano de una función general depende del punto y puede ser indefinido.

## 12. Proyectores espectrales y funciones de matrices

Si $A=Q\Lambda Q^T$ con $Q=(q_1,\ldots,q_n)$ ortogonal, al multiplicar por bloques se obtiene

$$A=\sum_{i=1}^n\lambda_i q_iq_i^T.$$

Cada $P_i=q_iq_i^T$ es un proyector ortogonal: $P_i^2=q_i(q_i^Tq_i)q_i^T=P_i$, $P_i^T=P_i$, y $P_iP_j=0$ cuando $i\ne j$. Además $\sum_iP_i=I$. Para un autovalor repetido, la suma de proyectores sobre las direcciones de ese autoespacio es independiente de la base ortonormal elegida: es la proyección ortogonal única al autoespacio. Por eso escribimos también $A=\sum_{\lambda\in\sigma(A)}\lambda P_{E_\lambda}$ agrupando por autovalor.

Para un polinomio $f$ se tiene $f(A)=Qf(\Lambda)Q^T$ por la regla de potencias y linealidad. Para una función analítica definida por una serie convergente como la exponencial, se justifica pasando al límite de las sumas parciales en dimensión finita. Para $A$ simétrica semidefinida positiva, definimos $A^{1/2}=Q\operatorname{diag}(\sqrt{\lambda_i})Q^T$. Es simétrica, semidefinida positiva, y su cuadrado es $A$. Si todos los autovalores son estrictamente positivos, existe también $A^{-1/2}$. Estas transformaciones serán útiles al estudiar métricas de masa y el blanqueamiento de datos. La descomposición de Cholesky y la SVD quedan para la Clase 08; no deben confundirse con la descomposición espectral, porque una factorización triangular y una diagonalización son objetos distintos.

**Ejemplo resuelto 7.** Con $A=\begin{pmatrix}2&1\\1&2\end{pmatrix}$, el proyector sobre $(1,1)/\sqrt2$ es $P_+=\tfrac12\begin{pmatrix}1&1\\1&1\end{pmatrix}$ y sobre $(1,-1)/\sqrt2$ es $P_-=\tfrac12\begin{pmatrix}1&-1\\-1&1\end{pmatrix}$. Los autovalores son $3,1$ respectivamente. Entonces $A^{1/2}=\sqrt3 P_++P_-$ y $e^{-tA}=e^{-3t}P_++e^{-t}P_-$. Si una temperatura inicial adimensional es $x_0=(1,0)^T$, la ecuación $\dot x=-Ax$ produce $x(t)=\frac12(e^{-3t}+e^{-t},e^{-3t}-e^{-t})^T$. Aquí la matriz es un ejemplo abstracto de sistema lineal; la segunda componente puede volverse negativa y no se interpreta como temperatura absoluta de un sistema pasivo de intercambio. Como desviaciones o variables generalizadas sí puede tener sentido.

## 13. Del oscilador simple a los modos normales

Recordemos el oscilador de la Clase 02: $m\ddot x+kx=0$, con $m>0,k>0$. Buscando soluciones $x(t)=a\cos(\omega t)+b\sin(\omega t)$ se obtiene $k-m\omega^2=0$, o $\omega^2=k/m$. El signo de $k$ es crucial: para $k<0$ las soluciones son exponenciales y el equilibrio es inestable. La frecuencia angular $\omega$ se mide en rad/s, la frecuencia ordinaria $f=\omega/(2\pi)$ en Hz; no identifiques autovalores de una matriz de rigidez con frecuencias sin considerar la masa.

Para un sistema de $n$ grados de libertad con pequeñas oscilaciones, alrededor del equilibrio estable escribimos la energía cinética $T=\frac12\dot x^TM\dot x$ y el potencial cuadrático $U=\frac12x^TKx$, con $M=M^T>0$ y $K=K^T$. Si $U$ proviene de un potencial suave, $K$ es el Hessiano en el equilibrio. Suponemos matrices constantes, fuerzas conservativas, ausencia de amortiguamiento y coordenadas independientes. La ecuación de Euler–Lagrange de $\mathcal L=T-U$ es

$$\frac{d}{dt}\left(\frac{\partial \mathcal L}{\partial\dot x}\right)-\frac{\partial\mathcal L}{\partial x}=M\ddot x+Kx=0.$$

La derivada respecto a $x$ de $\tfrac12x^TKx$ es $Kx$ porque $K$ es simétrica (en componentes aparece la suma de $K_{ij}$ y $K_{ji}$ dividida por dos). Buscamos movimientos de forma fija $x(t)=v\cos(\omega t+\phi)$. Al sustituir, queda $(K-\omega^2M)v\cos(\omega t+\phi)=0$. Para una oscilación no trivial, la identidad temporal exige

$$Kv=\lambda Mv,\qquad \lambda=\omega^2.$$

Es el **problema generalizado de autovalores**. El vector $v$ da proporciones entre desplazamientos, no amplitudes absolutas; éstas se fijan por condiciones iniciales. La ecuación característica es $\det(K-\lambda M)=0$. Si $M=mI$, podemos analizar $K/m$; si las masas difieren, $M^{-1}K$ generalmente no es simétrica en la geometría euclidiana. No uses `eigh(M^{-1}K)` como si lo fuera.

## 14. Teorema modal con masas distintas

Para $M$ simétrica definida positiva, el teorema espectral permite construir $M^{1/2}$ invertible y simétrica. Sea $u=M^{1/2}v$, entonces

$$M^{-1/2}KM^{-1/2}u=\lambda u.$$

La matriz $S=M^{-1/2}KM^{-1/2}$ es simétrica porque al transponer se invierte el orden y los factores extremos son iguales. Por el teorema espectral, existe una base ortonormal $U$ con $U^TSU=\Lambda$. Define $V=M^{-1/2}U$. Sus columnas satisfacen $Kv_i=\lambda_i Mv_i$ y

$$V^TMV=I,\qquad V^TKV=\Lambda.$$

Estas igualdades son consecuencia directa de sustituir $V$ y de $U^TU=I$. Si $K$ es semidefinida positiva, $u^TSu=(M^{-1/2}u)^TK(M^{-1/2}u)\ge0$; por tanto los $\lambda_i$ son no negativos. Si $K$ es indefinida aparecerán modos con $\lambda<0$, correspondientes a inestabilidad. Otra prueba de ortogonalidad para autovalores distintos usa $v_i^TKv_j=\lambda_jv_i^TMv_j$ y la simetría de $K$ y $M$ para intercambiar índices: $(\lambda_j-\lambda_i)v_i^TMv_j=0$. La ortogonalidad relevante es la inducida por $M$, no necesariamente la euclidiana. Para autovalores repetidos se puede elegir una base ortonormal en esa métrica.

Al introducir coordenadas modales $x=Vq$, se cumple $q=V^TMx$ (de $V^TMV=I$ se deduce que $V^TM$ es la inversa de la matriz cuadrada $V$). Multiplica $MV\ddot q+KVq=0$ por $V^T$ para obtener $\ddot q+\Lambda q=0$. Cada coordenada evoluciona independientemente. Para $\lambda_i>0$, $q_i(t)=q_i(0)\cos(\omega_i t)+\dot q_i(0)\sin(\omega_i t)/\omega_i$. Para $\lambda_i=0$, la solución es $q_i(0)+\dot q_i(0)t$. Para $\lambda_i<0$, usa $\alpha=\sqrt{-\lambda_i}$ y funciones hiperbólicas $q_i(0)\cosh(\alpha t)+\dot q_i(0)\sinh(\alpha t)/\alpha$. No dividas por una frecuencia nula.

La energía se separa en $E=\tfrac12\sum_i(\dot q_i^2+\lambda_i q_i^2)$. Derivando, $\dot E=\sum_i\dot q_i(\ddot q_i+\lambda_i q_i)=0$. En un sistema estable cada término es no negativo. Para una masa en kg, los vectores normalizados respecto de $M$ tienen unidades $\mathrm{kg}^{-1/2}$ si se escoge $V^TMV=I$ adimensional; entonces $q$ tiene unidades $\sqrt{\mathrm{kg}}\,\mathrm m$. El producto $Vq$ siempre recupera desplazamientos en metros. Las masas y unidades no desaparecen al diagonalizar, se incorporan a las coordenadas.

## 15. Ejemplo resuelto 8: dos masas iguales unidas por tres resortes

Imagina dos bloques de masa $m=1\,\mathrm{kg}$ sobre una superficie sin fricción. Cada uno está unido a una pared por un resorte $k=4\,\mathrm{N/m}$, y ambos se conectan entre sí por otro resorte de igual constante. Los desplazamientos $x_1,x_2$ se miden hacia la derecha desde el equilibrio. El potencial es $U=\tfrac12kx_1^2+\tfrac12k(x_2-x_1)^2+\tfrac12kx_2^2$. Expandiendo: $U=\tfrac12x^T Kx$, donde

$$M=I\;\mathrm{kg},\qquad K=\begin{pmatrix}8&-4\\-4&8\end{pmatrix}\;\mathrm{N/m}.$$

La ecuación característica es $(8-\lambda)^2-16=0$, de donde $\lambda_1=4$ y $\lambda_2=12$ en $\mathrm{s^{-2}}$. El primer autoespacio está generado por $(1,1)^T$ porque $(K-4I)v=0$ exige $x_1=x_2$. El segundo por $(1,-1)^T$. El modo en fase no estira el resorte central y tiene menor frecuencia; el modo en oposición lo estira más y tiene mayor rigidez efectiva. Las frecuencias angulares son $2$ y $2\sqrt3\approx3.4641\,\mathrm{rad/s}$, y las ordinarias $1/\pi\approx0.3183$ y $\sqrt3/\pi\approx0.5513\,\mathrm{Hz}$. El signo de cada autovector se puede invertir sin cambiar la física.

Toma $x(0)=(0.1,0)^T\,\mathrm m$, $\dot x(0)=0$. Con $V=\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}$ en valores numéricos SI, $q(0)=V^TMx(0)=(0.1/\sqrt2,0.1/\sqrt2)^T$. Entonces

$$x_1(t)=0.05[\cos(2t)+\cos(2\sqrt3 t)],\quad x_2(t)=0.05[\cos(2t)-\cos(2\sqrt3 t)].$$

Las condiciones iniciales se verifican sustituyendo $t=0$ y derivando. Inicialmente $T=0$, $U=\frac12(8)(0.1)^2=0.04\,\mathrm J$. Cada energía modal vale $\tfrac12\lambda_i(0.1/\sqrt2)^2$, es decir $0.01$ y $0.03\,\mathrm J$. Su suma es $0.04\,\mathrm J$ para todo tiempo. Aunque ambos bloques muestran superposición de frecuencias, las coordenadas modales son oscilaciones puras. Un experimento que excite solo $x(0)\propto(1,1)$ no revelará el modo antisimétrico: el espectro observado depende de cómo se excite y se mida el sistema.

## 16. Ejemplo resuelto 9: masas desiguales y un modo rígido

Toma el mismo sistema de tres resortes, pero con $m_1=1\,\mathrm{kg}$ y $m_2=2\,\mathrm{kg}$. Se conserva $K$ y ahora $M=\operatorname{diag}(1,2)$. Expande el determinante:

$$\det(K-\lambda M)=(8-\lambda)(8-2\lambda)-16=2\lambda^2-24\lambda+48.$$

Al dividir por dos, $\lambda^2-12\lambda+24=0$, cuyas raíces son $6\pm2\sqrt3$. Los vectores se obtienen de $(8-\lambda)v_1-4v_2=0$: si $v_1=1$, $v_2=(8-\lambda)/4$. Para normalizarlos en la métrica de masa, divide por $\sqrt{1+2v_2^2}$. Para los dos valores, el producto de las razones de componentes es $(8-\lambda_-)(8-\lambda_+)/16=-1/2$. Así, el producto interno de masa de los vectores sin normalizar es $1+2(-1/2)=0$; su producto interno euclidiano es $1-1/2=1/2$. Esto demuestra con números por qué no debemos exigir ortogonalidad euclidiana. Las frecuencias se obtienen como raíces positivas, aproximadamente $1.5924$ y $3.0764\,\mathrm{rad/s}$.

Ahora elimina los resortes a las paredes y conserva solo el central $k=4$. Resulta $K=4\begin{pmatrix}1&-1\\-1&1\end{pmatrix}$. El vector $(1,1)^T$ pertenece al núcleo y su valor propio generalizado es cero: ambos bloques trasladados igual no alteran la longitud del resorte. El segundo modo puede elegirse $(2,-1)^T$, que cumple $K(2,-1)^T=6M(2,-1)^T$, por lo que $\omega=\sqrt6\,\mathrm{rad/s}$. Si la velocidad inicial de ambos bloques es común y no hay desplazamiento relativo, todo el sistema se traslada con velocidad constante. El modo cero es una simetría física, no un fallo del solver. Un valor pequeño ligeramente negativo debido al redondeo puede tratarse como cero si existe justificación mediante la escala del problema y el residuo. Un negativo significativo no debe truncarse: indicaría inestabilidad, errores de signo o un modelo que no corresponde a un equilibrio estable.

## 17. Cadena de masas y operadores discretos

Para $n$ masas iguales unidas por resortes de constante $k$, con extremos fijos en $x_0=x_{n+1}=0$, la fuerza sobre la masa $j$ es $-k(2x_j-x_{j-1}-x_{j+1})$. En forma matricial, $K=kL_n$ donde $L_n$ es tridiagonal con $2$ en la diagonal y $-1$ en las sub/superdiagonales. Propón el patrón $v_j^{(r)}=\sin(j\theta_r)$, $j=1,\ldots,n$. El extremo izquierdo se satisface automáticamente. El derecho exige $\sin((n+1)\theta_r)=0$, de modo que $\theta_r=r\pi/(n+1)$ para $r=1,\ldots,n$. Usando la identidad $\sin((j+1)\theta)+\sin((j-1)\theta)=2\sin(j\theta)\cos\theta$,

$$ (L_nv^{(r)})_j=2(1-\cos\theta_r)v_j^{(r)},\quad \lambda_r=\frac{4k}{m}\sin^2\frac{r\pi}{2(n+1)}.$$

Estos valores son estrictamente crecientes porque los argumentos pertenecen a $(0,\pi/2)$. Así las $n$ direcciones no nulas son independientes; por simetría son ortogonales. Para un ejemplo con $n=3$ y $k/m=1\,\mathrm{s^{-2}}$, los valores son $2-\sqrt2,2,2+\sqrt2\,\mathrm{s^{-2}}$. El patrón fundamental tiene todos los desplazamientos del mismo signo, el segundo tiene el centro inmóvil, el tercero alterna signos. Al aumentar $n$ hay más modos y las formas se asemejan a ondas estacionarias. El laboratorio comprobará la fórmula y dibujará patrones con sus nodos y condiciones de frontera.

Esta matriz también surge al discretizar el operador diferencial $-d^2/ds^2$ en el intervalo $[0,\pi]$ con extremos de Dirichlet. En una malla $s_j=jh$, $h=\pi/(n+1)$, la diferencia central de segundo orden es $(f_{j+1}-2f_j+f_{j-1})/h^2$. Se obtiene $L_n/h^2$ y los valores propios discretos $\lambda_r^{(h)}=4h^{-2}\sin^2(rh/2)$. Para cada $r$ fijo, $\sin(rh/2)=rh/2-(rh/2)^3/6+O(h^5)$, por tanto

$$\lambda_r^{(h)}=r^2-\frac{r^4h^2}{12}+O(h^4).$$

Converge al valor $r^2$ del problema continuo. El signo de la corrección muestra que para esta discretización las frecuencias cuadradas bajas se subestiman. No esperes el mismo orden de precisión para modos que crecen con $n$ hasta el límite de resolución. Esta es la conexión concreta con Calin §2.10: allí se considera el problema continuo y se buscan funciones propias normalizadas con redes neuronales. Aquí construimos la solución de referencia por diferencias finitas, sin entrenar redes todavía. La malla interior y el peso de integración $h$ serán necesarios si queremos comparar normas discretas y continuas. Con datos experimentales, la resolución espacial limitará qué modos se distinguen.

## 18. Ejemplo resuelto 10: operador cuántico de dos niveles

En mecánica cuántica, un observable en dimensión finita se representa por una matriz hermítica y sus autovalores son posibles resultados de medida. Tomemos un Hamiltoniano real simétrico $H=\begin{pmatrix}E_0&g\\g&E_0\end{pmatrix}$, donde $E_0,g$ tienen unidades de energía. Es un modelo de dos estados acoplados, no una descripción universal de un átomo. Los valores son $E_\pm=E_0\pm g$, con estados normalizados $v_\pm=(1,\pm1)^T/\sqrt2$. Para $g\ne0$ la degeneración de los estados no acoplados se rompe por una separación de magnitud $2|g|$.

La ecuación de Schrödinger dependiente del tiempo $i\hbar\dot\psi=H\psi$ admite solución $\psi(t)=\sum_{\pm}c_\pm e^{-iE_\pm t/\hbar}v_\pm$. Si $\psi(0)=(1,0)^T$, $c_+=c_-=1/\sqrt2$. Sustituyendo y usando las identidades de Euler se obtiene

$$\psi(t)=e^{-iE_0t/\hbar}\binom{\cos(gt/\hbar)}{-i\sin(gt/\hbar)}.$$

Las probabilidades de medir los estados de la base original son $\cos^2(gt/\hbar)$ y $\sin^2(gt/\hbar)$; suman uno en todo instante. Al contrario de la dinámica mecánica de segundo orden, aquí la frecuencia de fase es $E/\hbar$ y puede cambiar por una fase global sin cambiar las probabilidades. Los autovalores energéticos no son $\omega^2$. El laboratorio utilizará unidades adimensionales $\hbar=1$ explícitamente, comparando la solución analítica con la exponencial matricial y comprobando la norma con el producto interno hermítico. Esto prepara la simulación de operadores de mayor tamaño.

## 19. Covarianza y PCA: primera conexión con los datos

Sea $X\in\mathbb R^{N\times d}$ una matriz de mediciones, filas como observaciones y columnas como variables. Centra cada característica con su media de entrenamiento $\mu$. Llama $X_c=X-\mathbf1\mu^T$. Adoptamos covarianza muestral $C=X_c^TX_c/(N-1)$ para $N>1$ (MML emplea en el capítulo 10 una convención con divisor $N$; la dirección propia no cambia, pero los valores se escalan). La matriz es simétrica y semidefinida positiva, pues $w^TCw=\|X_cw\|^2/(N-1)\ge0$. Por tanto admite una base ortonormal de autovectores con autovalores no negativos. El número de valores estrictamente positivos coincide con el rango de $X_c$; al centrar, las filas suman cero, así que el rango no supera $\min(d,N-1)$.

La varianza muestral de los datos proyectados sobre una dirección unitaria $w$ es precisamente $w^TCw$, porque la proyección centrada tiene media cero. Por el cociente de Rayleigh, la máxima varianza se obtiene en un autovector de $\lambda_{\max}$. Para buscar otra dirección ortogonal a la primera, restringimos la búsqueda a su complemento ortogonal; por el teorema espectral, el mayor valor restante es el siguiente autovalor. Repetimos el argumento para obtener las componentes principales. Este criterio de máxima varianza tiene una interpretación geométrica complementaria: el error cuadrático de reconstrucción al proyectar sobre los primeros $r$ autovectores es la suma de los autovalores descartados multiplicada por $N-1$. En efecto, cada fila centrada se descompone ortogonalmente y la suma de los cuadrados de las coordenadas de cada dirección vale $(N-1)\lambda_i$. En la futura unidad de ML estudiaremos validación, elección de dimensión y SVD para evitar formar explícitamente una covarianza mal condicionada.

**Ejemplo resuelto 11.** Supón dos características centradas y expresadas en unidades comparables con $C=\begin{pmatrix}4&3\\3&4\end{pmatrix}$. Los valores propios son $7,1$. Las direcciones son $(1,1)/\sqrt2$ y $(1,-1)/\sqrt2$. La primera explica $7/(7+1)=87.5\%$ de la varianza total, la segunda $12.5\%$. Proyectar a una sola dimensión elimina la coordenada antisimétrica. Para un dato centrado $(3,1)^T$, su coordenada principal es $4/\sqrt2$; la reconstrucción de rango uno es $(2,2)^T$ y el residuo $(1,-1)^T$, ortogonal a la primera dirección. El error cuadrático de ese dato es $2$; el valor propio descartado es una varianza promedio y no tiene por qué coincidir con el error de cada observación.

Si las columnas son voltios y temperaturas, una covarianza sin tratamiento de unidades puede dar predominio a la variable con escala numérica mayor. Estandarizar con parámetros de entrenamiento cambia la métrica y por tanto las direcciones principales. PCA no identifica automáticamente causas físicas; maximizar varianza puede preservar ruido de alta amplitud. En datos de oscilación, los modos mecánicos y los autovectores de la covarianza solo coinciden bajo condiciones adicionales, por ejemplo excitaciones modales no correlacionadas en coordenadas adecuadas y varianzas distintas. En el laboratorio generaremos datos sintéticos y verificaremos la varianza proyectada y la reconstrucción; no usaremos observaciones de prueba para aprender las direcciones.

## 20. Métodos numéricos: iteración de la potencia y diagnóstico

Para calcular el autovector dominante de una matriz diagonalizable, supongamos que existe un único autovalor de mayor módulo, $|\lambda_1|>|\lambda_j|$ para $j>1$, con $\lambda_1\ne0$. Descompón $x_0=\sum_i c_iv_i$, con $c_1\ne0$. Por linealidad,

$$A^kx_0=\lambda_1^k\left(c_1v_1+\sum_{j>1}c_j(\lambda_j/\lambda_1)^k v_j\right).$$

Los cocientes de módulo menor que uno se atenúan exponencialmente; la dirección converge al autoespacio dominante. Si $\lambda_1<0$, las iteraciones normalizadas pueden alternar signo, aunque la recta converge. Para matrices simétricas con semilla no ortogonal al modo dominante, es suficiente multiplicar y normalizar en cada paso para evitar crecimiento descontrolado. Una estimación del autovalor se obtiene con el cociente de Rayleigh $x^TAx/(x^Tx)$. La rapidez depende del cociente espectral y del coeficiente inicial; si el vector inicial pertenece exactamente a un autoespacio distinto, no descubrirá el dominante en aritmética exacta. Cuando el mayor módulo está repetido, la demostración ya no garantiza convergencia a una dirección única.

Para verificar un par calculado $(\hat\lambda,\hat v)$, usa el residuo $r=A\hat v-\hat\lambda\hat v$. Una medida adimensional es

$$\eta=\frac{\|r\|_2}{(\|A\|_2+|\hat\lambda|)\|\hat v\|_2},$$

si el denominador es positivo. Si $A=0$ y $\hat\lambda=0$, el residuo exacto es cero. Para un problema generalizado sustituimos $r=K\hat v-\hat\lambda M\hat v$ y el denominador por $(\|K\|_2+|\hat\lambda|\|M\|_2)\|\hat v\|_2$. Usamos el mismo sistema de unidades y escalas para las comprobaciones. Para una matriz simétrica con $\|\hat v\|=1$ y $\hat\lambda$ real, expandir $\hat v=Qc$ da $\|r\|_2^2=\sum_i |\lambda_i-\hat\lambda|^2c_i^2\ge\min_i|\lambda_i-\hat\lambda|^2$. Así hay por lo menos un autovalor a distancia no mayor que el residuo. La cota no asegura un autovector preciso si el espectro es casi degenerado.

**Ejemplo resuelto 12 (sensibilidad).** Sean $A=\operatorname{diag}(1,1+\epsilon)$ y $\tilde A=A+\begin{pmatrix}0&\epsilon\\\epsilon&0\end{pmatrix}$, con $\epsilon>0$. La perturbación tiene norma $\epsilon$ pero la dirección propia superior de $\tilde A$ es independiente de $\epsilon$: restando $I$ y dividiendo por $\epsilon$ obtenemos $\begin{pmatrix}0&1\\1&1\end{pmatrix}$. Su autovalor superior es $(1+\sqrt5)/2$ y su autovector proporcional a $(1,(1+\sqrt5)/2)^T$. El ángulo con $e_2$ es $\arctan(2/(1+\sqrt5))\approx31.7^\circ$. Incluso una perturbación diminuta gira las direcciones en un ángulo finito porque el salto espectral también es diminuto. Comparar columnas de dos solvers sin ajustar signos y subespacios es una prueba poco informativa. Para grupos de valores repetidos se comparan proyectores de los subespacios completos.

Con NumPy usa `np.linalg.eigh(A)` para matrices reales simétricas o hermíticas (autovalores ordenados ascendentemente), `np.linalg.eig(A)` para matrices generales (sin orden garantizado) y `scipy.linalg.eigh(K, M)` para el problema generalizado simétrico con $M$ definida positiva. Los autovectores se devuelven en columnas. Para ejercicios exactos de pequeño tamaño, SymPy permite obtener polinomios y bases sin redondear. No construyas polinomios característicos de alto grado para resolver espectros numéricos generales; el cálculo de raíces es sensible y existen algoritmos específicos más adecuados. Iteración de la potencia es una herramienta pedagógica y una opción cuando basta una dirección dominante y el producto matriz-vector es barato; no sustituye a un solver de espectro completo. Para matrices grandes dispersas, como mallas físicas, pueden emplearse métodos iterativos de Krylov; no cubriremos sus demostraciones aún.

## 21. Laboratorios, proyecto integrador y protocolo de verificación

Abre [laboratorio.ipynb](laboratorio.ipynb) con el kernel del entorno IRBIS ML. Los seis bloques A–F son autocontenidos dentro de un único cuaderno. Antes de ejecutar cada uno, estima manualmente al menos un resultado. A compara el cálculo exacto con la geometría de transformaciones y matrices defectivas; B demuestra numéricamente positividad, iteración de la potencia y sensibilidad; C resuelve dos masas iguales y verifica energía y condiciones iniciales; D aborda masas distintas, un modo rígido y la integración numérica de las ecuaciones; E verifica cadenas discretas y la convergencia a funciones propias de Dirichlet; F estudia un Hamiltoniano de dos niveles y PCA con datos sintéticos. Se emplean semillas fijas para reproducibilidad y los gráficos incluyen unidades cuando corresponde. La biblioteca SciPy ya forma parte del entorno del curso. No se necesita ningún dato externo ni conexión a internet.

**Proyecto integrador:** diseña un sistema de cuatro masas positivas unidas por resortes lineales, con extremos fijos. Elige masas entre 0.5 y 2 kg y rigideces entre 2 y 20 N/m. Construye $M$ diagonal y $K$ sumando a cada par de nodos el bloque $k\begin{pmatrix}1&-1\\-1&1\end{pmatrix}$, y a cada nodo conectado a pared su rigidez en la diagonal. Justifica que la energía potencial es una suma de cuadrados. Obtén los valores y formas propias con `scipy.linalg.eigh`, verifica $V^TMV$ y $V^TKV$ y los residuos escalados. Excita dos modos a la vez y reconstruye el desplazamiento temporal. Compara con `solve_ivp` usando tolerancias declaradas. Elimina luego los dos resortes a pared y explica la aparición del modo rígido. Perturba una masa un 1 % y calcula el cambio relativo de frecuencias no nulas (no dividas por cero). Discute si tu elección de condiciones iniciales excita todos los modos; mide en un solo nodo y explica qué información pierdes si algún modo tiene allí un nodo de amplitud cero. Entrega una memoria con modelo, supuestos, unidades, código, figuras, verificación y conclusiones. Distingue resultados simulados de datos reales. No basta que el gráfico «se vea correcto»: la comprobación energética y los residuos son obligatorios.

## 22. Formulario, glosario y errores frecuentes

| Concepto | Relación | Hipótesis |
|---|---|---|
| Ecuación propia | $Av=\lambda v,\ v\ne0$ | Matriz cuadrada |
| Autoespacio | $E_\lambda=\ker(A-\lambda I)$ | Sobre el cuerpo elegido |
| Polinomio | $p_A(t)=\det(tI-A)$ | Raíces contadas con multiplicidad |
| Diagonalización | $A=PDP^{-1}$ | Base de autovectores |
| Teorema espectral | $A=Q\Lambda Q^T$ | Real simétrica |
| Rayleigh | $x^TAx/(x^Tx)$ | $x\ne0$, extremos si simétrica |
| Modos mecánicos | $Kv=\omega^2 Mv$ | Conservativo, $M>0$, estable si $K\ge0$ |
| Normalización modal | $V^TMV=I$ | Base generalizada simétrica |
| Coordenadas | $q=V^TMx$ | Normalización anterior |
| PCA | $C=X_c^TX_c/(N-1)$ | $N>1$, centrado de entrenamiento |

Glosario: eigenvalue (autovalor), eigenvector (autovector), eigenspace (autoespacio), eigendecomposition (descomposición propia o espectral cuando procede), defective matrix (matriz defectiva), spectral radius (radio espectral), Rayleigh quotient (cociente de Rayleigh), normal mode (modo normal), stiffness matrix (matriz de rigidez), mass matrix (matriz de masa), spectral gap (separación espectral), covariance (covarianza), principal component (componente principal).

Errores frecuentes: (i) aceptar el vector cero como autovector; (ii) deducir independencia solo porque los vectores son distintos; (iii) confundir multiplicidad algebraica con geométrica; (iv) usar transpuesta en lugar de inversa para una base no ortonormal; (v) declarar toda matriz real diagonalizable sobre reales; (vi) aplicar `eigh` a una matriz general; (vii) interpretar $\lambda$ como Hz sin raíz ni división por $2\pi$; (viii) descartar un modo nulo sin explicar sus condiciones de frontera; (ix) normalizar con la métrica incorrecta; (x) confiar en un residuo pequeño sin estudiar separación espectral; (xi) considerar el signo de un autovector como una predicción única; (xii) aprender covarianza con datos de prueba. Revisa estos puntos después de cada práctica. Una vez concluyas [ejercicios.ipynb](ejercicios.ipynb), contrasta con [soluciones.ipynb](soluciones.ipynb) y realiza la [evaluación](evaluacion.md) sobre 20 puntos sin consultar la clave hasta terminar. La Clase 08 continuará con Cholesky, SVD, pseudoinversa, rango efectivo y aproximaciones de bajo rango.
