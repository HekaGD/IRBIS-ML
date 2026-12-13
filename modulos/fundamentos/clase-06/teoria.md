# Clase 06 · Geometría y transformaciones lineales

**IRBIS ML — Módulo I, Unidad 3. Edición universitaria extendida.** Tiempo sugerido: 12–14 horas, distribuidas en tres sesiones. Requisitos: clases 03 y 05, sistemas lineales, bases, rango y manejo de NumPy. En esta clase trabajaremos principalmente sobre espacios vectoriales reales de dimensión finita. La extensión a funciones y números complejos será explícita; autovalores y SVD se reservarán para las clases siguientes.

## 0. Ruta de estudio

Al finalizar, debes poder demostrar que una aplicación es lineal, construir su matriz desde bases arbitrarias, transformar coordenadas sin confundir el objeto con su representación, demostrar Cauchy–Schwarz y la desigualdad triangular euclidiana, construir bases ortonormales, deducir proyectores y utilizar mínimos cuadrados con QR. En física, aprenderás a separar componentes de fuerzas, interpretar energías cuadráticas, rotar coordenadas y extraer señales de una mezcla mediante proyecciones. En ML, reconocerás por qué una capa afín no es estrictamente lineal y por qué la geometría del espacio de características influye en las predicciones.

| Sesión | Horas | Trabajo |
|---|---:|---|
| A | 4 | Transformaciones, coordenadas, matrices y rotaciones |
| B | 4 | Productos internos, normas, ángulos, ortogonalidad, Gram–Schmidt |
| C | 4–6 | Proyecciones, mínimos cuadrados, laboratorios y evaluación |

Fuente principal: Deisenroth, Faisal y Ong, *Mathematics for Machine Learning* (MML), §§2.7–2.8, pp. 48–63, y capítulo 3, pp. 70–95 de la paginación impresa del borrador suministrado. Complemento: Zhang et al., *Dive into Deep Learning*, §§2.3.8–2.3.11. Las demostraciones reconstruidas, los ejemplos de física y el tratamiento computacional con QR son ampliaciones didácticas propias. Lee las secciones al avanzar; no es necesario memorizar todo el capítulo antes de empezar.

## 1. Del espacio vectorial a la geometría

En la Clase 05 estudiamos qué vectores pueden generarse a partir de otros. Esa estructura algebraica permite sumar vectores, multiplicarlos por escalares y resolver restricciones. Sin embargo, no nos dice cómo medir longitudes ni ángulos. Un espacio vectorial, por sí solo, no lleva un producto interno privilegiado. Por ejemplo, un vector de parámetros $(a,b)$ podría representar una posición y una velocidad, con unidades distintas. La suma de sus cuadrados no tendría significado físico inmediato sin una elección de escalas.

Considera una fuerza en un plano. Si conocemos sus coordenadas cartesianas, podemos calcular el trabajo sobre un desplazamiento. Pero si medimos la misma fuerza respecto a dos ejes oblicuos, las componentes cambian; el trabajo físico no. El desafío consiste en distinguir el objeto geométrico de sus coordenadas y transformar también la regla de medición. Esto evita errores que aparecerían tanto al cambiar de sistema de referencia como al procesar datos de sensores.

Usaremos $V,W$ para espacios vectoriales, $x\in V$ para el objeto, $[x]_B$ para su columna de coordenadas en la base ordenada $B$ y $A$ para una matriz. La transpuesta es $A^T$. Cuando todos los vectores estén expresados en una base cartesiana ortonormal, omitiremos el subíndice de coordenadas. Una matriz puede representar una colección de vectores o una aplicación lineal; identifica siempre cuál de las dos interpretaciones corresponde.

## 2. Aplicaciones lineales: definición y consecuencias

Sean $V,W$ espacios sobre $\mathbb R$. Una función $T:V\to W$ es lineal si, para cualesquiera $x,y\in V$ y $a,b\in\mathbb R$,

$$
T(ax+by)=aT(x)+bT(y).
$$

Esta condición equivale a aditividad y homogeneidad. En efecto, tomando $a=b=1$ se obtiene aditividad, y tomando $b=0$ se obtiene homogeneidad. Recíprocamente, aplicar aditividad a $ax$ y $by$, y luego homogeneidad, recupera la definición. Por homogeneidad con $a=0$, $T(0)=0$. La condición es necesaria pero insuficiente: $T(x)=x^2$ sobre $\mathbb R$ satisface $T(0)=0$, pero $T(2)=4\ne 2T(1)=2$.

Por inducción, si $T$ es lineal, preserva cualquier combinación lineal finita:

$$
T\left(\sum_{j=1}^n c_jv_j\right)=\sum_{j=1}^n c_jT(v_j).
$$

Para $n=1$ es homogeneidad; si vale para $n$, separamos el último término de la suma de $n+1$ y aplicamos aditividad. Esto explica por qué conocer las imágenes de una base basta para conocer la transformación completa. No hace falta conocer la imagen de infinitos vectores.

**Ejemplo resuelto 1.** Sea $T(x,y,z)=(2x-y,z+x)$. Para $u=(1,0,2)$ y $v=(0,3,-1)$, $T(u)=(2,3)$ y $T(v)=(-3,-1)$. Con coeficientes 2 y -1, $2u-v=(2,-3,5)$; $T(2u-v)=(7,7)=2T(u)-T(v)$. La verificación de este par ilustra el comportamiento, pero no demuestra linealidad global. La demostración general consiste en sustituir $au+bv$ y distribuir los coeficientes en cada componente, lo cual funciona porque ambas componentes son combinaciones lineales sin término constante.

Una derivada es también lineal: para funciones diferenciables, $(af+bg)'=af'+bg'$. En cambio, $f\mapsto f^2$ es no lineal, pues $(f+g)^2$ contiene $2fg$. La ecuación del oscilador $m\ddot x+kx=0$ es lineal en la función $x$ cuando $m,k$ son constantes. Si $x_1,x_2$ son soluciones, cualquier combinación lineal también lo es. Esto no implica que un modelo sea lineal en todos sus parámetros: $\sin(\omega t)$ es no lineal en $\omega$.

## 3. Coordenadas y matriz de una transformación

Sean $B=(b_1,\ldots,b_n)$ base de $V$ y $C=(c_1,\ldots,c_m)$ base de $W$. Todo $x\in V$ admite coordenadas únicas $x=\sum_j\xi_jb_j$. Escribimos $[x]_B=(\xi_1,\ldots,\xi_n)^T$. La matriz de $T$ respecto a $B,C$ se define por sus columnas:

$$
A=[T]_{C\leftarrow B}=\begin{pmatrix}[T(b_1)]_C&\cdots &[T(b_n)]_C\end{pmatrix}.
$$

**Demostración del teorema de representación.** Por linealidad, $T(x)=\sum_j\xi_jT(b_j)$. Al expresar cada imagen en $C$ y agrupar coordenadas, el coeficiente de $c_i$ es $\sum_j A_{ij}\xi_j$. Por tanto $[T(x)]_C=A[x]_B$. Recíprocamente, dada cualquier matriz $A\in\mathbb R^{m\times n}$, definimos una aplicación mediante esa igualdad; es lineal porque la multiplicación matricial distribuye sumas y escalares. Es única porque dos aplicaciones que coinciden sobre una base coinciden sobre cualquier combinación de sus elementos. Así, fijadas las bases, existe una correspondencia biyectiva entre aplicaciones lineales y matrices de tamaño $m\times n$.

Para el ejemplo 1, con bases canónicas, las columnas son $T(e_1)=(2,1)$, $T(e_2)=(-1,0)$, $T(e_3)=(0,1)$. Luego

$$
A=\begin{pmatrix}2&-1&0\\1&0&1\end{pmatrix}.
$$

Multiplicar $A(2,-3,5)^T$ da $(7,7)^T$. Observa que las dos dimensiones no tienen por qué coincidir. La matriz tiene dos filas por la dimensión del codominio y tres columnas por la del dominio. La transformación no puede ser inyectiva porque una dimensión de información se pierde, como veremos enseguida.

## 4. Composición, inversa, imagen y núcleo

Sean $T:V\to W$, $S:W\to U$ lineales. La composición es lineal porque $S(T(ax+by))=aS(T(x))+bS(T(y))$. Si las bases intermedias coinciden y las matrices son $A$ y $D$, entonces

$$
[S\circ T]=DA.
$$

El factor derecho actúa primero. Si los datos vienen en una base distinta de la esperada por $S$, primero hay que transformar las coordenadas intermedias. No se puede intercambiar el orden por conveniencia.

La imagen es $\operatorname{im}T=\{T(x):x\in V\}$ y el núcleo $\ker T=\{x:T(x)=0\}$. Son subespacios: la imagen contiene el cero y es cerrada por combinaciones lineales porque $aT(x)+bT(y)=T(ax+by)$; el núcleo lo es porque aplicar $T$ a una combinación de sus elementos da cero. De la Clase 05 recordamos $\dim V=\dim\ker T+\dim\operatorname{im}T$.

**Proposición.** $T$ es inyectiva si y solo si $\ker T=\{0\}$. Si es inyectiva, $T(x)=T(0)$ implica $x=0$. Si el núcleo es trivial y $T(x)=T(y)$, entonces $T(x-y)=0$, por lo que $x=y$. Es sobreyectiva si su imagen coincide con $W$. Una aplicación lineal biyectiva tiene inversa lineal: dados $u=T(x),v=T(y)$, $T^{-1}(au+bv)=T^{-1}(T(ax+by))=ax+by$. Un isomorfismo preserva la estructura vectorial, pero no necesariamente longitudes. Un endomorfismo tiene dominio y codominio iguales; un automorfismo es un endomorfismo biyectivo.

En el ejemplo 1, resolver $2x-y=0$, $x+z=0$ produce $y=2x,z=-x$. Por tanto $\ker T=\operatorname{span}\{(1,2,-1)\}$, y el rango vale 2, igual a la dimensión del codominio. Es sobreyectiva, no inyectiva. Una perturbación proporcional a $(1,2,-1)$ en los parámetros no modifica la salida. En un sensor con esa matriz, la dirección del núcleo es invisible: para recuperarla haría falta información adicional, no un algoritmo más sofisticado sobre las mismas mediciones.

## 5. Cambios de base: objeto frente a representación

Sea $B=(b_1,\ldots,b_n)$ base de $\mathbb R^n$, con columnas expresadas en la base canónica, y $P_B=[b_1\ \cdots\ b_n]$. Por la definición de coordenadas,

$$
x=P_B[x]_B,\qquad [x]_B=P_B^{-1}x.
$$

$P_B$ es invertible porque sus columnas son una base. Si $D$ es otra base, $P_D[x]_D=P_B[x]_B$, de donde

$$
[x]_D=P_D^{-1}P_B[x]_B.
$$

La matriz de cambio de $B$ a $D$ es $P_D^{-1}P_B$, no $P_B^{-1}P_D$. La forma más segura de recordar el orden consiste en imaginar la ruta: primero reconstruimos el vector canónico y después calculamos sus coordenadas en la base de destino. En código, `np.linalg.solve(P_D, P_B @ x_B)` evita calcular inversas explícitas. Cuando $P_D$ es ortogonal, su inversa coincide con su transpuesta, pero para una base oblicua esto no vale.

**Ejemplo resuelto 2.** Supón $b_1=(1,1)$, $b_2=(1,0)$ y $x=(4,2)$. Buscamos $x=\alpha b_1+\beta b_2$. La segunda componente da $\alpha=2$; la primera, $\beta=2$. En consecuencia $[x]_B=(2,2)$. Si los números $(2,2)$ se interpretaran como coordenadas cartesianas, representarían otro vector. El objeto físico original tiene longitud $\sqrt{20}$, no $\sqrt8$.

Sea ahora $A$ la matriz canónica de $T: \mathbb R^n\to\mathbb R^m$. En base $B$ del dominio y $C$ del codominio,

$$
[T]_{C\leftarrow B}=P_C^{-1}AP_B.
$$

**Demostración.** Para todo $\xi=[x]_B$, $x=P_B\xi$, $T(x)=AP_B\xi$ y $[T(x)]_C=P_C^{-1}AP_B\xi$. Como vale para todo $\xi$, la matriz es la indicada. En particular para un endomorfismo y una misma base en entrada y salida, $A_B=P_B^{-1}AP_B$. Esta relación se denomina semejanza. Preserva rango (multiplicar por matrices invertibles no cambia el rango), y también preserva el polinomio característico, asunto de la Clase 07. Si las bases son distintas en dominio y codominio se habla de equivalencia de matrices, que es una relación más general.

**Ejemplo resuelto 3.** Considera $A=\mathrm{diag}(2,1)$, $B=((1,1),(1,0))$. Entonces

$$
P_B=\begin{pmatrix}1&1\\1&0\end{pmatrix},\quad P_B^{-1}=\begin{pmatrix}0&1\\1&-1\end{pmatrix},\quad A_B=\begin{pmatrix}1&0\\1&2\end{pmatrix}.
$$

Calculamos $AP_B=\begin{pmatrix}2&2\\1&0\end{pmatrix}$ y multiplicamos por $P_B^{-1}$ a la izquierda. Para $[x]_B=(2,2)$, $A_B[x]_B=(2,6)$. Reconstruimos $P_B(2,6)^T=(8,2)^T$, exactamente $A(4,2)^T$. Los dos procedimientos no son dos fenómenos distintos, sino representaciones del mismo operador.

## 6. Aplicaciones afines y transformaciones en ML

Una aplicación afín tiene la forma $F(x)=Ax+b$. En general $F(0)=b\ne0$ y no es lineal. No obstante, preserva combinaciones afines: si $\sum_i\alpha_i=1$, entonces $F(\sum_i\alpha_ix_i)=\sum_i\alpha_iF(x_i)$. En efecto, el término constante de la suma del lado derecho es $(\sum_i\alpha_i)b=b$. Esto explica por qué las rectas y los segmentos se transforman en rectas, segmentos o puntos bajo aplicaciones afines.

Ejemplo físico: un sensor de temperatura produce voltaje $V=aT+b$. El offset $b$ representa la salida a temperatura de referencia cero, no una propiedad lineal de la temperatura. Restar el offset recupera una relación lineal si el modelo es válido en el intervalo de calibración. Cambiar de escala Celsius a Kelvin es una traslación afín. En ML una capa densa antes de la activación es $z=Wx+b$; solo es lineal si $b=0$. Si apilamos capas afines sin activaciones no lineales, la composición sigue siendo afín: $W_2(W_1x+b_1)+b_2=(W_2W_1)x+W_2b_1+b_2$. Profundidad sin no linealidad no produce una familia más general de funciones afines.

En coordenadas homogéneas podemos escribir $\binom{F(x)}1=\begin{pmatrix}A&b\\0&1\end{pmatrix}\binom x1$. Esta es una transformación lineal del espacio ampliado, restringida a puntos con última coordenada 1; no demuestra que $F$ fuese lineal en el espacio original. Será útil en geometría computacional e imágenes.

## 7. Normas y distancias

Una norma es una función $\|\cdot\|:V\to\mathbb R$ que satisface positividad ($\|x\|\ge0$, igualdad solo para $x=0$), homogeneidad absoluta ($\|ax\|=|a|\|x\|$) y desigualdad triangular ($\|x+y\|\le\|x\|+\|y\|$). En $\mathbb R^n$ las normas de uso frecuente son

$$
\|x\|_1=\sum_i|x_i|,\quad \|x\|_2=\sqrt{\sum_ix_i^2},\quad \|x\|_\infty=\max_i|x_i|.
$$

Para la primera, la desigualdad triangular se deduce de $|x_i+y_i|\le|x_i|+|y_i|$ sumando sobre $i$. Para la última, cada $|x_i+y_i|$ es a lo sumo $\|x\|_\infty+\|y\|_\infty$; al tomar el máximo se conserva la cota. Las otras dos propiedades son inmediatas. Para la euclidiana necesitaremos Cauchy–Schwarz, que probaremos más adelante. La familia $\ell_p$ para $p\ge1$ define normas; no vamos a demostrar Minkowski en esta clase, pero sí el caso $p=2$. Para $0<p<1$ la fórmula no es en general norma: con $p=1/2$, $x=(1,0)$, $y=(0,1)$, la expresión de $x+y$ vale 4 mientras que la suma de las expresiones individuales vale 2.

En dos dimensiones, los puntos de norma unitaria forman un rombo para $\ell_1$, un círculo para $\ell_2$ y un cuadrado para $\ell_\infty$. La norma elegida cambia la geometría: dos errores con el mismo máximo pueden distribuirse muy distintamente entre componentes. La regularización L1 favorecerá soluciones dispersas bajo ciertas condiciones, mientras L2 penaliza cuadráticamente magnitudes grandes; su estudio estadístico se hará en el módulo de ML clásico.

**Ejemplo resuelto 4.** Para $x=(3,-4)$, $\|x\|_1=7$, $\|x\|_2=5$, $\|x\|_\infty=4$. Si cada componente es un desplazamiento en metros, todas las normas tienen unidades de metros, pero solo la euclidiana corresponde a la longitud física ordinaria en ejes cartesianos. En cambio, para parámetros con unidades heterogéneas, define escalas de referencia antes de medir una norma; estandarizar puede ayudar en ML, pero no reemplaza la justificación física.

Las normas inducen métricas $d(x,y)=\|x-y\|$: positividad y separación provienen de la norma, simetría de la homogeneidad con $a=-1$, y desigualdad triangular de escribir $x-z=(x-y)+(y-z)$. No toda métrica proviene de una norma. La distancia al cuadrado, por ejemplo, no satisface en general la desigualdad triangular: en la recta, $d^2(0,2)=4>1+1$.

En dimensión finita se pueden comparar magnitudes: $\|x\|_\infty\le\|x\|_2\le\sqrt n\|x\|_\infty$ porque el mayor cuadrado es menor o igual que la suma, y cada cuadrado es a lo sumo el máximo. Además $\|x\|_2\le\|x\|_1\le\sqrt n\|x\|_2$; la primera sigue de expandir el cuadrado de la suma de valores absolutos, la segunda de Cauchy–Schwarz entre $(|x_i|)$ y el vector de unos. La equivalencia de normas no significa que sus valores coincidan.

## 8. Productos internos: geometría euclidiana y generalizada

Sobre un espacio real, un producto interno $\langle x,y\rangle$ es bilineal, simétrico y definido positivo: $\langle x,x\rangle>0$ para $x\ne0$. La bilinealidad significa linealidad separada en cada argumento. El producto escalar ordinario $x^Ty=\sum_ix_iy_i$ tiene estas propiedades: distribuye las sumas y los escalares, intercambia argumentos porque los productos reales conmutan, y la suma de cuadrados es estrictamente positiva para un vector no nulo.

En una base arbitraria $B=(b_i)$ definimos la matriz de Gram $G_{ij}=\langle b_i,b_j\rangle$. Si $x=\sum_i\xi_i b_i$ y $y=\sum_j\eta_jb_j$, por bilinealidad

$$
\langle x,y\rangle=\sum_{ij}\xi_iG_{ij}\eta_j=\xi^TG\eta.
$$

$G$ es simétrica, y para $\xi\ne0$, $\xi^TG\xi=\|\sum_i\xi_i b_i\|^2>0$, porque la independencia de la base asegura que la combinación es no nula. Recíprocamente, si $G$ es simétrica definida positiva, $x^TGy$ define un producto interno: las propiedades de linealidad y simetría resultan de la multiplicación matricial, y la positividad está en la hipótesis. La simetría por sí sola no basta: $\mathrm{diag}(1,-1)$ da un cuadrado negativo en la dirección $(0,1)$. Una matriz semidefinida positiva singular puede producir una seminorma, no una norma sobre todo el espacio.

**Ejemplo resuelto 5.** Para la base del ejemplo 2, $G=P_B^TP_B=\begin{pmatrix}2&1\\1&1\end{pmatrix}$. Con $[x]_B=(2,2)$,

$$
[x]_B^TG[x]_B=(2,2)\begin{pmatrix}6\\4\end{pmatrix}=20.
$$

La longitud correcta es $\sqrt{20}$, igual en cualquier base si transformamos la métrica junto con las coordenadas. Para cambiar de coordenadas $x=P\xi$, $y=P\eta$, una métrica original $G$ se convierte en $P^TGP$. Esta es una congruencia, no una semejanza: la matriz del operador transforma de manera diferente de la matriz del producto interno. En física, las formas cuadráticas de energía siguen la regla de congruencia.

**Interpretación física.** Para $v\in\mathbb R^n$ velocidades de masas positivas $m_i$, $M=\mathrm{diag}(m_i)$ define $\langle u,v\rangle_M=u^TMv$. La energía cinética es $E_k=\tfrac12 v^TMv$. La norma inducida $\sqrt{v^TMv}$ tiene unidades de raíz de energía si usamos SI; no es una rapidez ordinaria. Al cambiar coordenadas generalizadas, $M$ transforma por congruencia. Este hecho anticipa la ortogonalidad respecto a la masa de los modos normales. En el laboratorio comprobaremos la invariancia de la energía para una base oblicua.

## 9. Desigualdad de Cauchy–Schwarz y norma inducida

**Teorema.** En un espacio con producto interno real,

$$
|\langle x,y\rangle|\le\sqrt{\langle x,x\rangle}\sqrt{\langle y,y\rangle}.
$$

**Demostración.** Si $y=0$ ambos lados son cero. Para $y\ne0$, por positividad, para cualquier $t\in\mathbb R$,

$$
0\le\langle x-ty,x-ty\rangle=\langle x,x\rangle-2t\langle x,y\rangle+t^2\langle y,y\rangle.
$$

El polinomio es una parábola con coeficiente principal positivo. Completamos el cuadrado o derivamos respecto de $t$, obteniendo su mínimo en $t_*=\langle x,y\rangle/\langle y,y\rangle$. Sustituyendo,

$$
0\le \langle x,x\rangle-\frac{\langle x,y\rangle^2}{\langle y,y\rangle}.
$$

Multiplicamos por $\langle y,y\rangle>0$ y tomamos raíces no negativas. La igualdad se alcanza si y solo si $x-t_*y=0$, es decir, si los vectores son linealmente dependientes (incluyendo el caso de un vector nulo). Este argumento contiene ya la fórmula de proyección sobre una recta: veremos que la distancia mínima es exactamente la norma de ese residuo.

**Corolario.** $\|x\|=\sqrt{\langle x,x\rangle}$ es una norma. Positividad y homogeneidad se obtienen directamente del producto interno. Para probar la desigualdad triangular, expandimos

$$
\|x+y\|^2=\|x\|^2+2\langle x,y\rangle+\|y\|^2\le(\|x\|+\|y\|)^2.
$$

La raíz cuadrada conserva la desigualdad. Esto demuestra en particular la propiedad triangular de la norma euclidiana. No toda norma proviene de un producto interno: toda norma inducida debe satisfacer la ley del paralelogramo $\|x+y\|^2+\|x-y\|^2=2\|x\|^2+2\|y\|^2$, deducida al expandir ambos cuadrados. Para la norma L1 con $x=e_1,y=e_2$, el lado izquierdo vale 8 y el derecho 4; por tanto L1 no es inducida por ningún producto interno.

## 10. Ángulos, trabajo y similitud coseno

Para $x,y$ no nulos, definimos $\cos\theta=\langle x,y\rangle/(\|x\|\|y\|)$, con $0\le\theta\le\pi$. Cauchy–Schwarz asegura que el cociente pertenece a $[-1,1]$. El ángulo no está definido si uno de los vectores es cero. En NumPy conviene limitar con `np.clip` el coseno calculado a ese intervalo antes de `arccos`: un resultado como 1.0000000000000002 puede surgir por redondeo, aunque matemáticamente sea imposible. Antes hay que comprobar que las normas no sean cero.

**Ejemplo resuelto 6.** Una fuerza $F=(3,4)$ N actúa sobre un desplazamiento $d=(2,1)$ m. El trabajo vale $W=F\cdot d=6+4=10$ J. Las normas son 5 N y $\sqrt5$ m. Luego $\cos\theta=10/(5\sqrt5)=2/\sqrt5$ y $\theta\approx26.565^\circ$. Si la fuerza fuese perpendicular al desplazamiento, el trabajo sería cero aunque ambas magnitudes fuesen grandes. Si fuese opuesta, el trabajo sería negativo. El producto interno tiene un signo y una magnitud; la norma solo mide tamaño.

En ML la similitud coseno compara la dirección de dos representaciones. Para vectores unitarios $\hat x,\hat y$ se tiene $\|\hat x-\hat y\|^2=2-2\cos\theta$. Así, minimizar la distancia euclidiana entre vectores normalizados equivale a maximizar el coseno. Pero normalizar descarta la magnitud, que puede ser informativa. Dos espectros con la misma forma y distinta intensidad tienen coseno 1; si interesa medir concentración absoluta, ignorar la amplitud puede ser perjudicial. La distancia $1-\cos\theta$ no es en general una métrica; por ejemplo, en el círculo unitario los ángulos 0°, 60°, 120° dan distancia 1.5 entre extremos y 0.5+0.5 por la ruta intermedia.

## 11. Ortogonalidad y bases ortonormales

Dos vectores son ortogonales si $\langle x,y\rangle=0$. Una familia de vectores no nulos mutuamente ortogonales es linealmente independiente. **Demostración:** si $\sum_i\alpha_iq_i=0$, al tomar producto interno con $q_j$ queda $\alpha_j\langle q_j,q_j\rangle=0$; por positividad, $\alpha_j=0$ para todo $j$. Una familia ortonormal satisface además $\|q_i\|=1$. Si es base, cada vector se expande como

$$
x=\sum_i\langle q_i,x\rangle q_i.
$$

Para demostrarlo, escribe $x=\sum_i\alpha_iq_i$ y toma producto interno con $q_j$; la ortonormalidad deja únicamente $\alpha_j$. De la misma expansión se obtiene la identidad de Parseval finita: $\|x\|^2=\sum_i|\langle q_i,x\rangle|^2$. Con una familia ortonormal incompleta, la suma no supera $\|x\|^2$ (desigualdad de Bessel), como veremos al separar la proyección y el residuo.

La identidad pitagórica para vectores ortogonales sigue de expandir $\|x+y\|^2=\|x\|^2+2\langle x,y\rangle+\|y\|^2$. El término cruzado desaparece. Para una familia finita mutuamente ortogonal, la norma cuadrada de la suma es la suma de normas cuadradas. En física esta separación es valiosa porque una descomposición en componentes ortogonales permite distribuir energía sin términos cruzados, siempre que el producto interno corresponda a la forma cuadrática física relevante.

Una matriz cuadrada $Q$ es ortogonal si $Q^TQ=I$; sus columnas forman una base ortonormal. Como tiene rango completo, $Q^{-1}=Q^T$ y también $QQ^T=I$. Preserva productos internos: $(Qx)^TQy=x^TQ^TQy=x^Ty$, por tanto longitudes, distancias y ángulos. Una matriz rectangular con columnas ortonormales satisface $Q^TQ=I$ pero $QQ^T$ es un proyector, no la identidad en general. En métrica $G$, la propiedad correspondiente de una base es $Q^TGQ=I$. Para un operador que preserve la métrica, la condición es $A^TGA=G$; son dos afirmaciones diferentes.

## 12. Rotaciones y reflexiones

Una rotación activa de ángulo $\theta$ en el plano, antihoraria respecto a ejes cartesianos fijos, transforma $e_1$ en $(\cos\theta,\sin\theta)$ y $e_2$ en $(-\sin\theta,\cos\theta)$. La matriz es

$$
R(\theta)=\begin{pmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{pmatrix}.
$$

Multiplicar $R^TR$ produce diagonales $\cos^2\theta+\sin^2\theta=1$ y términos cruzados nulos. Su determinante es 1, por lo que preserva orientación además de la métrica. Una reflexión respecto al eje horizontal, $H=\mathrm{diag}(1,-1)$, es ortogonal pero tiene determinante -1. En general una matriz ortogonal tiene determinante ±1 porque $\det(Q^TQ)=\det(Q)^2=1$. No toda matriz ortogonal es una rotación propia.

**Ejemplo resuelto 7.** Rotamos $x=(2,1)$ activamente 90°: $R(\pi/2)x=(-1,2)$. En cambio, si los ejes giran 90° y el vector físico permanece fijo, sus coordenadas respecto a los ejes nuevos son $R(\pi/2)^Tx=(1,-2)$. La distinción entre rotación activa y cambio pasivo de base evita cambiar el signo del ángulo incorrectamente. Ambos conservan longitud $\sqrt5$.

Las matrices de rotación en tres dimensiones dependen del eje; alrededor de $z$, se conserva la componente $z$ y se aplica el bloque bidimensional a $(x,y)$. En general las rotaciones en 3D no conmutan: una rotación de 90° sobre $x$ seguida por una de 90° sobre $z$ produce un resultado distinto del orden inverso. Este orden es crucial al transformar medidas de acelerómetros entre marcos de referencia. La composición de matrices ortogonales sigue siendo ortogonal, ya que $(RS)^T(RS)=S^TR^TRS=I$. En el laboratorio comprobaremos rotaciones, reflexiones y transformaciones afines sobre una figura de puntos.

## 13. Complemento ortogonal

Para un subespacio $U\subset V$, definimos $U^\perp=\{v:\langle v,u\rangle=0\ \forall u\in U\}$. Es un subespacio: toda combinación lineal de vectores ortogonales a cada $u$ mantiene producto cero. Si $v$ pertenece a $U\cap U^\perp$, entonces $\langle v,v\rangle=0$, por lo que $v=0$. En dimensión finita se tiene $V=U\oplus U^\perp$: elegimos una base ortonormal de $U$ y la extendemos a una de $V$ mediante Gram–Schmidt; los vectores adicionales son ortogonales a $U$ y generan su complemento. La construcción se demuestra en la sección siguiente.

Si $A$ tiene columnas que generan $U$ en un espacio euclidiano, entonces $U^\perp=\ker A^T$: $A^Tv=0$ equivale a que $v$ sea ortogonal a cada columna y, por bilinealidad, a toda su combinación lineal. Así, $\dim U^\perp=n-\operatorname{rank}A$. En mecánica podemos separar desplazamientos tangentes a una restricción y componentes normales; en ajuste de datos, el residuo óptimo es ortogonal a las columnas del diseño. Una fuerza normal ideal a una restricción fija y sin fricción no realiza trabajo sobre un desplazamiento tangente. La condición es geométrica, no una afirmación general de que toda fuerza normal carece de trabajo para cualquier movimiento.

## 14. Gram–Schmidt: construcción y demostración

Dada una familia independiente $v_1,\ldots,v_k$, queremos una base ortonormal que genere el mismo subespacio. Primero $u_1=v_1$, $q_1=u_1/\|u_1\|$. Para $j>1$ quitamos de $v_j$ todas las componentes a lo largo de los $q_i$ previos:

$$
u_j=v_j-\sum_{i=1}^{j-1}\langle q_i,v_j\rangle q_i,\qquad q_j=\frac{u_j}{\|u_j\|}.
$$

**Demostración por inducción.** Supongamos que los primeros $q_i$ son ortonormales y generan el mismo espacio que los primeros $v_i$. Para $l<j$,

$$
\langle q_l,u_j\rangle=\langle q_l,v_j\rangle-\sum_{i<j}\langle q_i,v_j\rangle\langle q_l,q_i\rangle=0.
$$

Si $u_j=0$, entonces $v_j$ sería combinación de los anteriores, contradiciendo independencia. Por tanto la normalización existe. Como $u_j$ es combinación de $v_j$ y de los anteriores, el nuevo $q_j$ está en el espacio generado por los primeros $v_i$. Recíprocamente $v_j=\|u_j\|q_j+\sum_{i<j}\langle q_i,v_j\rangle q_i$ pertenece al espacio generado por los primeros $q_i$. Los espacios coinciden y la inducción queda completa. La misma construcción vale para un producto interno general, cambiando la regla de medir y proyectar.

**Ejemplo resuelto 8.** Sean $v_1=(1,1,0)$, $v_2=(1,0,1)$. Obtenemos $q_1=(1,1,0)/\sqrt2$. El coeficiente $q_1^Tv_2=1/\sqrt2$. Restamos $(1/2,1/2,0)$ a $v_2$ y queda $u_2=(1/2,-1/2,1)$, de norma $\sqrt{3/2}$. Luego $q_2=(1,-1,2)/\sqrt6$. Verificación: $q_1^Tq_2=0$, ambas normas valen 1. El complemento ortogonal es generado por $(1,-1,-1)$, pues su producto con ambos vectores originales es cero. Normalizándolo a $q_3=(1,-1,-1)/\sqrt3$, obtenemos una base ortonormal completa de $\mathbb R^3$.

En aritmética exacta, Gram–Schmidt clásico funciona siempre para columnas independientes. En coma flotante, restar componentes casi iguales puede destruir dígitos significativos (Clase 03). Gram–Schmidt modificado actualiza el residuo después de cada proyección, reduciendo la pérdida de ortogonalidad en muchos casos, aunque no la elimina en matrices mal condicionadas. Los algoritmos de Householder usados habitualmente en bibliotecas son más robustos. Si una norma residual es diminuta, no debes dividir ciegamente: puede indicar dependencia numérica. El umbral debe considerar escalas y precisión; no existe un umbral absoluto universal que certifique dependencia matemática.

## 15. Proyección ortogonal sobre una recta

Sea $u\ne0$ y $U=\operatorname{span}\{u\}$. La proyección de $x$ sobre $U$ es el vector $p=\alpha u$ más próximo a $x$. Minimizamos $f(\alpha)=\|x-\alpha u\|^2$. La expansión es $\|x\|^2-2\alpha\langle u,x\rangle+\alpha^2\|u\|^2$. El mínimo único cumple $f'=0$ porque $f''=2\|u\|^2>0$:

$$
\alpha=\frac{\langle u,x\rangle}{\langle u,u\rangle},\qquad p=\frac{\langle u,x\rangle}{\langle u,u\rangle}u.
$$

El residuo $r=x-p$ satisface $\langle u,r\rangle=0$. Alternativamente, una vez encontrada una descomposición ortogonal, para cualquier $z\in U$,

$$
\|x-z\|^2=\|r+(p-z)\|^2=\|r\|^2+\|p-z\|^2\ge\|r\|^2.
$$

La igualdad exige $z=p$. Esta prueba geométrica muestra por qué es mínimo global único y no solo un punto estacionario. No requiere cálculo diferencial. El proyector euclidiano es $P=uu^T/(u^Tu)$. La expresión es invariante ante multiplicar $u$ por un escalar no nulo; la recta generada es la misma.

**Ejemplo resuelto 9.** Una partícula tiene velocidad $v=(4,3)$ m/s y se mueve cerca de una guía cuya dirección es $u=(1,1)$. La velocidad tangencial es $(7/2,7/2)$ m/s y la normal $(1/2,-1/2)$ m/s. Comprobamos ortogonalidad: $1/2-1/2=0$. La rapidez total al cuadrado es 25; las componentes contribuyen $24.5$ y $0.5$. Para masa 2 kg, la energía cinética es 25 J y se separa en 24.5 J tangenciales y 0.5 J normales. Si una restricción elimina instantáneamente la componente normal, la energía no tiene por qué conservarse: el cálculo anterior solo descompone la velocidad original.

## 16. Proyección sobre un subespacio arbitrario

Sea $U=\operatorname{col}B$ donde $B\in\mathbb R^{n\times k}$ tiene columnas independientes. Buscamos $p=Bc$. Exigimos $B^T(x-Bc)=0$; esto equivale a que el residuo sea ortogonal a cada generador. Resulta el sistema

$$
B^TBc=B^Tx,\qquad P=B(B^TB)^{-1}B^T.
$$

¿Por qué podemos invertir $B^TB$? Para $c\ne0$, $c^TB^TBc=\|Bc\|^2>0$ por independencia. Es definida positiva y, por tanto, invertible: un vector no nulo del núcleo contradiría la positividad. El residuo obtenido es ortogonal a $U$, por lo que el argumento pitagórico de la sección anterior demuestra minimización única. Si las columnas son ortonormales, $B^TB=I$ y $P=BB^T$. Para columnas dependientes el inverso escrito no existe, aunque la proyección sigue existiendo y siendo única; basta elegir una base del mismo subespacio o utilizar una factorización adecuada. En la práctica no calcularemos la inversa explícita de la matriz de Gram.

**Propiedades.** $P^2=P$ porque al multiplicar se cancela $B^TB$; $P^T=P$ porque $B^TB$ es simétrica y su inversa también. $P$ fija los vectores de $U$, y anula $U^\perp$. Recíprocamente, cualquier matriz real simétrica e idempotente es un proyector ortogonal: $x=Px+(I-P)x$, $P(I-P)=0$, y $(Px)^T(I-P)x=x^TP^T(I-P)x=0$. Su imagen y núcleo son complementos ortogonales. La idempotencia por sí sola no garantiza ortogonalidad: $A=\begin{pmatrix}1&1\\0&0\end{pmatrix}$ satisface $A^2=A$ pero no es simétrica. Proyecta oblicuamente sobre el eje horizontal.

**Ejemplo resuelto 10.** Usa $B=[(1,1,0)^T,(1,0,1)^T]$, $x=(2,1,3)^T$. Tenemos $B^TB=\begin{pmatrix}2&1\\1&2\end{pmatrix}$ y $B^Tx=(3,5)^T$. Resolviendo $2c_1+c_2=3$, $c_1+2c_2=5$, obtenemos $c_1=1/3,c_2=7/3$. Entonces $p=(8/3,1/3,7/3)$ y $r=(-2/3,2/3,2/3)$. Los productos $r^Tb_1$ y $r^Tb_2$ valen cero. La distancia cuadrada es $4/3$. Si usamos las columnas ortonormales del ejemplo 8, obtendremos el mismo vector proyectado aunque los coeficientes de representación serán diferentes. Esta invariancia es una buena prueba computacional.

La proyección sobre un espacio afín $a+U$ se obtiene como $a+P_U(x-a)$. Se traslada el origen al punto $a$, se proyecta en el subespacio de direcciones y se vuelve al origen original. El mapa es afín, no necesariamente lineal. La desigualdad de Bessel se obtiene de $x=Px+r$ ortogonal: $\|x\|^2=\sum_i|q_i^Tx|^2+\|r\|^2\ge\sum_i|q_i^Tx|^2$.

## 17. Proyecciones ponderadas y métricas experimentales

Con producto interno $\langle x,y\rangle_G=x^TGy$ y $G$ simétrica definida positiva, la condición de ortogonalidad del residuo es $B^TG(x-Bc)=0$. Por tanto

$$
P_G=B(B^TGB)^{-1}B^TG.
$$

La matriz $B^TGB$ es definida positiva por el mismo argumento anterior. $P_G$ es idempotente, y satisface $P_G^TG=GP_G$ (autoadjunta respecto a la métrica). No tiene por qué ser simétrica con la transpuesta ordinaria. La prueba de minimalidad usa Pitágoras en el producto interno $G$, no en el euclidiano. Para velocidades de dos masas, una proyección ortogonal respecto a la masa permite separar movimiento colectivo y movimiento relativo de manera que sus energías cinéticas sumen sin términos cruzados.

**Ejemplo resuelto 11.** Sean $m_1=2,m_2=1$ kg, velocidades $v=(3,-1)$ m/s y dirección colectiva $u=(1,1)$, con $G=\mathrm{diag}(2,1)$. El coeficiente de proyección es $(2\cdot3+1\cdot(-1))/(2+1)=5/3$ m/s, que es la velocidad del centro de masa. La componente colectiva es $(5/3,5/3)$, la relativa $(4/3,-8/3)$. Su producto interno ponderado es $2(5/3)(4/3)+(5/3)(-8/3)=0$. La energía inicial vale $(2\cdot9+1)/2=9.5$ J; las contribuciones son $25/6$ J y $16/3$ J, que suman $9.5$ J. Una proyección ordinaria daría la media aritmética 1 m/s, que no es la velocidad del centro de masa cuando las masas son diferentes.

En experimentos con errores independientes de varianza conocida $\sigma_i^2>0$, minimizar $\sum_i(r_i/\sigma_i)^2$ equivale a usar $G=\mathrm{diag}(\sigma_i^{-2})$. Si el error es gaussiano con covarianza definida positiva $\Sigma$ conocida, la log-verosimilitud negativa, salvo constantes, es $\tfrac12r^T\Sigma^{-1}r$. Con errores correlacionados aparecen términos fuera de la diagonal. Esta conexión probabilística se profundizará en el curso de inferencia. No se debe confundir peso estadístico inverso de varianza con una masa física, aunque ambas sean matrices de métrica. Tampoco se deben estimar pesos a partir del conjunto de prueba para mejorar artificialmente el resultado.

## 18. Productos internos de funciones y señales

La geometría anterior se extiende a funciones. Sobre funciones reales continuas en $[a,b]$ con $a<b$, definimos $\langle f,g\rangle=\int_a^b f(t)g(t)\,dt$. Es bilineal y simétrico por propiedades de la integral. Si $f\ne0$ como función continua, existe un intervalo de longitud positiva donde $f^2>0$, por lo que la integral de $f^2$ es positiva. En el espacio $L^2$ se trabaja con clases de equivalencia de funciones iguales casi en todas partes; de otro modo funciones que solo difieran en un conjunto de medida cero tendrían distancia cero. Para señales complejas se requiere conjugación en el primer argumento, $\langle f,g\rangle=\int f^*g$, y la propiedad correspondiente es simetría conjugada, no simetría real.

En $[0,2\pi]$, $\langle\sin t,\cos t\rangle=\tfrac12\int_0^{2\pi}\sin 2t\,dt=0$ y ambas normas cuadradas valen $\pi$. También son ortogonales a la constante 1. Para $s(t)=2\cos t+3\sin t+0.5\cos2t$, la proyección sobre $\operatorname{span}\{\cos t,\sin t\}$ es $2\cos t+3\sin t$ porque las frecuencias enteras distintas son ortogonales sobre periodos completos. Podemos demostrarlo con identidades producto-a-suma: $\cos mt\cos nt=[\cos(m-n)t+\cos(m+n)t]/2$, y la integral de $\cos kt$ en un periodo común es cero para enteros $k\ne0$; análogamente para seno-coseno.

Al muestrear, la integral se aproxima con una suma ponderada por $\Delta t$. Si tomamos una malla uniforme de $N$ puntos en $[0,2\pi)$ sin repetir el extremo, las funciones de frecuencias enteras adecuadas conservan ortogonalidad discreta, siempre que no exista aliasing. Una ventana incompleta, muestreo irregular o frecuencia no entera puede destruirla. En ese caso no basta dividir por las normas; hay que resolver el sistema de Gram o el ajuste de mínimos cuadrados. Este será el laboratorio de recuperación de señales: no es una clase completa de Fourier, sino una aplicación geométrica que anticipa análisis espectral, filtrado y representaciones de datos. Para normalizar funciones con unidades físicas se deben tener en cuenta las unidades de la variable de integración.

## 19. Mínimos cuadrados como problema geométrico

En la Clase 05 estudiamos $Ax=b$. Con datos experimentales ruidosos es habitual que $b$ no pertenezca a $\operatorname{col}A$. Buscamos entonces un vector de parámetros $\hat\theta$ tal que $A\hat\theta$ sea el punto del espacio columna más cercano a $b$. El objetivo $L(\theta)=\|A\theta-b\|^2$ satisface

$$
L(\theta)=\theta^TA^TA\theta-2\theta^TA^Tb+b^Tb.
$$

La condición de primer orden puede deducirse por variación sin cálculo multivariable: para cualquier dirección $h$,

$$
L(\theta+th)=L(\theta)+2t h^TA^T(A\theta-b)+t^2\|Ah\|^2.
$$

Si $\theta$ minimiza, el coeficiente lineal debe anularse para todo $h$, de modo que $A^TA\theta=A^Tb$. Recíprocamente, cuando esta ecuación vale, la diferencia de pérdidas es $t^2\|Ah\|^2\ge0$ para cualquier desplazamiento. El mínimo es global y, si las columnas son independientes, único. Si no son independientes, las predicciones óptimas siguen siendo únicas, pero los parámetros no: sumar un vector de $\ker A$ no cambia $A\theta$. El MSE es la misma pérdida dividida por el número de observaciones, lo que no altera el minimizador. Esto generaliza los ajustes de caída libre y Hooke de las primeras clases.

**Ejemplo resuelto 12.** Un sensor de desplazamiento tiene un offset $b$ y una sensibilidad $a$; medimos $(t,y)=(0,1),(1,2),(2,4)$. Sea $\theta=(b,a)$, $A=\begin{pmatrix}1&0\\1&1\\1&2\end{pmatrix}$, $y=(1,2,4)^T$. La primera entrada de $A^Ty$ es $1+2+4=7$ y la segunda es $0\cdot1+1\cdot2+2\cdot4=10$. El sistema normal es

$$
\begin{pmatrix}3&3\\3&5\end{pmatrix}\binom ba=\binom7{10},\quad a=3/2,\quad b=5/6.
$$

Las predicciones son $(5/6,7/3,23/6)$ y el residuo $r=y-A\theta=(1/6,-1/3,1/6)$. Sus sumas ponderadas con las dos columnas son 0: $1/6-1/3+1/6=0$ y $-1/3+2/6=0$. El MSE es $(1/36+1/9+1/36)/3=1/18$. No se ajustan exactamente las tres observaciones, pero ninguna otra recta tiene menor suma de cuadrados. En un problema experimental real, este ajuste no basta para afirmar que la ley es lineal; se necesitan validación, intervalos e inspección de residuos. El ejemplo es didáctico, no datos de laboratorio reales.

## 20. Factorización QR y estabilidad numérica

Gram–Schmidt sobre las columnas independientes de $A$ da $A=QR$ con $Q\in\mathbb R^{n\times k}$, $Q^TQ=I_k$, $R\in\mathbb R^{k\times k}$ triangular superior e invertible. La construcción muestra que $a_j=\sum_{i\le j}r_{ij}q_i$ con $r_{ij}=q_i^Ta_j$ para $i<j$ y $r_{jj}=\|u_j\|>0$. Esto prueba la factorización sin asumirla. Para hallar los parámetros, proyectamos $b$ sobre la imagen: $p=QQ^Tb$. Como $A\hat\theta=QR\hat\theta=p$, al multiplicar por $Q^T$ queda

$$
R\hat\theta=Q^Tb.
$$

Se resuelve por sustitución hacia atrás. No necesitamos formar $A^TA$. Si $A$ está mal condicionada, las ecuaciones normales pueden empeorar el problema: en norma espectral y para rango columna completo, $\kappa_2(A^TA)=\kappa_2(A)^2$, relación que se deduce de que sus autovalores son los cuadrados de los valores singulares de $A$ (se demostrará al estudiar SVD). No es necesario conocer SVD para entender el peligro: en una matriz casi dependiente, restar entradas muy parecidas de la matriz de Gram puede redondear a cero diferencias importantes.

En NumPy, `Q,R=np.linalg.qr(A,mode='reduced')`, luego `theta=np.linalg.solve(R,Q.T@b)` si hay rango completo. `np.linalg.lstsq(A,b,rcond=None)` maneja también rango deficiente y devuelve una solución de norma mínima entre los minimizadores. Las rutinas pueden adoptar convenciones de signo distintas para las columnas de Q y las filas de R; eso no cambia el producto QR ni el proyector. No compares Q elemento por elemento sin tener en cuenta esta libertad. Para probar una factorización usa la norma de $A-QR$ y la de $Q^TQ-I$. Un residuo pequeño no garantiza coeficientes precisos cuando el sistema es mal condicionado, como vimos en Clase 05.

Código de referencia (la implementación paso a paso se encuentra en el laboratorio):

```python
import numpy as np
A = np.array([[1.,0.],[1.,1.],[1.,2.]])
b = np.array([1.,2.,4.])
Q,R = np.linalg.qr(A, mode='reduced')
theta = np.linalg.solve(R, Q.T @ b)
r = b - A @ theta
assert np.allclose(A.T @ r, 0)
assert np.allclose(theta, [5/6, 1.5])
print(theta, np.mean(r*r))
```

El código comprueba la condición de optimalidad; no prueba por sí mismo el teorema, que se dedujo arriba. Para datos de escala muy diferente, usa tolerancias relativas y absolutas apropiadas. Para comparar algoritmos, registra dimensiones, dtype, condición estimada y la norma del error. No confundas un buen ajuste sobre datos usados para estimar parámetros con capacidad de generalizar a nuevos datos.

## 21. Laboratorios y proyecto integrador

El [laboratorio](laboratorio.ipynb) contiene seis bloques: A, transformaciones y coordenadas; B, normas, métricas y energía; C, ortogonalización y QR; D, proyección euclidiana y ponderada; E, análisis de señales; F, mínimos cuadrados y estabilidad. Cada bloque comienza con la hipótesis y verifica una identidad matemática. Ejecuta primero con los valores originales, cambia después un solo parámetro y explica qué permanece invariante. Las señales y mediciones son sintéticas. Los cuadernos no requieren GPU ni acceso a internet.

Proyecto: construye un modelo de movimiento rectilíneo $y(t)=y_0+v_0t+gt^2/2$ con $t$ en segundos y $y$ en metros, en sentido positivo hacia abajo. Simula 40 observaciones en $[0,2]$ s con ruido gaussiano de desviación 0.02 m, semilla 2026. Selecciona por adelantado 30 para ajuste y 10 para prueba (intercaladas o con un generador reproducible). Construye las tres columnas del diseño, verifica rango, estima parámetros con QR y `lstsq`, compara el residuo de entrenamiento y MSE de prueba. Repite el experimento comprimiendo el intervalo a $[0,0.02]$ s; conserva el ruido absoluto y analiza la condición del diseño. Las columnas tienen unidades distintas: la condición numérica depende de la escala de coordenadas de parámetros; reporta tanto el diseño original como una versión de columnas escaladas, y convierte los coeficientes de regreso a unidades físicas. Explica por qué un intervalo demasiado corto puede hacer difícil separar velocidad y aceleración aunque el ajuste reproduzca bien posiciones cercanas al origen. No extrapoles el modelo fuera del régimen físico sin justificación.

Entrega un notebook que muestre el modelo, la construcción de matrices, los resultados con unidades, dos gráficas de predicción y residuos, y una discusión de al menos 200 palabras sobre identificabilidad, sensibilidad y la diferencia entre una proyección y una predicción fuera de muestra. Incluye una sección de limitaciones: modelo ideal, ruido simulado independiente, ausencia de errores en el tiempo y ausencia de resistencia del aire. La evaluación no premia solo un MSE bajo, sino el razonamiento físico, la reproducibilidad y la interpretación.

## 22. Formulario, glosario y comprobaciones

| Concepto | Expresión / condición |
|---|---|
| Linealidad | $T(ax+by)=aT(x)+bT(y)$ |
| Matriz de cambio | $[x]_C=P_C^{-1}P_B[x]_B$ |
| Matriz del operador | $A'=P_C^{-1}AP_B$ |
| Gram | $G_{ij}=\langle b_i,b_j\rangle$ |
| Métrica | $\|x\|_G=\sqrt{x^TGx}$, $G$ definida positiva |
| Cauchy–Schwarz | $\lvert\langle x,y\rangle\rvert\le\|x\|\|y\|$ |
| Ortonormalidad | $Q^TQ=I$ |
| Proyector | $P=B(B^TB)^{-1}B^T$ |
| Proyector ponderado | $P_G=B(B^TGB)^{-1}B^TG$ |
| Mínimos cuadrados | $A^T(A\theta-b)=0$ |
| QR | $A=QR$, $R\hat\theta=Q^Tb$ |

Glosario: *linear mapping*, aplicación lineal; *basis change*, cambio de base; *inner product*, producto interno; *norm*, norma; *orthogonal complement*, complemento ortogonal; *projection*, proyección; *least squares*, mínimos cuadrados; *conditioning*, condicionamiento; *residual*, residuo; *rank deficiency*, deficiencia de rango; *affine mapping*, aplicación afín; *cosine similarity*, similitud coseno.

Antes de pasar de clase, revisa estos errores frecuentes: confundir lineal con afín; confundir matriz de cambio de base con rotación activa; usar producto escalar ordinario con coordenadas oblicuas; considerar ortogonal cualquier matriz idempotente; calcular una proyección con columnas no independientes como si la matriz de Gram fuese invertible; usar `*` en lugar de `@`; tratar un ángulo con vector cero como 0°; dividir por una norma residual casi nula; considerar toda métrica una norma; usar el conjunto de prueba durante la estimación. En cada caso, intenta construir un contraejemplo simple antes de consultar las soluciones.

## 23. Evaluación y lectura posterior

Completa [Ejercicios](ejercicios.ipynb) a mano y en Python antes de abrir [Soluciones](soluciones.ipynb). La [evaluación](evaluacion.md) suma 20 puntos con rúbrica y respuestas justificadas; meta sugerida 14/20. Registra tu nota y el laboratorio como completados solamente al realizar las actividades. Consulta las [referencias](referencias.md) para localizar las secciones del material. La siguiente clase estudiará autovalores, autovectores y diagonalización, con aplicaciones a modos normales. En esa clase veremos cuándo podemos elegir bases que simplifican operadores sin perder la geometría, y por qué no toda matriz admite una base de autovectores.
