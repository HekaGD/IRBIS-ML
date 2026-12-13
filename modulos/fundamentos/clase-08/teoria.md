# Clase 08 · Descomposiciones matriciales y SVD

**Módulo I · Unidad 3: Álgebra lineal · Nivel universitario · 12–14 horas sugeridas.**

## 0. Ruta de estudio

En las clases anteriores aprendimos a resolver sistemas, reconocer subespacios, construir bases ortonormales y diagonalizar operadores simétricos. En esta sesión vamos a reunir esos resultados en herramientas que funcionan incluso cuando una matriz no es cuadrada, tiene columnas redundantes o representa un experimento incapaz de distinguir algunos parámetros. El objetivo no es memorizar una función de NumPy: es poder decidir qué descomposición usar, justificar la decisión y comprobar el resultado.

Dedica aproximadamente cuatro horas a las secciones 1–10, tres a las secciones 11–18, cuatro al [laboratorio](laboratorio.ipynb) y dos a los [ejercicios](ejercicios.ipynb) y la [evaluación](evaluacion.md). Es una sugerencia flexible, no una exigencia de completar todo en una sesión. Antes de avanzar, comprueba que sabes encontrar un núcleo, interpretar el producto interno y demostrar que una matriz simétrica admite una base ortonormal de autovectores. Si no, repasa las clases 05–07. Utiliza lápiz y papel antes de ejecutar los cálculos de tamaño pequeño. Las [soluciones](soluciones.ipynb) están separadas para favorecer el trabajo autónomo.

Fuente central: Deisenroth, Faisal y Ong, *Mathematics for Machine Learning* (ejemplar del proyecto, borrador 2024 del libro de 2020), §§4.3, 4.5–4.7, §10.4. Los desarrollos sobre pseudoinversa, Tikhonov, incertidumbre y los experimentos físicos son ampliaciones propias; la motivación física de problemas inversos se apoya en la introducción de la parte III de Calin. Consulta [referencias](referencias.md) para las páginas. Trabajaremos sobre matrices reales; en espacios complejos la transpuesta se sustituye por la adjunta conjugada.

## 1. ¿Qué significa factorizar una matriz?

Un número admite varias factorizaciones; por ejemplo, $12=3\cdot4$. Para matrices, la multiplicación no es conmutativa: si $A=BC$, aplicar $A$ a un vector equivale a aplicar primero $C$ y después $B$. Una buena factorización revela una propiedad y convierte un cálculo complicado en varios cálculos sencillos. No todas exigen las mismas hipótesis.

Considera una matriz de sensibilidad experimental $A\in\mathbb R^{m\times n}$. El vector $x\in\mathbb R^n$ contiene parámetros desconocidos y $b\in\mathbb R^m$ contiene mediciones. El modelo directo es $b=Ax$; el inverso pregunta qué $x$ pudo producir $b$. Si hay cien sensores y tres parámetros, $A$ es rectangular. No tiene autovalores en el sentido habitual de $Av=\lambda v$, pues la entrada y la salida pertenecen a espacios de dimensiones distintas. Sin embargo, sí tiene direcciones de entrada que se transmiten con una ganancia bien definida a direcciones ortogonales de salida. Esa descripción es la SVD.

| Factorización | Hipótesis usual | Utilidad |
|---|---|---|
| LU (con permutación de filas) | Cuadrada no singular | Resolver sistemas generales repetidos |
| QR reducida | Rectangular, rango columna completo para resolver por sustitución | Mínimos cuadrados |
| Cholesky | Simétrica definida positiva | Sistemas de rigidez anclados, covarianzas |
| Espectral ortogonal | Real simétrica | Modos normales, formas cuadráticas |
| SVD | Cualquier matriz real | Rango, pseudoinversa, compresión, sensibilidad |

El propósito no es calcular siempre todas las factorizaciones. Resolver un sistema definido positivo mediante Cholesky suele ser más barato que construir una SVD completa. En cambio, si sospechamos falta de rango, una factorización con diagnóstico explícito de valores singulares es más informativa. Una matriz dispersa de diez millones de entradas no debe convertirse automáticamente a formato denso; la estructura y los recursos disponibles también forman parte del problema.

## 2. Recordatorio de QR y presentación de LU

En la Clase 06 vimos $A=QR$, con $Q^TQ=I$ y $R$ triangular superior, para $m\ge n$ y columnas independientes. Multiplicar por $Q^T$ conserva las coordenadas de la proyección sobre la imagen. Por eso el ajuste de mínimos cuadrados puede resolverse por sustitución en $Rx=Q^Tb$. Esta estrategia evita formar $A^TA$.

En eliminación gaussiana, si un pivote $a_{jj}$ es no nulo, restamos $l_{ij}=a_{ij}/a_{jj}$ veces la fila pivote a la fila $i$. Si no intercambiamos filas, registrando esos multiplicadores en una triangular inferior unitaria $L$, se obtiene $A=LU$; si hay permutaciones, una convención habitual es $PA=LU$. Algunas bibliotecas devuelven $A=PLU$; siempre se debe leer y verificar la convención. La inversión de una permutación es su transpuesta. Una vez factorizado $A$, cada nuevo término independiente requiere dos sustituciones, no repetir la eliminación completa.

**Ejemplo resuelto 1.** Sea $A=\begin{pmatrix}2&1\\4&3\end{pmatrix}$, $b=(3,7)^T$. El multiplicador de eliminación es $4/2=2$; queda la segunda fila $(0,1)$. Entonces

$$L=\begin{pmatrix}1&0\\2&1\end{pmatrix},\qquad U=\begin{pmatrix}2&1\\0&1\end{pmatrix}.$$

Primero $Ly=b$ implica $y_1=3$, $2y_1+y_2=7$, luego $y_2=1$. Después $Ux=y$ implica $x_2=1$, $2x_1+1=3$, luego $x_1=1$. Verificamos $Ax=(3,7)^T$. Si hubiéramos usado un algoritmo con pivoteo parcial, probablemente habría intercambiado las filas; los factores serían otros, pero la solución sería la misma.

## 3. Positividad y factorización de Cholesky

Una matriz real simétrica $A$ es definida positiva (SPD) si $x^TAx>0$ para todo $x\ne0$. Si solo se cumple $\ge0$ es semidefinida positiva (PSD). Por el teorema espectral, escribir $x=Qz$ da $x^TAx=\sum_i\lambda_i z_i^2$; por tanto SPD equivale a que todos sus autovalores sean estrictamente positivos. No basta con que sus entradas sean positivas: $\begin{pmatrix}1&2\\2&1\end{pmatrix}$ tiene autovalores $3,-1$.

**Teorema de Cholesky.** Toda matriz SPD admite una única factorización $A=LL^T$, con $L$ triangular inferior y diagonal positiva. Recíprocamente, una triangular inferior con diagonal positiva genera una SPD mediante $LL^T$.

**Demostración por inducción.** Para orden uno, $a>0$ y $l=\sqrt a$ es la única solución positiva. Supón ahora que

$$A=\begin{pmatrix}a&r^T\\r&B\end{pmatrix},\quad a>0.$$

La forma cuadrática de $(-r^Ty/a,y)^T$, para cualquier $y\ne0$, vale $y^T(B-rr^T/a)y>0$. Así el complemento de Schur $S=B-rr^T/a$ es SPD. Por hipótesis inductiva $S=L_2L_2^T$ con diagonal positiva, de manera única. Construimos

$$L=\begin{pmatrix}\sqrt a&0\\r/\sqrt a&L_2\end{pmatrix}.$$

Multiplicando se recupera $A$. El primer elemento y la primera columna quedaron determinados por $a,r$; el bloque restante es único por inducción. Recíprocamente, si $L$ tiene diagonal positiva es invertible, y $x^TLL^Tx=\|L^Tx\|_2^2>0$ para $x\ne0$. Esto demuestra existencia, unicidad y la condición de positividad.

Igualar entradas de $LL^T$ conduce a las recurrencias computacionales

$$l_{jj}=\sqrt{a_{jj}-\sum_{k<j}l_{jk}^2},\qquad l_{ij}=\frac{a_{ij}-\sum_{k<j}l_{ik}l_{jk}}{l_{jj}},\quad i>j.$$

El radicando es positivo en aritmética exacta bajo las hipótesis. Un radicando negativo en código puede indicar una matriz no SPD o problemas de redondeo en una matriz casi singular. No es correcto aplicar valor absoluto para ocultar el fallo. La factorización densa cuesta aproximadamente $n^3/3$ operaciones de coma flotante bajo el conteo habitual, frente a unos $2n^3/3$ de LU. Las dos sustituciones cuestan $O(n^2)$ por vector.

**Ejemplo resuelto 2.** Dada $A=\begin{pmatrix}4&2&2\\2&5&1\\2&1&3\end{pmatrix}$, calculamos $l_{11}=2$, $l_{21}=l_{31}=1$, $l_{22}=\sqrt{5-1}=2$, $l_{32}=(1-1)/2=0$, $l_{33}=\sqrt{3-1}=\sqrt2$. Luego

$$L=\begin{pmatrix}2&0&0\\1&2&0\\1&0&\sqrt2\end{pmatrix}.$$

Para $b=(8,8,6)^T$, resolver $Ly=b$ da $y=(4,2,\sqrt2)^T$. Resolver $L^Tx=y$ da $x=(1,1,1)^T$. Comprueba el producto original. La forma de $L$ también prueba que $A$ es SPD, sin calcular explícitamente su espectro.

## 4. Cholesky en física: energía y covarianza

En un sistema elástico lineal, el potencial alrededor del equilibrio puede escribirse $V(q)=\frac12q^TKq$. Si las restricciones eliminan todos los modos rígidos y el equilibrio es estrictamente estable en el modelo cuadrático, $K$ será SPD. Minimizar $V(q)-f^Tq$ equivale a resolver $Kq=f$. Con $K=LL^T$ obtenemos un método de resolución eficiente. Si el sistema no está anclado y $K$ tiene un núcleo debido a traslaciones rígidas, Cholesky estándar no se aplica; hay que introducir condiciones físicas justificadas o tratar el núcleo de forma explícita. Agregar $\epsilon I$ altera el modelo, no elimina mágicamente un problema de interpretación.

Otra aplicación es generar ruido correlacionado. Sea $z$ un vector de media cero y covarianza identidad. Si $C=LL^T$ es una covarianza SPD, definimos $e=Lz$. Entonces $\mathbb E[e]=0$ y

$$\operatorname{Cov}(e)=\mathbb E[(Lz)(Lz)^T]=L\mathbb E[zz^T]L^T=LL^T=C.$$

Si $z$ es normal estándar multivariado, $e$ tiene distribución normal de covarianza $C$. Si $z$ no es gaussiano, sigue cumpliendo la covarianza, pero no necesariamente la distribución normal. En sentido inverso, resolver $Lw=e$ produce $\operatorname{Cov}(w)=I$; esta operación se llama blanqueamiento. No garantiza independencia para distribuciones arbitrarias; para la normal multivariada, una covarianza diagonal sí implica independencia.

**Ejemplo resuelto 3.** Para dos sensores con desviaciones estándar 2 y 3 unidades y correlación $\rho=1/2$, $C=\begin{pmatrix}4&3\\3&9\end{pmatrix}$. El factor es $L=\begin{pmatrix}2&0\\1.5&\sqrt{6.75}\end{pmatrix}$. Las dos lecturas se construyen como $e_1=2z_1$ y $e_2=1.5z_1+\sqrt{6.75}z_2$. El ruido compartido $z_1$ crea covarianza $2(1.5)=3$. Un investigador que suponga sensores independientes al combinar estas mediciones estaría perdiendo información sobre la incertidumbre conjunta. En el laboratorio compararemos covarianzas teóricas y estimadas con una muestra finita, que naturalmente no son idénticas.

## 5. Definición y dimensiones de la SVD

Sean $A\in\mathbb R^{m\times n}$ y $p=\min(m,n)$. Existen matrices ortogonales $U\in\mathbb R^{m\times m}$, $V\in\mathbb R^{n\times n}$ y una matriz rectangular diagonal $\Sigma\in\mathbb R^{m\times n}$, con entradas no negativas ordenadas $\sigma_1\ge\cdots\ge\sigma_p\ge0$, tales que

$$A=U\Sigma V^T.$$

Los $v_i$ son vectores singulares derechos, en el espacio de entradas; los $u_i$ son izquierdos, en el de salidas. Para $i\le r=\operatorname{rank}(A)$,

$$Av_i=\sigma_i u_i,\qquad A^Tu_i=\sigma_i v_i.$$

La SVD completa incluye bases ortonormales de ambos espacios. La SVD económica usa $U_p$ de forma $m\times p$, el vector $s$ de longitud $p$ y $V_p^T$ de forma $p\times n$. La compacta conserva únicamente los $r$ valores positivos. Económica no significa truncada a un rango menor: puede representar exactamente $A$. La truncada a $k<r$ sí pierde información.

Por ejemplo, con $A$ de $500\times3$ hay solo tres valores singulares, aunque la matriz $U$ completa tenga 500 columnas. Crear esa matriz completa cuando solo se desean los tres modos observables es desperdiciar memoria. En NumPy `U, s, Vt = np.linalg.svd(A, full_matrices=False)` retorna $V^T$, no $V$. La reconstrucción `(U * s) @ Vt` usa broadcasting para multiplicar cada columna de $U$ por su valor singular. El error de interpretar `Vt` como $V$ se descubre verificando la reconstrucción; puede pasar inadvertido si la matriz es diagonal.

## 6. Demostración del teorema de existencia

La clave es aplicar el teorema espectral a $A^TA$, que sí es cuadrada, simétrica y PSD. En efecto, para cualquier $x\in\mathbb R^n$,

$$x^TA^TAx=(Ax)^T(Ax)=\|Ax\|_2^2\ge0.$$

Por tanto existe una base ortonormal $v_1,\ldots,v_n$ tal que $A^TAv_i=\lambda_i v_i$, con $\lambda_i\ge0$. Ordenamos los autovalores en forma decreciente, escribimos $\sigma_i=\sqrt{\lambda_i}$ para los positivos, y definimos $u_i=Av_i/\sigma_i$. Para $i,j\le r$,

$$u_i^Tu_j=\frac{v_i^TA^TAv_j}{\sigma_i\sigma_j}=\frac{\lambda_j\delta_{ij}}{\sigma_i\sigma_j}=\delta_{ij}.$$

Así los $u_i$ son ortonormales. Además, $\lambda_i=0$ implica $\|Av_i\|^2=0$, luego $Av_i=0$. Las imágenes de la base de entrada son las combinaciones de $u_1,\ldots,u_r$; al ser independientes, $r$ es el rango y no supera $m$. Completamos los $u_i$ a una base ortonormal de $\mathbb R^m$ mediante Gram–Schmidt. En esta base, $Av_i$ tiene coordenadas $\sigma_i e_i$ para $i\le r$ y cero para los demás. Por consiguiente $AV=U\Sigma$, y multiplicar por $V^T$ demuestra la factorización. Además $A^Tu_i=A^TAv_i/\sigma_i=\sigma_i v_i$ para los positivos. Los vectores restantes de $U$ están en $\ker A^T$, pues son ortogonales a todas las columnas de $A$.

Los valores singulares son únicos como lista ordenada: los cuadrados positivos son los autovalores positivos de $A^TA$ contando multiplicidad y se añaden ceros hasta longitud $p$. Los vectores singulares no son únicos. Un cambio simultáneo de signo de $u_i,v_i$ no altera $\sigma_i u_iv_i^T$. En un bloque de valores repetidos, una rotación ortogonal común de las bases izquierdas y derechas conserva el producto. Por eso comparar directamente dos vectores de bibliotecas diferentes no es un buen test; compara subespacios, reconstrucción y ortogonalidad.

La prueba es constructiva pero no prescribe el algoritmo numérico recomendado. Formar $A^TA$ puede destruir información relativa a direcciones de baja ganancia por redondeo; las rutinas profesionales de SVD emplean métodos directos de reducción y no necesitan construir esa matriz de Gram como paso inicial.

## 7. Ejemplo rectangular completo

**Ejemplo resuelto 4.** Sea

$$A=\begin{pmatrix}1&1\\1&1\\1&-1\end{pmatrix}.$$

Multiplicar da $A^TA=\begin{pmatrix}3&1\\1&3\end{pmatrix}$. La ecuación característica es $(3-\lambda)^2-1=0$, de donde $\lambda_1=4$, $\lambda_2=2$. Los autovectores normalizados son $v_1=(1,1)^T/\sqrt2$, $v_2=(1,-1)^T/\sqrt2$. Así $\sigma_1=2$, $\sigma_2=\sqrt2$. Multiplica por $A$: $Av_1=(\sqrt2,\sqrt2,0)^T$ y $Av_2=(0,0,\sqrt2)^T$. Dividiendo por las ganancias obtenemos $u_1=(1,1,0)^T/\sqrt2$, $u_2=(0,0,1)^T$. Podemos escoger $u_3=(1,-1,0)^T/\sqrt2$. Comprueba que $A^Tu_3=0$.

La factorización completa es

$$U=\begin{pmatrix}1/\sqrt2&0&1/\sqrt2\\1/\sqrt2&0&-1/\sqrt2\\0&1&0\end{pmatrix},\quad \Sigma=\begin{pmatrix}2&0\\0&\sqrt2\\0&0\end{pmatrix},\quad V=\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}.$$

Para verificar sin multiplicar tres matrices, escribe $A=2u_1v_1^T+\sqrt2 u_2v_2^T$. El primer término es $\begin{pmatrix}1&1\\1&1\\0&0\end{pmatrix}$ y el segundo $\begin{pmatrix}0&0\\0&0\\1&-1\end{pmatrix}$. Su suma recupera exactamente $A$.

Si $A$ describe sensores, la entrada simétrica $v_1$ se amplifica por 2 y se mide en la combinación de los dos primeros sensores; la antisimétrica $v_2$ se mide en el tercero con ganancia $\sqrt2$. La diferencia entre las dos primeras lecturas no contiene señal del modelo ideal y sirve para detectar ruido o un modelo inadecuado.

## 8. Geometría, comparación con autovalores y cuatro subespacios

Escribe $x=\sum_j\alpha_jv_j$. Entonces $Ax=\sum_{i=1}^r\sigma_i\alpha_i u_i$. La transformación $V^T$ expresa $x$ en las direcciones de entrada, $\Sigma$ cambia sus escalas y puede eliminar componentes o añadir coordenadas nulas, y $U$ lo expresa en coordenadas de salida. Una esfera unitaria se transforma en una elipsoide (o una elipsoide degenerada). Los semiejes no nulos son los valores singulares. Una inversión de orientación puede estar contenida en las matrices ortogonales; no todos esos factores son rotaciones propias.

La diagonalización $A=P\Lambda P^{-1}$ expresa una aplicación cuadrada en una sola base de autovectores, si existe. La SVD usa dos bases y siempre existe. Una matriz simétrica con autovalores negativos tiene valores singulares $|\lambda_i|$; el signo se absorbe en una base. Una matriz no normal puede tener autovalores pequeños y valores singulares grandes. Por ejemplo $A=\begin{pmatrix}0&10\\0&0\end{pmatrix}$ tiene ambos autovalores cero, pero $Ae_2=10e_1$. Su mayor ganancia singular es 10 y su rango es uno. La potencia $A^2=0$ describe una cuestión diferente: la aplicación repetida del operador.

La SVD también organiza los cuatro subespacios fundamentales:

| Subespacio | Base | Dimensión |
|---|---|---:|
| $\operatorname{im}A$ | $u_1,\ldots,u_r$ | $r$ |
| $\ker A^T$ | $u_{r+1},\ldots,u_m$ | $m-r$ |
| $\operatorname{im}A^T$ | $v_1,\ldots,v_r$ | $r$ |
| $\ker A$ | $v_{r+1},\ldots,v_n$ | $n-r$ |

**Demostración.** Las imágenes de la base de entrada ya se conocen, por lo que las primeras $r$ columnas de $U$ generan la imagen. Por ortogonalidad, sus complementos son exactamente los vectores que anulan todas las columnas de $A$ al tomar productos internos, es decir el núcleo de $A^T$. La demostración para $A^T$ intercambia los roles de $U$ y $V$. Esto vuelve a demostrar rango–nulidad y la igualdad de rango fila y columna de la Clase 05. En la SVD económica pueden faltar vectores del núcleo si $n>m$; para una base completa usa `full_matrices=True` o una rutina específica de espacio nulo.

## 9. Normas matriciales y condicionamiento

La norma espectral inducida por la norma euclidiana es $\|A\|_2=\max_{\|x\|_2=1}\|Ax\|_2$. Si $x=V\alpha$, entonces $\|\alpha\|=1$ y $\|Ax\|^2=\sum_i\sigma_i^2\alpha_i^2\le\sigma_1^2$. La igualdad se alcanza con $x=v_1$. Por tanto $\|A\|_2=\sigma_1$. La norma de Frobenius mide la suma cuadrática de todas las entradas: $\|A\|_F^2=\operatorname{tr}(A^TA)=\sum_i\sigma_i^2$. No se debe confundir la norma espectral con la de Frobenius; `np.linalg.norm(A)` usa Frobenius para una matriz 2D por defecto, mientras `ord=2` selecciona la espectral.

Para $A$ cuadrada invertible, la SVD de su inversa invierte los factores: $A^{-1}=V\Sigma^{-1}U^T$, y $\|A^{-1}\|_2=1/\sigma_n$. El número de condición es $\kappa_2(A)=\sigma_1/\sigma_n$. Para rectangular de rango completo se puede usar la razón entre el mayor y el menor singular de la lista de longitud $p$; para rango deficiente esa razón es infinita. La condición restringida a las direcciones observables usa $\sigma_r$ en el denominador; siempre especifica cuál usas. Si $m<n$, rango fila completo no implica que el problema inverso tenga solución única.

**Ejemplo resuelto 5.** Sea $A=\operatorname{diag}(1,10^{-4})$. Para $x=(1,1)^T$, $b=(1,10^{-4})^T$. Un error $\delta b=(0,10^{-3})^T$ produce $\delta x=(0,10)^T$, aunque la perturbación de datos tiene norma $0.001$. El número de condición es $10^4$. El sistema tiene solución única y puede resolverse con residuo exactamente cero; aun así, los parámetros inferidos a partir de datos perturbados pueden ser muy malos. La dificultad es del problema, no necesariamente del algoritmo.

Cuando $A$ tiene rango columna completo, los valores propios de $A^TA$ son $\sigma_i^2$, y $\kappa_2(A^TA)=\kappa_2(A)^2$. Así una condición de $10^8$ puede convertirse en $10^{16}$ al formar las ecuaciones normales, cercana al inverso del epsilon de máquina de float64. Las ecuaciones normales siguen siendo matemáticamente válidas; lo que cambia es la precisión disponible. QR y SVD suelen evitar ese deterioro adicional. No pueden, sin embargo, recuperar direcciones que los datos no miden de forma fiable.

## 10. Rango exacto, numérico y efectivo

En álgebra exacta, el rango es el número de valores singulares estrictamente positivos. En cómputo, un singular teóricamente nulo puede aparecer como $10^{-16}$ debido al redondeo. Se utiliza un umbral, por ejemplo $\tau=\max(m,n)\,\epsilon_{\mathrm{mach}}\sigma_1$, donde $\epsilon_{\mathrm{mach}}$ depende del tipo numérico. Un rango numérico es entonces $\#\{i:\sigma_i>\tau\}$. Es una convención dependiente de escala y precisión, no una verdad física absoluta. Si $A=0$, todos los singulares son cero y el rango es cero incluso cuando $\tau=0$.

El rango efectivo para un experimento debe considerar además magnitud del ruido, unidades, precisión del modelo y amplitud esperada de parámetros. Una dirección singular de $10^{-6}$ puede ser matemáticamente no nula y resoluble en aritmética de máquina, pero ser inutilizable si la incertidumbre de las observaciones es $10^{-3}$. El corte de máquina detecta degeneración numérica, no necesariamente degeneración experimental. Si hay parámetros con unidades distintas, una razón entre singulares de la matriz sin escalar puede depender arbitrariamente de si expresamos una longitud en metros o milímetros. Escala las coordenadas según magnitudes físicas y, si corresponde, blanquea los datos; documenta los cambios para regresar a unidades físicas.

Para comparar rangos, conserva el mismo criterio de tolerancia y no reemplaces `matrix_rank` por un conteo de desigualdad estricta a cero en coma flotante. En presencia de singulares repetidos o muy próximos, una base individual puede ser sensible aunque el subespacio conjunto sea estable. El objeto relevante para medir estabilidad de un subespacio es su proyector ortogonal, no el signo de cada vector.

## 11. Pseudoinversa de Moore–Penrose

Para una matriz rectangular o singular no existe inversa ordinaria. Definimos

$$A^+=V_r\operatorname{diag}(1/\sigma_1,\ldots,1/\sigma_r)U_r^T.$$

Si $r=0$, $A^+$ es la matriz cero de forma $n\times m$. Las cuatro ecuaciones de Penrose son $AA^+A=A$, $A^+AA^+=A^+$, $(AA^+)^T=AA^+$ y $(A^+A)^T=A^+A$. Para demostrarlas, sustituimos la SVD compacta. Por ortonormalidad, $AA^+=U_rU_r^T$ y $A^+A=V_rV_r^T$; ambos son proyectores simétricos. Multiplicar nuevamente por $A$ y $A^+$ respectivamente da las dos primeras identidades. La pseudoinversa coincide con la inversa cuando $A$ es cuadrada no singular.

**Unicidad.** Sea $B$ otra matriz que satisface las cuatro identidades. En bases singulares, $C=V^TBU$, y la matriz de $A$ tiene un bloque invertible $D=\operatorname{diag}(\sigma_1,\ldots,\sigma_r)$ y ceros restantes. De $\Sigma C\Sigma=\Sigma$ se obtiene $C_{11}=D^{-1}$. La simetría de $\Sigma C$ fuerza $C_{12}=0$, y la de $C\Sigma$ fuerza $C_{21}=0$. Finalmente $C\Sigma C=C$ fuerza $C_{22}=0$. Los bloques vacíos no requieren tratamiento adicional. Por tanto $C=\Sigma^+$ y $B=A^+$.

**Ejemplo resuelto 6.** Sea $A=\begin{pmatrix}1&1\\2&2\end{pmatrix}=ab^T$, con $a=(1,2)^T$, $b=(1,1)^T$. Como $u=a/\sqrt5$, $v=b/\sqrt2$, $\sigma=\sqrt{10}$, se obtiene $A^+=ba^T/(\|a\|^2\|b\|^2)=\frac1{10}\begin{pmatrix}1&2\\1&2\end{pmatrix}$. Para datos $y=(3,6)^T$, $A^+y=(1.5,1.5)^T$. Todas las soluciones exactas tienen suma 3; la pseudoinversa escoge la de menor norma euclidiana. Si las variables tuvieran escalas físicas distintas, esa elección matemática no sería automáticamente la de menor energía; habría que escoger una métrica adecuada.

## 12. Mínimos cuadrados de mínima norma: demostración

Considera $\min_x\|Ax-b\|_2^2$. Sea $x=V\alpha$ y $\beta=U^Tb$. Por la invariancia de la norma bajo una matriz ortogonal,

$$\|Ax-b\|^2=\sum_{i=1}^r(\sigma_i\alpha_i-\beta_i)^2+\sum_{i=r+1}^{m}\beta_i^2.$$

Cada término del primer sumatorio alcanza su mínimo cero cuando $\alpha_i=\beta_i/\sigma_i$. Las coordenadas $\alpha_{r+1},\ldots,\alpha_n$ quedan libres porque no influyen en $Ax$. Todas las soluciones son

$$x=A^+b+z,\quad z\in\ker A.$$

La solución $A^+b$ es ortogonal al núcleo y $\|A^+b+z\|^2=\|A^+b\|^2+\|z\|^2$. Se demuestra que $z=0$ da la única solución de mínima norma. La predicción ajustada $AA^+b$ es la proyección de $b$ en $\operatorname{im}A$; el residuo es ortogonal a ese espacio. Si $b$ pertenece a la imagen, el residuo mínimo vale cero; si no, es positivo. Esto incluye sistemas sobredeterminados, subdeterminados, incompatibles y degenerados.

**Ejemplo resuelto 7.** Un sensor mide la suma de dos fuentes: $A=(1\ \ 1)$, $b=6$. Cualquier $(3+t,3-t)$ es solución exacta. La norma cuadrática es $(3+t)^2+(3-t)^2=18+2t^2$ y se minimiza en $t=0$. No hay evidencia de que las fuentes reales sean iguales: es solamente la convención de mínima norma. Añadir un sensor que mida $x_1-x_2$ permitiría distinguirlas. Este ejemplo es una advertencia para ML: si dos características son redundantes, la función de pérdida puede tener una familia de minimizadores y los pesos individuales no son identificables.

En código, `np.linalg.lstsq(A,b,rcond=None)` devuelve solución, información de residuos, rango y singulares. El arreglo de residuos puede venir vacío si no hay rango columna completo o si $m\le n$, lo que no implica error cero; calcula `np.linalg.norm(A @ x - b)` explícitamente. `pinv` es útil para estudiar el operador completo, pero no es necesario formar una matriz pseudoinversa si solo quieres resolver un término independiente. Ambos métodos emplean un criterio numérico para descartar valores demasiado pequeños.

## 13. Aproximaciones de rango bajo

La forma compacta puede escribirse $A=\sum_{i=1}^r\sigma_i u_iv_i^T$. Cada producto externo tiene rango uno y norma de Frobenius uno antes de multiplicarlo por $\sigma_i$. Además, $\langle u_iv_i^T,u_jv_j^T\rangle_F=(u_i^Tu_j)(v_i^Tv_j)=\delta_{ij}$. Es una expansión ortogonal en el espacio de matrices equipado con el producto interno de Frobenius. Definimos

$$A_k=\sum_{i=1}^{k}\sigma_i u_iv_i^T,$$

con $0\le k\le r$. La suma vacía es la matriz cero. El rango es exactamente $k$ si todos los valores retenidos son positivos. El error de reconstrucción satisface

$$\|A-A_k\|_2=\sigma_{k+1},\qquad \|A-A_k\|_F^2=\sum_{i=k+1}^r\sigma_i^2,$$

con error cero cuando $k=r$. El primero mide el peor error sobre entradas unitarias; el segundo mide energía cuadrática total perdida. El porcentaje de energía matricial retenida es $\sum_{i\le k}\sigma_i^2/\sum_i\sigma_i^2$ para una matriz no nula. No siempre equivale a porcentaje de información científica ni a varianza estadística si no hemos centrado los datos.

**Ejemplo resuelto 8.** Para $A=\operatorname{diag}(6,3,1)$, $A_1=\operatorname{diag}(6,0,0)$ tiene error espectral 3 y Frobenius $\sqrt{10}$. Con rango 2, ambos errores valen 1. La energía retenida para $k=1$ es $36/46\approx78.26\%$, y para $k=2$ es $45/46\approx97.83\%$. El hecho de retener casi 98% no significa que la tercera dirección carezca de importancia; si contiene una señal diagnóstica de amplitud pequeña, podría ser precisamente lo que queremos medir.

## 14. Teorema de Eckart–Young–Mirsky: optimalidad

Para toda matriz $B$ de rango a lo sumo $k<r$, las dos normas anteriores tienen como minimizador $A_k$. Demostraremos ambas versiones. Para la norma espectral, considera $S=\operatorname{span}(v_1,\ldots,v_{k+1})$. Tiene dimensión $k+1$. Como $\dim\ker B\ge n-k$, se tiene $\dim S+\dim\ker B>n$. Por la fórmula de dimensión de la suma de subespacios, existe un vector unitario $x\in S\cap\ker B$. Escribe $x=\sum_{i\le k+1}c_i v_i$, con $\sum c_i^2=1$. Entonces

$$\|(A-B)x\|^2=\|Ax\|^2=\sum_{i\le k+1}\sigma_i^2c_i^2\ge\sigma_{k+1}^2.$$

Al tomar el máximo sobre vectores unitarios, $\|A-B\|_2\ge\sigma_{k+1}$. Como $A_k$ alcanza la cota, es óptima. Si $k\ge r$, basta escoger $B=A$. No hemos supuesto que $A$ sea simétrica ni cuadrada.

Para Frobenius, sea $P$ el proyector ortogonal sobre $\operatorname{im}B$, de dimensión $d\le k$. Descomponemos cada columna del error en la componente paralela a la imagen de $B$ y su componente perpendicular:

$$\|A-B\|_F^2=\|(I-P)A\|_F^2+\|PA-B\|_F^2\ge\|(I-P)A\|_F^2.$$

Por invariancia de Frobenius al multiplicar a la derecha por $V$, $\|PA\|_F^2=\sum_{i=1}^r\sigma_i^2\|Pu_i\|^2$. Definimos $w_i=\|Pu_i\|^2$, para la base completa de $U$. Cada $w_i\in[0,1]$ y $\sum_{i=1}^m w_i=\operatorname{tr}P=d\le k$. Al extender la lista de $\sigma_i^2$ con ceros, su suma ponderada no supera $\sum_{i=1}^k\sigma_i^2$: si un peso queda fuera de los primeros $k$ mientras uno de los primeros no está saturado, trasladarlo al índice anterior no reduce la suma; como los pesos son no negativos y su total no excede $k$, la cota se cumple. Por ortogonalidad de $P$ e $I-P$,

$$\|(I-P)A\|_F^2=\|A\|_F^2-\|PA\|_F^2\ge\sum_{i>k}\sigma_i^2.$$

$A_k$ alcanza la cota porque su imagen es el espacio de los primeros $k$ vectores izquierdos y $PA=A_k$. Esto concluye la demostración. Si hay un empate $\sigma_k=\sigma_{k+1}$, diferentes subespacios dentro del bloque empatado pueden alcanzar el mismo error. Tampoco debemos asumir unicidad en norma espectral incluso sin empate: por ejemplo, $\operatorname{diag}(3,1)$ se aproxima con $\operatorname{diag}(2,0)$ y $\operatorname{diag}(3,0)$ con error espectral 1. El teorema garantiza una solución óptima, no una descripción universal de todos los minimizadores.

## 15. Compresión de imágenes y campos físicos

Una imagen de escala de grises se puede representar como matriz $A$ de $m\times n$ intensidades. En vez de guardar $mn$ números, guardamos $U_k$, $s_k$ y $V_k^T$, que requieren $k(m+n+1)$ números reales. La reducción ideal de conteo es $mn/[k(m+n+1)]$. Para una imagen $512\times512$ y $k=20$, guardamos $20(1025)=20500$ números, frente a $262144$, un factor de aproximadamente 12.79. No es una estimación directa del tamaño de un archivo PNG o JPEG: las intensidades originales podrían ocupar 8 bits por píxel mientras los factores usan float64, y existen metadatos, cuantización y codificación. Si los factores usan 64 bits y los píxeles originales 8, la razón ideal de bytes se reduce a $262144/(8\cdot20500)\approx1.60$.

**Ejemplo resuelto 9.** Imagina un campo de temperatura discreto con matriz $A=f g^T$, donde $f$ es el perfil espacial y $g$ la evolución temporal. Si ninguno es nulo, solo hay un modo singular, de valor $\|f\|\|g\|$, y $A_1=A$. Una suma de tres patrones separables tiene rango a lo sumo tres, aunque su matriz sea muy grande. En un experimento real con ruido, la matriz podría tener rango algebraico máximo, pero una caída marcada del espectro señalaría una estructura dominante de pocos patrones. Esto inspira la descomposición ortogonal propia (POD) de campos físicos. Sus modos son patrones estadísticos de los datos, no necesariamente los autovectores dinámicos de las ecuaciones de movimiento. Los dos coinciden solo bajo condiciones adicionales sobre la dinámica, la excitación y la métrica.

El laboratorio generará una imagen térmica sintética y comparará varios rangos utilizando exactamente la misma escala de color. Sin esa precaución, dos imágenes normalizadas por separado pueden parecer más parecidas de lo que son. Además del error de Frobenius, examinaremos una región localizada de señal débil. Filtrar ruido mediante rango bajo funciona si hay separación entre componentes de señal y ruido; no hay teorema que garantice que toda componente singular pequeña sea ruido. Si una imagen reconstruida se recorta al intervalo válido de intensidades, ese recorte es un posprocesamiento que puede aumentar el rango; ya no es exactamente la solución de Eckart–Young.

## 16. PCA mediante SVD y la conexión con Clase 07

Supongamos $N\ge2$ observaciones en filas y $d$ características en columnas. Calcula la media de entrenamiento $\mu$, y centra $X_c=X-\mathbf 1\mu^T$. La covarianza muestral es $C=X_c^TX_c/(N-1)$. Si $X_c=U\Sigma V^T$, entonces

$$C=V\frac{\Sigma^T\Sigma}{N-1}V^T.$$

Los autovalores de covarianza son $\sigma_i^2/(N-1)$ (y ceros adicionales cuando corresponda). Las direcciones principales son las columnas de $V$. Para un vector centrado $x$, el código de $k$ componentes es $z=V_k^Tx$; en notación de observaciones por filas, $Z=X_cV_k$. La reconstrucción de datos es $X_k=ZV_k^T+\mathbf 1\mu^T$. Esta es precisamente la reconstrucción óptima de rango $k$ del conjunto centrado, más la media. Por eso las perspectivas de máxima varianza y mínimo error se conectan: la energía retenida en el subespacio es la suma de los cuadrados singulares seleccionados; dividir por $N-1$ produce varianza explicada.

**Ejemplo resuelto 10.** Considera cuatro mediciones centradas $(2,0),(-2,0),(0,1),(0,-1)$. Tenemos $X_c^TX_c=\operatorname{diag}(8,2)$; por tanto los singulares son $\sqrt8,\sqrt2$, y las varianzas muestrales $8/3$ y $2/3$. La primera componente explica $8/(8+2)=80\%$. Las dos primeras observaciones se reconstruyen exactamente con una componente, mientras las otras dos se reconstruyen como $(0,0)$. El error cuadrático total es 2, el singular descartado al cuadrado. El MSE por elemento es $2/(4\cdot2)=0.25$, mientras el error cuadrático medio por observación es $2/4=0.5$. La convención de denominador debe indicarse siempre.

En ML primero divide entrenamiento y prueba. Aprende $\mu$, escalas opcionales y direcciones $V_k$ solo con entrenamiento. Para transformar prueba resta la misma media, no una media calculada con datos de prueba. La elección de $k$ debe utilizar entrenamiento y validación o criterios físicos; no la prueba final. Estandarizar características altera la geometría y equivale a analizar otra covarianza; para magnitudes con unidades diferentes puede ser razonable, pero no es un paso universal. Para datos de sensores con diferentes precisiones puede ser preferible una métrica ligada a la incertidumbre. El curso retomará PCA como método de aprendizaje no supervisado; hoy nos interesa su fundamento algebraico.

## 17. Problemas inversos: sensibilidad y regularización

En física el modelo directo puede ser una integral, una ecuación diferencial o un operador de observación. Tras discretizarlo a menudo obtenemos $b=Ax+e$, donde $e$ representa ruido y discrepancia de modelo. Un problema bien planteado en el sentido de Hadamard requiere existencia, unicidad y dependencia continua de los datos. En dimensión finita, una matriz invertible cumple las tres condiciones matemáticas, pero una condición grande puede hacer impracticable la recuperación con precisión experimental. En problemas continuos, un operador suavizante puede tener inversa no acotada; refinar la discretización puede empeorar la condición. El capítulo introductorio de la parte III de Calin motiva esta distinción. No estamos resolviendo aquí todos los problemas inversos de ese libro: estudiaremos el caso lineal finito para preparar esa etapa.

Escribe $b=Ax_*+e$. En las coordenadas singulares,

$$u_i^Tb=\sigma_i v_i^Tx_*+u_i^Te.$$

La pseudoinversa produce, para $i\le r$,

$$v_i^T\hat x=v_i^Tx_*+\frac{u_i^Te}{\sigma_i}.$$

Si $e$ tiene media cero y covarianza $s_e^2I$, las coordenadas de ruido $u_i^Te$ tienen varianza $s_e^2$ y son incorrelacionadas. La varianza de la coordenada estimada es $s_e^2/\sigma_i^2$. Para una matriz de rango columna completo, la covarianza total es $s_e^2 V\operatorname{diag}(1/\sigma_i^2)V^T$. Para rango deficiente, esta expresión con $V_r$ describe solamente la parte estimable; no quiere decir que las direcciones del núcleo tengan incertidumbre física cero. La pseudoinversa las fija a cero por construcción, aunque los parámetros verdaderos podrían tener componentes allí. Un estimador puede ser preciso en el espacio observable y sesgado en el núcleo.

**SVD truncada (TSVD).** Elegimos conservar $k$ direcciones y definimos $\hat x_k=\sum_{i=1}^k(u_i^Tb/\sigma_i)v_i$. Los componentes no retenidos se anulan, lo cual elimina su amplificación de ruido pero introduce sesgo si el objeto real tiene energía en ellos. Para ruido de media cero, el error cuadrático esperado de parámetros es

$$\mathbb E\|\hat x_k-x_*\|^2=s_e^2\sum_{i\le k}\frac1{\sigma_i^2}+\sum_{i>k}^{n}|v_i^Tx_*|^2.$$

La demostración sigue de la ortogonalidad de $V$: cada coordenada retenida tiene error de media cero y la varianza anterior; cada descartada tiene error determinista $-v_i^Tx_*$. Así aparece explícitamente el intercambio entre sesgo y varianza. No podemos calcular la segunda suma con los datos de un experimento real porque $x_*$ es desconocido. Una simulación sí permite usarla para comprender el fenómeno. No confundas minimizar ese error con elegir parámetros a partir de la solución verdadera en aplicaciones reales.

**Ejemplo resuelto 11.** $A=\operatorname{diag}(1,0.01)$, $x_*=(2,1)^T$, $e=(0.02,0.02)^T$. Los datos son $(2.02,0.03)^T$. La inversa da $(2.02,3)^T$ y el error cuadrático de parámetros vale $0.0004+4=4.0004$. TSVD de rango 1 da $(2.02,0)^T$, con error cuadrático $0.0004+1=1.0004$. La solución exacta de los datos ruidosos tiene residuo cero, pero la truncada es más cercana al objeto verdadero en este caso. Si el segundo parámetro verdadero fuera grande y el ruido muy pequeño, truncar podría ser peor. No existe un rango óptimo universal independiente del problema y del ruido.

## 18. Tikhonov y filtros espectrales

Otra estrategia consiste en minimizar

$$J_\alpha(x)=\|Ax-b\|^2+\alpha\|x\|^2,\qquad\alpha>0.$$

Aquí $\alpha$ multiplica directamente la norma al cuadrado; algunos textos usan $\lambda^2$ en vez de $\alpha$. En coordenadas singulares $c_i=v_i^Tx$ y $\beta_i=u_i^Tb$, se separan los términos $(\sigma_i c_i-\beta_i)^2+\alpha c_i^2$ para $i\le r$. Derivando cada cuadrática respecto a $c_i$, se obtiene $(\sigma_i^2+\alpha)c_i=\sigma_i\beta_i$. Para las direcciones nulas, $c_i=0$. Por tanto

$$\hat x_\alpha=\sum_{i=1}^r\frac{\sigma_i}{\sigma_i^2+\alpha}(u_i^Tb)v_i.$$

La derivación matricial equivalente da $(A^TA+\alpha I)x=A^Tb$. La matriz es SPD porque $x^T(A^TA+\alpha I)x=\|Ax\|^2+\alpha\|x\|^2>0$. Podemos resolver mediante Cholesky para problemas bien escalados, o mediante QR/SVD del sistema aumentado $\begin{pmatrix}A\\\sqrt\alpha I\end{pmatrix}x\approx\begin{pmatrix}b\\0\end{pmatrix}$, evitando formar la Gram. El filtro de inversión $g_\alpha(\sigma)=\sigma/(\sigma^2+\alpha)$ está acotado por $1/(2\sqrt\alpha)$, pues $(\sigma-\sqrt\alpha)^2\ge0$. En cambio, $1/\sigma$ diverge cuando $\sigma\to0$. La fracción de señal retenida en cada dirección es $f_i=\sigma_i^2/(\sigma_i^2+\alpha)$, que va de cero a uno de forma suave. TSVD usa un filtro de señal binario. Esta diferencia explica que ambas estrategias puedan dar resultados distintos sin que ninguna sea siempre superior.

**Ejemplo resuelto 12.** Para los datos del ejemplo anterior y $\alpha=10^{-3}$, las coordenadas regularizadas son $2.02/1.001\approx2.01798$ y $0.01(0.03)/(0.0001+0.001)\approx0.27273$. El error cuadrático es aproximadamente $0.52925$, inferior al de TSVD en ese ejemplo. Observa que hemos penalizado también la dirección bien medida; no es simplemente una corrección exclusiva de la segunda coordenada. En el límite $\alpha\to0^+$ recuperamos la pseudoinversa en aritmética exacta; en el límite $\alpha\to\infty$ obtenemos cero.

Si los parámetros son magnitudes de unidades diferentes, la penalización euclidiana de sus valores numéricos puede no tener sentido. Podemos usar $\|L(x-x_0)\|^2$ para penalizar desviaciones de un estado de referencia o diferencias espaciales. La ecuación normal generalizada es $(A^TA+\alpha L^TL)x=A^Tb+\alpha L^TLx_0$, invertible si $\ker A\cap\ker L=\{0\}$. Si el ruido tiene covarianza SPD $C$, primero blanquea con Cholesky y resuelve mínimos cuadrados ponderados. Eso lleva a minimizar $(Ax-b)^TC^{-1}(Ax-b)$, más la penalización apropiada. No es obligatorio asumir que el ruido es gaussiano para definir esta métrica, aunque la interpretación de máxima verosimilitud sí depende de las hipótesis probabilísticas.

## 19. Aplicación: recuperar un perfil físico suavizado

Considera un arreglo de sensores que mide una señal espacial $x$ después de difuminarla. Un modelo sencillo es $A_{ij}\propto\exp[-(s_i-s_j)^2/(2w^2)]$, normalizado por fila para que una señal constante se conserve. El parámetro $w$ es la anchura del sensor; cuanto mayor sea, más promedia las variaciones cercanas. No lo confundas con la amplitud de ruido. El sistema discreto representa un suavizado, no un modelo universal de todos los instrumentos. Si se aproxima una integral continua, deben justificarse los pesos de cuadratura y las condiciones de frontera; nuestra normalización describe específicamente un promedio local discreto.

Para una malla de 80 puntos y ruido gaussiano añadido al vector de observaciones, veremos que algunos valores singulares son muy pequeños. La inversión sin regularización produce oscilaciones de gran amplitud y puede ser incompatible con el conocimiento físico, incluso si el residuo es mínimo. Aplicaremos TSVD y Tikhonov. Elegiremos el parámetro mediante el principio de discrepancia, es decir, buscaremos un residuo cuya norma sea cercana a la magnitud esperada del ruido $s_e\sqrt m$. La igualdad no es exacta para cada realización aleatoria; es un criterio de orden de magnitud basado en $\mathbb E\|e\|^2=ms_e^2$. Si hay error de modelo, el criterio debe incorporar ese término. En el laboratorio la selección no usa el perfil verdadero; este solo se utiliza después para calcular el error de reconstrucción y entender las limitaciones del método en una simulación controlada.

Puedes relacionar este problema con espectroscopía, sensores de temperatura, tomografía, ecuaciones integrales y reconstrucción de señales. Ninguna de estas aplicaciones requiere afirmar que un método de aprendizaje automático elimina la falta de identificabilidad. Si dos estados físicos producen mediciones indistinguibles, un método de inferencia puede incorporar una hipótesis adicional o una distribución a priori, pero no extraer información inexistente de las observaciones. Diseñar mejores sensores, modificar condiciones experimentales o añadir mediciones independientes puede ser más eficaz que cambiar el algoritmo.

## 20. Selección práctica de algoritmos y verificación

Para resolver un sistema general cuadrado, empieza por `solve`; para mínimos cuadrados, `lstsq`; para una matriz SPD con múltiples términos independientes, `cho_factor` y `cho_solve` de SciPy o dos sustituciones triangulares. Usa `svd` si necesitas el espectro, una aproximación de bajo rango o diagnóstico de identificabilidad. Si necesitas bases de un núcleo amplio, usa SVD completa. En la práctica la dimensión y la estructura dispersa determinan si conviene un algoritmo iterativo de valores singulares extremos. No calcules una inversa explícita solo para multiplicarla por un vector, pues suele ser más costoso y puede introducir errores adicionales. Los métodos que trabajan con el operador directamente pueden evitar almacenar una matriz completa.

Las verificaciones mínimas de una SVD son error relativo de reconstrucción, ortogonalidad de las bases y orden de los valores singulares; para una pseudoinversa, comprueba las cuatro identidades de Penrose o las propiedades del ajuste. En un cálculo mal condicionado los errores absolutos pueden crecer aunque el algoritmo sea estable: mide errores relativos con escalas pertinentes. Para Cholesky, comprueba simetría, diagonal positiva y reconstrucción. Para problemas de identificación, separa residual en datos, incertidumbre de parámetros y error de predicción en observaciones independientes. Un solo MSE no responde todas las preguntas. Usa semillas reproducibles y deja constancia de unidades, tolerancias y tipo numérico.

## 21. Laboratorios y proyecto integrador

Los seis laboratorios incluyen Cholesky y covarianza; geometría y cuatro subespacios de SVD; pseudoinversa y condicionamiento; compresión de imágenes sintéticas; PCA con separación entrenamiento/prueba; y recuperación de un perfil mediante regularización. Todos los ejemplos son ejecutables sin archivos externos. El proyecto consiste en diseñar un sensor de suavizado diferente, construir su operador para dos anchuras, simular ruido de dos niveles, elegir una regularización sin usar la verdad y comparar el resultado contra una simulación independiente. Entrega una tabla de condición, rango numérico, residual, error de parámetros (solo si la verdad está disponible) y tiempo de cálculo; explica por qué cambia cada magnitud. El informe debe incluir dos gráficos, una limitación física y una propuesta de mejora experimental. Como extensión, utiliza una penalización de diferencias finitas, compara con la norma euclidiana y justifica las condiciones de frontera.

## 22. Formulario y glosario

| Concepto | Expresión |
|---|---|
| Cholesky (SPD) | $A=LL^T$ |
| SVD | $A=U\Sigma V^T$ |
| Ganancia singular | $Av_i=\sigma_i u_i$ |
| Norma espectral | $\|A\|_2=\sigma_1$ |
| Frobenius | $\|A\|_F^2=\sum_i\sigma_i^2$ |
| Condición (rango completo) | $\kappa_2=\sigma_1/\sigma_p$ |
| Pseudoinversa | $A^+=V_r\Sigma_r^{-1}U_r^T$ |
| Ajuste de mínima norma | $\hat x=A^+b$ |
| Error óptimo de rango $k$ | $\sigma_{k+1}$ y $\sqrt{\sum_{i>k}\sigma_i^2}$ |
| PCA | $\lambda_i(C)=\sigma_i(X_c)^2/(N-1)$ |
| Tikhonov | $g_\alpha(\sigma)=\sigma/(\sigma^2+\alpha)$ |

**Glosario:** singular value = valor singular; right/left singular vector = vector singular derecho/izquierdo; low-rank approximation = aproximación de bajo rango; pseudoinverse = pseudoinversa; ill-conditioned = mal condicionado; ill-posed = mal planteado; regularization = regularización; whitening = blanqueamiento; rank truncation = truncamiento de rango; principal component = componente principal; residual = residuo; inverse problem = problema inverso.

Errores frecuentes: confundir singulares con autovalores de una matriz no simétrica; usar Cholesky en matrices semidefinidas; tomar `Vt` por `V`; invertir singulares cercanos a cero sin criterio; confundir energía retenida con relevancia científica; ajustar PCA usando prueba; comparar vectores singulares por signo; atribuir ruido a toda dirección de baja energía; confundir regularización con recuperación garantizada de la verdad; tratar un número de condición dependiente de unidades como propiedad absoluta.

## 23. Cierre y autoevaluación

Al finalizar deberías poder demostrar la existencia de SVD a partir del teorema espectral, derivar la pseudoinversa y justificar el ajuste de mínima norma, demostrar las cotas de aproximación óptima, explicar la conexión PCA–SVD y decidir entre factorizaciones según el modelo. Resuelve primero los [ejercicios](ejercicios.ipynb); compara con [soluciones](soluciones.ipynb) después. Realiza la [evaluación](evaluacion.md) sobre veinte puntos y registra tu nota en privado. El material disponible no equivale a una clase aprobada. La Clase 09 comienza cálculo diferencial y vectorial; necesitaremos normas, formas cuadráticas y transformaciones para interpretar gradientes, Jacobianos y Hessianos. La unidad posterior de optimización retomará el efecto del espectro sobre la convergencia de algoritmos.
