# Clase 10 · Diferenciación matricial y automática

**IRBIS ML | Módulo I | Unidad 4: Cálculo y optimización | Edición universitaria extendida**

## 0. Ruta de aprendizaje

En la Clase 09 aprendimos que la derivada es la mejor aproximación lineal local a una función diferenciable. Ahora usaremos ese concepto para calcular la sensibilidad de funciones con cientos o millones de parámetros sin escribir millones de derivadas. El objetivo es comprender la retropropagación antes de emplear los optimizadores de las próximas clases. La programación no sustituye la demostración: cada algoritmo se construirá a partir de diferenciales, productos internos y regla de la cadena.

Lectura principal: Deisenroth, Faisal y Ong, *Mathematics for Machine Learning*, §§5.4–5.6 (pp. 155–164 del ejemplar del proyecto). Complementos: Zhang et al., *Dive into Deep Learning*, §2.5 (pp. 60–64), y Prince, *Understanding Deep Learning*, §§7.2–7.4 (pp. 97–107, aproximadamente). La notación, los ejemplos numéricos, los experimentos físicos y las implementaciones son desarrollos didácticos propios. Consulta [Referencias](referencias.md).

Duración sugerida: 12–14 horas: 4 h teoría y demostraciones, 2 h cálculo a mano, 4 h laboratorios, 2 h ejercicios y evaluación, 2 h proyecto opcional. Prerrequisitos: clases 03, 05–06 y 09, álgebra de matrices, producto de Frobenius, Jacobiano y gradiente. Objetivos: deducir gradientes matriciales, implementar AD directa e inversa, comprobar JVP/VJP, derivar una red de dos capas por lotes, identificar fallos de autodiferenciación y calcular sensibilidades en modelos físicos.

## 1. De una derivada escalar a millones de parámetros

Considera una medición de temperatura $T(t)=T_a+A e^{-kt}$. Si el objetivo fuese estimar solo $k$, bastaría derivar una función escalar. Si calibramos cien sensores con parámetros distintos y un modelo compartido de respuesta, la entrada del problema puede ser un conjunto de matrices. Una función de pérdida reduce sus predicciones a un escalar. Para ajustar esos parámetros se necesita el gradiente respecto de todos ellos, no solo la pendiente en una dirección.

Diferenciación simbólica significa manipular expresiones para obtener una fórmula; diferenciación numérica por diferencias finitas evalúa una función en puntos vecinos; diferenciación automática (AD) evalúa derivadas de un programa aplicando reglas locales de derivación a cada operación ejecutada. AD no es aproximar una derivada con un paso pequeño. Sus resultados están sujetos a la aritmética de punto flotante, las reglas implementadas y la diferenciabilidad del programa. No descubre por sí misma la ley física correcta.

La distinción entre variable y parámetro depende del problema. En la ley de enfriamiento, $t$ puede ser una entrada fija y $k$ un parámetro entrenable. En otro experimento interesa calcular $\partial T/\partial t$. Una vez definido el mapa matemático, ambas son derivadas legítimas, pero responden a preguntas diferentes. El orden de los argumentos y sus unidades deben registrarse.

## 2. Convenciones, dimensiones y diferenciales

Usaremos vectores columna. Para $f:\mathbb R^n\to\mathbb R^m$ definimos $J_f\in\mathbb R^{m\times n}$ con $[J_f]_{ij}=\partial f_i/\partial x_j$. El diferencial aplicado a una perturbación $h$ es $Df(x)[h]=J_f h$. Para una pérdida escalar $L$, su gradiente columna satisface $dL=\nabla_x L^T dx$. Algunos libros escriben la derivada escalar como fila; es el traspuesto de nuestro gradiente. Esta elección no modifica la derivada, solo su representación.

Para una matriz $X\in\mathbb R^{m\times n}$ y una función escalar $L(X)$, el producto de Frobenius es

$$\langle A,B\rangle_F=\sum_{ij} A_{ij}B_{ij}=\operatorname{tr}(A^TB).$$

Por definición, $dL=\langle G,dX\rangle_F=\operatorname{tr}(G^T dX)$, con $G=\nabla_X L$ de la misma forma que $X$. Esta convención sirve también para tensores de cualquier forma, usando la suma sobre todos sus índices. El diferencial es un mapa lineal; escribir $dX$ no supone que todos los elementos cambien en la misma dirección.

**Demostración de unicidad.** Si dos matrices $G,H$ representan el mismo diferencial, entonces $\langle G-H,E\rangle_F=0$ para toda matriz perturbación $E$. Al elegir $E=G-H$ obtenemos $\|G-H\|_F^2=0$, luego $G=H$. La representación existe porque los elementos de la base canónica de matrices permiten reconstruir cualquier funcional lineal. Así, identificar el coeficiente de $dX$ dentro de una traza es una forma rigurosa de deducir un gradiente.

**Ejemplo 1.** Sea $L(X)=X_{11}^2+3X_{12}X_{21}$ para $X$ de forma $(2,2)$. Derivando elemento por elemento, $G=\begin{pmatrix}2X_{11}&3X_{21}\\3X_{12}&0\end{pmatrix}$. En $X=\begin{pmatrix}1&2\\4&5\end{pmatrix}$ resulta $G=\begin{pmatrix}2&12\\6&0\end{pmatrix}$. Si $E=\begin{pmatrix}0&1\\-1&0\end{pmatrix}$, la derivada direccional no normalizada es $12-6=6$. Al expandir $L(X+tE)=1+3(2+t)(4-t)=25+6t-3t^2$, el coeficiente de $t$ es exactamente seis. La matriz gradiente no tiene por qué ser simétrica aunque $X$ sea cuadrada.

## 3. Vectorización y Jacobianos de matrices

Si $F:\mathbb R^{p\times q}\to\mathbb R^{m\times n}$, cada salida $F_{ij}$ depende de $pq$ entradas. El arreglo de derivadas tiene cuatro índices $\partial F_{ij}/\partial X_{kl}$ y forma $(m,n,p,q)$. En álgebra lineal podemos vectorizar por columnas para representarlo como una matriz de tamaño $mn\times pq$. En NumPy, `reshape(-1, order='F')` corresponde a esa convención. El orden por defecto de NumPy es por filas; mezclarlo con una identidad derivada para columnas permuta índices y puede generar gradientes erróneos sin lanzar excepciones.

**Ejemplo 2.** Para $f=Ax$, $A\in\mathbb R^{m\times n}$, tenemos $f_i=\sum_j A_{ij}x_j$. Con $x$ fijo,

$$\frac{\partial f_i}{\partial A_{kl}}=\delta_{ik}x_l.$$

El diferencial general, si cambian ambos, es $df=dA\,x+A\,dx$. Se obtiene expandiendo $(A+E)(x+h)-Ax=Ex+Ah+Eh$; el último término es de segundo orden porque su norma está acotada por $\|E\|\|h\|$. Por columnas, $J_A=x^T\otimes I_m$. Para $A=\begin{pmatrix}1&2\\3&4\end{pmatrix}$ y $x=(2,-1)^T$, $f=(0,2)^T$. El Jacobiano respecto de $(A_{11},A_{21},A_{12},A_{22})$ es $\begin{pmatrix}2&0&-1&0\\0&2&0&-1\end{pmatrix}$. Perturbar únicamente $A_{21}$ cambia solo $f_2$ con pendiente dos.

El símbolo $\otimes$ denota el producto de Kronecker. Una identidad útil, con dimensiones compatibles, es $\operatorname{vec}(AXB)=(B^T\otimes A)\operatorname{vec}(X)$. Para demostrarla basta comprobar la igualdad sobre cada matriz base $E_{ij}=e_ie_j^T$ y usar linealidad: $AE_{ij}B=(Ae_i)(e_j^TB)$, cuya vectorización apila columnas proporcionales a $Ae_i$. Sin embargo, materializar el producto de Kronecker suele ser innecesario. La operación original `A @ E @ B` realiza directamente el JVP.

## 4. Herramientas de traza y regla del producto

La traza de una matriz cuadrada es la suma de sus elementos diagonales. Para $A\in\mathbb R^{m\times n}$ y $B\in\mathbb R^{n\times m}$, $\operatorname{tr}(AB)=\sum_{ij} A_{ij}B_{ji}=\operatorname{tr}(BA)$. La propiedad cíclica extiende este argumento a productos con traza definida. No permite permutar factores arbitrariamente: $\operatorname{tr}(ABC)$ en general difiere de $\operatorname{tr}(ACB)$.

Si $Z=XY$, entonces $dZ=dX\,Y+X\,dY$. La demostración proviene de expandir $(X+E)(Y+F)=XY+EY+XF+EF$ y acotar el producto de perturbaciones. Para $Z=X^T$, $dZ=(dX)^T$. Y para $L=\operatorname{tr}(X)$, $dL=\operatorname{tr}(I^T dX)$, así que el gradiente es $I$. Si $L=\operatorname{tr}(C^T X)$, el gradiente es $C$.

**Ejemplo 3.** Si $Z=R^TR$ (matriz de Gram), $dZ=dR^TR+R^TdR$. Sea $L=\langle C,Z\rangle_F$. Entonces $dL=\operatorname{tr}(C^T dR^T R)+\operatorname{tr}(C^T R^T dR)$. En el primer término usamos la invariancia de la traza bajo trasposición y en el segundo la forma de Frobenius. Resulta $\nabla_R L=R(C+C^T)$. Si $C$ es antisimétrica, el gradiente y la pérdida son cero: toda matriz de Gram es simétrica. Si $C=I$, $L=\|R\|_F^2$ y el gradiente es $2R$. Comprueba numéricamente que la forma del gradiente coincide con $R$ y no con $C$.

## 5. Gradientes de formas cuadráticas y energía

Para $L(x)=x^TAx$, con $A$ constante, el diferencial es $dx^TAx+x^T A dx = [(A+A^T)x]^T dx$. Por tanto $\nabla_x L=(A+A^T)x$. Solo si $A=A^T$ es válido escribir $2Ax$. La parte antisimétrica de $A$ no aporta a la forma cuadrática. Con $x$ fijo, $dL=x^T dA x=\operatorname{tr}(xx^T dA)$, luego $\nabla_A L=xx^T$.

**Ejemplo 4.** Dos masas conectadas mediante resortes tienen energía potencial $U(q)=\frac12 q^T Kq$, con $K=\begin{pmatrix}8&-4\\-4&8\end{pmatrix}\,\mathrm{N/m}$. Si $q=(0.10,-0.05)^T$ m, $Kq=(1,-0.8)^T$ N. Por consiguiente $U=\frac12(0.10+0.04)=0.07$ J y la fuerza es $F=-Kq=(-1,0.8)^T$ N. La derivada de la energía respecto de un desplazamiento mide una fuerza, no otra energía. Para $K=\sum_j k_j B_j$, $\partial U/\partial k_j=\frac12 q^TB_jq$. Si el resorte central corresponde a $B=\begin{pmatrix}1&-1\\-1&1\end{pmatrix}$, la sensibilidad es $(0.15)^2/2=0.01125\,\mathrm{m}^2$.

La misma identidad es útil para regularización: $\frac{\lambda}{2}\|w\|^2$ tiene gradiente $\lambda w$. El término de penalización cambia el problema de inferencia; no es una ley física por defecto. Para un sistema físico, una matriz de masa o rigidez debe respetar simetría y las condiciones de positividad apropiadas. Diferenciar respecto de una matriz libre no impone esas restricciones.

## 6. Derivadas del determinante, log-determinante e inversa

Sea $X$ invertible. Diferenciando $XX^{-1}=I$, obtenemos $dX\,X^{-1}+X\,d(X^{-1})=0$, por lo que

$$d(X^{-1})=-X^{-1}(dX)X^{-1}.$$

La identidad es local: en una matriz singular no se puede evaluar la inversa ordinaria. Para derivar el determinante, usamos $\det(X+tE)=\det(X)\det(I+tX^{-1}E)$. La fórmula de Leibniz para el determinante muestra que el coeficiente de $t$ de $\det(I+tB)$ es $\operatorname{tr}B$: cada permutación no identidad necesita al menos dos factores fuera de la diagonal. Así,

$$D\det(X)[E]=\det(X)\operatorname{tr}(X^{-1}E).$$

Si $\det X>0$, $d\log\det X=\operatorname{tr}(X^{-1}dX)$ y $\nabla_X\log\det X=X^{-T}$. En particular, para una matriz simétrica definida positiva (SPD) se simplifica a $X^{-1}$. La derivada del determinante también existe en singularidad por ser polinómica; la fórmula con inversa no se aplica allí. El log-determinante no está definido como logaritmo real si el determinante es no positivo.

**Ejemplo 5.** Para $X=\begin{pmatrix}4&1\\1&2\end{pmatrix}$, $\det X=7$, $X^{-1}=\frac17\begin{pmatrix}2&-1\\-1&4\end{pmatrix}$. Si la perturbación es $E=\begin{pmatrix}0&1\\1&0\end{pmatrix}$, la derivada de $\log\det X$ es $-2/7$. Verificación exacta: $\det(X+tE)=8-(1+t)^2=7-2t-t^2$. El factor dos aparece porque cambian simultáneamente las dos entradas fuera de la diagonal. Si se parametriza una matriz simétrica mediante un único escalar para ambas posiciones, la regla de la cadena debe sumar las dos contribuciones.

Computacionalmente, usar `slogdet` o Cholesky evita calcular primero un determinante que puede subdesbordar o desbordar. Para $X=LL^T$ SPD, $\log\det X=2\sum_i\log L_{ii}$. Las expresiones analíticas de gradiente contienen inversas; para aplicarlas conviene resolver sistemas lineales cuando no se necesita la matriz inversa explícita.

## 7. Mínimos cuadrados matriciales

Sea $X\in\mathbb R^{N\times d}$ la matriz de observaciones, $W\in\mathbb R^{d\times m}$ la matriz de parámetros, $Y\in\mathbb R^{N\times m}$ las mediciones y $R=XW-Y$. Definimos $L=\frac1{2N}\|R\|_F^2$ (media sobre observaciones, suma sobre salidas). Como $dL=\frac1N\operatorname{tr}(R^T X dW)$, resulta

$$\nabla_W L=\frac1N X^T(XW-Y).$$

Si se añade $b\in\mathbb R^m$ a cada fila, $R=XW+\mathbf1 b^T-Y$, el diferencial respecto de $b$ contiene $\mathbf1^T R$ y $\nabla_b L=R^T\mathbf1/N$. No promediamos dos veces. Si la biblioteca usa la media sobre todos los $Nm$ elementos, su gradiente es $1/m$ veces el de nuestra pérdida sin alterar el factor $1/2$.

**Ejemplo 6.** Dos observaciones $X=\begin{pmatrix}1&2\\2&1\end{pmatrix}$, $w=(1,0)^T$, $y=(2,3)^T$: $r=(-1,-1)^T$, $L=0.5$, $g=X^Tr/2=(-1.5,-1.5)^T$. La perturbación $h=(1,-1)^T$ tiene derivada direccional cero, pero el nuevo valor puede aumentar por el término cuadrático. El Hessiano es $H=X^TX/N=\begin{pmatrix}2.5&2\\2&2.5\end{pmatrix}$, con autovalores $4.5$ y $0.5$. La geometría es anisótropa: ciertas direcciones cambian la pérdida nueve veces más rápido en curvatura que otras. Esto enlaza con el número de condición de las clases 05–08.

## 8. Grafos computacionales: composición y dependencias

Un grafo dirigido acíclico representa un cálculo con nodos de valores intermedios y aristas que indican dependencia. Cada nodo $z_i=\phi_i(z_{p_1},...,z_{p_k})$ tiene una derivada local respecto a sus entradas. Una evaluación topológica (de padres a hijos) calcula todos los valores. La misma operación puede aparecer varias veces con argumentos distintos; un parámetro compartido puede alimentar varias ramas. Es esa estructura la que permite reutilizar resultados.

Si $L=g(u,v)$ y $u=u(x)$, $v=v(x)$, entonces $dL=g_u du+g_v dv$. Sustituir los diferenciales de $u,v$ da $\frac{dL}{dx}=g_u u'+g_v v'$. Las contribuciones deben sumarse. Una implementación que sustituya el adjunto de $x$ por el último valor recibido descartaría una rama y sería incorrecta. Este caso aparece incluso en $x^2=x\cdot x$ si se representa la multiplicación con el mismo nodo en ambas posiciones.

**Ejemplo 7.** $u=xy$, $v=x+y$, $w=u+v$, $L=w^2$ en $x=2,y=3$. La pasada hacia adelante da $u=6,v=5,w=11,L=121$. La pasada inversa inicia $\bar L=1$, $\bar w=22$, $\bar u=\bar v=22$. Desde $u$ llega a $x$ una contribución $22y=66$, desde $v$ llega 22, total 88. Para $y$ llegan $22x=44$ y 22, total 66. Expandir $L=(xy+x+y)^2$ confirma $\partial_xL=2w(y+1)=88$, $\partial_yL=2w(x+1)=66$. La retropropagación reutilizó $w$ y su adjunto sin expandir el cuadrado.

## 9. Diferenciación automática directa: JVP

La regla de la cadena de la Clase 09 implica que una perturbación inicial $\dot x=h$ se propaga como $\dot z_i=\sum_{p\in\operatorname{pa}(i)} D_p\phi_i[\dot z_p]$. Así obtenemos $\dot y=J_f(x)h$, conocido como producto Jacobiano-vector o JVP. La pasada se ejecuta en el mismo orden que el cálculo original.

Una forma de derivarla algebraicamente consiste en los números duales $a+b\epsilon$ con $\epsilon^2=0$. Su suma y producto son $(a,b)+(c,d)=(a+c,b+d)$ y $(a,b)(c,d)=(ac,ad+bc)$. Para una función elemental diferenciable $g$, $g(a+b\epsilon)=g(a)+g'(a)b\epsilon$. Cada operación transporta el valor y la tangente; por inducción topológica, la tangente final es la derivada direccional exacta en aritmética real. En el laboratorio construiremos una clase `Dual` para varias primitivas sin utilizar PyTorch.

**Ejemplo 8.** $f(x,y)=(xy+\sin x,e^y+x^2)$ en $(0,1)$ y dirección $(2,-1)$. Para $xy$, tangente $y\dot x+x\dot y=2$. Para $\sin x$, $\cos x\dot x=2$. Primera salida: 4. Segunda salida: $e^y\dot y+2x\dot x=-e$. El Jacobiano explícito es $\begin{pmatrix}1+\cos0&0\\0&e\end{pmatrix}=\begin{pmatrix}2&0\\0&e\end{pmatrix}$; multiplicarlo por $(2,-1)$ reproduce el resultado. Una semilla canónica $e_j$ devuelve la columna $j$ del Jacobiano. Una evaluación directa por dirección no produce necesariamente todas las derivadas.

## 10. Diferenciación automática inversa: VJP y adjuntos

En una pérdida escalar se desea el efecto de muchos parámetros sobre una sola salida. Definimos el adjunto de un nodo $z$ por $\bar z=\nabla_z L$, con la misma forma que el valor. La identidad $\langle \bar z,dz\rangle=\sum_p\langle \bar z,D_p\phi[dp]\rangle=\sum_p\langle D_p\phi^*[\bar z],dp\rangle$ determina la regla local inversa. Aquí $D_p\phi^*$ es el adjunto del operador diferencial, que para vectores reales se representa como el Jacobiano traspuesto. Para una salida vectorial y semilla $v$, el modo inverso devuelve $J_f^T v$ (VJP, según convención columna). Equivale al gradiente de $v^T f$ si $v$ es constante.

**Demostración del algoritmo.** Ordena los nodos de modo que cada padre preceda al hijo. Inicializa todos los adjuntos en cero y asigna a la salida escalar la semilla uno. Recorre los nodos en orden topológico inverso. En cada nodo reemplaza el término $\langle\bar z,dz\rangle$ del diferencial total por las contribuciones correspondientes a sus padres. Por inducción, la suma de términos representa el mismo funcional lineal en cada paso. Cuando solo quedan las entradas, el coeficiente de cada perturbación es su gradiente, por unicidad de la representación del diferencial. Si hay varias ramas, sus contribuciones se acumulan. El algoritmo exige conocer los valores intermedios necesarios para las derivadas locales; almacenarlos o recomputarlos es una decisión de memoria y tiempo.

**Ejemplo 9.** En $z=Wx+b$, con $\bar z=\delta$, el diferencial es $dz=dW x+Wdx+db$. Entonces $dL=\delta^T dW x+\delta^T W dx+\delta^T db$. Los adjuntos son $\bar W=\delta x^T$, $\bar x=W^T\delta$ y $\bar b=\delta$. Para $W=\begin{pmatrix}1&2\\-1&3\end{pmatrix}$, $x=(2,1)$ y $\delta=(4,-2)$ se obtiene $\bar W=\begin{pmatrix}8&4\\-4&-2\end{pmatrix}$, $\bar x=(6,2)^T$, $\bar b=(4,-2)^T$. Una multiplicación por $W$ en vez de $W^T$ sería dimensionalmente imposible para una matriz rectangular y podría pasar inadvertida para una cuadrada.

## 11. Coste, memoria y dualidad

Supón que una función tiene $n$ entradas, $m$ salidas y coste de evaluación $C$. Si cada primitiva admite JVP y VJP de coste comparable a la operación original, obtener una dirección mediante modo directo cuesta del orden de $C$; obtener un adjunto para una semilla mediante modo inverso también, más almacenamiento o recomputación de intermedios. El Jacobiano completo requiere hasta $n$ pasadas directas o $m$ inversas, con agrupamientos y estructuras especiales que pueden cambiar el coste. El modo inverso es natural para $L:\mathbb R^p\to\mathbb R$ con $p$ grande. El directo es adecuado si hay pocas entradas y muchas salidas, o si solo se requiere una dirección. No hay una superioridad universal.

La identidad de dualidad es

$$v^T(Jh)=(J^Tv)^T h.$$

Es una consecuencia de la asociatividad del producto matricial, pero se convierte en una prueba muy útil para una implementación: el valor calculado por JVP y VJP debe coincidir para semillas arbitrarias. Una coincidencia no demuestra que ambos sean correctos si comparten el mismo error, por lo que también conviene verificar contra una derivada analítica o diferencias finitas. Construir un Jacobiano denso de forma $10^5\times10^5$ exige $10^{10}$ números, unos 80 GB en float64 sin contar memoria auxiliar. Un producto Jacobiano-vector puede evitar ese almacenamiento por completo.

El modo directo suele almacenar los valores y tangentes activos, mientras que el inverso necesita valores intermedios para la pasada hacia atrás. La memoria depende de la vida útil de los nodos y de las operaciones; el checkpointing guarda solo ciertos estados y recalcula otros. El intercambio coste-memoria se estudiará con mayor detalle en sistemas de ML.

## 12. Reglas locales para arreglos y broadcasting

Para $Z=A B$ y adjunto $G$ de la misma forma que $Z$, se tiene $\bar A=GB^T$ y $\bar B=A^TG$. Se prueba por $\langle G,dA B+A dB\rangle_F=\langle GB^T,dA\rangle_F+\langle A^TG,dB\rangle_F$. Para el producto elemento a elemento $Z=A\odot B$, $\bar A=G\odot B$, $\bar B=G\odot A$ si las formas coinciden. Para $Z=A^T$, $\bar A=G^T$. Para una suma de todos los elementos, se replica el adjunto escalar en cada posición. Para una media se divide por el número de elementos incluidos en la reducción.

El broadcasting es una aplicación lineal que replica los valores de una entrada; su adjunto suma sobre las dimensiones replicadas. Si $Z_{ij}=A_{ij}+b_j$, $dZ_{ij}=dA_{ij}+db_j$. Por tanto $\bar b_j=\sum_i G_{ij}$. Esta fórmula sigue siendo válida si $G$ incluye ya un factor $1/N$ de una media. Si un argumento tiene forma $(1,d)$ y se expande a $(N,d)$, hay que sumar el eje cero manteniendo la dimensión singleton. Si se elimina una dimensión mediante `sum(axis=...)`, el adjunto debe restaurarla antes de replicar.

**Ejemplo 10.** Para $Z=A+b$ con $A$ de forma $(2,3)$ y $G=\begin{pmatrix}1&2&3\\4&5&6\end{pmatrix}$, $\bar b=(5,7,9)^T$. Con $b=(0.1,0.2,0.3)$ y perturbación $db=(1,0,-1)$, $dL=5-9=-4$. La misma cantidad se obtiene sumando $G_{i1}-G_{i3}$ para cada fila. Un error común es tomar la media de $G$ por filas en el backward del broadcasting; se obtendría la mitad de la derivada verdadera.

## 13. Activaciones no lineales y pérdida

La capa afín $z=Wx+b$ tiene un Jacobiano constante respecto a $x$. Componer únicamente capas afines produce otra función afín, por lo que se necesitan activaciones no lineales para representar respuestas más complejas. Para $\sigma(z)=1/(1+e^{-z})$, $\sigma'=\sigma(1-\sigma)$. Para $a=\tanh z$, $a'=1-a^2$, obtenido de la identidad $\cosh^2 z-\sinh^2 z=1$. ReLU es $\max(0,z)$, con derivada cero para $z<0$ y uno para $z>0$; no es diferenciable en cero. Una biblioteca puede elegir un valor convencional en cero, no una derivada clásica inexistente.

La activación elemento a elemento tiene Jacobiano diagonal. El producto con la diagonal se calcula sin construirla: $\bar z=\bar a\odot \phi'(z)$. En valores grandes de $|z|$, tanh y sigmoid se saturan, por lo que su derivada se aproxima a cero. Una señal de error puede atenuarse a lo largo de muchas capas. También puede crecer si las matrices amplifican la norma de los adjuntos. La Clase 11 estudiará cómo estos gradientes se usan en la optimización; aquí interesa su cálculo.

Para una pérdida de error cuadrático $\ell=\tfrac12\|\hat y-y\|^2$, $\bar{\hat y}=\hat y-y$. Para clasificación binaria con logit $z$ y etiqueta $y\in\{0,1\}$, $\ell=\log(1+e^z)-yz$, cuya derivada es $\sigma(z)-y$. La representación log-sum-exp evita evaluar logaritmos de probabilidades redondeadas a cero. En Python `np.logaddexp(0,z)` evalúa el primer término de forma estable. No confundas el gradiente respecto de un logit con el gradiente respecto de la probabilidad después de sigmoid.

## 14. Retropropagación de una red de dos capas: demostración

Fijemos la convención para una observación columna: $z_1=W_1x+b_1$, $a_1=\tanh z_1$, $\hat y=W_2a_1+b_2$, $L=\frac12\|\hat y-y\|^2$. Si $x\in\mathbb R^d$, hay $h$ unidades ocultas y $m$ salidas, las formas son $W_1:(h,d)$, $b_1:(h,)$, $W_2:(m,h)$, $b_2:(m,)$. Define $\delta_2=\hat y-y$. De las reglas locales, $\nabla_{W_2}L=\delta_2a_1^T$, $\nabla_{b_2}L=\delta_2$, y el adjunto de $a_1$ es $W_2^T\delta_2$. Como $da_1=\operatorname{diag}(1-a_1^2)dz_1$, tenemos $\delta_1=(W_2^T\delta_2)\odot(1-a_1^2)$. Finalmente, $\nabla_{W_1}L=\delta_1x^T$, $\nabla_{b_1}L=\delta_1$, $\nabla_x L=W_1^T\delta_1$.

La demostración no requiere ninguna particularidad de una librería; sustituimos diferenciales de cada capa en $dL=\delta_2^T d\hat y$ y agrupamos por perturbación. Se observa que un mismo adjunto sirve para el gradiente de pesos, sesgos y entrada. Para una red más profunda repetimos $\delta_l=(W_{l+1}^T\delta_{l+1})\odot\phi_l'(z_l)$. Las matrices de derivadas no se construyen de forma explícita.

**Ejemplo 11.** Un modelo de una entrada, dos neuronas ocultas y una salida: $x=2$, $W_1=(0,0)^T$, $b_1=(0,0)^T$, $W_2=(2,-1)$, $b_2=1$, $y=3$. Entonces $z_1=a_1=0$, $\hat y=1$, $L=2$, $\delta_2=-2$. Los gradientes $W_2$ son cero porque sus entradas ocultas son cero; $\nabla_{b_2}=-2$. No obstante, $\delta_1=(-4,2)^T$ y $\nabla_{W_1}=(-8,4)^T$. Aunque una capa tenga activaciones nulas, su gradiente de entrada puede ser distinto de cero si su derivada local no se anula. Si además $W_2$ fuese cero, también se anularía el adjunto de la primera capa para este ejemplo.

## 15. Retropropagación vectorizada por lotes

Para $N$ observaciones almacenadas como filas de $X\in\mathbb R^{N\times d}$, preservamos los pesos anteriores y escribimos $Z_1=XW_1^T+\mathbf1 b_1^T$, $A_1=\tanh Z_1$, $\hat Y=A_1W_2^T+\mathbf1 b_2^T$. La pérdida será $L=\frac1{2N}\|\hat Y-Y\|_F^2$. Las matrices adjuntas tienen forma de sus respectivos valores. Al aplicar la regla de producto y la del broadcasting obtenemos

$$D_2=(\hat Y-Y)/N,\qquad G_{W_2}=D_2^TA_1,\qquad G_{b_2}=D_2^T\mathbf1,$$
$$D_1=(D_2W_2)\odot(1-A_1^2),\qquad G_{W_1}=D_1^TX,\qquad G_{b_1}=D_1^T\mathbf1.$$

La división por $N$ aparece únicamente en $D_2$. Para demostrar que el cálculo por lotes coincide con el promedio de los gradientes individuales, considera $L=\frac1N\sum_i \ell_i$. La linealidad del diferencial implica $dL=\frac1N\sum_i d\ell_i$. Agrupar los productos exteriores $\delta_{2,i}a_{1,i}^T$ en una multiplicación matricial produce exactamente $D_2^TA_1$. En el laboratorio D verificaremos ambas formulaciones, además de un chequeo por diferencias centrales. Las formas son un mecanismo de control: $D_2^T:(m,N)$ y $A_1:(N,h)$ generan $(m,h)$. NumPy usa vectores unidimensionales que no cambian de forma con `.T`; `np.outer` o el reshape explícito evitan confusiones.

## 16. Diferenciación mediante PyTorch

PyTorch registra las operaciones que participan en el cálculo del gradiente de tensores flotantes con `requires_grad=True`. Después de evaluar una pérdida escalar `L`, `L.backward()` acumula el gradiente en `.grad` de los tensores hoja relevantes. Para ejecutar otra pasada independiente, se debe poner a cero o a `None` el gradiente de las hojas, o utilizar `torch.autograd.grad` para devolver los gradientes directamente. No es necesario tener una GPU para estos ejemplos. La clase utiliza `float64` en verificaciones pequeñas, de modo que diferencias de redondeo sean menores; en entrenamiento real se suelen utilizar otras precisiones.

```python
import torch
x = torch.tensor([2., 3.], dtype=torch.float64, requires_grad=True)
L = (x[0]*x[1] + x.sum())**2
L.backward()
print(x.grad)  # [88., 66.]
x.grad = None
```

Para salidas vectoriales, `backward(gradient=v)` calcula el producto con la semilla indicada; llamar a `.sum().backward()` usa implícitamente una semilla de unos. Esto no es el Jacobiano completo. `torch.autograd.functional.jvp` y `vjp` permiten comparar ambos productos, aunque algunas implementaciones de JVP se apoyan internamente en AD inversa. La idea matemática es independiente del mecanismo interno. PyTorch no es requisito de las clases anteriores: el laboratorio ejecuta todas las comprobaciones NumPy y omite explícitamente la sección PyTorch si no está instalado. Consulta las instrucciones de instalación opcional.

## 17. Interrupción del grafo, acumulación y control de flujo

`detach()` crea una vista del valor sin conexión de gradiente con el grafo anterior; puede compartir almacenamiento. Es útil si una cantidad debe considerarse constante. `with torch.no_grad():` desactiva el registro de operaciones del bloque, por ejemplo para evaluación o actualización manual de parámetros. No debe rodear un cálculo cuyos gradientes se necesitan después. Convertir un tensor a un escalar Python con `.item()` o pasar por NumPy rompe la cadena de derivadas respecto al cálculo original; volver a crear un tensor con `requires_grad=True` no reconecta el historial.

**Ejemplo 12.** $y=x^2$, $L=yx$ en $x=3$. La derivada completa de $x^3$ es 27. Si se utiliza $y$ desprendido del grafo, el valor de $L$ sigue siendo 27 pero la derivada será $y=9$. Si ejecutas `backward` dos veces sobre dos grafos nuevos sin limpiar `.grad`, la suma es 54 para el caso completo. Si intentas reutilizar un grafo liberado, la biblioteca puede indicar que los intermediarios se han descartado. El error no se soluciona usando indiscriminadamente `retain_graph=True`: conviene construir un grafo nuevo cuando cambian los parámetros.

Los condicionales y bucles ordinarios pueden ser diferenciados según las operaciones ejecutadas. En una rama `if x > 0`, la derivada calculada es la de esa rama, no la de la decisión discreta. En un punto de cambio puede no existir derivada. Las operaciones `argmax`, redondeo e indexación por índices enteros plantean dificultades porque la salida cambia discretamente. No confundas una derivada devuelta por una biblioteca con una garantía de diferenciabilidad de toda la función.

## 18. Verificación de gradientes y precisión

Para una función suave $L$ y dirección $h$, compara $g^Th$ con $[L(\theta+\epsilon h)-L(\theta-\epsilon h)]/(2\epsilon)$. La expansión de Taylor muestra que el error de truncamiento es $O(\epsilon^2)$ cuando la tercera derivada direccional está acotada. El redondeo crece aproximadamente como $O(u/\epsilon)$ para valores de escala razonable; por eso el error suele presentar una curva en U. No existe un paso universal, especialmente cuando las variables tienen unidades y escalas diferentes. Una comparación relativa robusta usa $|a-b|/\max(1,|a|,|b|)$ y también examina el error absoluto para derivadas pequeñas.

Un chequeo direccional requiere dos evaluaciones adicionales independientemente del número de parámetros. Varias direcciones aleatorias proporcionan evidencia, pero no garantizan que todas las componentes sean correctas. En redes pequeñas podemos verificar también cada coordenada. Deben fijarse los datos, las semillas aleatorias y cualquier estado del modelo. Evita puntos no diferenciables de ReLU, operaciones estocásticas no controladas y perturbaciones que salgan del dominio de una función.

En `float32`, las perturbaciones muy pequeñas pueden no modificar el valor almacenado y el cociente central puede devolver cero aunque el gradiente no lo sea. En modelos con gradientes muy pequeños o muy grandes conviene comprobar finitud (`np.isfinite`) y escalas. La diferenciación automática evita el error de truncamiento de diferencias finitas, pero no arregla expresiones algebraicamente inestables ni cancelaciones numéricas del cálculo original.

## 19. Diferenciación implícita de sistemas físicos

La simulación física a menudo se expresa por una ecuación lineal de equilibrio $K(\theta)u(\theta)=f(\theta)$. Supón que $K$ es invertible en un entorno del parámetro considerado. Diferenciando, $Kdu+dK\,u=df$, luego

$$du=K^{-1}(df-dK\,u).$$

No es necesario diferenciar las operaciones internas de un algoritmo de eliminación. La sensibilidad del desplazamiento es la solución de un nuevo sistema con la misma matriz. Si $L(u,\theta)$ depende de muchas componentes de $\theta$, definimos $p$ por $K^Tp=\nabla_u L$. Entonces

$$dL=\langle\nabla_\theta L|_u,d\theta\rangle+p^T(df-dK\,u).$$

**Demostración.** Sustituimos $du$ en $dL=\nabla_u L^Tdu+d_\theta L|_u$. Como $p^TK=\nabla_u L^T$, se obtiene la expresión anterior sin formar $K^{-1}$. Una resolución adjunta permite evaluar las sensibilidades de todos los parámetros de una pérdida escalar, en lugar de resolver un sistema directo por parámetro. Si $K$ es singular, debe formularse un problema restringido o regularizado; las identidades no garantizan existencia de una derivada única.

**Ejemplo 13.** $K=\begin{pmatrix}k_a+k_c&-k_c\\-k_c&k_b+k_c\end{pmatrix}$ con $k_a=k_b=4$ N/m, $k_c=2$ N/m y $f=(1,0)$ N. Entonces $K=\begin{pmatrix}6&-2\\-2&6\end{pmatrix}$, $u=(6,2)^T/32=(0.1875,0.0625)^T$ m. Si $L=u_2$, $p=(2,6)^T/32$. Para el resorte central $B_c=\begin{pmatrix}1&-1\\-1&1\end{pmatrix}$, $\partial L/\partial k_c=-p^TB_cu=-(p_1-p_2)(u_1-u_2)=0.015625\,\mathrm{m}/(\mathrm{N/m})$. Aumentar la rigidez central transmite más desplazamiento a la segunda masa en este régimen. Los signos dependen de cuál sea la salida observada; no todas las componentes de desplazamiento decrecen al aumentar una rigidez.

## 20. Aplicación: calibración con ruido correlacionado

Sean $r=y-\mu$ los residuos de una medición multivariada y $C$ su covarianza SPD. La pérdida gaussiana negativa, sin constante independiente de los parámetros, es $L=\frac12\log\det C+\frac12 r^TC^{-1}r$. Se deduce de la densidad normal multivariada; aquí la introducimos como ejemplo de diferenciación matricial y no como sustituto de la futura unidad de estadística. Para $r$ fijo, usamos las identidades de la sección 6. Con $z=C^{-1}r$,

$$dL=\tfrac12\operatorname{tr}(C^{-1}dC)-\tfrac12 z^T dC z,$$
$$\nabla_C L=\tfrac12(C^{-T}-zz^T).$$

Para la media $\mu$, $d r=-d\mu$ y, por simetría de $C^{-1}$, $\nabla_\mu L=-C^{-1}r$. Los dos términos de la pérdida equilibran la dispersión y el ajuste. Minimizar solamente el término cuadrático podría preferir covarianzas muy grandes que oculten residuos. El término log-determinante penaliza la expansión indiscriminada del volumen de incertidumbre. Con pocos datos, estimar una matriz de covarianza sin restricciones puede ser mal planteado.

Si $C=LL^T+\epsilon I$, con $\epsilon>0$, entonces $C$ es SPD para cualquier $L$ real. Por el diferencial de un producto, $\nabla_L \mathcal L=(G+G^T)L$, donde $G=\nabla_C \mathcal L$. En la pérdida anterior $G$ es simétrica. Esta parametrización mantiene positividad incluso cuando las entradas de $L$ varían; sin embargo, $L$ no es único si es libre, pues $LQ$ genera la misma covarianza para $Q$ ortogonal. Una factorización de Cholesky con triangular inferior y diagonal positiva puede eliminar esa ambigüedad cuando no se añade una restricción adicional incompatible. En el laboratorio F se verifica el gradiente de una factorización libre con regularización diagonal fija.

## 21. Derivadas de orden superior y producto Hessiano-vector

Para $L$ dos veces diferenciable, el Hessiano $H$ es el Jacobiano del gradiente columna. El JVP del gradiente en dirección $v$ es $Hv$. Para un escalar, también se obtiene al diferenciar $\nabla L^T v$ respecto a los parámetros cuando el Hessiano es simétrico. Esto permite usar curvatura sin materializar una matriz de tamaño $p\times p$. Una red no lineal puede tener un Hessiano indefinido aunque su pérdida sea no negativa; una función no negativa no es necesariamente convexa.

Para mínimos cuadrados $L=\frac12\sum_i r_i^2$, $\nabla L=J_r^T r$. Derivando nuevamente,

$$H=J_r^T J_r+\sum_i r_i H_{r_i}.$$

El primer término es semidefinido positivo porque $v^T J_r^T J_r v=\|J_rv\|^2$. El segundo contiene curvatura de los residuos y puede tener cualquier signo. Gauss–Newton aproxima el Hessiano descartando ese término, lo cual puede ser útil si los residuos son pequeños y las segundas derivadas no son demasiado grandes. Es una aproximación, no una identidad general.

**Ejemplo 14.** $L(x,y)=\frac12(xy-1)^2$. $g=((xy-1)y,(xy-1)x)^T$. En $(0,0)$, $g=0$, pero $H=\begin{pmatrix}0&-1\\-1&0\end{pmatrix}$ tiene autovalores $-1,1$. Para $v=(2,3)$, $Hv=(-3,-2)^T$. A lo largo de $x=y=t$, $L=\frac12(1-t^2)^2<1/2$ para $0<|t|<1$; a lo largo de $x=-y=t$ aumenta. El origen es una silla. Gauss–Newton en este punto daría cero porque el Jacobiano del residuo se anula. La diferencia entre ambos es importante al analizar superficies de pérdida de redes.

## 22. Sensibilidad física frente a derivabilidad del programa

En un modelo de enfriamiento con $T(t)=T_a+A e^{-kt}$ y parámetros $\theta=(A,k)$, el Jacobiano de una observación es $(e^{-kt},-At e^{-kt})$. Si $t$ se mide en segundos, $k$ tiene unidad $\mathrm{s}^{-1}$ y la segunda derivada parcial tiene unidades de temperatura multiplicadas por segundos. Para datos $T_i$, la pérdida cuadrática $\frac1{2N}\sum_i(T(t_i)-T_i)^2$ tiene gradiente $J^Tr/N$. El modo directo es apropiado para evaluar la evolución de una perturbación en $k$, mientras el inverso es apropiado si se estiman muchos parámetros de sensores con una pérdida común. Las operaciones del modelo son suaves y se puede verificar ambos modos con la expresión cerrada.

**Ejemplo 15.** En $A=40$ K, $k=0.1\,\mathrm{s}^{-1}$ y $t=10$ s, $\partial_A T=e^{-1}\approx0.3679$, $\partial_kT=-400e^{-1}\approx-147.15\,\mathrm{K\,s}$. Una perturbación de $+0.001\,\mathrm{s}^{-1}$ predice un descenso aproximado de $0.14715$ K; el cambio exacto $40(e^{-1.01}-e^{-1})\approx-0.14642$ K confirma la validez local. La magnitud de la derivada depende de la escala de las unidades; compararla sin normalizar con $\partial_A T$ sería engañoso. Para tiempos cercanos a cero la derivada en $k$ se anula, por lo que el experimento aporta poca información sobre la velocidad de enfriamiento.

La precisión del gradiente no demuestra identificabilidad: dos parámetros redundantes pueden producir la misma salida y un Hessiano singular. Tampoco garantiza que los datos estén libres de sesgo. Antes de entrenar un modelo físico, comprueba sus unidades, dominio, condiciones iniciales, supuestos y diseño de experimentos. Esta conexión con las clases 05, 08 y 09 es fundamental en Scientific Machine Learning.

## 23. Laboratorios, práctica y proyecto integrador

Abre el [Laboratorio](laboratorio.ipynb) y ejecuta sus celdas en orden. Los experimentos A–F cubren: cálculo matricial y chequeo de trazas; números duales, JVP y VJP; motor inverso escalar con ramas compartidas; red por lotes con backpropagation manual y comprobación opcional mediante PyTorch; sensibilidades adjuntas de un sistema de resortes; covarianzas, log-determinante y Hessiano-vector. Todos utilizan datos sintéticos o parámetros idealizados, no datos experimentales de una investigación real.

Proyecto propuesto: modelar una cadena de cuatro masas estáticas con cinco resortes (dos extremos anclados). Define las matrices elementales $B_j$ a partir de diferencias de desplazamiento y construye $K=\sum_j k_jB_j$. Simula dos condiciones de carga y mide dos desplazamientos por condición. Define una pérdida de mínimos cuadrados sobre esas cuatro observaciones y calcula el gradiente respecto de los cinco resortes mediante el método adjunto. Comprueba al menos cinco direcciones con diferencias finitas; explica por qué cuatro observaciones escalares pueden no identificar cinco rigideces de manera local (el Jacobiano tiene rango a lo sumo cuatro). Propón una tercera carga, revisa el rango numérico del Jacobiano y justifica qué información adicional aporta. Entrega una gráfica de sensibilidad con unidades, valores de los parámetros, error de chequeo y discusión de las limitaciones. No uses el valor verdadero de los parámetros como dato de ajuste.

Después realiza los [Ejercicios](ejercicios.ipynb) sin consultar sus respuestas. Compara con [Soluciones](soluciones.ipynb) cuando hayas intentado cada problema. La [Evaluación](evaluacion.md) vale 20 puntos y tiene una clave de corrección al final; no se considera aprobado hasta registrar tus propios resultados.

## 24. Formulario y errores frecuentes

| Objeto | Identidad (convención columna) |
|---|---|
| Gradiente matricial | $dL=\operatorname{tr}(G^TdX)$ |
| Producto | $d(AB)=dA B+A dB$ |
| VJP de producto | $G_A=G B^T$, $G_B=A^TG$ |
| Forma cuadrática | $\nabla_x(x^TAx)=(A+A^T)x$ |
| Gram | $d(R^TR)=dR^TR+R^TdR$ |
| Inversa | $dX^{-1}=-X^{-1}dX X^{-1}$ |
| Log-determinante | $\nabla_X\log\det X=X^{-T}$ |
| JVP / VJP | $Jh$, $J^Tv$ |
| Adjuntos de capa | $\delta x^T$, $W^T\delta$, $\delta$ |
| Broadcasting | Sumar ejes replicados |
| Problema implícito | $Kdu=df-dK\,u$ |
| Hessiano-vector | $D(\nabla L)[v]=Hv$ |

Errores frecuentes: confundir un tensor de derivadas con el gradiente escalar; intercambiar órdenes de vectorización; olvidar el traspuesto del Jacobiano; perder contribuciones de ramas; dividir la pérdida por el tamaño del lote dos veces; pedir `backward()` sin semilla para una salida no escalar; desligar accidentalmente una variable del grafo; reutilizar gradientes acumulados; comprobar ReLU en el punto de quiebre; construir una inversa para resolver un sistema; asumir que un gradiente correcto implica un parámetro físicamente recuperable.

Glosario: *automatic differentiation* (diferenciación automática), *forward mode* (modo directo), *reverse mode* (modo inverso), *tangent* (tangente), *adjoint/cotangent* (adjunto/cotangente), *computational graph* (grafo computacional), *backpropagation* (retropropagación), *leaf tensor* (tensor hoja), *gradient accumulation* (acumulación de gradientes), *gradient checking* (verificación de gradientes), *Hessian-vector product* (producto Hessiano-vector). En la próxima clase aplicaremos estos resultados para deducir descenso del gradiente, tasas de aprendizaje, convergencia y condicionamiento.
