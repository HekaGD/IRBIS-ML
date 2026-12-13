# Clase 27 — Métodos kernel y SVM no lineales

**Módulo II · Unidad 8 · SVM y métodos kernel**

## 0. Ruta de aprendizaje

En la Clase 26 encontramos el hiperplano de máximo margen mediante un problema convexo. Ahora construiremos fronteras no lineales sin abandonar esa estructura de optimización. El propósito es comprender cómo un producto interno implícito cambia la geometría de los datos, qué condiciones hacen válida una función kernel y cómo se evalúa un algoritmo sobre observaciones independientes. Estudia primero las demostraciones, luego ejecuta [el laboratorio](laboratorio.ipynb), desarrolla [los ejercicios](ejercicios.ipynb) y revisa [las soluciones](soluciones.ipynb). Reserva 12–14 horas incluyendo la [evaluación](evaluacion.md) y el proyecto. Las [referencias](referencias.md) distinguen las lecturas del desarrollo didáctico. Todos los experimentos son sintéticos.

## 1. Motivación: separar en otro espacio

Consideremos un experimento que mide dos amplitudes normalizadas $x_1,x_2$. Supongamos que un régimen físico corresponde a la misma fase relativa de ambos canales y otro a fases opuestas. Una simplificación idealizada es $y=\operatorname{sign}(x_1x_2)$. Los cuatro puntos $(\pm1,\pm1)$ constituyen un problema XOR (con una convención de etiquetas concreta). No existe un hiperplano que separe correctamente las cuatro esquinas: el origen pertenece a ambas envolventes convexas. Si un separador asignara puntuaciones estrictamente positivas a las dos esquinas de la clase positiva, asignaría puntuación positiva a su promedio; las dos negativas exigirían simultáneamente puntuación negativa al mismo origen.

Introducimos una transformación $\phi:\mathcal X\to\mathcal H$ y un clasificador $f(x)=\langle w,\phi(x)\rangle+b$. El hiperplano está en el espacio $\mathcal H$, no necesariamente en el espacio de entrada. Si la representación transforma una estructura curvada en una separable, el problema sigue siendo lineal respecto al peso. La frontera original es el conjunto de preimágenes de los puntos del hiperplano: no tiene por qué ser una recta. Esta observación conecta la Clase 22 (funciones de base) con la Clase 26 (margen máximo).

**Ejemplo 1.** Para $\phi(x)=x_1x_2$, las dos esquinas positivas se transforman en 1 y las negativas en −1. El peso $w=1$ y el intercepto $b=0$ satisfacen las restricciones canónicas de margen duro. No hemos añadido información al experimento; hemos hecho explícita una interacción ya presente en las mediciones. El producto puede ser inadecuado si los canales contienen desfases instrumentales no corregidos.

![XOR y proyección del espacio transformado](figuras/01-xor.png)

## 2. Producto interno implícito: kernel trick

Un kernel real de producto interno es una función de dos argumentos $k(x,z)=\langle\phi(x),\phi(z)\rangle_{\mathcal H}$. No es indispensable conocer las coordenadas de $\phi(x)$ para calcular el producto. En la formulación dual de SVM, los datos de entrenamiento intervienen mediante productos internos. Sustituirlos por $k(x_i,x_j)$ permite resolver el problema de margen máximo en otro espacio, sin construir toda su matriz de características.

Para $x,z\in\mathbb R^2$, el binomio proporciona

$$ (x^Tz)^2=(x_1z_1+x_2z_2)^2=x_1^2z_1^2+2x_1x_2z_1z_2+x_2^2z_2^2. $$

Por consiguiente, una representación correcta es

$$\phi_2(x)=(x_1^2,\sqrt2 x_1x_2,x_2^2)^T.$$

El factor $\sqrt2$ es esencial: el producto de las dos coordenadas centrales debe aportar el factor 2. Usar directamente $x_1x_2$ sin ese factor sigue definiendo una representación válida, pero ya no corresponde al kernel $(x^Tz)^2$.

**Ejemplo 2.** Para $x=(1,2)$ y $z=(3,-1)$, el producto original vale 1. En el espacio transformado obtenemos $(1,2\sqrt2,4)$ y $(9,-3\sqrt2,1)$, cuyo producto es $9-12+4=1$. El kernel entrega el mismo resultado con menos operaciones. Para un grado $q$ en $d$ dimensiones hay $\binom{d+q-1}{q}$ monomios homogéneos distintos. Con $d=100,q=3$ son 171700 coordenadas; el producto interno original requiere del orden de cien multiplicaciones.

El ahorro no es gratuito: la representación dual utiliza un número de coeficientes dependiente del tamaño de la muestra. Si las características explícitas son pocas y hay millones de observaciones, puede resultar preferible un método primal.

## 3. Matrices de Gram y positividad semidefinida

Para $n$ puntos definimos $K_{ij}=k(x_i,x_j)$. Cuando las características son finitas y las organizamos por filas en $\Phi$, se tiene $K=\Phi\Phi^T$. La simetría de $K$ procede de la simetría del producto interno. Para todo $c\in\mathbb R^n$,

$$c^TKc=c^T\Phi\Phi^Tc=\|\Phi^Tc\|^2\ge0.$$

La demostración se extiende a un espacio de Hilbert mediante $c^TKc=\|\sum_i c_i\phi(x_i)\|^2$. Esta es la propiedad PSD (positive semidefinite). Un kernel válido debe satisfacerla para **todo conjunto finito** de puntos, no solo el conjunto observado. La positividad semidefinida permite que algunos autovalores sean cero. No exige que la matriz sea invertible. En el caso de puntos repetidos, dos filas coinciden y la Gram es singular.

**Ejemplo 3.** Una supuesta similitud con matriz $K=\begin{pmatrix}1&2\\2&1\end{pmatrix}$ tiene todas sus entradas positivas, pero $c=(1,-1)^T$ da $c^TKc=-2$. Sus autovalores son 3 y −1. No puede representar productos internos reales. Por el contrario, una Gram válida puede contener entradas negativas, por ejemplo el kernel lineal entre vectores antiparalelos.

![Matrices de Gram lineal, RBF y similitud inválida](figuras/02-gram.png)

En código, comprueba simetría y espectro con `np.linalg.eigvalsh`. El error de redondeo puede generar autovalores negativos del orden de la precisión numérica multiplicada por la escala de la matriz; no es lo mismo que un autovalor claramente negativo. Una comprobación de una Gram particular puede refutar validez global, pero no demostrarla. Añadir una diagonal positiva a una matriz indefinida puede corregir esa matriz particular, sin demostrar que el kernel propuesto sea válido sobre cualquier conjunto.

## 4. Reconstrucción finita y geometría inducida

Sea $K=U\Lambda U^T$ la descomposición espectral de una Gram PSD, con $\Lambda$ diagonal no negativa. Definimos $F=U\Lambda^{1/2}$. Entonces $FF^T=K$, de modo que la fila $i$ de $F$ es una representación euclídea del punto $x_i$ que reproduce todos los productos internos observados. Eliminando autovalores nulos se obtiene una representación de dimensión igual al rango. Esto es una reconstrucción del conjunto finito; para extenderla a nuevos puntos debemos especificar cómo evaluamos el kernel con esas consultas.

A partir del producto interno también obtenemos distancias:

$$\begin{aligned}d_k(x,z)^2&=\|\phi(x)-\phi(z)\|^2\\&=k(x,x)+k(z,z)-2k(x,z).\end{aligned}$$

Puede tratarse de una pseudométrica si entradas distintas tienen idéntica representación. El ángulo se obtiene normalizando el kernel por la raíz del producto de las diagonales, siempre que ambas normas sean positivas. Cauchy–Schwarz implica $|k(x,z)|^2\le k(x,x)k(z,z)$.

**Ejemplo 4.** En XOR el kernel homogéneo cuadrático cumple $\phi(x)=\phi(-x)$. Para $x=(1,1)$ y $z=(-1,-1)$, las diagonales valen 4 y la similitud también 4, por tanto $d_k=0$. En el espacio original la distancia es $2\sqrt2$. La pérdida de orientación es una ventaja si el régimen físico es invariante ante la inversión simultánea de signos, y una desventaja si el signo absoluto contiene información.

## 5. Kernels lineal y polinomial

El kernel lineal $k(x,z)=x^Tz$ recupera exactamente la SVM de la clase anterior. El kernel polinomial generalizado se escribe

$$k(x,z)=(\gamma x^Tz+r)^q,\qquad \gamma>0,\quad r\ge0,\quad q\in\mathbb N_{>0}.$$

La expansión multinomial produce productos de características hasta grado $q$ si $r>0$, y exclusivamente de grado $q$ si $r=0$. Los coeficientes de la expansión son no negativos bajo estas condiciones. Se pueden incorporar sus raíces cuadradas al mapa de características. En particular no es necesario que un kernel polinomial tenga valores positivos para entradas distintas. Exponentes fraccionarios arbitrarios o desplazamientos negativos no están cubiertos por esta demostración.

**Ejemplo 5.** Con $q=2,\gamma=r=1$ y una variable, $k(x,z)=1+2xz+x^2z^2$. La representación es $(1,\sqrt2 x,x^2)$ y su norma cuadrada es $(1+x^2)^2$. Para $x=2,z=3$ el kernel vale 49. En una ley física de baja complejidad un polinomio cuadrático puede ser más interpretable que un RBF. En cambio, elevar productos internos grandes a una potencia alta puede dar matrices mal condicionadas. Escalar las entradas y verificar la geometría es parte del modelado, no un detalle cosmético.

## 6. Kernel gaussiano RBF

El kernel de base radial gaussiana es

$$k_\gamma(x,z)=\exp(-\gamma\|x-z\|^2),\qquad\gamma>0.$$

También se parametriza como $\exp(-\|x-z\|^2/(2\ell^2))$ con $\gamma=1/(2\ell^2)$. La longitud $\ell$ mide la escala de similitud. La prueba de validez utiliza $\|x-z\|^2=\|x\|^2+\|z\|^2-2x^Tz$ y la serie de Taylor de la exponencial:

$$ k_\gamma(x,z)=e^{-\gamma\|x\|^2}e^{-\gamma\|z\|^2}\sum_{m=0}^\infty\frac{(2\gamma)^m}{m!}(x^Tz)^m.$$

Cada sumando es un kernel válido (producto interno tensorial de grado $m$, escalado por funciones de cada entrada); la suma parcial tiene forma cuadrática no negativa. Para un conjunto finito, el límite de estas formas cuadráticas conserva la desigualdad. Esto demuestra la propiedad PSD sin construir el mapa infinito. La aproximación por truncamiento es una posible estrategia computacional, pero la convergencia y el error dependen de las normas de los datos.

**Ejemplo 6.** Para dos entradas separadas por una distancia 2 y $\gamma=0.5$, la similitud es $e^{-2}\approx0.1353$. Con $\gamma=0.05$ sube a $e^{-0.2}\approx0.8187$. Por tanto el segundo modelo considera muy similares las observaciones en esa escala. Si la variable es longitud en metros, gamma tiene unidades inversas de metros cuadrados. Cambiar a centímetros sin transformar gamma altera el modelo; para conservarlo, divide gamma por 10000.

![Efecto de gamma sobre similitud y distancia inducida](figuras/03-rbf.png)

## 7. Límites de gamma y escala física

Para RBF se cumple $k(x,x)=1$. Todas las representaciones tienen norma unitaria y $d_k(x,z)=\sqrt{2-2e^{-\gamma\|x-z\|^2}}$. Cerca de $x=z$, Taylor produce $d_k\approx\sqrt{2\gamma}\|x-z\|$. A grandes separaciones la distancia se aproxima a $\sqrt2$: el kernel pierde capacidad de distinguir si dos observaciones están muy lejos o extremadamente lejos. Si gamma tiende a cero, todos los puntos se representan casi igual y la Gram tiende a la matriz de unos; si gamma tiende a infinito y los puntos son distintos, la Gram tiende a la identidad. En este último límite, puntos de consulta alejados de todos los puntos de entrenamiento tienen similitudes próximas a cero. Una SVM RBF entonces devuelve aproximadamente el intercepto, no una ley física extrapolada.

**Ejemplo 7.** Para $x=0,z=1,\gamma=\ln 2$, $k=1/2$ y la distancia RKHS vale 1. En cambio, para gamma muy pequeño la distancia tiende a 0, aunque la distancia original siga siendo 1. Las diferencias de escala modifican el margen geométrico en el espacio transformado. Por eso no se debe comparar el ancho de margen de dos kernels como si ambos estuvieran expresados en las mismas unidades físicas.

## 8. Construcción de kernels y conocimiento físico

Si $k_1,k_2$ son válidos, $a k_1+b k_2$ con $a,b\ge0$ es válido: la forma cuadrática es la suma ponderada de dos cantidades no negativas. El producto puntual $k_1k_2$ también lo es: el mapa puede representarse como el producto tensorial de los dos mapas, y su producto interno factoriza. En matrices, esto corresponde al producto de Hadamard, no al producto matricial convencional. Otra operación válida es $g(x)k(x,z)g(z)$ para una función real $g$, pues se trata de escalar el mapa por $g(x)$. Un kernel normalizado es un caso particular cuando todas las diagonales son positivas.

Podemos aplicar RBF a $Ax$ con una transformación fija. Esto da $k(x,z)=\exp[-(x-z)^TM(x-z)]$ con $M=A^TA\succeq0$. En física, $M$ puede reflejar la covarianza del ruido (si es invertible), el escalado por incertidumbres de calibración o una longitud de correlación conocida. Una estimación de $M$ a partir de datos debe realizarse únicamente con entrenamiento. No basta con que una expresión sea simétrica, acotada o parecida a una distancia para concluir que es PSD. Por ejemplo, el kernel sigmoidal de ciertos parámetros no satisface PSD en general.

**Ejemplo 8.** Si los canales tienen incertidumbres independientes $\sigma_1=0.1$ y $\sigma_2=2$, se puede usar $A=\operatorname{diag}(10,0.5)$ para una distancia en unidades de ruido. Una diferencia $(0.1,2)$ tiene norma transformada $\sqrt2$. Con RBF de gamma $1/2$ la similitud es $e^{-1}$. Esta decisión supone que la incertidumbre representa la escala física relevante; no es necesariamente óptima para toda tarea de clasificación.

## 9. Introducción a RKHS y propiedad reproductora

Un espacio de Hilbert es un espacio vectorial con producto interno completo respecto a su norma. Un espacio de Hilbert con kernel reproductor (RKHS) es un espacio de funciones en el que la evaluación puntual es una funcional lineal continua. Dado un kernel PSD, construimos inicialmente combinaciones finitas $f=\sum_i a_i k(\cdot,x_i)$ y definimos

$$\langle f,g\rangle_{\mathcal H}=\sum_{i,j}a_i b_j k(x_i,z_j),\qquad g=\sum_j b_j k(\cdot,z_j).$$

La propiedad PSD garantiza una seminorma no negativa. Identificamos elementos de norma cero y completamos el espacio. Cauchy–Schwarz asegura $|f(x)|\le\|f\|_{\mathcal H}\sqrt{k(x,x)}$, de modo que evaluar en un punto es continuo. El cálculo directo da la propiedad reproductora

$$\langle f,k(\cdot,x)\rangle_{\mathcal H}=f(x).$$

El mapa canónico $\phi(x)=k(\cdot,x)$ tiene productos internos iguales a $k(x,z)$. Por tanto no es necesario imaginar coordenadas físicas infinitas. La afirmación de existencia y unicidad del RKHS corresponde al teorema de Moore–Aronszajn. La construcción anterior explica su núcleo, pero no pretende sustituir todas las sutilezas de una prueba de análisis funcional. El teorema de Mercer proporciona bajo hipótesis adicionales una expansión en autofunciones de un operador integral; no debe identificarse sin condiciones con la mera diagonalización de una Gram finita.

**Ejemplo 9.** Para $f=2k(\cdot,a)-k(\cdot,b)$, $k(a,a)=k(b,b)=1$ y $k(a,b)=0.25$, se obtiene $f(a)=1.75$, $f(b)=-0.5$ y $\|f\|^2=4+1-4(0.25)=4$. La norma mide la geometría funcional del kernel, no la suma de cuadrados de las predicciones en una cuadrícula.

## 10. SVM no lineal: formulación primal y dual

En el espacio de Hilbert el problema primal de margen suave es

$$\min_{w,b,\xi}\frac12\|w\|^2+C\sum_i\xi_i,\qquad y_i(\langle w,\phi(x_i)\rangle+b)\ge1-\xi_i,\quad\xi_i\ge0.$$

El argumento de Lagrange de la Clase 26 permanece válido. Estacionariedad en $w$ da $w=\sum_i\alpha_i y_i\phi(x_i)$; en $b$ da $\sum_i\alpha_i y_i=0$ y en holguras da $0\le\alpha_i\le C$. Sustituyendo,

$$\boxed{\max_\alpha\ \mathbf1^T\alpha-\tfrac12\alpha^T YKY\alpha,\qquad y^T\alpha=0,\quad0\le\alpha_i\le C}$$

con $Y=\operatorname{diag}(y)$. Para cualquier $v$, $v^TYKYv=(Yv)^TK(Yv)\ge0$, por lo que el objetivo de maximización es cóncavo. El conjunto factible es compacto para C finito; existe un máximo. La dualidad fuerte se obtiene mediante factibilidad estricta del primal con holguras suficientemente grandes. Incluso si el dual no tiene una solución única, la componente regularizada $w$ sí es única. La predicción requiere solo productos internos entre la consulta y los vectores con multiplicador no nulo:

$$\boxed{f(x)=\sum_i\alpha_i y_i k(x_i,x)+b.}$$

**Ejemplo 10.** Para dos puntos de clases opuestas con diagonales unitarias y similitud $r=1/2$, ambos multiplicadores son iguales a $a$. El dual es $W(a)=2a-(1-r)a^2=2a-a^2/2$. La derivada se anula en $a=2$; con $C=3$ se obtiene ese valor, $b=0$ y $\|w\|^2=a^2(2-2r)=4$. El semimargen en características es $1/2$. En el caso $C<2$ el máximo queda en $a=C$ y no se puede recuperar el intercepto mediante un soporte libre.

## 11. KKT, intercepto y certificación computacional

Sea $g_i=\sum_j\alpha_j y_jK_{ij}$, $m_i=y_i(g_i+b)$. Con $0<\alpha_i<C$, KKT implica $m_i=1$; entonces $b=y_i-g_i$. Promediar sobre soportes libres reduce pequeñas discrepancias numéricas. Con $\alpha_i=0$, $m_i\ge1$; con $\alpha_i=C$, $m_i\le1$. Si no hay soportes libres, las desigualdades determinan un intervalo admisible. Para etiqueta positiva, un multiplicador cero impone $b\ge1-g_i$ y uno saturado $b\le1-g_i$. Para etiqueta negativa, un multiplicador cero impone $b\le-1-g_i$ y uno saturado $b\ge-1-g_i$. Se escoge un intercepto factible, no necesariamente único.

Calculamos $v=\alpha\odot y$, $\xi_i=\max(0,1-m_i)$ y

$$P=\tfrac12v^TKv+C\sum_i\xi_i,\qquad D=\sum_i\alpha_i-\tfrac12v^TKv.$$

Para primal y dual factibles, $P-D\ge0$ y una brecha pequeña certifica proximidad al óptimo en valor objetivo. Además comprobamos $y^T\alpha\approx0$, límites de caja y complementariedad $\alpha_i(m_i-1+\xi_i)\approx0$, $(C-\alpha_i)\xi_i\approx0$. El solver SLSQP del laboratorio es didáctico y no sustituye un algoritmo de producción especializado.

**Ejemplo 11.** En el laboratorio C, $P=20.49517973$ y $D=20.49517872$. La brecha es aproximadamente $1.01\times10^{-6}$; 17 de 48 multiplicadores son positivos por encima de la tolerancia usada. Las puntuaciones en 50 consultas difieren de SVC en menos de $4\times10^{-7}$. Una comparación solo de etiquetas habría sido mucho menos informativa: dos modelos pueden asignar la misma clase con puntuaciones diferentes.

![Frontera RBF y condiciones KKT](figuras/04-dual.png)

## 12. Regularización conjunta y fronteras de decisión

$C$ controla el coste de las violaciones de margen en relación con la norma RKHS. Gamma modifica la propia geometría del espacio. En general C pequeño favorece mayor regularización, mientras gamma grande permite variaciones locales más rápidas. Estos efectos interactúan: no existe una relación monótona universal entre gamma y exactitud de prueba. Para una entrada nueva la suma de kernels puede producir regiones de decisión desconectadas. La clase predicha es el signo de $f(x)$, no una probabilidad posterior. Un valor positivo grande puede producir alta confianza operativa bajo un modelo de calibración, pero esa calibración debe validarse por separado.

**Ejemplo 12.** En un problema radial, $y$ depende de $\|x\|$ con ruido. El modelo lineal no representa una circunferencia; el cuadrático puede usar $w_1x_1^2+w_3x_2^2+b$. En el laboratorio D, con 1000 observaciones y 35 % reservado para prueba, lineal, polinomial de grado 2 y RBF obtienen exactitudes balanceadas de 0.50, 0.949 y 0.949. Es una comparación de tres configuraciones concretas: no prueba que todos los modelos RBF y polinomiales tengan igual rendimiento. El éxito del polinomio tiene una explicación física: el criterio generador depende del radio.

![Fronteras comparadas sobre los datos de entrenamiento](figuras/05-fronteras.png)

## 13. Selección de C y gamma sin fuga

La validación cruzada debe construir una partición de prueba exterior antes de buscar hiperparámetros. Dentro de entrenamiento se ajustan los escaladores en cada fold y se evalúa una cuadrícula de C y gamma en escala logarítmica. El promedio de los folds permite seleccionar una combinación; después se reajusta sobre todo entrenamiento y se mide una sola vez la prueba. Si varios modelos obtienen rendimiento parecido, conviene examinar estabilidad, complejidad y coste. No se deben modificar parámetros tras observar test y seguir llamándolo independiente. Para comparar procedimientos completos sin un test externo, se puede usar validación anidada.

![Mapa de validación cruzada de C y gamma](figuras/06-validacion.png)

En el laboratorio D, la cuadrícula de 4 valores de C y 6 de gamma selecciona $C=100,\gamma=0.1$ después de estandarizar. El promedio de validación es 0.94586 y el test 0.947. La diferencia entre estos valores no basta para estimar incertidumbre sobre otras poblaciones. Con señales agrupadas por planta o instrumento se necesita una partición por unidad, no una partición aleatoria de ventanas. El escalado dentro del pipeline es indispensable incluso si utilizamos un kernel que depende solo de distancias.

## 14. Centrado y normalización de Gram

Sea $\bar\phi=n^{-1}\sum_i\phi(x_i)$ y $H=I-\mathbf1\mathbf1^T/n$. Centrar las características produce una Gram $K_c=HKH$, pues en dimensión finita $\Phi_c=H\Phi$. Sigue siendo PSD porque $v^THKHv=(Hv)^TK(Hv)\ge0$. Las sumas de filas y columnas son cero. Para una consulta $z$, el vector $k_z$ contiene $k(x_i,z)$. La similitud centrada con la misma media de entrenamiento es

$$k_{c,z}=k_z-\frac{\mathbf1^Tk_z}{n}\mathbf1-\frac{K\mathbf1}{n}+\frac{\mathbf1^TK\mathbf1}{n^2}\mathbf1.$$

No centres el bloque de prueba usando su propia media: cambiaría el origen del espacio respecto al modelo ajustado. Esta operación es importante para Kernel PCA y regresiones sin intercepto; para SVM con intercepto libre, las traslaciones comunes de características pueden absorberse en el intercepto. No hace falta centrar automáticamente toda Gram para SVC.

**Ejemplo 13.** Si $K=I_3$, la matriz centrada es $I_3-\mathbf1\mathbf1^T/3$ con diagonal $2/3$ y entradas fuera de diagonal $-1/3$. Los autovalores son 1,1,0. La matriz ha perdido un grado de libertad por el centrado, no por un fallo numérico.

## 15. Teorema de representación y Kernel Ridge

Considera minimizar $\sum_i L(y_i,f(x_i))+\lambda\|f\|_{\mathcal H}^2$ con $\lambda>0$. Descomponemos $f=f_\parallel+f_\perp$ respecto al subespacio generado por $k(\cdot,x_i)$. Por propiedad reproductora, $f_\perp(x_i)=0$. Así la pérdida no cambia al quitar $f_\perp$, mientras la norma cuadrada disminuye en $\|f_\perp\|^2$. Un minimizador debe pertenecer a ese subespacio. Este argumento prueba la forma de representación finita para el caso descrito, incluso en un RKHS infinito. Generalizaciones del teorema permiten otras penalizaciones crecientes de la norma.

Para pérdida cuadrática y sin intercepto separado, usamos la convención $\tfrac12\|\Phi w-y\|^2+\tfrac\lambda2\|w\|^2$. La solución primal satisface $(\Phi^T\Phi+\lambda I)w=\Phi^Ty$. Multiplicando se comprueba $(\Phi^T\Phi+\lambda I)\Phi^T=\Phi^T(K+\lambda I)$. Por invertibilidad de ambas matrices regularizadas en dimensión finita,

$$w=\Phi^Ta,\quad a=(K+\lambda I)^{-1}y,\qquad \hat y(z)=k_z^Ta.$$

En código se usa un sistema lineal, no la inversa explícita. Esta lambda corresponde a pérdida sumada, no a la lambda de la Clase 22 que dividía por $n$; aquella convención requiere $n\lambda$ aquí. Si $K$ es singular, los coeficientes de representación de la misma función pueden no ser únicos, pero la solución del sistema regularizado es una elección bien definida.

**Ejemplo 14.** Para $K=\begin{pmatrix}1&0.5\\0.5&1\end{pmatrix}$, $y=(1,-1)$, $\lambda=0.5$, el vector $y$ es autovector de $K$ con autovalor 0.5. Así $a=y/(0.5+0.5)=y$ y las predicciones de entrenamiento son $Ka=(0.5,-0.5)$. La regularización contrae el ajuste. Si $\lambda$ aumenta, la contracción de las direcciones de autovalor pequeño es mayor, tal como en la interpretación espectral de Ridge.

## 16. Support Vector Regression y extrapolación

La regresión por vectores de soporte (SVR) usa la pérdida insensible a epsilon, $L_\epsilon(y,f)=\max(0,\lvert y-f\rvert-\epsilon)$. Se puede escribir con dos holguras no negativas: $y_i-f_i\le\epsilon+\xi_i$, $f_i-y_i\le\epsilon+\xi_i^*$ y objetivo $\|w\|^2/2+C\sum_i(\xi_i+\xi_i^*)$. Los multiplicadores asociados producen $w=\sum_i(\alpha_i-\alpha_i^*)\phi(x_i)$ y $\sum_i(\alpha_i-\alpha_i^*)=0$. Los multiplicadores están acotados por C; puntos estrictamente dentro del tubo no necesitan soportes. El dual maximiza $-\tfrac12v^TKv-\epsilon\sum_i(\alpha_i+\alpha_i^*)+y^Tv$, con $v=\alpha-\alpha^*$. Esta extensión no equivale a regresión Ridge: la pérdida es distinta y la solución suele ser más dispersa.

**Ejemplo 15.** Para un residuo de 0.12 y $\epsilon=0.08$, la pérdida SVR vale 0.04; para 0.05 vale cero. En el laboratorio E ajustamos una oscilación amortiguada $e^{-0.35t}\cos(2.4t)$ usando 45 medidas ruidosas entre 0 y 5 s. Kernel Ridge RBF recupera la curva dentro del intervalo (RMSE frente a la ley verdadera 0.02039) y obtiene 0.04882 fuera entre 5 y 9 s. SVR conserva 8 soportes de 45 observaciones. No debemos atribuir validez física a predicciones fuera del intervalo solo porque la oscilación simulada decae. Un RBF sin intercepto predice hacia cero lejos de los datos; con intercepto libre predice hacia el intercepto. Una ley oscilatoria persistente o un cambio de régimen exigiría estructura adicional.

![Kernel Ridge y SVR sobre oscilación amortiguada](figuras/07-regresion.png)

## 17. Coste computacional y aproximaciones

Una Gram densa de $n$ muestras ocupa $8n^2$ bytes en float64. Evaluar sus elementos con RBF de $d$ características requiere del orden de $n^2d$ operaciones; la resolución directa de un sistema denso cuesta del orden de $n^3$. SVC utiliza técnicas de optimización que no necesariamente almacenan la Gram completa; el tiempo depende del conjunto, C, kernel, tolerancia y caché. La predicción sobre una observación usa aproximadamente tantos productos kernel como soportes, más el intercepto. Una alta proporción de soportes puede resultar costosa en adquisición de señales en tiempo real.

**Ejemplo 16.** Con $n=50000$, una Gram float64 requiere 20 GB decimales, aproximadamente 18.63 GiB, sin incluir copias ni solver. No intentes reservarla para comprobar el cálculo. Métodos aproximados como Nyström (seleccionar puntos de referencia y usar la descomposición de una Gram pequeña) y características aleatorias de Fourier (aproximar kernels estacionarios mediante proyecciones aleatorias) permiten combinar kernels con métodos primales. Son aproximaciones, no resultados exactos. La elección de los puntos de referencia o parámetros aprendidos debe formar parte del entrenamiento; el error de aproximación y la generalización se verifican por separado.

## 18. Aplicación a unidades experimentales independientes

En espectros acústicos, cada ventana puede heredar la respuesta de un sensor, ruido ambiental, geometría de montaje o características individuales de la planta. El kernel puede reconocer dichas huellas aunque no exista una relación con la etiqueta física. En el laboratorio F simulamos 40 unidades, cada una con veinte ventanas y huellas aleatorias independientes de la etiqueta. Con división aleatoria por ventanas, la exactitud balanceada fuera de fold fue 1.0; con unidades completas reservadas fue 0.57125. No son datos de plantas reales. No se afirma que la tasa agrupada sea exactamente la probabilidad de azar: es una realización finita con dependencias dentro de grupos.

![Validación por unidades y coste de almacenamiento](figuras/08-grupos.png)

El diseño debe corresponder a la aplicación: si deseamos predecir el estado hídrico de una planta nueva, reservamos plantas completas. Si interesa transferir a otro día o aparato, agrupamos también esas fuentes de cambio según el diseño. Si ambas condiciones aparecen para cada planta, el análisis requiere respetar las medidas repetidas y la unidad de asignación. Antes de aplicar SVM, documenta unidades, frecuencia de muestreo, preprocesamiento, definición de etiqueta y protocolo de riego. Evita que las características incluyan identificadores del tratamiento o información obtenida después de la decisión. La calibración, selección de umbral y búsqueda de hiperparámetros deben realizarse dentro del conjunto de desarrollo. No interpretes un margen alto como evidencia causal del mecanismo acústico.

## 19. Laboratorios y proyecto integrador

A. Verifica un producto interno cuadrático explícito y una Gram inválida; interpreta sus autovalores. B. Estudia la similitud y la distancia inducida al variar gamma. C. Resuelve el dual con SLSQP y comprueba KKT, brecha y predicción contra SVC con kernel precomputado. D. Compara fronteras lineal, polinomial y RBF; usa validación cruzada para elegir C y gamma sin utilizar test. E. Implementa Kernel Ridge, verifica identidad primal-dual y compara SVR en una señal amortiguada. F. Analiza huellas por unidad y calcula requisitos de memoria.

**Proyecto (adicional a la evaluación).** Diseña un clasificador de dos regímenes de oscilación. Genera al menos 30 unidades independientes con al menos dos características informativas y una huella de grupo. Introduce ruido de medición y reserva unidades completas como test antes de elegir parámetros. Compara regresión logística, SVM lineal, polinomial y RBF con el mismo protocolo. Reporta exactitud balanceada, matriz de confusión, número de soportes y tiempo de entrenamiento medido en tu equipo. Justifica la transformación de unidades y evalúa sensibilidad a C y gamma. Presenta una gráfica de fronteras si usas dos dimensiones o una sección del espacio manteniendo las demás constantes. Distingue el rendimiento predictivo de una afirmación causal. Incluye semilla, versiones y limitaciones. Rúbrica: diseño sin fuga (6), deducciones y modelo (4), reproducibilidad (4), análisis de resultados y limitaciones (6).

## 20. Formulario, errores frecuentes y cierre

| Concepto | Expresión |
|---|---|
| Kernel válido | $k(x,z)=\langle\phi(x),\phi(z)\rangle$ |
| Gram PSD | $c^TKc\ge0$ |
| Distancia inducida | $d_k^2=k(x,x)+k(z,z)-2k(x,z)$ |
| RBF | $k=\exp(-\gamma\Vert x-z\Vert ^2)$ |
| Dual SVM | $D=\sum_i\alpha_i-\alpha^TYKY\alpha/2$ |
| Puntuación | $f(x)=\sum_i\alpha_iy_ik(x_i,x)+b$ |
| Norma | $\Vert w\Vert ^2=(\alpha\odot y)^TK(\alpha\odot y)$ |
| Centrado | $K_c=HKH$ |
| Kernel Ridge | $(K+\lambda I)a=y$ |
| SVR | $L_\epsilon=\max(0,\lvert y-f\rvert-\epsilon)$ |

Antes de cerrar, explica sin consultar el texto por qué los kernels válidos no requieren que todas sus entradas sean positivas; por qué la simetría no es suficiente; por qué el mapa polinomial incluye $\sqrt2$; qué ocurre con gamma extrema; y cómo se verifica la igualdad primal-dual sin calcular coordenadas de $w$. Comprueba que una Gram de consulta tiene forma $(n_{\mathrm{consulta}},n_{\mathrm{entrenamiento}})$ y columnas en el mismo orden del entrenamiento. No uses `fit_transform` en test. No confundas PSD con invertibilidad, SVM con un modelo probabilístico, kernel RBF con una densidad normalizada, ni margen RKHS con distancia física en el espacio original.

La Unidad 8 concluye con el desarrollo de SVM lineales y no lineales, no con una aprobación automática. Continúa con la evaluación cuando puedas derivar y aplicar las expresiones sin depender de la implementación. La Clase 28 iniciará la Unidad 9: árboles de decisión para clasificación y regresión, con particiones recursivas, impureza y poda.
