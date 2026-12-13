# Clase 05 · Fundamentos de álgebra lineal

**IRBIS ML · Módulo I · Unidad 3 · Física de pregrado.** Prerrequisitos: [Python](../clase-02/teoria.md), [NumPy](../clase-03/teoria.md) y [datos científicos](../clase-04/teoria.md). Duración sugerida: 12 horas, repartidas en 4 h de teoría, 3 h de problemas a mano, 3 h de laboratorio, 1 h de interpretación y 1 h de evaluación. Si una demostración no se entiende, conviene dedicarle otra sesión antes de avanzar. No requiere GPU.

## 0. Ruta de estudio

Esta clase cambia el énfasis del curso: dejamos de tratar las matrices únicamente como contenedores de números y empezamos a estudiarlas como representaciones de relaciones entre espacios vectoriales. Al finalizar podrás determinar si un sistema tiene solución, construir todas sus soluciones, demostrar que un conjunto es un subespacio, decidir independencia lineal, construir bases y explicar por qué un parámetro físico puede no ser identificable aunque el modelo reproduzca perfectamente las observaciones.

El eje bibliográfico es Deisenroth, Faisal y Ong, capítulo 2, §§2.1–2.6, pp. impresas 19–48, y el comienzo de §2.7, junto con §2.7.3 para imagen y núcleo (p. 58 y siguientes). Zhang et al., §2.3, pp. 41–53, refuerza la notación de arreglos y productos. Se sigue el orden lógico sistemas → matrices → eliminación → espacios → independencia → bases y rango. Las demostraciones aquí desarrolladas, los algoritmos con pivoteo, los ejemplos de circuitos y estática, y la discusión de identificabilidad son ampliaciones didácticas. Consulta las [referencias](referencias.md) para distinguir el alcance de cada lectura.

| Sesión | Secciones | Evidencia de aprendizaje |
|---|---|---|
| A | 1–6 | Sistemas resueltos a mano y comprobados |
| B | 7–11 | Demostraciones sobre subespacios y bases |
| C | 12–16 | Rango, nulidad y aplicaciones físicas |
| D | 17–22 | Computación, problemas y evaluación |

**Convención:** trabajaremos principalmente sobre el cuerpo de los reales. Los vectores son columnas en las fórmulas, aunque NumPy use arreglos unidimensionales para representarlos. Las igualdades algebraicas son exactas; las verificaciones en punto flotante son aproximadas. Todas las magnitudes físicas se expresan en SI salvo indicación explícita.

## 1. ¿Por qué álgebra lineal para física y ML?

En la Clase 01 inferimos la gravedad a partir de mediciones de caída libre. Con posición inicial y velocidad inicial conocidas, la única incógnita era $g$. Si ambas fueran desconocidas, la ley física seguiría siendo $y(t)=y_0+v_0t+gt^2/2$, pero ahora deberíamos determinar tres parámetros. El producto de matrices organiza simultáneamente todas las observaciones. La palabra lineal se refiere aquí a los parámetros, no a la trayectoria respecto del tiempo: una parábola es lineal en los coeficientes $y_0,v_0,g$.

Para tiempos $t_1,\dots,t_m$, definimos

$$
X=\begin{pmatrix}1&t_1&t_1^2/2\\\vdots&\vdots&\vdots\\1&t_m&t_m^2/2\end{pmatrix},\qquad
\theta=\begin{pmatrix}y_0\\v_0\\g\end{pmatrix},\qquad \mathbf y=X\theta.
$$

Si medimos tres veces en el mismo instante, las tres filas de $X$ coinciden. No se han obtenido tres ecuaciones independientes, aunque haya tres mediciones. Podemos mejorar la precisión de una observación mediante repetición, pero no identificar tres parámetros solo con esa información. Esta distinción entre cantidad de datos y diversidad de información será fundamental en regresión, redes neuronales, problemas inversos y diseño experimental.

Otras situaciones: las corrientes de un circuito satisfacen ecuaciones de Kirchhoff; las tensiones de cables obedecen el equilibrio de fuerzas; las fuerzas sobre masas unidas por resortes se escriben como $K\mathbf x$; un campo discretizado se representa por un vector de valores nodales. En mecánica cuántica un estado vive en un espacio vectorial complejo; en procesamiento de imágenes un arreglo de píxeles puede convertirse en un vector. No todas estas aplicaciones son lineales en toda circunstancia: un resorte real puede apartarse de Hooke y una red neuronal completa tiene activaciones no lineales. Las partes lineales de esos modelos son precisamente las que estudiaremos ahora.

## 2. Sistemas de ecuaciones lineales y notación matricial

Un sistema de $m$ ecuaciones con $n$ incógnitas adopta la forma

$$
\sum_{j=1}^{n}a_{ij}x_j=b_i,\quad i=1,\ldots,m,
\qquad A\mathbf x=\mathbf b,
\quad A\in\mathbb R^{m\times n},\ \mathbf x\in\mathbb R^n,\ \mathbf b\in\mathbb R^m.
$$

El índice $i$ recorre ecuaciones y el $j$ recorre incógnitas. Una fila indica una restricción; una columna indica el efecto de una incógnita sobre todas las ecuaciones. Esta doble interpretación explica dos perspectivas complementarias: resolver la intersección de restricciones o buscar una combinación de columnas que produzca $\mathbf b$.

Para el modelo $2x+y=5$, $x-y=1$ tenemos

$$
A=\begin{pmatrix}2&1\\1&-1\end{pmatrix},\quad \mathbf b=\binom51.
$$

Sumamos las ecuaciones para obtener $3x=6$, de modo que $x=2$ y $y=1$. Verificación: $2(2)+1=5$ y $2-1=1$. Gráficamente, son dos rectas que se cortan en $(2,1)$. Si la segunda ecuación fuera $4x+2y=10$, describiría la misma recta y habría infinitas soluciones. Si fuera $4x+2y=11$, las rectas serían paralelas distintas: ninguna solución. No hay una regla que permita decidir por el número de ecuaciones solamente.

En dimensiones superiores, cada ecuación con coeficientes no todos nulos representa un hiperplano afín. Los sistemas compatibles pueden tener como conjunto solución un punto, una recta, un plano o un subespacio afín de mayor dimensión. Una ecuación $0=0$ no impone restricciones; $0=c$ con $c\ne0$ hace incompatible todo el sistema. La eliminación convierte restricciones complicadas en otras equivalentes que dejan visible esta estructura.

**Ejemplo resuelto 1 — calibración de dos sensores.** Dos canales miden mezclas lineales de dos desplazamientos desconocidos $u,v$ en mm: $s_1=2u+v=5$ mm y $s_2=u-v=1$ mm. El sistema anterior proporciona $(u,v)=(2,1)$ mm. Los coeficientes son adimensionales. Si el segundo canal fuera una copia escalada del primero, no podríamos separar los desplazamientos. El resultado no demuestra que el modelo del sensor sea exacto: debemos validar la linealidad en el rango de uso.

## 3. Matrices como operadores y como colecciones de columnas

Sea $A=[\mathbf a_1\ \cdots\ \mathbf a_n]$. Por definición del producto matriz-vector,

$$
A\mathbf x=\sum_{j=1}^n x_j\mathbf a_j.
$$

**Demostración.** La componente $i$ del miembro derecho es $\sum_j x_j(\mathbf a_j)_i=\sum_j a_{ij}x_j$, exactamente la componente $i$ de $A\mathbf x$. Como todas coinciden, los vectores son iguales. Por ello resolver $A\mathbf x=\mathbf b$ equivale a escribir $\mathbf b$ como combinación de columnas de $A$.

Para $A\in\mathbb R^{m\times n}$ y $B\in\mathbb R^{n\times p}$, la entrada del producto $AB$ es $(AB)_{ij}=\sum_{k=1}^n a_{ik}b_{kj}$. Las dimensiones internas deben coincidir. Para comprobar asociatividad de tres matrices compatibles, desarrollamos $((AB)C)_{ij}=\sum_l\sum_k a_{ik}b_{kl}c_{lj}$. Como las sumas son finitas se pueden reordenar y se obtiene $\sum_k a_{ik}\sum_l b_{kl}c_{lj}=(A(BC))_{ij}$. No es necesario que los factores conmuten.

Por ejemplo, para

$$
P=\begin{pmatrix}1&1\\0&1\end{pmatrix},\quad Q=\begin{pmatrix}2&0\\0&1\end{pmatrix},
$$

se obtiene $PQ=\begin{pmatrix}2&1\\0&1\end{pmatrix}$, pero $QP=\begin{pmatrix}2&2\\0&1\end{pmatrix}$. Aplicar una deformación y luego un escalamiento no necesariamente equivale al orden inverso. Esto también explica por qué no podemos permutar arbitrariamente las capas lineales de una red.

La identidad $I_n$ deja inalterado un vector de $n$ componentes. La transpuesta intercambia filas y columnas: $(A^T)_{ij}=a_{ji}$; de la definición se deduce $(AB)^T=B^TA^T$. Una matriz cuadrada es invertible si existe $A^{-1}$ tal que $AA^{-1}=A^{-1}A=I$. La inversa es única: si $B$ y $C$ son inversas, $B=B(AC)=(BA)C=C$. No es una división elemento a elemento. Para resolver un sistema numéricamente preferiremos `solve` en vez de calcular la inversa y multiplicar, porque evita trabajo y errores innecesarios.

En NumPy `A @ x` es producto matricial, mientras `A * x` es multiplicación elemento a elemento con broadcasting. Una matriz de rigidez tiene unidades N/m y sus columnas actúan sobre desplazamientos en m; no se puede sumar una matriz de rigidez a una matriz de masa sin introducir factores con unidades apropiadas. El álgebra no elimina la necesidad de análisis dimensional.

## 4. Operaciones elementales y equivalencia de sistemas

Deisenroth §2.3.2 introduce tres operaciones sobre las filas de la matriz aumentada $[A\mid\mathbf b]$:

1. Intercambiar dos filas.
2. Multiplicar una fila por un escalar distinto de cero.
3. Sumar a una fila un múltiplo de otra fila distinta.

Cada operación se aplica también al término independiente. Son reversibles: el intercambio es su propia inversa, el escalamiento por $c$ se revierte con $1/c$, y sumar $c$ veces otra fila se revierte restando ese múltiplo. Una operación elemental equivale a multiplicar a la izquierda por una matriz elemental invertible $E$. Así $A\mathbf x=\mathbf b$ implica $EA\mathbf x=E\mathbf b$; al multiplicar la última igualdad por $E^{-1}$ recuperamos la primera. La implicación recíproca justifica que el conjunto solución es idéntico, no solo que se conserva alguna solución.

No podemos multiplicar una fila por cero: perderíamos una restricción. Tampoco conviene modificar columnas como si fueran filas; un intercambio de columnas cambia el orden de las variables y requiere rastrear esa permutación. Los métodos de esta clase no permutan columnas. Al intercambiar ecuaciones físicas con unidades distintas, primero se deben expresar cada ecuación en unidades consistentes o trabajar con ecuaciones adimensionalizadas. En los ejemplos de equilibrio, todas las filas de fuerzas tienen las mismas unidades.

Una matriz en forma escalonada tiene las filas nulas abajo, cada primer elemento no nulo (pivote) más a la derecha que el anterior y ceros por debajo de los pivotes. En forma escalonada reducida (RREF) los pivotes son unos y son los únicos elementos no nulos de sus respectivas columnas. Gauss obtiene forma escalonada y usa sustitución hacia atrás; Gauss–Jordan obtiene RREF. Ambas son herramientas exactas si se usan números racionales; en cálculo flotante se debe definir qué se considera aproximadamente cero.

## 5. Eliminación de Gauss paso a paso

**Ejemplo resuelto 2 — sistema de tres ecuaciones.** Queremos resolver

$$
\left[\begin{array}{rrr|r}1&2&-1&2\\2&1&1&4\\-1&1&2&1\end{array}\right].
$$

Primero eliminamos las entradas debajo del pivote 1 en la primera columna: $F_2\leftarrow F_2-2F_1$, $F_3\leftarrow F_3+F_1$.

$$
\left[\begin{array}{rrr|r}1&2&-1&2\\0&-3&3&0\\0&3&1&3\end{array}\right]
\xrightarrow{F_3\leftarrow F_3+F_2}
\left[\begin{array}{rrr|r}1&2&-1&2\\0&-3&3&0\\0&0&4&3\end{array}\right].
$$

Desde la última fila obtenemos $z=3/4$. La segunda implica $-3y+3z=0$, luego $y=3/4$. La primera da $x=2-2(3/4)+3/4=5/4$. Sustituimos en las ecuaciones originales: $5/4+6/4-3/4=2$, $10/4+3/4+3/4=4$, $-5/4+3/4+6/4=1$. La solución es única, pues cada variable tiene pivote y el procedimiento fija una tras otra.

Para Gauss–Jordan podemos dividir la última fila por 4, dividir la segunda por $-3$, sumar la tercera a la segunda, sumar la tercera a la primera y restar dos veces la segunda a la primera. La parte izquierda queda $I_3$ y la derecha contiene la solución. Verifica cada paso: después de dividir, la segunda fila es $[0,1,-1\mid0]$; sumando la tercera se obtiene $[0,1,0\mid3/4]$. En la primera, la suma de la tercera elimina $-1$ y deja $11/4$; restar dos veces la segunda da $5/4$.

Si el candidato a pivote es cero y hay un elemento no nulo debajo, se intercambian filas. Si toda la columna restante es cero, no hay pivote en esa columna y se pasa a la siguiente. En cálculos flotantes, elegir el elemento de mayor valor absoluto de la columna restante (pivoteo parcial) evita dividir innecesariamente por números muy pequeños. No garantiza exactitud arbitraria: el propio sistema puede ser mal condicionado.

## 6. Sistemas compatibles, incompatibles y solución general

**Ejemplo resuelto 3.** Sea

$$
A=\begin{pmatrix}1&2&-1\\2&4&-2\\1&1&0\end{pmatrix},\qquad b=\begin{pmatrix}3\\6\\2\end{pmatrix}.
$$

Restamos dos veces la primera fila de la segunda; queda una fila nula. Restamos la primera de la tercera y obtenemos $-y+z=-1$. Por tanto $y=1+z$ y $x=3-2(1+z)+z=1-z$. Con $z=t\in\mathbb R$,

$$
\mathbf x=\underbrace{\begin{pmatrix}1\\1\\0\end{pmatrix}}_{\mathbf x_p}+t\underbrace{\begin{pmatrix}-1\\1\\1\end{pmatrix}}_{\mathbf v}.
$$

Comprueba que $A\mathbf x_p=b$ y $A\mathbf v=0$. La segunda ecuación es redundante, pero aún quedan dos restricciones independientes para tres incógnitas. Si cambiamos únicamente $b_2$ de 6 a 7, la operación $F_2-2F_1$ produce $0=1$: incompatible. El mismo $A$ puede dar un sistema compatible o incompatible dependiendo de $b$.

**Teorema (estructura de las soluciones).** Si existe una solución particular $x_p$ de $Ax=b$, entonces el conjunto completo de soluciones es $x_p+\ker A$, donde $\ker A=\{v:Av=0\}$. Prueba en ambas direcciones: si $x$ es solución, $A(x-x_p)=b-b=0$, por lo que $x-x_p\in\ker A$. Recíprocamente, si $v\in\ker A$, $A(x_p+v)=b+0=b$. No hay otras soluciones. En particular, un sistema homogéneo siempre es compatible porque $A0=0$. Si el núcleo es trivial y el sistema compatible, la solución es única. Si el núcleo contiene $v\ne0$, toda la recta $x_p+tv$ consiste en soluciones distintas.

Para $b\ne0$ la solución general no es un espacio vectorial, pues no contiene al vector cero; es una traslación de un espacio vectorial, llamada espacio afín. Esta diferencia será útil en geometría de restricciones y optimización. No confundas una variable libre con una variable sin significado físico: puede corresponder a una dirección que el aparato de medición no puede observar, o a un desplazamiento rígido que las fuerzas internas no restringen.

## 7. Del conjunto de vectores al espacio vectorial

Hasta ahora hemos usado columnas de números. La idea abstracta es que objetos como funciones, polinomios y matrices pueden sumarse y multiplicarse por escalares conservando su naturaleza. Deisenroth §2.4 comienza con grupos y luego formaliza espacios vectoriales. Un grupo aditivo es un conjunto con suma cerrada, asociativa, elemento neutro e inversos; si la suma es conmutativa es abeliano.

Un espacio vectorial $V$ sobre $\mathbb R$ es un conjunto con suma $V\times V\to V$ y multiplicación por escalares $\mathbb R\times V\to V$ que satisfacen, para cualesquiera $u,v,w\in V$ y $a,b\in\mathbb R$:

| Propiedad | Identidad |
|---|---|
| Cerradura de suma | $u+v\in V$ |
| Asociatividad | $(u+v)+w=u+(v+w)$ |
| Conmutatividad | $u+v=v+u$ |
| Neutro aditivo | existe $0_V$ con $v+0_V=v$ |
| Inverso aditivo | existe $-v$ con $v+(-v)=0_V$ |
| Cerradura por escalares | $av\in V$ |
| Distribución sobre vectores | $a(u+v)=au+av$ |
| Distribución sobre escalares | $(a+b)v=av+bv$ |
| Compatibilidad escalar | $a(bv)=(ab)v$ |
| Identidad escalar | $1v=v$ |

Esta lista separa las clausuras, aunque es habitual integrarlas en la definición de las operaciones. No basta que un conjunto tenga elementos que parecen vectores. Los axiomas dependen tanto del conjunto como de las operaciones y del cuerpo de escalares. Por ejemplo, $\mathbb Z^2$ con la suma habitual no es un espacio sobre $\mathbb R$: $(1/2)(1,0)$ no pertenece al conjunto. El conjunto de velocidades de módulo constante tampoco lo es; la suma de una velocidad y su opuesta da cero, que no tiene ese módulo si es positivo.

**Demostración 1.** De $(0+0)v=0v+0v$ y $(0+0)v=0v$ se sigue, al sumar el inverso aditivo de $0v$, que $0v=0_V$. Luego $v+(-1)v=(1-1)v=0_V$, de modo que $(-1)v=-v$. También $a0_V=0_V$ por $a(0_V+0_V)=a0_V+a0_V$. Son consecuencias, no axiomas adicionales. Distingue el escalar cero del vector cero: tienen funciones algebraicas distintas.

**Ejemplo físico.** El conjunto de soluciones de la ecuación diferencial homogénea $\ddot x+\omega^2 x=0$ para una frecuencia fija y sobre un intervalo dado forma un espacio de funciones: si $u,v$ son soluciones, $a u+b v$ también lo es porque la derivación es lineal. En cambio, las soluciones de $\ddot x+\omega^2x=f(t)$ con forzamiento no nulo no forman un espacio vectorial: la combinación cambia el forzamiento a $(a+b)f(t)$. Es otra manifestación de la solución particular más solución homogénea.

## 8. Subespacios y criterio de combinación lineal

Un subespacio $W$ de $V$ es un subconjunto que es espacio vectorial con las operaciones heredadas. En lugar de verificar todos los axiomas otra vez, usamos un criterio práctico.

**Teorema de subespacio.** $W\subseteq V$ es subespacio si y solo si $W$ es no vacío y para cualesquiera $u,v\in W$ y $a,b\in\mathbb R$, $au+bv\in W$. La necesidad es inmediata por cerradura. Para la suficiencia, toma $w\in W$; al poner $a=b=0$ obtienes $0_V\in W$. Con $a=b=1$ obtienes cerradura de suma; con $b=0$ obtienes cerradura por escalares y con $a=-1$ obtienes inverso aditivo. Los demás axiomas se heredan de $V$, de modo que se satisfacen todos.

**Ejemplo resuelto 4 — plano de restricción.** Sea $W=\{(x,y,z)\in\mathbb R^3:x+2y-z=0\}$. Contiene cero. Si $u,v\in W$, la función $\ell(x,y,z)=x+2y-z$ cumple $\ell(au+bv)=a\ell(u)+b\ell(v)=0$. Por el criterio, $W$ es subespacio. Además, $z=x+2y$, por lo que cada elemento puede expresarse como $x(1,0,1)+y(0,1,2)$. Es un plano por el origen. Para el plano $x+2y-z=1$, el cero no pertenece al conjunto y no es subespacio. Tampoco lo es el conjunto de vectores no negativos: multiplicar por $-1$ viola la restricción.

En ML, un modelo lineal sin intercepto produce predicciones en un subespacio de $\mathbb R^m$. Si sumamos un vector de sesgos fijo, la familia de predicciones se convierte en un espacio afín; si el sesgo es un parámetro libre, puede añadirse una columna de unos a la matriz de diseño. En física, las restricciones homogéneas suelen describir desplazamientos compatibles o estados que respetan una ley de conservación lineal. Las restricciones no lineales, como $\|v\|=1$, no pueden tratarse automáticamente como subespacios.

Intersección: si $U,W$ son subespacios, $U\cap W$ es subespacio porque contiene cero y es cerrado bajo cualquier combinación de elementos de ambos. La unión no necesariamente lo es: los ejes $x$ e $y$ en $\mathbb R^2$ contienen $(1,0)$ y $(0,1)$, pero su unión no contiene $(1,1)$. Su suma $U+W=\{u+w:u\in U,w\in W\}$ sí es subespacio, ya que $a(u_1+w_1)+b(u_2+w_2)=(au_1+bu_2)+(aw_1+bw_2)$.

## 9. Combinaciones lineales y espacio generado

Una combinación lineal de $v_1,\ldots,v_k$ es $\sum_{i=1}^k c_iv_i$. El espacio generado (span) es el conjunto de todas esas combinaciones:

$$
\operatorname{span}(v_1,\ldots,v_k)=\left\{\sum_{i=1}^k c_i v_i:c_i\in\mathbb R\right\}.
$$

Es un subespacio: contiene cero mediante todos los coeficientes nulos, y una combinación de dos combinaciones sigue siendo una combinación de los mismos generadores. Si cualquier subespacio $W$ contiene a todos los $v_i$, debe contener sus combinaciones; por tanto el span es el menor subespacio que contiene a los generadores. Puede tener dimensión menor que $k$: algunos generadores pueden ser redundantes. Por convenio, el span del conjunto vacío es $\{0\}$.

Ejemplo: con $v_1=(1,0,1)$, $v_2=(0,1,2)$ y $v_3=(1,1,3)=v_1+v_2$, el tercer generador no aporta ninguna dirección nueva. El span de los tres coincide con el plano del ejemplo 4. Para probar si $b=(2,-1,0)$ pertenece a ese plano, buscamos $b=2v_1-v_2=(2,-1,0)$; sí. Para $b=(2,-1,1)$, la tercera coordenada necesaria es 0, no 1; no pertenece.

Con la matriz $A=[v_1\ v_2\ v_3]$, comprobar pertenencia al span es exactamente resolver $Ac=b$. Los coeficientes pueden no ser únicos; si un vector redundante se usa en una combinación, podemos redistribuir su contribución entre los otros. En una representación física, los generadores podrían ser patrones de señal de sensores, modos de vibración o soluciones fundamentales de una EDO. El span define todas las configuraciones alcanzables por superposición, siempre que el modelo sea lineal.

## 10. Independencia lineal y redundancia

Los vectores $v_1,\ldots,v_k$ son linealmente independientes si la única combinación que da cero es la trivial:

$$
c_1v_1+\cdots+c_kv_k=0\implies c_1=\cdots=c_k=0.
$$

En caso contrario son dependientes. La definición no pide que cada par sea diferente, ni que los vectores sean perpendiculares. Un conjunto que contiene cero es dependiente: basta escoger coeficiente 1 para ese vector y cero para los otros. Un solo vector no nulo es independiente.

**Demostración 2 (criterio de redundancia).** Si hay una relación no trivial, existe $j$ con $c_j\ne0$. Aislando $v_j$, $v_j=-\sum_{i\ne j}(c_i/c_j)v_i$, es combinación de los demás. Recíprocamente, si uno es combinación de los otros, pasándolo al miembro izquierdo aparece una relación cuyo coeficiente para ese vector es 1, por lo que no es trivial. Se concluye que eliminar un generador redundante no modifica el span.

**Ejemplo resuelto 5.** $v_1=(1,1,0)$, $v_2=(1,0,1)$, $v_3=(0,1,1)$ no son múltiplos entre sí. Para verificar independencia, escribimos $c_1+c_2=0$, $c_1+c_3=0$, $c_2+c_3=0$. De las primeras dos, $c_2=c_3=-c_1$. La tercera da $-2c_1=0$, de donde todos son cero. Son independientes. Si agregamos $v_4=(2,1,1)=v_1+v_2$, el conjunto se hace dependiente. Este ejemplo muestra que la independencia se refiere al conjunto completo: en $\mathbb R^2$ tres direcciones distintas siempre son dependientes, aunque cada pareja sea independiente.

En términos matriciales, las columnas de $A$ son independientes si y solo si $Ax=0$ tiene únicamente la solución trivial. El algoritmo de reducción de filas identifica si todas las columnas poseen pivote. Cuando falta alguno, hay variables libres que proporcionan relaciones lineales no triviales. En datos experimentales, una característica que es exactamente la suma de otras no añade un grado de libertad; si es casi la suma, la dependencia es aproximada y afecta a la estabilidad numérica.

## 11. Bases, coordenadas y dimensión

Una base de $V$ es una colección ordenable de vectores que genera $V$ y es linealmente independiente. Las dos condiciones son esenciales: un conjunto independiente puede no generar todo el espacio; uno generador puede contener redundancias. Una base permite representar cada vector mediante coordenadas únicas.

**Demostración 3 (unicidad de coordenadas).** Si $v=\sum_i a_i b_i=\sum_i c_i b_i$, al restar se obtiene $\sum_i(a_i-c_i)b_i=0$. La independencia obliga a $a_i=c_i$ para cada índice. La existencia viene de que la base genera $V$. Por ello la matriz de columnas de una base de $\mathbb R^n$ proporciona un sistema de coordenadas, no solo una lista de direcciones. Al cambiar el orden, cambian las coordenadas en el mismo orden.

**Demostración 4 (número de elementos de una base).** Supongamos que $s_1,\ldots,s_m$ generan $V$ y $u_1,\ldots,u_k$ son independientes. Escribimos $u_1$ como combinación de los $s_i$; como $u_1\ne0$, al menos un coeficiente es no nulo. Despejando ese $s_i$ podemos sustituirlo por $u_1$ sin perder capacidad de generación. Repetimos con $u_2$: no puede depender únicamente de $u_1$, por independencia, así que en una representación con los nuevos generadores tiene coeficiente no nulo de alguno de los $s_i$ restantes. Lo sustituimos. En el paso $j$, $u_j$ no pertenece al span de los $u_1,\ldots,u_{j-1}$, por lo que queda algún generador original que puede sustituirse. El proceso no puede superar $m$ pasos; luego $k\le m$. Si ambos conjuntos son bases, cada uno es independiente y el otro generador, por lo que $k\le m$ y $m\le k$; necesariamente tienen el mismo número de vectores. Esta es la idea del lema de intercambio, suficiente para espacios finitos.

Definimos la dimensión de $V$ como el número de elementos de una base, bien definido por la demostración anterior. La dimensión de $\mathbb R^n$ es $n$ porque la base canónica contiene $n$ vectores unitarios. Un conjunto de $n$ vectores independientes de $\mathbb R^n$ es base: si no generara, podríamos agregar un vector fuera del span conservando independencia, contradiciendo el límite $n$. Similarmente, un conjunto generador de $n$ vectores debe ser independiente; de lo contrario eliminaríamos uno y quedaría un generador con menos de $n$ elementos.

**Ejemplo resuelto 6 — coordenadas oblicuas.** En $\mathbb R^2$ considera $b_1=(1,1)$ y $b_2=(1,-1)$. Buscamos las coordenadas de $v=(4,2)$: $a+b=4$, $a-b=2$, de donde $a=3$, $b=1$. Así $v=3b_1+b_2$. Son coordenadas en esa base, no una nueva magnitud física. Los vectores $b_1,b_2$ son independientes por el mismo sistema homogéneo. En la siguiente clase estudiaremos cómo transformar coordenadas, métricas y proyecciones de forma sistemática.

**Espacios de funciones.** $P_2$, el espacio de polinomios de grado a lo sumo dos, tiene base $(1,t,t^2)$ y dimensión 3. La independencia se deduce de que un polinomio idénticamente cero tiene todos sus coeficientes cero (por evaluación de derivadas en $t=0$). Un oscilador armónico con $\omega>0$ tiene como base de soluciones $(\cos\omega t,\sin\omega t)$: cualquier solución satisface dos condiciones iniciales que fijan los coeficientes y esas dos funciones son independientes al evaluar en $0$ y derivar allí. Aunque una función tenga infinitos valores, el espacio concreto de soluciones puede tener dimensión finita. La dimensión de un modelo no es el número de muestras con que lo representamos.

## 12. Rango, espacio fila y espacio columna

Para $A\in\mathbb R^{m\times n}$, el espacio columna $\operatorname{Col}(A)$ es el span de las columnas, subespacio de $\mathbb R^m$. El espacio fila $\operatorname{Row}(A)$ es el span de las filas, identificadas con vectores de $\mathbb R^n$. El rango es la dimensión del espacio columna y coincide con la del espacio fila. Vamos a justificarlo utilizando eliminación, en vez de tomar la igualdad como un hecho aislado.

Sea $R=EA$ una forma escalonada obtenida con operaciones elementales; $E$ es invertible por ser producto de matrices invertibles. El espacio fila no cambia al multiplicar por $E$: cada fila de $R$ es combinación de las de $A$, y las de $A=E^{-1}R$ son combinaciones de las de $R$. Las filas no nulas de $R$ son independientes: en una combinación que dé cero, el coeficiente de la primera fila no nula debe ser cero al observar su columna pivote, pues todas las filas inferiores son cero en ella. Repetimos hacia abajo. Las filas no nulas generan el espacio fila, luego su dimensión es el número $r$ de pivotes.

Para las columnas, $A\mathbf c=0$ si y solo si $R\mathbf c=0$ (multiplicar por $E$). Así las relaciones de dependencia entre columnas con los mismos índices se conservan. Las columnas pivote de $R$ son independientes: al restringirse a las filas pivote forman una matriz triangular con diagonal no nula. Además, cualquier columna de $R$ tiene las últimas $m-r$ componentes cero y las columnas pivote generan ese espacio de dimensión $r$. Por tanto las columnas pivote de $A$ son independientes y generan $\operatorname{Col}(A)$; su dimensión también es $r$. Se ha probado la igualdad de rangos fila y columna, así como un método constructivo para obtener sus bases.

**Advertencia.** Para hallar una base del espacio columna se seleccionan las columnas **de la matriz original** con índices pivote, no las columnas de $R$. Las operaciones de fila pueden cambiar el subespacio columna. Para el espacio fila sí sirven las filas no nulas de $R$.

**Ejemplo resuelto 7.** Considera

$$
A=\begin{pmatrix}1&2&0&1\\2&4&1&4\\3&6&1&5\end{pmatrix}.
$$

La tercera fila es suma de las dos primeras. Restamos $2F_1$ de $F_2$ y $3F_1$ de $F_3$, y restamos la nueva segunda de la tercera; resulta

$$
R=\begin{pmatrix}1&2&0&1\\0&0&1&2\\0&0&0&0\end{pmatrix}.
$$

Los pivotes están en columnas 1 y 3 (índices Python 0 y 2). Una base de $\operatorname{Col}(A)$ es $\{(1,2,3)^T,(0,1,1)^T\}$; una del espacio fila es $\{(1,2,0,1),(0,0,1,2)\}$. Observa que la columna 2 es dos veces la primera y la cuarta es la primera más dos veces la tercera. El rango es 2, inferior al máximo $\min(3,4)=3$.

Rango completo no significa siempre invertible: una matriz rectangular de $m\times n$ con rango $\min(m,n)$ tiene rango completo, pero la inversa bilateral solo existe para matrices cuadradas. Una matriz alta con columnas independientes puede identificar un parámetro único si los datos son compatibles, pero no representar cualquier vector del codominio. Una matriz ancha con filas independientes puede representar cualquier vector del codominio, pero las soluciones no son únicas.

## 13. Núcleo, imagen y teorema rango–nulidad

La aplicación $T_A:\mathbb R^n\to\mathbb R^m$, $T_A(x)=Ax$, es lineal porque $A(au+bv)=aAu+bAv$. Su imagen es $\operatorname{Im}(T_A)=\operatorname{Col}(A)$, y su núcleo es $\ker A$. Ambos son subespacios: si $u,v\in\ker A$, $A(au+bv)=0$; si $y_1=Ax_1,y_2=Ax_2$ están en la imagen, su combinación $ay_1+by_2=A(ax_1+bx_2)$ también pertenece. Estos argumentos no necesitan que $A$ sea cuadrada.

**Teorema rango–nulidad.** Si $A$ tiene $n$ columnas y rango $r$, entonces

$$
\dim\ker A+\dim\operatorname{Im}(T_A)=n,
\qquad \dim\ker A=n-r.
$$

Prueba constructiva por eliminación: en RREF del sistema homogéneo hay $r$ variables pivote determinadas linealmente por las $n-r$ libres. Para cada variable libre elegimos el valor 1 para ella y 0 para las otras y calculamos las variables pivote. Los vectores así obtenidos pertenecen al núcleo. Son independientes porque sus componentes libres forman la identidad: una combinación nula obliga a que todos los coeficientes sean cero. Generan el núcleo porque cualquier solución queda determinada por sus componentes libres y la combinación con esos coeficientes reproduce la solución. Hay exactamente $n-r$ vectores de base. Como la imagen tiene dimensión $r$, se cumple el teorema.

Una segunda prueba, independiente del algoritmo: elige una base $u_1,\dots,u_k$ del núcleo y extiéndela a una base $u_1,\dots,u_k,w_1,\dots,w_{n-k}$ del dominio (se agregan vectores fuera del span hasta generar). Las imágenes $Aw_i$ generan la imagen, pues los términos $Au_j$ son cero. Si $\sum c_iAw_i=0$, entonces $\sum c_iw_i\in\ker A$ y puede escribirse con los $u_j$. La independencia de la base extendida obliga a todos los $c_i=0$. Los $Aw_i$ son una base de la imagen, de dimensión $n-k$, y resulta $r+k=n$. Este razonamiento se generaliza a aplicaciones lineales entre espacios finitos.

En el ejemplo 7, el sistema homogéneo da $x_1=-2x_2-x_4$, $x_3=-2x_4$. Tomando $s=x_2,t=x_4$,

$$
\ker A=\operatorname{span}\left\{\begin{pmatrix}-2\\1\\0\\0\end{pmatrix},\begin{pmatrix}-1\\0\\-2\\1\end{pmatrix}\right\}.
$$

La nulidad es 2 y $2+2=4$. Multiplica cada vector por la matriz original para verificarlo. En el laboratorio construiremos programáticamente esta base y veremos que una biblioteca puede entregar otra igualmente válida, con vectores ortonormales y signos diferentes. Las bases no son únicas; se compara el subespacio o se verifica que sus vectores sean independientes, estén en el núcleo y tengan la dimensión correcta.

## 14. Criterio de compatibilidad e invertibilidad

**Teorema.** Un sistema $Ax=b$ es compatible si y solo si $\operatorname{rank}(A)=\operatorname{rank}([A\mid b])$. Prueba: si $Ax=b$, entonces $b$ pertenece al span de las columnas de $A$ y agregarlo no modifica dicho espacio ni su dimensión. Si $b$ no pertenece al span, agregarlo produce una dirección independiente de una base existente, aumentando el rango exactamente en uno. Por contraposición, igualdad de rangos implica pertenencia y, por tanto, solución.

Si el sistema es compatible, las soluciones forman un espacio afín de dimensión $n-r$. Si $r=n$ la solución es única; si $r<n$ hay infinitas. Una matriz cuadrada $A\in\mathbb R^{n\times n}$ tiene inversa si y solo si $r=n$. Demostración: si es invertible, $Ax=0\implies x=A^{-1}0=0$, así por rango–nulidad $r=n$. Si $r=n$, el núcleo es trivial y las columnas generan todo $\mathbb R^n$, por lo que para cada columna canónica $e_i$ hay una única solución $x_i$ de $Ax_i=e_i$. Reunimos las $x_i$ en $B$ y $AB=I$. Entonces $A(BA-I)=0$; como el núcleo es trivial, cada columna de $BA-I$ es cero, luego $BA=I$. Así $B=A^{-1}$.

| Condición exacta | Consecuencia |
|---|---|
| $\operatorname{rank}A<\operatorname{rank}[A\mid b]$ | No hay solución exacta |
| Rangos iguales y $r=n$ | Solución única |
| Rangos iguales y $r<n$ | Infinitas soluciones, dimensión $n-r$ |
| $m<n$ | Nunca solución única si el sistema es compatible |
| $r=m$ | Compatible para todo $b\in\mathbb R^m$ |

La última condición equivale a sobreyectividad; $r=n$ equivale a inyectividad. Una aplicación lineal es inyectiva si $Ax=Ay\implies x=y$, equivalente a núcleo trivial porque $A(x-y)=0$. Es sobreyectiva si toda salida $b$ pertenece a la imagen. Estas palabras tendrán un papel importante en transformaciones y modelos generativos. En cálculo aproximado no conviene aplicar la igualdad de rangos ciegamente con tolerancias distintas: ruido y escalas pueden producir clasificaciones inestables. La estructura exacta del modelo y los residuos deben acompañar al rango numérico.

## 15. Aplicación física I: equilibrio de una partícula y de un circuito

### 15.1 Dos cables en equilibrio

Una masa de 10 kg cuelga de un nudo en el plano sostenido por dos cables que forman 30° y 60° con la horizontal, uno hacia la izquierda y otro hacia la derecha. Suponemos cables ideales sin masa, gravedad uniforme $g=9.81$ m/s², tensiones no negativas y equilibrio estático. El vector de fuerzas externas es $(0,-mg)$ y las tensiones actúan según sus direcciones unitarias.

$$
\begin{pmatrix}-\cos30^\circ&\cos60^\circ\\\sin30^\circ&\sin60^\circ\end{pmatrix}\binom{T_L}{T_R}=\binom{0}{98.1}.
$$

La primera fila da $T_R=\sqrt3T_L$. En la segunda, $(1/2)T_L+(\sqrt3/2)(\sqrt3T_L)=2T_L=98.1$, de modo que $T_L=49.05$ N y $T_R=49.05\sqrt3\approx84.96$ N. El rango es 2 porque las direcciones no son colineales. Las tensiones son positivas, condición física que una solución algebraica no garantiza por sí sola. Si la geometría cambia, hay que comprobarla nuevamente. Cables casi horizontales requieren fuerzas grandes para compensar la componente vertical del peso: esta situación también ilustra sensibilidad física, aunque el sistema siga siendo invertible.

Si añadimos un tercer cable vertical, hay tres tensiones y dos ecuaciones. Una posible solución toma $T_3=0$ y las tensiones anteriores. Existe ahora un grado de libertad: imponer elasticidad, longitud o una tensión conocida puede fijar las restantes. La no negatividad restringe el intervalo de soluciones físicamente admisibles, pero no añade una ecuación lineal independiente.

### 15.2 Dos mallas resistivas

Considera dos mallas de corriente continua que comparten un resistor de 2 Ω. Los resistores exclusivos valen 4 Ω y 3 Ω, y las fuentes algebraicas de las mallas son 12 V y 5 V en el sentido de las corrientes de malla $i_1,i_2$ (ambas orientadas coherentemente de modo que se opongan en la rama común). La ley de Kirchhoff de voltajes, usando $V=RI$, produce

$$
\begin{pmatrix}6&-2\\-2&5\end{pmatrix}\binom{i_1}{i_2}=\binom{12}{5}.
$$

Multiplicando la primera ecuación por 5 y la segunda por 2 y sumando, resulta $26i_1=70$, luego $i_1=35/13\approx2.6923$ A. De la segunda, $i_2=(5+2i_1)/5=27/13\approx2.0769$ A. La corriente en el resistor común es $i_1-i_2=8/13$ A. Sustituye para verificar ambas ecuaciones.

La potencia entregada por las fuentes es $12i_1+5i_2$, mientras la potencia disipada es $4i_1^2+3i_2^2+2(i_1-i_2)^2$. Al multiplicar el sistema por $(i_1,i_2)$ a la izquierda, se obtiene exactamente esta identidad. No es coincidencia numérica: la simetría de la matriz de resistencias codifica que la rama común contribuye a ambas mallas. El laboratorio contrasta la igualdad de potencias. Los circuitos son modelos ideales de baja tensión para análisis matemático, no instrucciones de montaje.

## 16. Aplicación física II: matriz de rigidez y modos rígidos

Dos masas desplazadas horizontalmente $x_1,x_2$ están unidas por un resorte de constante $k>0$ sin anclaje exterior. El resorte responde al desplazamiento relativo $x_2-x_1$ medido desde el equilibrio. En régimen estático las fuerzas restauradoras son $-Kx$, con

$$
K=k\begin{pmatrix}1&-1\\-1&1\end{pmatrix},\qquad Kx=f.
$$

La segunda fila es opuesta a la primera, de modo que $\operatorname{rank}K=1$. El núcleo es el span de $(1,1)^T$: trasladar ambas masas por igual no cambia la extensión del resorte. Es un modo rígido. La imagen es el span de $(1,-1)^T$: las fuerzas internas son iguales y opuestas. Para equilibrio, las fuerzas externas deben sumar cero. Si $f=(F,-F)$, se exige $x_1-x_2=F/k$. Con $F=4$ N y $k=20$ N/m, la diferencia es 0.2 m, pero los desplazamientos absolutos no se fijan.

Una solución particular es $(0.1,-0.1)$ m; cualquier $(0.1+c,-0.1+c)$ también lo es. La elección de centro de masa fijo para masas iguales elimina esa ambigüedad mediante $x_1+x_2=0$. No es una consecuencia de la ecuación original; es una condición adicional. Si $f=(4,0)$ N, el sistema es incompatible: la fuerza externa neta no es cero, y el sistema libre no puede estar en equilibrio estático. En dinámica el centro de masa aceleraría.

Al añadir resortes de anclaje de constantes $k_L,k_R\ge0$,

$$
K_a=\begin{pmatrix}k+k_L&-k\\-k&k+k_R\end{pmatrix}.
$$

Para cualquier $x$,

$$
x^TK_ax=k(x_1-x_2)^2+k_Lx_1^2+k_Rx_2^2.
$$

Si al menos un anclaje es positivo, la expresión es cero solo para $x_1=x_2=0$: el término del resorte exige igualdad y el anclaje exige que el correspondiente desplazamiento sea cero. Si $K_ax=0$, entonces $x^TK_ax=0$ y por lo anterior $x=0$. El rango es 2, la solución estática es única. Esta demostración evita usar determinantes y anticipa el concepto de matriz definida positiva.

Con $k=20$, $k_L=10$, $k_R=0$ N/m y $f=(4,-4)$ N, la suma de las ecuaciones da $10x_1=0$, por lo que $x_1=0$ y $x_2=-0.2$ m. Al variar $k_L$ veremos cómo el desplazamiento absoluto cambia con el anclaje y la carga neta. La energía elástica es $U=\tfrac12x^TK_ax$ (J). Los autovalores y los modos normales dinámicos se desarrollarán en una clase posterior; aquí la física se usa para entender el núcleo, la imagen y la compatibilidad.

## 17. Aplicación a ML: identificabilidad y diseño de características

**Ejemplo resuelto 8.** Un modelo de calibración predice $y=\theta_1x+\theta_2(2x)$ a partir de una magnitud $x$ adimensional. Con $x=(1,2,3)$, la matriz de diseño $X$ tiene columnas $(1,2,3)$ y $(2,4,6)$. Su rango es 1. Si los objetivos son $y=(5,10,15)$, todas las parejas $\theta_1+2\theta_2=5$ son soluciones exactas. El núcleo es el span de $(-2,1)$: moverse en esa dirección no modifica las predicciones. En física esto puede corresponder a dos parámetros que aparecen únicamente mediante una combinación efectiva. Un algoritmo de optimización puede devolver una pareja específica sin que ambas magnitudes hayan sido medidas de manera independiente.

Si añadimos ruido $y=(5.1,9.8,15.2)$, los datos ya no son exactamente proporcionales a $x$. Aun así, las predicciones dependen solo de $q=\theta_1+2\theta_2$. La pérdida es

$$
L(q)=\frac1{3}\sum_{i=1}^3(qx_i-y_i)^2.
$$

Derivando como en la Clase 01, $q^*=(x^Ty)/(x^Tx)=(5.1+19.6+45.6)/14=70.3/14\approx5.02143$. Los minimizadores satisfacen $\theta_1+2\theta_2=q^*$. Ninguna reducción de ruido puede identificar por separado ambos parámetros si el diseño sigue siendo proporcional. La solución de norma mínima satisface $\theta_2=2\theta_1$: al minimizar $\theta_1^2+\theta_2^2$ con $\theta_1=q^*-2\theta_2$, la derivada es $-4(q^*-2\theta_2)+2\theta_2=0$ y resulta $\theta_2=2q^*/5$, $\theta_1=q^*/5$. Este criterio extra selecciona una representación, no una verdad experimental sobre los parámetros.

Una nueva observación con sensibilidad a los parámetros distinta de esa proporción puede recuperar el rango, siempre que el modelo físico realmente permita cambiar la sensibilidad. En el laboratorio se añade la fila $(1,1)$ a $X$ y se comprueba que las columnas ahora son independientes. En un diseño de caída libre, medir en tiempos distintos permite identificar $y_0,v_0,g$. Para tres tiempos distintos, si una combinación de las columnas fuera cero, el polinomio $a+bt+ct^2/2$ tendría tres raíces distintas. Un polinomio no nulo de grado a lo sumo dos no puede tener tres raíces, por el teorema del factor; por tanto $a=b=c=0$ y hay rango 3. Con tiempos repetidos se reduce el rango. Elegir tiempos distintos pero muy próximos puede conservar rango exacto y, sin embargo, amplificar mucho el ruido. Volveremos a ello al estudiar estabilidad.

En redes neuronales, una capa lineal $Y=XW$ también tiene direcciones que no se observan si $X$ es deficiente en rango: si $XV=0$, entonces $X(W+V)=XW$. El problema se analiza columna por columna de $W$. Una capa con activación posterior puede producir salidas idénticas si sus entradas coinciden; no se deduce que todos los parámetros de una red profunda sean identificables. La elección de características, la regularización y los nuevos datos ayudan de maneras distintas. No hay que confundir precisión de predicción con precisión en la estimación física.

## 18. Implementación desde cero: algoritmo de Gauss–Jordan

El objetivo del algoritmo no es competir con LAPACK; es mostrar cómo se construyen pivotes y variables libres. Usaremos números flotantes con tolerancia, y en un ejemplo compararemos con racionales exactos mediante SymPy. La implementación en el [laboratorio](laboratorio.ipynb) recibe una matriz de coeficientes y una columna de términos independientes. Para cada columna de coeficientes busca el máximo absoluto desde la fila activa; si el máximo es menor que la tolerancia, omite la columna. Si no, intercambia filas, divide por el pivote y resta múltiplos de esa fila de todas las otras. Al final devuelve matriz reducida e índices pivote. No intenta pivotar la columna aumentada, porque queremos identificar las variables del sistema. En aritmética exacta las filas de coeficientes nulos con término independiente no nulo revelan contradicciones; el código comprueba además el residuo de la solución particular candidata en las ecuaciones originales.

Para resolver un sistema compatible en RREF, fija las variables libres en cero y lee las variables pivote; así se construye $x_p$. Para cada variable libre $j$ construye un vector nulo con componente $j=1$, otras libres cero y componentes pivote iguales al negativo de la correspondiente columna reducida. Reúne esos vectores en una matriz $N$ y verifica $AN\approx0$. El caso sin variables libres produce una matriz de forma $(n,0)$, no un vector cero que se tome por base. En caso incompatible se puede seguir calculando una base del núcleo de $A$, pero no se devuelve una solución particular.

En la implementación, las entradas deben ser finitas y de forma correcta. La tolerancia para pivotes se adapta a la escala inicial de los coeficientes mediante una normalización global; la detección de compatibilidad utiliza el residuo original con una escala basada en la norma infinita de los datos y del producto matriz-vector. Se trata de una implementación pedagógica para matrices pequeñas y escalas razonables. No es una certificación de rango o consistencia frente a ruido; el cálculo de rango por valores singulares, que estudiaremos después, es más robusto en muchos casos. Para datos de diferentes unidades, primero usa un escalamiento físicamente razonable.

En un sistema cuadrado denso de $n$ incógnitas, eliminar por debajo del pivote $k$ modifica aproximadamente $(n-k)^2$ entradas; el total es proporcional a $\sum_{j=1}^{n-1}j^2=(n-1)n(2n-1)/6$, de orden $O(n^3)$. La sustitución hacia atrás es $O(n^2)$; la matriz densa ocupa $O(n^2)$ memoria. Gauss–Jordan tiene también coste cúbico en el caso cuadrado. Para grandes matrices dispersas de física numérica convienen métodos especializados, factorizaciones o iterativos; no implementaremos esos algoritmos todavía.

## 19. NumPy, SymPy, SciPy y estabilidad numérica

El álgebra exacta distingue claramente entre cero y no cero; un computador aproxima números reales mediante una cantidad finita de bits. El mismo problema puede tener solución matemática única y ser extremadamente sensible a cambios diminutos de los datos. Un residual pequeño no garantiza que el error de la solución sea pequeño.

**Ejemplo resuelto 9.** Sea

$$
A_\varepsilon=\begin{pmatrix}1&1\\1&1+\varepsilon\end{pmatrix},\qquad b=\binom2{2+\varepsilon}.
$$

Para $\varepsilon\ne0$, restar la primera ecuación de la segunda da $\varepsilon x_2=\varepsilon$, por lo que $x=(1,1)$. Perturbemos únicamente la segunda entrada de $b$ en $\delta$. Ahora $\varepsilon x'_2=\varepsilon+\delta$, $x'_2=1+\delta/\varepsilon$ y $x'_1=1-\delta/\varepsilon$. Con $\varepsilon=10^{-8}$ y $\delta=10^{-8}$, cambia el vector solución de $(1,1)$ a $(0,2)$ aunque la perturbación de las mediciones sea pequeña. Si $\varepsilon=0$, las filas son iguales y aparece un núcleo no trivial. El límite de matrices invertibles puede ser singular; no debe confundirse el límite con una matriz de rango completo.

La norma de residuo $\|b-A\hat x\|_2$ mide el incumplimiento de las ecuaciones para una solución calculada. El error hacia adelante mide $\|\hat x-x\|_2$ con respecto a una solución de referencia. En el experimento anterior podemos resolver el problema perturbado con residual casi nulo y error respecto al problema original grande. El número de condición en norma 2 para una matriz invertible es $\kappa_2(A)=\|A\|_2\|A^{-1}\|_2$, medida adimensional que depende del escalamiento de las variables. Su interpretación geométrica mediante valores singulares se reserva a otra clase. Una cota útil (con $b\ne0$ y solo perturbación en $b$) es

$$
\frac{\|\Delta x\|_2}{\|x\|_2}\le\kappa_2(A)\frac{\|\Delta b\|_2}{\|b\|_2}.
$$

Prueba: $A\Delta x=\Delta b$, luego $\|\Delta x\|\le\|A^{-1}\|\|\Delta b\|$. Además $\|b\|=\|Ax\|\le\|A\|\|x\|$ implica $1/\|x\|\le\|A\|/\|b\|$. Multiplica las dos desigualdades. Se usan normas inducidas; no se afirma que la cota se alcance en toda perturbación. El número de condición no es una incertidumbre estadística; es una propiedad de sensibilidad del sistema para una norma y escala elegidas.

| Herramienta | Uso adecuado |
|---|---|
| `np.linalg.solve(A,b)` | Matriz cuadrada no singular; evita calcular inversa |
| `np.linalg.matrix_rank(A)` | Rango numérico estimado mediante tolerancia sobre valores singulares |
| `np.linalg.lstsq(A,b,rcond=None)` | Ajuste de mínimos cuadrados, solución de norma mínima si no es única |
| `scipy.linalg.null_space(A)` | Base ortonormal numérica del núcleo |
| `sympy.Matrix(A).rref()` | Reducción exacta para enteros o racionales |
| `np.linalg.cond(A)` | Estimación de sensibilidad, con el escalamiento elegido |

El rango numérico depende de la tolerancia. NumPy usa por defecto un umbral dependiente del mayor valor singular, dimensiones y precisión de punto flotante. No se trata de una ley física: si la incertidumbre instrumental es mayor que el redondeo, puede ser más razonable analizar direcciones mal observadas a partir del ruido y escalas físicas. La matriz aumentada con magnitudes heterogéneas puede requerir normalización adicional. Para probar una identidad usa `np.allclose` con tolerancias explícitas cuando sea necesario, no igualdad bit a bit. Para demostraciones exactas usa `sympy.Rational(1,3)` en vez de un flotante aproximado.

**Una precisión bibliográfica:** §2.3.4 del ejemplar de Deisenroth explica la resolución de sistemas suponiendo que exista solución. Allí aparece la expresión $(A^TA)^{-1}A^Tb$ para columnas independientes. En esta clase distinguimos explícitamente el caso compatible del caso con ruido: si no existe solución exacta, esa expresión resuelve mínimos cuadrados, no $Ax=b$. No se recomienda formar $A^TA$ ni invertirlo explícitamente para resolver numéricamente el ajuste; usaremos `lstsq`. La teoría completa de proyecciones y mínimos cuadrados se desarrollará posteriormente.

## 20. Laboratorio integrador y metodología científica

Los cinco bloques del [laboratorio ejecutable](laboratorio.ipynb) son: A) eliminación e interpretación geométrica de sistemas; B) subespacios, bases y núcleo con comprobaciones exactas; C) equilibrio de cables y circuito de dos mallas; D) resortes libres y anclados; E) identificabilidad de parámetros y sensibilidad numérica. Los cuadernos usan datos sintéticos y parámetros especificados, no mediciones experimentales reales. Antes de ejecutar cada celda, intenta predecir su forma y resultado. Cambia un dato a la vez para identificar relaciones causales dentro del modelo. Guarda un cuaderno personal aparte de la edición distribuida si deseas conservar tus notas.

Procedimiento para resolver problemas nuevos:

1. Identifica las incógnitas, los coeficientes y el término independiente, con unidades y signos.
2. Determina qué condiciones físicas producen cada ecuación. Declara restricciones extra, como tensión no negativa o centro de masa fijo.
3. Reduce a mano un caso pequeño. Localiza pivotes y variables libres.
4. Decide compatibilidad e identifica una solución particular y base del núcleo si corresponde.
5. Contrasta con un algoritmo numérico y comprueba los residuos en las ecuaciones originales; si hay ruido, cuantifica error y sensibilidad.
6. Interpreta qué combinaciones de incógnitas son observables, y qué información adicional sería necesaria.

En el proyecto integrador elegirás una de dos rutas: calibración de sensores de desplazamiento o sistema de tres masas unidas por dos resortes. Para sensores, diseña una matriz con columnas independientes y otra con dependencia; calcula cómo se propaga una perturbación; modifica la geometría o las sensibilidades para resolver la ambigüedad. Para resortes, deduce la matriz a partir de la energía elástica, verifica simetría, rango, traslación rígida y compatibilidad de fuerzas, y añade una condición que elimine el modo rígido. No basta presentar gráficas: cada gráfica debe responder una pregunta sobre el modelo.

## 21. Formulario, glosario y errores frecuentes

| Concepto | Relación |
|---|---|
| Sistema | $Ax=b$ |
| Combinación de columnas | $Ax=\sum_j x_j a_j$ |
| Subespacio | no vacío y cerrado bajo $au+bv$ |
| Soluciones compatibles | $x_p+\ker A$ |
| Independencia | $Ac=0\implies c=0$ |
| Base | generación + independencia |
| Rango | $r=\dim\operatorname{Col}(A)=\dim\operatorname{Row}(A)$ |
| Nulidad | $n-r$ |
| Compatibilidad | $\operatorname{rank} A=\operatorname{rank}[A\mid b]$ |
| Residuo | $b-A\hat x$ |

| English | Español |
|---|---|
| Linear system | Sistema lineal |
| Row echelon form | Forma escalonada por filas |
| Reduced row echelon form | Forma escalonada reducida |
| Pivot / free variable | Pivote / variable libre |
| Span | Espacio generado |
| Linear independence | Independencia lineal |
| Basis / dimension | Base / dimensión |
| Column space / row space | Espacio columna / espacio fila |
| Kernel / null space | Núcleo / espacio nulo |
| Rank / nullity | Rango / nulidad |
| Affine space | Espacio afín |
| Ill-conditioning | Mal condicionamiento |
| Identifiability | Identificabilidad |

Errores de los que debes cuidarte: contar ecuaciones en lugar de pivotes; confundir matriz con aplicación y vector de coordenadas con objeto físico; aplicar operaciones solo a $A$ sin modificar $b$; dividir por un pivote cero; usar como base de la imagen las columnas de la matriz reducida; confundir dependencia con falta de perpendicularidad; considerar que toda solución no homogénea es subespacio; interpretar la solución de norma mínima como la verdadera combinación de parámetros; creer que más cifras impresas significan más precisión; suponer que un residual pequeño demuestra que la solución es estable.

Una prueba debe usar hipótesis claras y cubrir todos los elementos, no solo algunos ejemplos. Un contraejemplo sí basta para refutar una afirmación universal. En los problemas de subespacios, verificar unos cuantos vectores con Python puede orientar, pero no reemplaza una demostración. Del mismo modo, los gráficos de las rectas en dos dimensiones ilustran la compatibilidad, pero no constituyen un algoritmo para sistemas de cien incógnitas. La combinación de razonamiento abstracto, cálculo manual y comprobación numérica es el objetivo de esta unidad.

## 22. Ejercicios, evaluación y próxima clase

Trabaja primero los diez problemas del [cuaderno de ejercicios](ejercicios.ipynb). No consultes el [cuaderno de soluciones](soluciones.ipynb) hasta que hayas escrito un intento propio, incluidas las demostraciones a mano. La [evaluación](evaluacion.md) vale 20 puntos, con clave razonada en las soluciones. Meta de referencia: 14/20; una nota baja en independencia o rango indica que conviene repasar antes de pasar a transformaciones. Registra la calificación únicamente después de resolverla. Completar los notebooks no equivale automáticamente a aprobar la clase.

En la Clase 06 estudiaremos transformaciones lineales, cambios de base, productos internos, normas, ortogonalidad y proyecciones. Los autovalores, factorizaciones y descomposición en valores singulares requieren sus propias deducciones y podrán ocupar clases adicionales. La Unidad 3 mantiene su alcance matemático; la distribución temporal se ajustará a la profundidad necesaria, sin omitir contenidos para cumplir un número rígido de clases.
