# Clase 41 — Redes residuales (ResNet) y redes neuronales de grafos (GNN)

Módulo III · Unidad 17 · Deep Learning · 12–14 horas sugeridas.

## 0. Ruta de aprendizaje

Esta clase cierra el estudio de las arquitecturas fundamentales de Deep Learning. Después de aprender a representar funciones mediante MLP, calcular gradientes, estabilizar el entrenamiento y procesar imágenes y secuencias, investigaremos dos problemas diferentes pero relacionados. ¿Cómo modificar una representación muchas veces sin perder fácilmente la señal original? ¿Cómo procesar datos cuya estructura no es una cuadrícula ni una secuencia, sino una red de relaciones? Las conexiones residuales responden a la primera pregunta y las redes de grafos a la segunda. Ambas pueden combinarse.

Objetivos: deducir el Jacobiano de un bloque residual y sus límites de estabilidad; construir adyacencias y Laplacianos; demostrar la equivariancia a permutaciones; comprender la convolución de grafos, el sobrealisado y la agregación de mensajes; diseñar una red para fuerzas internas que respete simetrías físicas. Para estudiar, repasa las clases 7–8 (espectro y SVD), 37–39 (gradientes, normalización y CNN). Las lecturas principales son Prince, capítulos 11 y 13. Las deducciones de difusión, fuerzas y los experimentos son extensiones propias.

## 1. Profundidad y degradación de redes

Una red ordinaria compone funciones: $h_{l+1}=f_l(h_l)$. Teóricamente, añadir capas a un modelo suficientemente flexible podría mejorar la representación. En la práctica, conseguir que las capas adicionales implementen la identidad no es trivial. Una red más profunda puede presentar mayor error incluso en entrenamiento; este problema no se explica únicamente por sobreajuste. Los gradientes pueden disminuir, crecer o cambiar de forma irregular entre entradas vecinas. Prince distingue estas dificultades de optimización de la mera capacidad expresiva. ReLU e inicialización He ayudan, pero no son una demostración de convergencia.

Una conexión de salto permite que la representación viaje directamente y que la rama entrenable aprenda una corrección. No debemos confundir una red residual con un ensamble de redes entrenadas por separado: las ramas comparten una representación y sus pesos se ajustan conjuntamente. Tampoco significa que el error sea siempre pequeño al iniciar, porque depende del objetivo, la escala de las ramas y la cabeza de salida.

## 2. Bloque residual: definición y dimensiones

Con vectores columna definimos

$$h_{l+1}=h_l+F_l(h_l;\theta_l).$$

La suma requiere dimensiones compatibles. Si la entrada tiene dimensión $d$ y la salida $d'$, se puede sustituir la identidad por una proyección $P_l$ de tamaño $d'\times d$:

$$h_{l+1}=P_lh_l+F_l(h_l;\theta_l).$$

En una CNN, esa proyección puede ser una convolución $1\times1$, posiblemente con stride. No se trata de concatenar canales: la suma es componente a componente. Una rama residual típica contiene dos convoluciones, normalización y activación. En una variante preactivada las transformaciones no lineales se aplican dentro de la rama antes de la suma; en una posactivada aparece una activación después de sumar. La identidad en el Jacobiano corresponde al caso sin activación posterior, o al preactivado de dimensiones iguales.

**Ejemplo 1.** Si $h=(2,-1)^T$ y $F(h)=(-0.2,0.3)^T$, entonces $h_{nuevo}=(1.8,-0.7)^T$. La rama aprende un desplazamiento, no debe construir de nuevo los dos valores. Con $F=0$ obtenemos exactamente la identidad. Una rama inicializada cerca de cero permite comenzar cerca de una transformación conocida, aunque un exceso de parámetros nulos puede bloquear algunos gradientes.

**Ejemplo 2.** Una entrada de 32 canales y salida de 64 requiere una proyección de 32 a 64 canales. Un kernel $1\times1$ con sesgo tiene $32\cdot64+64=2112$ parámetros. Si la rama usa stride 2, la ruta de salto debe producir la misma resolución. Verificar ambos tamaños antes de sumar evita errores comunes en PyTorch.

## 3. Backpropagation residual

Sea $g_{l+1}=\nabla_{h_{l+1}}J$. Tomamos el diferencial $dh_{l+1}=(I+J_{F_l})dh_l$. Sustituyendo en $dJ=g_{l+1}^Tdh_{l+1}$ y reconociendo el coeficiente de $dh_l$ resulta

$$g_l=(I+J_{F_l})^Tg_{l+1}=g_{l+1}+J_{F_l}^Tg_{l+1}.$$

Hay dos aportes y ambos deben acumularse. El gradiente de los parámetros de la rama se obtiene con $\nabla_{\theta_l}J=J_{\theta_l}F_l^Tg_{l+1}$, donde el Jacobiano se toma respecto a los parámetros. La ruta identidad no tiene parámetros entrenables. Una proyección modifica el término directo por $P_l^Tg_{l+1}$; si es entrenable también recibe gradiente.

**Ejemplo 3.** Para $y=x+\tanh(Wx)$ y $J=\frac12\|y-t\|^2$, tenemos $u=y-t$ y

$$\nabla_x J=u+W^T[(1-\tanh^2(Wx))\odot u].$$

En el laboratorio A se calculan estas expresiones para cinco variables y se comparan con diferencias finitas centrales de paso $10^{-5}$. El error relativo obtenido fue $1.3062\times10^{-11}$, evidencia de consistencia para el caso probado. Si se olvida sumar $u$, la comprobación falla. El error relativo se define por la norma de la diferencia dividida por la suma de normas; cuando ambas son casi cero conviene usar tolerancia absoluta.

![Gradientes en recurrencias escalares](figuras/01-gradientes.png)

## 4. Estabilidad y rutas alternativas

Para $L$ bloques, el Jacobiano total es el producto ordenado $J=(I+J_{F_{L-1}})\cdots(I+J_{F_0})$. Al expandir formalmente aparecen rutas que saltan algunas ramas, incluida la identidad. Las matrices no conmutan en general: no podemos reordenar factores. Tampoco la presencia de una identidad evita cancelaciones.

Por la desigualdad triangular, $\|(I+J_F)v\|\leq(1+\|J_F\|_2)\|v\|$. La desigualdad triangular inversa da $\|(I+J_F)v\|\geq(1-\|J_F\|_2)\|v\|$. Si cada $\|J_{F_l}\|_2\leq\epsilon_l<1$, se obtiene

$$\prod_l(1-\epsilon_l)\|v\|\leq\|Jv\|\leq\prod_l(1+\epsilon_l)\|v\|.$$

Esto no certifica que los productos estén cerca de uno para profundidades enormes. Si las escalas disminuyen proporcionalmente a $1/L$, las cotas pueden permanecer finitas bajo condiciones apropiadas. En cambio, una rama grande puede provocar explosión. Para $F(x)=-x$, el bloque residual completo es cero y su derivada también. En una red posactivada una ReLU posterior puede anular la ruta directa.

**Ejemplo 4.** En una cadena escalar residual $h_{l+1}=(1+a)h_l$, la derivada total es $(1+a)^L$. Con $a=-0.2$ y 50 bloques resulta $0.8^{50}\approx1.43\times10^{-5}$; con $a=0.2$ obtenemos $1.2^{50}\approx9100.44$. Ningún argumento basado solamente en el nombre ResNet excluye esos resultados. El segundo experimento de A utiliza matrices aleatorias iguales entre configuraciones y mide la raíz del promedio de valores singulares al cuadrado, no el gradiente de una tarea entrenada.

![Productos de Jacobianos](figuras/02-jacobianos.png)

## 5. ResNet, bloques y dinámica continua

En una ResNet convolucional habitual se encadenan grupos de bloques, aumentando los canales al reducir la resolución espacial. Una cabeza de pooling global y una capa lineal producen las predicciones. Un bloque básico utiliza dos convoluciones espaciales; un cuello de botella puede usar una convolución $1\times1$ para reducir canales, una $3\times3$ para mezclar vecinos y otra $1\times1$ para expandir. El nombre cuello de botella hace referencia a esa dimensión interna y no implica pérdida irreversible en toda la red, pues existe el salto. Las variantes concretas difieren en el orden de operaciones y proyecciones.

La fórmula $h_{l+1}=h_l+\Delta t f(h_l)$ recuerda a Euler explícito aplicado a $\dot h=f(h)$. Esta conexión es útil para entender modelos dinámicos y Neural ODE, que estudiaremos más adelante. Sin embargo, una ResNet con ramas distintas en cada capa no es automáticamente una integración precisa de una ecuación diferencial física. Las ramas pueden tener parámetros dependientes de profundidad y no existe necesariamente un tiempo medido en segundos.

**Ejemplo 5.** Para $\dot h=-kh$, Euler produce $h_{l+1}=(1-k\Delta t)h_l$. La estabilidad asintótica escalar requiere $|1-k\Delta t|<1$, es decir, $0<k\Delta t<2$ si $k>0$. Con $k=2$ y paso 0.1, el factor es 0.8; con paso 1.1 el factor es −1.2, alternante e inestable. Una suma residual no sustituye el análisis de estabilidad del integrador.

## 6. Datos en grafos: estructura y tareas

Un grafo $G=(V,E)$ tiene un conjunto de nodos y aristas. Las aristas pueden ser dirigidas, no dirigidas, ponderadas o poseer características vectoriales. Un nodo puede representar una partícula, un sensor, una molécula o una celda de una malla. Su numeración es convencional: cambiar el orden de los nodos no cambia el sistema físico. Una matriz de características $X\in\mathbb R^{N\times d}$ contiene una fila por nodo. Para las aristas se pueden guardar distancias, constantes elásticas, conductancias o tipos de enlace. El grafo no es necesariamente fijo: en un sistema de partículas la lista de vecinos puede variar con el tiempo.

Las tareas de nodo predicen una magnitud para cada nodo, las de arista estiman propiedades de relaciones y las de grafo producen un valor global. En regresión de fuerzas se necesita una salida vectorial por partícula. En predicción de energía total se necesita una salida escalar invariante ante el orden y, para interacciones extensivas, apropiada al número de partículas. Una clasificación de una molécula puede usar una representación global. No es correcto mezclar sin criterio estos objetivos.

## 7. Adyacencia y representación dispersa

Para un grafo no dirigido y sin lazos, $A_{ij}=A_{ji}\geq0$ representa la intensidad de conexión entre nodos $i,j$, con $A_{ii}=0$. Definimos $d_i=\sum_j A_{ij}$ y $D=\mathrm{diag}(d_i)$. El grado ponderado no necesariamente es un conteo entero. Un grafo dirigido requiere fijar si la fila representa origen o destino. Aquí, en la agregación, $A_{ij}$ pondera el mensaje que llega al nodo $i$ desde $j$.

**Ejemplo 6.** Para la cadena 1–2–3, con pesos unitarios,

$$A=\begin{pmatrix}0&1&0\\1&0&1\\0&1&0\end{pmatrix},\quad D=\mathrm{diag}(1,2,1).$$

Si $x=(2,0,1)^T$, entonces $Ax=(0,3,0)^T$. El nodo central suma los valores de sus dos vecinos. Si dividimos por el grado, la representación central vale 1.5. La primera operación conserva información sobre el número de vecinos; la segunda evita que el tamaño de la suma dependa trivialmente del grado. En grafos dispersos, guardar las aristas evita una matriz densa de $N^2$ entradas. Para un grafo no dirigido podemos guardar ambas orientaciones para realizar sumas entrantes.

## 8. Laplaciano: energía y espectro

El Laplaciano combinatorio se define como $L=D-A$. Por simetría,

$$x^TLx=\sum_i d_ix_i^2-\sum_{ij}A_{ij}x_ix_j=\frac12\sum_{ij}A_{ij}(x_i-x_j)^2.$$

Por tanto, $L$ es positivo semidefinido si los pesos son no negativos. Además, $L\mathbf1=0$. En un grafo conectado, $x^TLx=0$ implica $x_i=x_j$ en todas las aristas y, por conectividad, $x$ constante. En un grafo con varias componentes, la dimensión del núcleo es igual al número de componentes conexas. Los autovectores asociados a autovalores bajos representan señales que cambian suavemente en el grafo, en el sentido de esta energía. No son ondas sinusoidales ordinarias salvo en geometrías particulares.

**Ejemplo 7.** En la cadena de tres nodos del ejemplo anterior, $x=(2,0,1)^T$ tiene energía $4+1=5$. El Laplaciano es

$$L=\begin{pmatrix}1&-1&0\\-1&2&-1\\0&-1&1\end{pmatrix}.$$

Sus autovalores son 0, 1 y 3. Se comprueba que $L(1,0,-1)^T=(1,0,-1)^T$. El modo de mayor frecuencia de grafo es proporcional a $(1,-2,1)^T$. Una perturbación uniforme no produce diferencias a través de las aristas.

## 9. Difusión en grafos

La ecuación $\dot x=-\kappa Lx$ modela una difusión lineal en una red con capacidades iguales. Si $\kappa>0$, su solución es $x(t)=Qe^{-\kappa t\Lambda}Q^Tx(0)$ mediante diagonalización espectral. La suma se conserva porque $\mathbf1^TL=0$. La energía $E=x^TLx/2$ disminuye: $\dot E=x^TL\dot x=-\kappa\|Lx\|^2\leq0$. En una red conectada el límite es la media inicial uniforme. Con capacidades distintas se necesitaría una matriz de masa y se conservaría la suma ponderada adecuada; no debemos interpretar cualquier difusión de grafos como un proceso térmico real.

**Ejemplo 8.** Euler explícito da $x^{t+1}=(I-\eta L)x^t$, con $\eta=\kappa\Delta t$. Si $0<\eta<2/\lambda_{max}$, todos los modos no nulos tienen módulo menor que uno. Una condición más fuerte, $\eta\leq1/d_{max}$, mantiene no negativas las entradas de $I-\eta L$, de modo que cada actualización es una combinación convexa. Son condiciones diferentes: estabilidad espectral no implica preservación de positividad. En B utilizamos $\eta=0.9/\lambda_{max}$ para ocho nodos. La suma inicial 2 se conserva hasta redondeo y la energía al paso 40 es $2.3054\times10^{-5}$ según la convención sin factor medio del código.

![Difusión y energía en una red](figuras/03-difusion.png)

## 10. Agregación de mensajes

Una capa de message passing define mensajes $m_{ij}=\phi(h_i,h_j,e_{ij})$ y una agregación $m_i=\mathrm{AGG}_{j\in N(i)}m_{ij}$. La actualización es $h_i'=\psi(h_i,m_i)$. Las funciones $\phi$ y $\psi$ comparten parámetros entre nodos y aristas; AGG debe ser independiente del orden de los vecinos. Suma, media y máximo son ejemplos. La suma distingue algunas multiplicidades que la media no distingue. El máximo ignora la multiplicidad y puede ser sensible a una medición extrema. No todas las agregaciones son inyectivas, por lo que algunos grafos distintos resultan indistinguibles para una arquitectura particular.

**Ejemplo 9.** Los conjuntos de mensajes escalares $\{1,3\}$ y $\{1,1,3,3\}$ tienen media 2 y máximo 3, pero sumas 4 y 8. Si el objetivo es contar interacciones, la suma es más adecuada; si queremos intensidad promedio por enlace, puede preferirse la media. Para una energía extensiva la suma global de contribuciones locales puede ser una hipótesis física razonable. Para temperatura media no lo sería sin dividir por el tamaño o ponderar por capacidades.

## 11. GCN: convolución normalizada

Una variante clásica introduce autoenlaces $\widetilde A=A+I$, grados $\widetilde D_{ii}=\sum_j\widetilde A_{ij}$ y matriz simétrica

$$B=\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}.$$

La capa con características por filas se escribe $H'=\sigma(BHW+\mathbf1b^T)$. Si $H$ es $N\times d_{in}$ y $W$ es $d_{in}\times d_{out}$, el resultado es $N\times d_{out}$. El número de pesos no depende de $N$. Esta normalización es una elección de arquitectura y no equivale a dividir simplemente cada fila por su grado. El autoenlace asegura un grado positivo para nodos aislados y permite que sus características participen. Con sesgo y activación, la salida de un nodo aislado es una transformación de sus propias características. El Laplaciano simétrico normalizado de la adyacencia ampliada es $I-B$.

**Ejemplo 10.** En la cadena de tres nodos, los grados ampliados son 2, 3, 2. Los pesos entre nodos 1 y 2 y entre 2 y 3 son $1/\sqrt6$, los autoenlaces son $1/2,1/3,1/2$. Para $x=(2,0,1)^T$ y $W=1$, la salida antes de activar es $(1,3/\sqrt6,1/2)^T$. No es una media aritmética por fila. Comprueba que $B\sqrt{\widetilde d}=\sqrt{\widetilde d}$.

![Adyacencia y representación de una GCN](figuras/04-gcn.png)

## 12. Demostración de equivariancia e invariancia

Una permutación de nodos se representa por una matriz ortogonal $P$, de modo que $X'=PX$, $A'=PAP^T$ y $D'=PDP^T$. Como $PIP^T=I$, la normalización satisface $B'=PBP^T$. Para una activación aplicada elemento a elemento,

$$\sigma(B'X'W+\mathbf1b^T)=\sigma(PBXW+P\mathbf1b^T)=P\sigma(BXW+\mathbf1b^T).$$

Esto demuestra equivariancia de la capa: cambiar el orden cambia de igual modo la salida por nodo. Por inducción, una composición de capas equivariantes también lo es. Un readout por suma o promedio satisface $\mathbf1^TPH=\mathbf1^TH$, por tanto es invariante. La permutación debe aplicarse simultáneamente a características, adyacencia, etiquetas y atributos de aristas. La invariancia global no implica que las salidas individuales permanezcan en la misma fila.

**Ejemplo 11.** Intercambia nodos 1 y 3 en la cadena anterior; la salida pasa de $(1,3/\sqrt6,0.5)$ a $(0.5,3/\sqrt6,1)$. La suma permanece igual. En C se verifica numéricamente el caso aleatorio de ocho nodos, tres entradas y cuatro canales: discrepancia máxima $1.11\times10^{-16}$. No basta con una prueba numérica para demostrar la propiedad universal; la igualdad algebraica proporciona esa demostración para la capa especificada.

## 13. Profundidad, sobrealisado y sobrecompresión

Tras $l$ capas locales, un nodo puede recibir información de nodos situados a distancia de hasta $l$ saltos. Con una GCN lineal simplificada sin pesos entrenables ni sesgos, $H_l=B^lH_0$. Supongamos un grafo no dirigido conectado con autoenlaces positivos. La matriz $B$ es similar a la matriz estocástica $\widetilde D^{-1}\widetilde A$, y por conectividad y aperiodicidad tiene autovalor 1 simple y todos los demás de módulo menor que uno. El autovector unitario correspondiente es $q=\sqrt{\widetilde d}/\|\sqrt{\widetilde d}\|$.

Al diagonalizar $B$, resulta $B^l\to qq^T$. Así, las representaciones convergen a una matriz de rango a lo sumo uno en el eje de nodos, con filas proporcionales a $\sqrt{\widetilde d_i}$. No tienen por qué ser literalmente iguales si los grados son distintos. Este es un modelo matemático de sobrealisado. No demuestra que todas las GNN no lineales sufran exactamente el mismo límite. La sobrecompresión (oversquashing) es otro problema: demasiada información de regiones alejadas debe comprimirse en un vector de tamaño fijo, especialmente a través de cuellos de botella topológicos.

**Ejemplo 12.** Si el segundo mayor módulo espectral es 0.8, una componente ortogonal a $q$ se reduce como máximo por $0.8^{20}\approx0.01153$ después de 20 capas. Una inyección inicial $H_{l+1}=(1-\alpha)BH_l+\alpha H_0$ con $0<\alpha<1$ tiene punto fijo $\alpha[I-(1-\alpha)B]^{-1}H_0$. La inversa existe porque el radio espectral de $(1-\alpha)B$ es menor que uno. En D, tras 60 capas la distancia a $qq^TH_0$ fue $5.13\times10^{-6}$ en difusión pura y 1.5968 con inyección inicial 0.2. Retener diferencias no garantiza que sean predictivamente útiles: debe evaluarse en una tarea.

![Sobrealisado e inyección de información inicial](figuras/05-sobrealisado.png)

## 14. Redes residuales sobre grafos y costo

Podemos construir $H_{l+1}=H_l+F_l(B,H_l)$ si coinciden los canales, preservando equivariancia a permutaciones cuando $F_l$ la respeta. Una proyección compartida por nodos también es equivariante. Una conexión de salto puede preservar información local, pero una pila de bloques residuales mal escalados todavía puede explotar. La inyección de $H_0$ en cada paso del ejemplo anterior no es exactamente el mismo operador que un salto identidad de una capa.

Con matrices densas, almacenar $A$ cuesta $O(N^2)$ y multiplicar $BH$ cuesta $O(N^2d)$. Para $E$ aristas no dirigidas, una implementación por lista de aristas y autoenlaces cuesta aproximadamente $O((N+E)d)$ para la agregación, más $O(Nd_{in}d_{out})$ para la transformación de canales. Una función de mensaje con MLP por arista añade costo por arista y memoria para autograd. En grafos muy grandes se puede muestrear vecinos o subgrafos, pero eso modifica la estimación de la agregación y puede introducir sesgo. En PyTorch, `index_add_` permite acumular mensajes por índices destino. Las bibliotecas especializadas no son necesarias para entender el mecanismo.

**Ejemplo 13.** Para 10000 nodos y 32 características, una adyacencia densa float32 consume 400 MB decimales, sin contar los gradientes. Con grado medio 8 hay aproximadamente 40000 aristas no dirigidas; almacenar ambos sentidos y los autoenlaces da 90000 índices de origen y destino. Dos enteros int64 por entrada ocupan 1.44 MB, más pesos y otras estructuras. La complejidad de una red de partículas con todos los pares sigue siendo cuadrática; una lista de vecinos por radio reduce aristas cuando la densidad y el radio lo permiten.

## 15. Física de partículas: fuerzas y energía

Sea $r_i\in\mathbb R^d$ la posición de la partícula $i$. Para resortes ideales sin longitud de reposo, con $k_{ij}=k_{ji}\geq0$, el potencial es $U=\frac12\sum_{i<j}k_{ij}\|r_i-r_j\|^2$. Diferenciando respecto a $r_i$ obtenemos

$$F_i=-\nabla_{r_i}U=\sum_jk_{ij}(r_j-r_i)=-[L_KR]_i.$$

El mensaje de una arista es un vector y su intercambio de sentido invierte el signo. Por parejas $F_{ij}=-F_{ji}$, luego $\sum_iF_i=0$ en ausencia de fuerzas externas. Además, para fuerzas centrales se anula el torque interno total. Estas afirmaciones no certifican conservación numérica de energía durante una integración temporal: esa propiedad depende también del integrador y de la naturaleza conservativa de las fuerzas. La suma neta cero implica conservación del momento lineal en el sistema continuo aislado, con masas constantes.

**Ejemplo 14.** Dos partículas están a $r_1=(0,0)$ y $r_2=(2,0)$ m, con $k=3$ N/m. La fuerza sobre la primera vale $(6,0)$ N y sobre la segunda $(-6,0)$ N. La energía potencial es 6 J. En E se verifica el caso de ocho partículas con constantes aleatorias simétricas, mediante diferencias finitas del potencial: error máximo $3.24\times10^{-10}$ y fuerza neta de orden $10^{-15}$. La gráfica muestra vectores de fuerza a escala reducida para evitar superposición.

![Fuerzas de partículas y transformación rígida](figuras/06-fuerzas.png)

## 16. Mensajes geométricos y simetrías físicas

La equivariancia a permutaciones no garantiza equivariancia a rotaciones. Si una MLP toma coordenadas cartesianas absolutas, puede aprender una dirección privilegiada artificial. Una alternativa para fuerzas centrales consiste en usar un escalar aprendido de la distancia al cuadrado:

$$F_i=\sum_j\phi_\theta(\|r_j-r_i\|^2,e_{ij})(r_j-r_i).$$

Si los atributos de arista son simétricos e invariantes y la misma función se aplica a ambos sentidos, la fuerza es antisimétrica. Bajo una transformación rígida $r_i'=Qr_i+a$ con $Q^TQ=I$, las diferencias se transforman mediante $Q$, pero las distancias no cambian; por tanto $F_i'=QF_i$. Esto vale para rotaciones y reflexiones. Una traslación por sí sola no cambia la fuerza. Las posiciones relativas tienen unidades de longitud y el coeficiente debe tener unidades de fuerza por longitud. Estandarizar entradas requiere conservar esa interpretación al convertir las salidas a unidades físicas.

**Ejemplo 15.** Para $\phi(s)=0.4+0.2s$ y una separación de 2 unidades de longitud, el coeficiente vale 1.2 y la magnitud de la fuerza 2.4 unidades de fuerza. El potencial por par compatible es $U(s)=0.2s+0.05s^2$ salvo constante, pues $F_i=2U'(s)(r_j-r_i)$. Si el coeficiente depende de entornos adicionales no basta esa integral unidimensional para certificar que todas las fuerzas provienen de un único potencial. Una arquitectura que predice energía escalar y deriva las fuerzas con autograd es una alternativa.

## 17. Implementación, generalización y resultados

En tareas transductivas se conocen todos los nodos y conexiones de un grafo, pero se ocultan algunas etiquetas durante el entrenamiento. Esto no equivale a evaluar grafos nuevos. Una tarea inductiva reserva grafos o nodos realmente no vistos, de acuerdo con la finalidad científica. En un conjunto de trayectorias de partículas, separar al azar frames adyacentes permite memorizar configuraciones casi idénticas. Se deben reservar simulaciones completas, geometrías o condiciones iniciales. La construcción de vecinos y normalización debe respetar esa separación y la causalidad si se predice evolución temporal. En una red de sensores no conviene construir aristas a partir de etiquetas de prueba o correlaciones que usan mediciones futuras.

**Ejemplo 16.** En F se entrenan dos redes densas de 12 bloques y 240 parámetros sobre $y=x+0.15\sin(2x)$, usando 500 ejemplos de entrenamiento, 150 de validación y 150 de prueba. El checkpoint se selecciona por validación. La residual obtiene RMSE 0.05508 y la red sin salto 0.98779. Ambas ramas tienen escala 0.2 y tanh. Atención: la salida de la red sin salto queda acotada a $[-0.2,0.2]$, por lo que el diseño favorece deliberadamente la residual y no constituye una comparación general de capacidad u optimización de ResNet. Para aislar optimización habría que equiparar la capacidad de salida, inicialización efectiva y presupuesto y repetir semillas.

![Entrenamiento de redes residuales y sin salto](figuras/07-resnet.png)

En el segundo experimento de F se generan 420 configuraciones independientes de seis partículas, con 280 de entrenamiento, 70 de validación y 70 de prueba. La ley central no lineal es la del ejemplo 15. Una MLP escalar de ancho 16 se comparte entre todos los pares y produce fuerzas al multiplicar por la diferencia de posiciones. El RMSE reservado por componente es 0.11395 frente a 3.84194 para la referencia nula. La fuerza neta máxima residual es $1.43\times10^{-6}$ y el error máximo tras una rotación de 90 grados y traslación es $2.86\times10^{-6}$ en float32. Los resultados no son evidencia experimental sobre un material real y no evalúan extrapolación a diferentes tamaños o densidades de partículas.

![Aprendizaje de mensajes centrales](figuras/08-mensajes.png)

## 18. Laboratorios y proyecto integrador

Abre [el laboratorio](laboratorio.ipynb) y ejecuta las celdas en orden. A: gradientes residuales y productos matriciales. B: Laplaciano y difusión. C: equivariancia de GCN. D: sobrealisado. E: fuerzas y energía. F: entrenamiento con PyTorch CPU (opcional). Las primeras cinco prácticas requieren solo el entorno habitual de NumPy y Matplotlib. Las figuras proceden de los outputs ejecutados. Si no tienes PyTorch, sigue la instalación opcional de Clase 38; no se requiere PyTorch Geometric. Mantén las semillas al reproducir y después cámbialas para estudiar sensibilidad.

El proyecto consiste en diseñar una GNN para fuerzas de una red elástica. Genera al menos 60 configuraciones independientes y guarda la semilla y parámetros del generador. Separa antes de ajustar el modelo. Compara con un predictor nulo y con el modelo lineal de resortes ajustado a datos de entrenamiento. Reporta RMSE por componente y por configuración, errores de fuerza neta, equivariancia a permutaciones y rotaciones, y resultados al cambiar moderadamente el rango de separaciones. No ajustes hiperparámetros con la prueba reservada. Distingue el error de la aproximación neuronal del error de discretización temporal si decides integrar el sistema. Presenta una tabla de unidades y una discusión de limitaciones. Resuelve los [ejercicios](ejercicios.ipynb) antes de consultar las [soluciones](soluciones.ipynb).

## 19. Formulario y errores frecuentes

Resumen matemático: bloque residual $h'=h+F(h)$; adjunto $(I+J_F)^Tg$; Laplaciano $L=D-A$; energía $x^TLx=\sum_{i<j}A_{ij}(x_i-x_j)^2$; difusión $x'=x-\eta Lx$; GCN $H'=\sigma(BHW+b)$; normalización $B=\widetilde D^{-1/2}(A+I)\widetilde D^{-1/2}$; equivariancia $f(PAP^T,PX)=Pf(A,X)$; readout invariante $\sum_i h_i$; mensaje geométrico $m_{ij}=\phi(\|r_j-r_i\|^2)(r_j-r_i)$.

Errores frecuentes: sumar tensores de distinta dimensión; olvidar el término directo del gradiente; asumir que el salto evita toda explosión; confundir normalización simétrica con media de vecinos; interpretar la GCN como difusión física sin revisar pesos y capacidades; afirmar que el sobrealisado da filas idénticas en todo grafo; confundir invariancia y equivariancia; usar coordenadas absolutas y exigir simetrías no incorporadas; contar dos veces las aristas al calcular energía; tratar ventanas de una misma trayectoria como muestras independientes; atribuir conservación de energía a la antisimetría por sí sola. Comprueba las propiedades con cálculos analíticos y pruebas numéricas, no solo con una curva de pérdida.

## 20. Cierre del Módulo III

Ahora puedes construir y analizar MLP, CNN, RNN, redes residuales y GNN, identificar sus hipótesis y diseñar evaluaciones reproducibles. La elección de arquitectura depende de la geometría y de las simetrías del problema: los datos tabulares no siempre justifican una CNN, los datos de grafos requieren considerar relaciones y los sistemas dinámicos necesitan causalidad. Una mayor capacidad no garantiza inferencia física válida. Antes de avanzar, explica por qué la suma de mensajes es invariante al orden de vecinos y por qué una salida vectorial puede ser equivariante a rotaciones. Demuestra nuevamente la forma cuadrática del Laplaciano y el backward residual sin mirar las fórmulas. Realiza la [evaluación](evaluacion.md) y consulta las [referencias](referencias.md). El Módulo IV comenzará con atención y Transformers: allí reutilizaremos la idea de agregar información entre elementos, pero con pesos de interacción dependientes del contenido.
