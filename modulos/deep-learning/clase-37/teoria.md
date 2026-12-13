# Clase 37 — Entrenamiento de redes neuronales y backpropagation

**Módulo III · Unidad 13 · Nivel universitario · 12–14 horas sugeridas**

## 0. Ruta de aprendizaje

La clase anterior mostró que una red multicapa puede representar funciones no lineales. Ahora se plantea la pregunta complementaria: ¿cómo encontrar los pesos y sesgos que representan una relación desconocida a partir de mediciones? La respuesta combina tres objetos diferentes: una arquitectura que define una familia de funciones, una pérdida que cuantifica el desacuerdo con las observaciones y un algoritmo de optimización que modifica los parámetros. Backpropagation no es por sí mismo el optimizador: es el procedimiento eficiente de cálculo de sus gradientes.

Prerrequisitos: regla de la cadena y diferenciación automática (clases 9–10), descenso de gradiente y métodos adaptativos (11–12), verosimilitud (17), entropía cruzada (20), logística (23), evaluación (35) y MLP (36). Estudia primero las deducciones; reproduce después los cálculos numéricos y ejecuta el laboratorio por celdas. Reserva los ejercicios para una segunda sesión. El objetivo no es memorizar una llamada a una biblioteca, sino poder verificar qué calcula y qué cantidad está minimizando.

Usaremos filas para representar observaciones; algunos textos usan vectores columna. Las transpuestas cambian según esa convención, no la matemática. En esta clase las redes se implementan en NumPy y las simulaciones no necesitan GPU. Fuentes principales: Prince, capítulos 6–7, y Zhang et al., sección 5.3; las aplicaciones y comprobaciones son desarrollos propios.

## 1. Del modelo al problema de optimización

Sea $D=\{(x_i,y_i)\}_{i=1}^n$ una colección de mediciones y $f_\theta$ una red con parámetros $\theta$. Si las observaciones independientes proceden de una distribución condicional con parámetro de localización $f_\theta(x_i)$, una elección natural de pérdida es la log-verosimilitud negativa. La independencia se refiere a unidades del diseño, no necesariamente a ventanas consecutivas del mismo registro. La función objetivo empírica regularizada será

$$J(\theta)=\frac1n\sum_{i=1}^n \ell(y_i,f_\theta(x_i))+\frac\lambda2\sum_l\|W_l\|_F^2.$$

Los sesgos quedan excluidos de la penalización en nuestra implementación. Esta es una decisión de modelado; otras convenciones son posibles. El factor $1/n$ hace comparable el gradiente promedio entre tamaños de lote. Cambiar a la suma sin ajustar la tasa de aprendizaje y la regularización cambia el procedimiento numérico.

**Ejemplo 1.** Para residuos $(-2,1,3)$, el MSE es $14/3$, y la pérdida media de medio cuadrado es $7/3$. Su gradiente respecto a las tres salidas es $(-2,1,3)/3$ si definimos residuo como predicción menos verdad. Si el residual se define al revés, cambia el signo. La constante $1/2$ simplifica las derivadas, pero no altera el minimizador no regularizado.

Es indispensable distinguir los parámetros aprendidos de los hiperparámetros elegidos: anchura, número de capas, tasa de aprendizaje, tamaño de lote, número de épocas y regularización. No deben decidirse observando repetidamente la prueba final. Una pérdida pequeña tampoco garantiza que la estimación del estado físico sea válida fuera de la distribución de entrenamiento.

## 2. Regla de la cadena escalar y acumulación de adjuntos

Para $z=g(u)$ y $J=f(z)$, la regla de la cadena da $\partial J/\partial u=(\partial J/\partial z)g'(u)$. Una red es un grafo de operaciones, no necesariamente una cadena simple. Si un valor alimenta múltiples operaciones, todas sus contribuciones se suman. Denotamos $\bar u=\partial J/\partial u$ (adjunto, sensibilidad de la salida escalar).

**Ejemplo 2.** Sean $u=wx$, $z=u+b$ y $J=z^2+u$. Con $w=1.5$, $x=2$, $b=-1$ tenemos $u=3$, $z=2$, $J=7$. Desde la salida, $\bar J=1$, $\bar z=2z=4$. El nodo $u$ recibe una contribución a través de $z$ y una directa: $\bar u=4+1=5$. Finalmente $\bar w=5x=10$, $\bar x=5w=7.5$ y $\bar b=4$. Si sobrescribes el adjunto de $u$ en lugar de acumularlo, el resultado será incorrecto.

![Grafo escalar con dos caminos desde u](figuras/01-grafo.png)

La derivada es local: una perturbación pequeña de $w$ cambia $J$ aproximadamente en $10\Delta w$. No predice exactamente una perturbación grande, porque la función es cuadrática. La suma de caminos es también fundamental en redes con conexiones residuales y parámetros compartidos.

## 3. Diferenciación automática y productos vector-Jacobiano

Para una transformación vectorial $z=g(u)$, el Jacobiano $Dg$ tiene entradas $\partial z_i/\partial u_j$. En convención de columnas, el gradiente de una función escalar satisface $\nabla_u J=(Dg)^T\nabla_z J$. En vez de construir todos los elementos del Jacobiano, el modo reverso calcula su acción transpuesta sobre el adjunto recibido. El costo de almacenar Jacobianos completos sería prohibitivo para tensores grandes.

El modo directo propaga tangentes $\dot z=Dg\dot u$; el modo reverso propaga cotangentes. Un producto Jacobiano-vector responde cómo cambia toda la salida en una dirección de entrada. Un producto vector-Jacobiano responde cómo una combinación escalar de salidas depende de cada entrada. En aprendizaje supervisado normalmente tenemos millones de parámetros y una salida escalar (la pérdida), por lo que el modo reverso es adecuado. El grafo se recorre en orden topológico en el forward y en orden inverso en el backward. Guardar activaciones cuesta memoria; recomputarlas permite ahorrar memoria a cambio de tiempo.

**Ejemplo 3.** Sea $g(u,v)=(u^2+v,uv)$, evaluada en $(2,3)$. El Jacobiano es $\begin{pmatrix}4&1\\3&2\end{pmatrix}$. Si el adjunto de salida es $(1,-2)^T$, entonces el de entrada es $(-2,-3)^T$. En un motor automático se consigue sin materializar el Jacobiano completo: las multiplicaciones y sumas conocen su regla local. La diferenciación automática no es diferenciación simbólica ni diferencias finitas: aplica la regla de la cadena a operaciones numéricas concretas.

## 4. Propagación hacia adelante con matrices

Usaremos una matriz $A_0=X\in\mathbb R^{B\times d_0}$ para un lote de $B$ observaciones. Cada capa tiene $W_l\in\mathbb R^{d_{l-1}\times d_l}$ y $b_l\in\mathbb R^{d_l}$. Definimos

$$Z_l=A_{l-1}W_l+\mathbf 1_B b_l^T,\qquad A_l=\phi_l(Z_l).$$

La activación se aplica elemento a elemento en las capas ocultas. Para regresión o clasificación con pérdidas fusionadas, la última capa entrega directamente las preactivaciones (logits cuando corresponde). El forward almacena tanto entradas como salidas intermedias suficientes para calcular las derivadas. En NumPy, la suma de $b_l$ se difunde sobre todas las filas; en el backward su gradiente deberá sumar esas mismas filas.

**Ejemplo 4.** Arquitectura $3\to4\to2\to1$: los pesos tienen formas $(3,4)$, $(4,2)$ y $(2,1)$; los sesgos tienen longitudes 4, 2 y 1. Son $12+8+2+4+2+1=29$ parámetros. Si $B=7$, las activaciones tienen formas $(7,3)$, $(7,4)$, $(7,2)$ y $(7,1)$. El gradiente de cada peso debe tener exactamente la forma de ese peso, independientemente de $B$.

No confundir dimensiones del lote, características y clases. Un vector de etiquetas de forma $(B,)$ restado a una predicción de forma $(B,1)$ puede producir por broadcasting una matriz $(B,B)$ sin lanzar excepción. Por ello las etiquetas binarias y continuas escalares se guardan como columnas.

## 5. Pérdidas de regresión y máxima verosimilitud

Supongamos $Y_i=f_\theta(x_i)+\varepsilon_i$, con ruido gaussiano centrado de varianza constante conocida $\sigma^2$. Descartando términos independientes de $\theta$, minimizar la log-verosimilitud negativa equivale a minimizar la suma de cuadrados dividida por $2\sigma^2$. Usaremos media de medio cuadrado con varianza implícita unitaria. Para $d_L$ salidas continuas,

$$J_{\rm reg}=\frac1{2B}\|Z_L-Y\|_F^2,\qquad \Delta_L=\frac{Z_L-Y}{B}.$$

Se promedia por observación, no por todos los elementos. Para varias salidas de unidades distintas, se recomienda ponderar por las incertidumbres o definir escalas explícitas: un error de 1 kelvin no es directamente comparable con un error de 1 voltio. Si conocemos la covarianza del ruido, la pérdida cuadrática generalizada utiliza su inversa. Si la varianza también se estima, debe incluirse el término logarítmico de normalización; minimizar solamente el residual normalizado permitiría inflar la incertidumbre arbitrariamente.

**Ejemplo 5.** Predicción escalar $z=3$ para $y=1$ implica pérdida $2$ y adjunto $2$. Si la varianza del sensor vale $4$, la parte dependiente de $z$ en la log-verosimilitud negativa es $0.5$, y su gradiente $0.5$. Una medición más incierta pesa menos, bajo este modelo probabilístico.

## 6. Clasificación binaria: BCE desde logits

La red entrega $z$. La probabilidad de clase positiva es $p=\sigma(z)=1/(1+e^{-z})$. La verosimilitud Bernoulli proporciona

$$\ell=-y\ln p-(1-y)\ln(1-p)=\ln(1+e^z)-yz.$$

Como $d\sigma/dz=p(1-p)$, derivando la última expresión obtenemos $\partial\ell/\partial z=p-y$. Para $y\in\{0,1\}$, una forma estable equivalente es $\operatorname{softplus}((1-2y)z)$. Usamos `np.logaddexp(0, (1-2*y)*z)` y `scipy.special.expit`. Así evitamos calcular primero probabilidades redondeadas a cero o uno y aplicarles un logaritmo.

**Ejemplo 6.** Para $z=2$ y $y=1$, $p\approx0.880797$, $\ell\approx0.126928$ y el gradiente es $-0.119203$. Para $z=-1000$ y $y=1$, la pérdida es prácticamente 1000, el gradiente aproximadamente $-1$. El modelo se equivoca con confianza y el gradiente sigue siendo importante. Una sigmoide oculta saturada, en cambio, puede impedir que esta señal llegue a capas iniciales. No debemos confundir ambas situaciones.

![Entropía cruzada y gradiente respecto del logit](figuras/03-perdida.png)

La salida de una red se interpreta como probabilidad estimada bajo el modelo. La calibración se comprueba con datos reservados, Brier y curvas de fiabilidad; no viene garantizada por utilizar sigmoide.

## 7. Clasificación multiclase: softmax y entropía cruzada

Para $K$ clases mutuamente excluyentes, $p_j=e^{z_j}/\sum_k e^{z_k}$. Con una etiqueta one-hot $y$, $\ell=-\sum_j y_j\ln p_j=\operatorname{logsumexp}(z)-\sum_j y_jz_j$. La derivada de logsumexp respecto a $z_j$ es $p_j$. Por tanto, $\partial\ell/\partial z_j=p_j-y_j$. Si se deriva softmax primero, su Jacobiano es $\operatorname{diag}(p)-pp^T$; al multiplicarlo por la derivada de la entropía cruzada se obtiene el mismo resultado. Esto evita construir una matriz $K\times K$ por muestra.

**Ejemplo 7.** Con logits $(1000,999,-1000)$, restamos su máximo 1000 antes de exponenciar. Los pesos no normalizados son $(1,e^{-1},e^{-2000})$ y las probabilidades aproximadamente $(0.731059,0.268941,0)$. Si la segunda clase es la correcta, el adjunto de salida es $(0.731059,-0.731059,0)$ (antes del promedio). La suma de sus componentes es cero, coherente con la invariancia al añadir una constante común a todos los logits.

Softmax no es apropiada si varias clases pueden ocurrir simultáneamente; en ese caso suele utilizarse una sigmoide por etiqueta y BCE multietiqueta, con normalización definida explícitamente. En nuestro código BCE corresponde exclusivamente a una salida binaria.

## 8. Deducción matricial de backpropagation

Definimos $\Delta_l=\partial J/\partial Z_l$ con la misma forma que $Z_l$. Supongamos conocida $\Delta_l$. Tomamos el diferencial de la capa afín:

$$dZ_l=dA_{l-1}W_l+A_{l-1}dW_l+\mathbf1_B db_l^T.$$

Usando $dJ=\operatorname{tr}(\Delta_l^T dZ_l)$ y la invariancia cíclica de la traza, identificamos los coeficientes de cada diferencial:

$$\boxed{\nabla_{W_l}J=A_{l-1}^T\Delta_l+\lambda W_l},\qquad \boxed{\nabla_{b_l}J=\Delta_l^T\mathbf1_B}.$$

La penalización agrega el término $\lambda W_l$ porque $d(\|W_l\|_F^2/2)=\operatorname{tr}(W_l^T dW_l)$. Para propagar la sensibilidad a la capa anterior, primero calculamos $\partial J/\partial A_{l-1}=\Delta_l W_l^T$. Después multiplicamos por la derivada de la activación:

$$\boxed{\Delta_{l-1}=(\Delta_l W_l^T)\odot\phi'_{l-1}(Z_{l-1})}.$$

El símbolo $\odot$ indica producto elemento a elemento. La fórmula se repite hasta la primera capa. La división por el tamaño de lote ya está incorporada en $\Delta_L$; no se divide nuevamente. Si se desea el gradiente respecto a las entradas, es $\Delta_1 W_1^T$ para la parte de datos. Los pesos de todas las capas deben permanecer congelados durante el backward; actualizarlos antes de terminar de propagar mezcla derivadas de puntos distintos del espacio de parámetros.

**Ejemplo 8.** Para una única entrada $(2,-1)$, adjunto de salida $(0.3,-0.4)$ y una capa afín de dos salidas, la matriz de gradientes de pesos sin regularización es el producto exterior $\begin{pmatrix}0.6&-0.8\\-0.3&0.4\end{pmatrix}$. El gradiente de sesgos es $(0.3,-0.4)$. Con dos observaciones, sumamos los productos exteriores; con pérdida media los adjuntos ya incluyen $1/B$.

## 9. Una red pequeña calculada a mano

**Ejemplo 9.** Sea $x=2$, una neurona oculta $h=\tanh(wx+b)$ y una salida lineal $z=vh+c$. Elegimos $w=0.5$, $b=-1$, $v=3$, $c=1$, objetivo $y=2$. El forward da $s=0$, $h=0$, $z=1$, $J=(z-y)^2/2=0.5$. Backward: $\bar z=-1$, $\bar v=\bar z h=0$, $\bar c=-1$, $\bar h=v\bar z=-3$, $\bar s=\bar h(1-h^2)=-3$, $\bar w=x\bar s=-6$ y $\bar b=-3$. Con tasa $0.1$ y actualización simultánea, los parámetros pasan a $(1.1,-0.7,3,1.1)$. La nueva salida es $3\tanh(1.5)+1.1\approx3.815$, con pérdida mayor que la inicial. ¡El gradiente correcto no basta para que cualquier paso reduzca la pérdida! Un paso más pequeño, por ejemplo $0.01$, sí la reduce en este caso.

Este ejercicio también muestra que un gradiente nulo en un peso no implica que la red entera esté en un punto estacionario. La activación anterior puede valer cero para esa observación, mientras otros parámetros reciben señal. En lotes distintos, las activaciones cambian. El gradiente refleja el efecto local de modificar cada parámetro en el estado actual del modelo.

## 10. Verificación mediante diferencias finitas

Para una componente $\theta_j$ aproximamos

$$g_j^{FD}=\frac{J(\theta+h e_j)-J(\theta-h e_j)}{2h}.$$

Taylor muestra que, si la tercera derivada está acotada, el error de truncamiento es $O(h^2)$. Pero las restas de números casi iguales amplifican el error de redondeo como $O(\epsilon/h)$, siendo $\epsilon$ la precisión de máquina. Conviene probar varios pasos en float64 y evitar los puntos no diferenciables de ReLU. Para comparar vectores, usamos $\|g-g^{FD}\|/(\|g\|+\|g^{FD}\|+\epsilon_0)$, con un pequeño estabilizador $\epsilon_0$; el notebook emplea el máximo del denominador y $10^{-15}$.

**Ejemplo 10.** En la red 3→4→2→1, con siete observaciones, activación tanh y regularización $\lambda=0.03$, el laboratorio verifica los 29 parámetros. Para $h=10^{-5}$ obtiene error relativo $9.90\times10^{-11}$. Esto avala esa implementación en ese punto, no demuestra su corrección para todos los posibles datos. También se comprueban logits extremos y normalización softmax.

![Error de diferencias centrales para varios pasos](figuras/02-gradientes.png)

La verificación exhaustiva cuesta dos forwards por parámetro. En redes grandes, comprobar derivadas direccionales aleatorias $g^Tv$ frente a diferencias centrales a lo largo de $v$ resulta más económico. Mantén fijo el lote y desactiva aleatoriedades del modelo durante ambas evaluaciones. Un error relativo grande puede reflejar una discontinuidad de la derivada o un mal paso, además de un fallo de código.

## 11. Descenso de gradiente, minibatches y épocas

El descenso de gradiente usa $\theta_{t+1}=\theta_t-\eta g_t$. Si $g_t=\nabla J(\theta_t)$, para una función con gradiente Lipschitz de constante $L$ vale

$$J(\theta-\eta g)\le J(\theta)-\eta(1-L\eta/2)\|g\|^2.$$

Esta desigualdad se deduce integrando el cambio del gradiente a lo largo del segmento; garantiza disminución para $0<\eta<2/L$, salvo gradiente cero. Las redes profundas no suelen tener una constante global conocida. SGD sustituye el gradiente completo por el de un lote. Una época es un recorrido por el conjunto de entrenamiento, un paso es una actualización y un lote es el conjunto utilizado en ese paso. En el entrenamiento barajamos índices sin reemplazo dentro de cada época y usamos el tamaño real del último lote.

**Ejemplo 11.** Con $n=630$ y $B=32$, hay $\lceil630/32\rceil=20$ actualizaciones por época. Durante 130 épocas se realizan 2600 actualizaciones. El último lote contiene 22 observaciones, por lo que promediarlo por 32 sería incorrecto. Para comparar costos entre tamaños de lote, no basta con igualar épocas: hay que registrar pasos, ejemplos procesados y tiempo.

## 12. Esperanza y covarianza del gradiente estocástico

A parámetros fijos, sean $g_i=\nabla\ell_i(\theta)$ y $g=n^{-1}\sum_i g_i$. Para índices uniformes independientes con reemplazo,

$$g_B=\frac1B\sum_{b=1}^B g_{I_b},\qquad E[g_B]=g.$$

Definimos $C=n^{-1}\sum_i(g_i-g)(g_i-g)^T$. Como las covarianzas cruzadas se anulan por independencia, $\operatorname{Cov}(g_B)=C/B$. Por tanto $E\|g_B-g\|^2=\operatorname{tr}(C)/B$. Para un subconjunto uniforme sin reemplazo de tamaño $B$, la expresión se multiplica por $(n-B)/(n-1)$. La prueba de este factor utiliza la covarianza negativa entre dos extracciones distintas. Durante una época barajada, los lotes posteriores dependen de los anteriores; el resultado a parámetros fijos no implica insesgamiento condicional en cada paso de entrenamiento real.

**Ejemplo 12.** El laboratorio C utiliza 256 observaciones y 2500 lotes simulados por tamaño. Obtiene $\operatorname{tr}(C)=1.0916$. Para $B=64$, predice un error cuadrático del gradiente de $0.0170563$ y mide $0.0169156$. La discrepancia finita es consistente con variabilidad Monte Carlo. Para $B=n$ con reemplazo el ruido no desaparece necesariamente; sin reemplazo se recupera exactamente el gradiente total.

![Reducción del ruido de gradiente con el tamaño del minibatch](figuras/04-minibatches.png)

En física experimental puede haber correlación entre ventanas. La fórmula anterior describe el muestreo de una tabla fija, no el número efectivo de unidades físicas independientes. Si las plantas tienen números de registros distintos, la pérdida media por ventana pondera más las plantas con más registros. Una pérdida media por planta expresa un objetivo diferente y puede requerir pesos o lotes balanceados por unidad.

## 13. Momentum y Adam

Momentum mantiene una velocidad acumulada. En la convención del notebook, $v_t=\beta v_{t-1}+g_t$ y $\theta_{t+1}=\theta_t-\eta v_t$. Otra convención utiliza $(1-\beta)g_t$; las tasas de aprendizaje no son directamente intercambiables. Si el gradiente fuese constante, $v_t\to g/(1-\beta)$ para $0\le\beta<1$. La acumulación favorece direcciones persistentes y puede atenuar oscilaciones. No elimina por sí sola mínimos locales ni asegura estabilidad para cualquier tasa.

Adam acumula momentos primero y segundo no centrado:

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2.$$

Las potencias, cuadrados, raíces y divisiones se aplican por componente. Se corrige la inicialización en cero mediante $\hat m_t=m_t/(1-\beta_1^t)$ y $\hat v_t=v_t/(1-\beta_2^t)$. La actualización es $\theta_{t+1}=\theta_t-\eta\hat m_t/(\sqrt{\hat v_t}+\epsilon)$. El contador $t$ aumenta por actualización, no por época. El segundo momento no es una varianza centrada. L2 añadido al gradiente tampoco equivale necesariamente a weight decay desacoplado de AdamW.

**Ejemplo 13.** Con $g_1=2$, $m_0=v_0=0$, $\beta_1=.9$, $\beta_2=.999$, resultan $m_1=.2$, $v_1=.004$, $\hat m_1=2$, $\hat v_1=4$. Para $\eta=.01$ y estabilizador despreciable, el parámetro disminuye aproximadamente $0.01$, no $0.02$. No se debe omitir la corrección de sesgo cuando se quiere reproducir Adam.

## 14. Comparación computacional de optimizadores

La red del laboratorio D tiene arquitectura 2→16→16→3, activaciones tanh, CE multiclase y una inicialización compartida. Hay tres regiones: interior radial, exterior con producto de coordenadas positivo y exterior con producto negativo. Se usan 630 observaciones de entrenamiento y 270 reservadas, 130 épocas y lote 32. No se hace búsqueda de hiperparámetros. Las tasas se fijaron de forma didáctica, no para declarar un ganador universal.

| Optimizador | Tasa | CE train | CE reservada | Exactitud balanceada reservada |
|---|---:|---:|---:|---:|
| SGD | 0.12 | 0.03268 | 0.07513 | 96.62 % |
| Momentum | 0.025 | 0.01363 | 0.06594 | 98.44 % |
| Adam | 0.012 | 0.00872 | 0.09032 | 97.68 % |

![Curvas de aprendizaje de tres optimizadores](figuras/05-optimizacion.png)

![Regiones multiclase aprendidas por la red entrenada con Adam](figuras/06-fronteras.png)

Adam alcanza la menor pérdida de entrenamiento, pero momentum obtiene la menor pérdida reservada al final en esta ejecución. Este es un recordatorio del Módulo II: optimización y generalización son conceptos distintos. Si utilizáramos esta comparación para seleccionar un modelo real, necesitaríamos una prueba independiente posterior; las curvas reservadas son diagnósticas y no se utilizaron para modificar las tasas. Un estudio comparativo riguroso exige repetir semillas y definir presupuestos de ajuste equivalentes.

## 15. Propagación en redes profundas

La sensibilidad a una entrada de una capa se obtiene multiplicando por pesos y derivadas de activación. Por submultiplicatividad de normas,

$$\|\Delta_l\|_F\le\|\Delta_L\|_F\prod_{j=l}^{L-1}\big(\|W_{j+1}\|_2\,\|\phi_j'\|_\infty\big).$$

Si el producto es pequeño, el gradiente puede desaparecer; si factores amplificadores se alinean, puede explotar. La cota superior grande no demuestra por sí sola explosión: la dirección del vector y los espectros importan. Para sigmoide, $\max|\phi'|=1/4$. Tanh tiene máximo uno pero se satura a grandes magnitudes. ReLU tiene derivada uno en su región positiva y cero en la negativa; una neurona siempre inactiva no recibe gradiente por sus entradas.

**Ejemplo 14.** En una cadena escalar de 24 capas, con factor local constante $0.25$, el adjunto de entrada es $0.25^{24}\approx3.55\times10^{-15}$ veces el de salida. Con factor $1.5$, sería $1.5^{24}\approx16834$. Esto no significa que todas las redes de sigmoide o de ReLU se comporten exactamente así. Las capas matriciales tienen direcciones y activaciones dependientes de los datos.

## 16. Inicialización y simetría

Con pesos centrados independientes, ancho de entrada $d$, varianza $s_w^2$, y activaciones de segundo momento $q$, la preactivación tiene segundo momento aproximadamente $ds_w^2q$ si se cumplen los supuestos de independencia. Para ReLU con preactivaciones simétricas, $E[\operatorname{ReLU}(Z)^2]=E[Z^2]/2$. De ahí surge la escala He $s_w^2=2/d$. Xavier/Glorot equilibra anchos de entrada y salida mediante $2/(d_{in}+d_{out})$. Son reglas aproximadas, no garantías de conservar la norma de cada gradiente. En tanh linealizada, Xavier busca evitar escalas extremas. Inicializar todos los pesos ocultos de manera idéntica mantiene simetrías que impiden aprender representaciones diferentes; los sesgos pueden comenzar en cero si los pesos rompen esa simetría.

En el laboratorio E simulamos 100 redes de 24 capas cuadradas de ancho 64, propagando un adjunto aleatorio desde la salida. La mediana RMS en la entrada fue $6.31\times10^{-16}$ con sigmoide y Xavier, $3.99\times10^{-8}$ con tanh y escala 0.5, y 0.594 con ReLU y He. La RMS inicial de salida era aproximadamente uno. Se comparan activaciones y escalas conjuntamente: no es un estudio causal que aísle una sola modificación ni un entrenamiento de esas redes.

![Normas de adjuntos al recorrer 24 capas](figuras/07-profundidad.png)

El clipping de norma global reemplaza $g$ por $g\min(1,c/\|g\|)$ si $\|g\|>0$. Limita la norma del gradiente entregado al optimizador, no necesariamente la magnitud final del paso de un método con momentum o escalado adaptativo. Tampoco resuelve el desvanecimiento. En la próxima unidad ampliaremos inicialización, normalización y regularización.

## 17. Aplicación a oscilaciones amortiguadas

Consideremos un oscilador con desplazamiento $x(t)=Ae^{-\alpha t}\cos(\omega t)$, con $\alpha=0.3\,\mathrm{s}^{-1}$ y $\omega=2\,\mathrm{rad/s}$. Esta forma corresponde a una solución subamortiguada con condiciones iniciales apropiadas; la velocidad inicial no es cero en esta expresión salvo que $\alpha=0$ o $A=0$. El modelo neuronal recibe tiempo y amplitud. Se generan 36 unidades simuladas con amplitudes distintas, 25 muestras temporales por unidad entre cero y cinco segundos y ruido gaussiano de desviación 0.035. El escalador se ajusta con unidades de entrenamiento; nueve unidades permanecen reservadas.

**Ejemplo 15.** Una red 2→32→32→1, con 1185 parámetros, tanh y Adam, aprende la respuesta. En una rejilla de tiempo para $A=1$, obtiene RMSE de 0.01921 dentro de 0–5 s y 0.19970 fuera de ese intervalo hasta 8 s, respecto a la ley verdadera sin ruido. En las nueve unidades reservadas, el RMSE respecto a la ley verdadera es 0.02444. Los valores pertenecen a datos simulados; las mediciones experimentales reales no ofrecen directamente la verdad sin ruido.

![Oscilación amortiguada, curva aprendida y pérdidas](figuras/08-fisica.png)

La extrapolación es más difícil porque la arquitectura no incorpora la ecuación diferencial. Una estrategia alternativa es aprender $\alpha,\omega$ mediante el modelo físico, o añadir un término residual físico al objetivo; se estudiará en Scientific ML. Para identificar estados hídricos a partir de emisiones acústicas, agrupa ventanas por planta y evita que el instrumento o la identidad de la planta sean atajos del clasificador. Usa etiquetas y tratamientos definidos previamente; la exactitud simulada no constituye evidencia de detección en plantas reales.

## 18. Implementación, diagnóstico y proyecto integrador

El notebook `laboratorio.ipynb` incluye seis prácticas: A grafo escalar, B gradientes y estabilidad numérica, C ruido de minibatches, D clasificación multiclase y optimizadores, E propagación profunda, F oscilación amortiguada. `ejercicios.ipynb` contiene diez problemas sin resolver; `soluciones.ipynb` incluye sus soluciones ejecutables. La red usa una lista de pares (W,b), almacena activaciones y preactivaciones, calcula gradientes en orden inverso y solo entonces realiza la actualización. No implementa un motor general de diferenciación automática: la regla de la cadena se programa específicamente para capas densas. El modo reverso general se trató en la clase 10 y se retomará al introducir frameworks.

**Ejemplo 16.** Para $J(w)=w^2/2$ y $w=3$, una actualización SGD completa con $\eta=0.2$ lleva a $w=2.4$ y $J=2.88$ desde $4.5$. Con $\eta=2.1$ lleva a $w=-3.3$ y $J=5.445$. Este test mínimo comprueba signo y escala de un optimizador; antes de probar una red grande, verifica una cuadrática conocida y luego una pequeña red capaz de sobreajustar un lote. Si ni siquiera logra aprender un lote diminuto, comprueba etiquetas, gradientes, formas y tasas. Si aprende entrenamiento pero no validación, investiga generalización, no exclusivamente el backward.

Proyecto adicional: construir un clasificador o regresor de estados de un oscilador simulado. Generar por lo menos 30 unidades independientes; documentar parámetros y ruido, definir unidad de análisis y particiones antes de entrenar. Implementar forward, pérdida, backward, gradcheck y SGD/Adam. Comparar con una referencia física o lineal, evaluar por unidades y representar curvas de aprendizaje, residuos y sensibilidad a tres semillas. Entregar código reproducible, resultados negativos y limitaciones. Si se seleccionan hiperparámetros, reservar una prueba que no participe en selección. No utilizar mediciones reales sin documentar su procedencia y tratamiento.

## 19. Formulario y errores frecuentes

| Cantidad | Expresión |
|---|---|
| Forward | $Z_l=A_{l-1}W_l+b_l$ |
| Adjunto de salida BCE/CE | $(p-y)/B$ |
| Adjunto de salida medio cuadrado | $(z-y)/B$ |
| Gradiente de peso | $A_{l-1}^T\Delta_l+\lambda W_l$ |
| Gradiente de sesgo | $\Delta_l^T\mathbf1_B$ |
| Recurrencia | $(\Delta_l W_l^T)\odot\phi'_{l-1}$ |
| SGD | $\theta\leftarrow\theta-\eta g_B$ |
| Covarianza minibatch con reemplazo | $C/B$ |
| He | $2/d_{in}$ (varianza de pesos) |

Errores típicos: aplicar sigmoide dos veces; usar logaritmos de probabilidades redondeadas; dividir el gradiente por el lote en cada capa; olvidar sumar sesgos; cambiar pesos durante backward; no acumular contribuciones de un nodo compartido; omitir corrección de momentos de Adam; evaluar con datos que intervinieron en el escalado; interpretar menor pérdida de entrenamiento como evidencia científica; tratar parámetros de inicialización como universales. Revisa dimensiones y escribe aserciones antes de optimizar. Un registro de experimentos debe guardar semillas, conjunto de datos, divisiones, versiones, hiperparámetros, cantidad de actualizaciones, objetivo y métricas.

## 20. Cierre y autoevaluación

Backpropagation permite calcular la sensibilidad de una pérdida escalar respecto a todos los parámetros con un recorrido inverso eficiente. Su eficacia proviene de reutilizar valores intermedios y productos vector-Jacobiano. La calidad de la solución depende además del optimizador, la pérdida, la representación, el acondicionamiento del problema y los datos. Comprueba si puedes explicar sin consultar las fórmulas por qué aparece una transpuesta, por qué se suman los gradientes de sesgo y por qué softmax más entropía cruzada produce una diferencia simple de probabilidades. Explica también por qué los gradientes locales correctos no certifican generalización.

Completa la evaluación sobre 20 puntos y conserva tus resultados en el registro de progreso. La disponibilidad de la clase no presupone su aprobación. Siguiente clase: generalización, regularización, inicialización y normalización en redes profundas.
