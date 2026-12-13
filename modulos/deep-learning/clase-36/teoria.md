# Clase 36 — Perceptrón y redes neuronales multicapa

**Módulo III · Unidad 12 · 12–14 horas sugeridas.** Prerrequisitos: clases 5–8 (álgebra lineal), 9–12 (cálculo y optimización), 20 (entropía cruzada), 23 (regresión logística), 26–27 (fronteras), 35 (evaluación). En esta clase el énfasis es la arquitectura y la representación; el entrenamiento mediante backpropagation se desarrollará rigurosamente en la Clase 37.

## 0. Ruta de aprendizaje

Al finalizar podrás distinguir neuronas, capas y parámetros; demostrar el teorema de convergencia del perceptrón para datos separables; construir una MLP en notación matricial; explicar cómo se forman regiones afines con ReLU; representar XOR y funciones continuas unidimensionales; interpretar el teorema de aproximación universal sin confundir existencia con entrenamiento; elegir salidas coherentes con magnitudes físicas y probabilidades. Trabaja primero los ejemplos a mano, después reproduce los seis laboratorios y finalmente resuelve los diez ejercicios sin consultar sus soluciones. Las pruebas se realizan con datos sintéticos. No hace falta GPU. Los diagramas y experimentos son originales; las referencias precisas están en [referencias](referencias.md).

## 1. Del aprendizaje clásico a una representación aprendida

Una regresión logística modela $P(Y=1\mid x)=\sigma(w^Tx+b)$. Su frontera para umbral 0.5 es un hiperplano. La clase 27 mostró cómo una transformación de características podía hacer separable un problema originalmente no lineal. Pero en muchos experimentos no conocemos de antemano la transformación adecuada. Una red neuronal aprende conjuntamente las transformaciones y la predicción. Si $x$ es un espectro, las capas podrían combinar canales vecinos, amplitudes y relaciones entre bandas; esas combinaciones no son necesariamente interpretables como modos físicos reales. La palabra representación describe el vector de activaciones intermedio, no una explicación causal. Un modelo puede aprender una huella del equipo o una planta particular en lugar del estado hídrico.

La red es una función paramétrica $f_\theta:x\mapsto\hat y$. La arquitectura especifica conexiones, tamaños y funciones de activación. El entrenamiento estima $\theta$ a partir de ejemplos mediante un objetivo; la inferencia evalúa la función con parámetros congelados. En una red densa todas las entradas de una capa contribuyen a cada unidad de la siguiente. No es un modelo fisiológico detallado de una neurona cerebral. Distingue además la etapa de diseño (elegir arquitectura) de la de estimación (ajustar parámetros), pues ambas requieren control de generalización. En una señal experimental, la elección de entradas y la partición por unidades preceden al ajuste.

## 2. Neurona artificial y perceptrón

Sea $x\in\mathbb R^d$. Una neurona calcula una transformación afín $z=w^Tx+b$ y una activación $a(z)$. En el perceptrón clásico se toma $\hat y=\operatorname{sign}(z)$, con etiquetas $\{-1,+1\}$ y una convención explícita en cero. El vector $w$ es normal al hiperplano $z=0$; $b$ desplaza la frontera sin rotarla. La puntuación $z$ no es una probabilidad ni una distancia sin normalizar. Si $w\ne0$, la distancia firmada es $z/\|w\|$. Aumentar simultáneamente $w,b$ por un factor positivo no cambia la decisión.

**Ejemplo 1.** Un detector utiliza entradas adimensionales $x=(2,1)$, $w=(0.5,-1)$ y $b=0.2$. Entonces $z=1-1+0.2=0.2$ y la clase predicha es +1. La distancia firmada es $0.2/\sqrt{1.25}=0.1789$. Cambiar solo el intercepto a −0.3 cambia la clase. Si ambas entradas tienen unidades físicas diferentes, normalízalas con escalas fijadas en entrenamiento: la suma debe ser dimensionalmente coherente.

## 3. Aprendizaje del perceptrón y convergencia

Absorbemos el intercepto con $\tilde x=(1,x^T)^T$, $\tilde w=(b,w^T)^T$. Para un ejemplo con margen no positivo, $y_i\tilde w^T\tilde x_i\leq0$, actualizamos

$$\tilde w\leftarrow\tilde w+\eta y_i\tilde x_i.$$

Con $\eta>0$, el margen de esa observación aumenta en $\eta\|\tilde x_i\|^2$. Esta regla es un paso de subgradiente de $\max(0,-y_i\tilde w^T\tilde x_i)$, eligiendo en cero un subgradiente que provoca actualización. No es la pérdida hinge de margen unitario de SVM. Las actualizaciones de otras observaciones pueden empeorar el margen actual, por lo que se repiten las pasadas por los datos.

**Demostración de convergencia.** Supón un conjunto finito estrictamente separable: existe un vector unitario $u$ con $y_i u^T\tilde x_i\geq\gamma>0$, y $\|\tilde x_i\|\leq R$. Parte de $\tilde w_0=0$ y usa tasa constante. Tras $M$ actualizaciones:

$$u^T\tilde w_M=\eta\sum_{m=1}^M y_{i_m}u^T\tilde x_{i_m}\geq M\eta\gamma.$$

Además, en cada error,

$$\|\tilde w_{m+1}\|^2=\|\tilde w_m\|^2+2\eta y_i\tilde w_m^T\tilde x_i+\eta^2\|\tilde x_i\|^2\leq\|\tilde w_m\|^2+\eta^2 R^2.$$

Por inducción $\|\tilde w_M\|\leq\eta R\sqrt M$. Cauchy–Schwarz implica $M\eta\gamma\leq\eta R\sqrt M$, de modo que $M\leq (R/\gamma)^2$. La cota se refiere al número de actualizaciones, no al número de épocas, y depende de la existencia de separación estricta en el espacio aumentado. No afirma que el hiperplano encontrado maximice el margen ni que sea único. Para datos no separables no hay esta garantía.

**Ejemplo 2.** Con $\tilde x=(1,2,-1)$, $y=-1$, $\tilde w=(0,0,0)$ y $\eta=0.5$, se obtiene $(-0.5,-1,0.5)$. El nuevo margen es $(-1)(-0.5-2-0.5)=3$. Si $R=3$ y $\gamma=0.5$, la cota es 36 actualizaciones.

![Perceptrón AND y actualizaciones](figuras/01-perceptron.png)

En el laboratorio A la regla separó AND en nueve épocas (la última sin cambios). Para XOR continuó actualizando cuatro veces por época en el orden usado. Esta trayectoria no es la prueba matemática de imposibilidad: esa prueba aparece a continuación.

## 4. XOR: límite de la separación lineal

Para XOR con entradas binarias, la clase positiva contiene $(1,0),(0,1)$ y la negativa $(0,0),(1,1)$. Si existiera un hiperplano con separación estricta, tendríamos $b<0$, $w_1+b>0$, $w_2+b>0$ y $w_1+w_2+b<0$. Sumando las dos desigualdades positivas se obtiene $w_1+w_2+2b>0$. Pero al sumar las dos negativas se obtiene la desigualdad opuesta. Contradicción. Geométricamente, las envolventes convexas de ambas clases intersectan en $(1/2,1/2)$, lo cual impide separación estricta. La conclusión no depende del algoritmo utilizado para entrenar un modelo lineal.

**Ejemplo 3.** Sea $s=x_1+x_2$ y $r(z)=\max(0,z)$. La red $f(x)=r(s)-2r(s-1)+r(s-2)$ tiene valores $0,1,1,0$ sobre las cuatro entradas. Tres neuronas ocultas calculan tres umbrales distintos y la capa de salida suma con coeficientes $(1,-2,1)$. En el dominio binario la tercera neurona no es necesaria, pero extiende la función triangular al resto de la recta. Con umbral 0.5 se obtiene XOR. Hemos construido los pesos analíticamente, no aprendido mediante descenso de gradiente. Una función que resuelve el conjunto binario no es necesariamente la extensión deseable a valores continuos.

![XOR y mapa triangular](figuras/02-xor.png)

## 5. Funciones de activación

Una capa sin activación no lineal es afín. Las activaciones modifican el conjunto de funciones representables y el flujo de gradientes. Las funciones principales son:

| Activación | Definición | Derivada fuera de puntos singulares | Rango |
|---|---|---|---|
| Identidad | $z$ | $1$ | real |
| Sigmoide | $(1+e^{-z})^{-1}$ | $a(1-a)$ | $(0,1)$ |
| Tanh | $\tanh z$ | $1-a^2$ | $(-1,1)$ |
| ReLU | $\max(0,z)$ | $\mathbf1_{z>0}$ | no negativo |
| Leaky ReLU | $\max(z,cz)$, $0<c<1$ | $1$ si positivo, $c$ si negativo | real |

Sigmoide y tanh se saturan para entradas de gran magnitud, haciendo muy pequeñas sus derivadas. ReLU no satura en la región positiva, pero una neurona permanentemente inactiva recibe gradiente cero en la región negativa. Su derivada en cero no existe; para diferenciación automática se suele elegir un subgradiente convencional. Leaky ReLU mantiene una pendiente no nula en la parte negativa. No existe una activación óptima para todos los problemas. Si una red representa un campo suave cuya segunda derivada debe calcularse, ReLU tiene segunda derivada nula casi en todas partes y singularidades en los quiebres; tanh u otras activaciones suaves pueden ser más adecuadas.

**Ejemplo 4.** Para $z=-2,0,2$, ReLU da $0,0,2$; sigmoide $0.1192,0.5,0.8808$; tanh $-0.9640,0,0.9640$. La derivada de la sigmoide en cero es 0.25; en $z=2$ vale aproximadamente 0.1050. Una cadena de muchas derivadas pequeñas puede atenuar la sensibilidad del modelo a perturbaciones en las primeras capas.

![Activaciones y derivadas](figuras/03-activaciones.png)

## 6. MLP: propagación hacia adelante

Para una red con $L$ capas parametrizadas, usa vectores columna en teoría:

$$h^{(0)}=x,\qquad z^{(l)}=W^{(l)}h^{(l-1)}+b^{(l)},\qquad h^{(l)}=a_l(z^{(l)}).$$

Si la capa anterior tiene $d_{l-1}$ unidades y la actual $d_l$, entonces $W^{(l)}\in\mathbb R^{d_l\times d_{l-1}}$, $b^{(l)}\in\mathbb R^{d_l}$. En NumPy utilizaremos observaciones por filas y pesos transpuestos respecto a esta notación: $H_l=a_l(H_{l-1}W_l+b_l)$, con $W_l\in\mathbb R^{d_{l-1}\times d_l}$. La suma del sesgo se aplica a todas las filas por broadcasting. Evita mezclar convenciones en una misma deducción. La salida de regresión normalmente no tiene activación; clasificación binaria usa un logit o su sigmoide y multiclase usa logits o softmax. Las capas intermedias no necesitan representar probabilidades.

**Ejemplo 5.** Para $x=(2,1)$, pesos por filas $W=\begin{pmatrix}1&-1&0.5\\2&1&-1\end{pmatrix}$, $b=(-1,0.5,0)$, la preactivación es $(3,-0.5,0)$. Después de ReLU, $h=(3,0,0)$. Con pesos de salida $(2,-1,0.5)^T$ y sesgo −0.2 se obtiene $5.8$. El laboratorio B verifica este resultado y la equivalencia de las operaciones vectorizadas con sus sumas escalares.

## 7. Conteo de parámetros y costo de inferencia

Cada capa densa tiene $d_l(d_{l-1}+1)$ parámetros, incluyendo sesgos. El total es

$$P=\sum_{l=1}^L d_l(d_{l-1}+1).$$

Una evaluación por lote de $n$ observaciones necesita del orden de $n\sum_l d_{l-1}d_l$ multiplicaciones y sumas; el costo exacto depende de la implementación. Los parámetros no incluyen las activaciones, que dependen de los datos; durante entrenamiento hay que almacenar activaciones intermedias para calcular derivadas. Un parámetro ocupa 4 bytes en float32, pero la memoria total de entrenamiento también incluye gradientes, estados del optimizador y buffers temporales. El conteo no determina por sí solo la capacidad efectiva ni la complejidad estadística.

**Ejemplo 6.** Arquitectura $4\to8\to6\to3$: $8(4+1)+6(8+1)+3(6+1)=40+54+21=115$ parámetros. Para 32 entradas, las salidas de las capas tienen dimensiones $32\times8$, $32\times6$ y $32\times3$. Los pesos ocupan 460 bytes en float32; no es una estimación de memoria completa. Si se duplica el ancho de las capas ocultas, la matriz entre ellas se hace cuatro veces mayor.

## 8. Por qué las capas lineales colapsan

Con dos capas afines sin activación, $f(x)=W_2(W_1x+b_1)+b_2=(W_2W_1)x+(W_2b_1+b_2)$. Por inducción, cualquier composición finita de capas afines es afín. No puede resolver XOR con una decisión lineal, aunque tenga millones de parámetros. El rango de la matriz efectiva no supera el mínimo ancho intermedio. Con un cuello de botella estrecho puede incluso representar menos transformaciones lineales que una sola capa sin esa restricción. Una salida sigmoide no elimina el límite geométrico si todas las capas anteriores son afines; el umbral sigue correspondiendo a un hiperplano.

**Ejemplo 7.** $h=2x+1$, $f=3h-4$ produce $6x-1$. Introduciendo ReLU entre las capas se obtiene $3\max(0,2x+1)-4$, cuya pendiente cambia en $x=-0.5$. Esta discontinuidad de la derivada, no de la función, es la fuente de flexibilidad en una red ReLU.

## 9. ReLU y funciones afines por tramos

Una red con entrada escalar y una capa oculta ReLU expresa $f(x)=c+\sum_j v_j\max(0,w_jx+b_j)$. Cada término con $w_j\ne0$ puede cambiar la pendiente en $-b_j/w_j$. Por tanto, con $m$ unidades hay como máximo $m+1$ intervalos afines, salvo coincidencias o cancelaciones. En varias dimensiones, cada unidad de la primera capa divide el espacio con un hiperplano. Fijar un patrón de activaciones equivale a sustituir cada ReLU por una identidad o cero; la composición se vuelve afín en esa región. La salida es continua incluso si los Jacobianos cambian entre regiones. No se debe concluir que todas las regiones tengan volumen positivo o que la red alcance la máxima cantidad teórica.

**Ejemplo 8.** $f(x)=1+2x-3r(x-1)+2r(x-3)$ tiene pendiente 2 para $x<1$, −1 para $1<x<3$ y 1 para $x>3$. El valor en $x=1$ es 3; en $x=3$ es 1. El término lineal se puede implementar con $x=r(x)-r(-x)$, por lo que no es necesario introducir una conexión especial en una MLP convencional.

## 10. Aproximación constructiva y universal

Sean nodos $t_0<t_1<\dots<t_m$ y valores $f_j=f(t_j)$. Define $s_j=(f_{j+1}-f_j)/(t_{j+1}-t_j)$. El interpolante lineal se representa mediante

$$g(x)=f_0+s_0(x-t_0)+\sum_{j=1}^{m-1}(s_j-s_{j-1})r(x-t_j).$$

En el primer tramo coincide con el interpolante. Cada vez que se cruza un nodo, la pendiente cambia exactamente en $s_j-s_{j-1}$. Por continuidad, el valor coincide también en los nodos siguientes. Si $f$ es continua en un intervalo compacto, es uniformemente continua. Para malla de ancho máximo $h$, cada punto interpolado es combinación convexa de los valores extremos, cuya diferencia con $f(x)$ no supera el módulo de continuidad $\omega_f(h)$. Al disminuir $h$, ese módulo tiende a cero. Esto demuestra constructivamente la aproximación universal unidimensional por ReLU. Si $f\in C^2$, el resto de interpolación lineal da $|f-g|\leq\max |f''|h^2/8$.

**Ejemplo 9.** Para $f(x)=x^2$ en $[0,2]$, nodos 0,1,2, pendientes 1 y 3, resulta $g(x)=x+2r(x-1)$. En $0.5$ predice 0.5 frente al valor 0.25. En $1.5$ predice 2.5 frente a 2.25. La cota $2\cdot1^2/8=0.25$ se alcanza en los puntos medios. Con paso 0.5, la cota baja a 0.0625.

![Aproximación de seno con ReLU](figuras/04-aproximacion.png)

En el laboratorio C, el error máximo para seno en $[0,2\pi]$ disminuye de 0.21051 con cuatro tramos a 0.00479 con 32. La garantía no dice que un entrenamiento encuentre esos pesos. El teorema general de aproximación universal establece que, bajo condiciones apropiadas sobre la activación y el dominio compacto, una red de una capa oculta con anchura suficiente puede aproximar funciones continuas arbitrariamente bien. No demuestra aprendizaje con pocos datos, buena extrapolación, optimización fácil ni aproximación eficiente. La demostración multidimensional completa requiere herramientas de análisis que quedan fuera de esta clase.

## 11. Profundidad y composición

La profundidad permite reutilizar resultados intermedios. Consideremos $T(x)=2r(x)-4r(x-1/2)+2r(x-1)$ en $[0,1]$. Sube linealmente de 0 a 1 y luego baja a 0. La composición $T\circ T$ divide cada uno de los dos tramos en dos nuevos; por inducción, $T^{\circ L}$ posee $2^L$ tramos lineales en ese dominio. Se implementa una copia del bloque por composición, fusionando la salida afín del bloque con la preactivación siguiente. Así, el número de unidades crece linealmente en $L$ en este ejemplo, mientras los tramos crecen exponencialmente. Una red superficial que represente exactamente esa función necesita al menos $2^L-1$ quiebres, y por tanto al menos ese número de unidades ReLU. Es una separación expresiva para una familia específica, no una prueba de que cualquier red profunda sea mejor que cualquier red superficial.

**Ejemplo 10.** $T(1/8)=1/4$; $T^{\circ2}(1/8)=1/2$ y $T^{\circ3}(1/8)=1$. La tercera composición tiene ocho tramos. El laboratorio verifica la construcción sin ajustar pesos a datos.

![Composición de mapas triangulares](figuras/05-profundidad.png)

## 12. Salidas y funciones de pérdida

La arquitectura debe respetar el tipo de observación. Para regresión real, una salida identidad permite valores positivos y negativos y la pérdida cuadrática corresponde a ruido normal homocedástico bajo hipótesis de máxima verosimilitud. Para una magnitud estrictamente positiva se puede usar softplus $\ln(1+e^z)$ o parametrizar el logaritmo; la pérdida y la incertidumbre deben definirse en la escala deseada. Para clasificación binaria se usa un logit $z$, $p=\sigma(z)$ y pérdida $\operatorname{softplus}(z)-yz$ con $y\in\{0,1\}$. En código se usa `np.logaddexp(0,z)` para evitar desbordamiento. Para $K$ clases mutuamente excluyentes, $p_k=e^{z_k}/\sum_j e^{z_j}$, con logsumexp estable. Restar el máximo logit no cambia la distribución; sumar una constante a todos los logits tampoco. Para etiquetas múltiples no excluyentes se usan sigmoides separadas, no softmax. La probabilidad producida no está automáticamente calibrada: se verifica en datos independientes.

**Ejemplo 11.** Logits $(2,1,0)$ dan probabilidades aproximadamente $(0.6652,0.2447,0.0900)$. Para etiqueta de clase 2 (numeración 1–3), la entropía cruzada es $-\ln 0.2447=1.4076$. Con logit binario 2 y etiqueta 0, la BCE es $\ln(1+e^2)=2.1269$.

## 13. Derivadas: adelanto del entrenamiento

Para una sola capa oculta tanh, en convención de filas, $H=\tanh(XW_1+b_1)$, $Z=HW_2+b_2$, $P=\sigma(Z)$. Si $J=\sum_i\ell_i/n$, la derivada de BCE respecto a cada logit es $(p_i-y_i)/n$. La regla de la cadena da $D=(P-Y)/n$, $G_{W_2}=H^TD$, $G_{b_2}=\sum_i D_i$, $D_H=(DW_2^T)\odot(1-H^2)$, $G_{W_1}=X^TD_H$, $G_{b_1}=\sum_i(D_H)_i$. El símbolo $\odot$ significa producto elemento a elemento. Todas las derivadas deben calcularse con el mismo estado de parámetros antes de actualizarlos. Estas fórmulas permiten ejecutar la práctica D; la deducción general y la conexión con diferenciación automática serán el foco de la clase siguiente. Una verificación de gradiente por diferencias finitas detecta errores de implementación, pero no demuestra que todas las derivadas sean correctas en cualquier punto.

**Ejemplo 12.** Con $z=0$, $p=0.5$, $y=1$ y un solo ejemplo, $\partial J/\partial z=-0.5$. Si una activación oculta vale 0.8, su peso de salida tiene derivada −0.4; una actualización con tasa 0.1 aumenta el peso 0.04. El laboratorio verifica la derivada de un parámetro de la primera capa con error absoluto menor que $10^{-8}$.

![Red entrenada sobre estados de cuadrantes](figuras/06-entrenamiento.png)

Con 780 observaciones de entrenamiento y 420 de prueba, la MLP tanh de 12 unidades obtuvo exactitud balanceada 96.65 %, frente a 56.10 % de regresión logística. BCE de prueba 0.09378. La arquitectura y el número de pasos están fijados de antemano; la curva de prueba es diagnóstica y no se usa para elegir el entrenamiento. Si se modifica el modelo a partir de ella, hará falta una nueva prueba. El resultado no demuestra superioridad universal sobre un modelo logístico con características producto, que ya sabemos que puede resolver la misma estructura.

## 14. Simetrías y parametrizaciones no identificables

Dos redes con pesos distintos pueden realizar exactamente la misma función. Permutar las unidades de una capa y permutar correspondientemente las entradas de la capa siguiente deja intacta la salida. En ReLU, para $c>0$, $r(cz)=cr(z)$. Multiplicar los pesos y el sesgo de una neurona por $c$ y dividir su peso de salida por $c$ conserva su contribución. Estas simetrías implican que una solución funcional no identifica una única lista de parámetros. Una penalización L2 puede distinguir parametrizaciones equivalentes; por ello la escala de los pesos afecta la optimización y regularización aunque las predicciones coincidan. En redes tanh, el cambio simultáneo de signo de pesos de entrada, sesgo y peso de salida también conserva la contribución.

**Ejemplo 13.** $2r(3x-1)=0.5r(12x-4)$ para todo $x$. Un análisis que atribuye mayor importancia física a la segunda neurona por tener peso 12 en vez de 3 es injustificado. Las unidades internas no se identifican necesariamente con estados o variables del fenómeno.

## 15. Redes como sustitutos de modelos físicos

Un surrogate aproxima una relación entrada-salida costosa o desconocida. Por ejemplo, el enfriamiento ideal cumple $dT/dt=-k(T-T_a)$ y $T(t)=T_a+Ae^{-kt}$. Una red puede aproximar $T$ en un intervalo, pero no satisface automáticamente la ecuación diferencial, la condición inicial ni el límite $T_a$. Una estrategia híbrida es $T_\theta(t)=T_a+e^{-kt}A_\theta(t)$, con restricciones apropiadas sobre $A_\theta$, o ajustar directamente el parámetro físico cuando se dispone del modelo. No se debe imponer una ley sin examinar si sus supuestos se cumplen (temperatura ambiente constante, ausencia de fuentes internas y transferencia aproximadamente lineal).

**Ejemplo 14.** Con $T_a=20$ °C, $A=60$ °C y $k=0.4\,\mathrm{min}^{-1}$, $T(5)=20+60e^{-2}\approx28.1201$ °C, $T(10)\approx21.0989$ °C. Si las entradas se expresan en segundos, $k$ debe cambiar a $0.4/60\,\mathrm{s}^{-1}$. Una red entrenada con minutos no puede recibir segundos sin la transformación correspondiente. En el laboratorio E se compara una MLP de dos capas ocultas con una base exponencial cuyo exponente se conoce. Esta última tiene una ventaja informativa deliberada: sirve como referencia física, no como comparación equitativa de capacidad estadística.

![Interpolación y extrapolación térmica](figuras/07-fisica.png)

El RMSE de la red fue 0.1402 °C dentro de 0–5 min y 1.2795 °C fuera (5–10 min). La base física obtuvo 0.0966 y 0.1528 °C. No garantiza que ese modelo sea correcto en un sistema real; muestra el beneficio de incorporar una forma funcional correcta en la simulación.

## 16. Diseño experimental y representaciones espurias

Una red de gran capacidad puede identificar unidades experimentales a partir de espectros, amplitudes de ruido, huellas electrónicas o identificadores. Una división aleatoria de ventanas de una misma planta permite que el modelo memorice la relación entre huella y etiqueta de tratamiento. Si el objetivo es predecir el estado de nuevas plantas, la unidad de partición es la planta y no la ventana. Ajusta el escalador, la selección de características y la arquitectura dentro de los datos de desarrollo. Una división por grupos solo es apropiada si el conjunto reservado contiene las condiciones de interés y suficientes grupos independientes; inspecciona la composición sin ajustar a los resultados de prueba. Para evolución temporal, separa también por fecha o experimento cuando sea relevante.

**Ejemplo 15.** 40 plantas, 20 ventanas por planta: hay 800 filas, pero no 800 plantas independientes. En el laboratorio F una MLP con identidad explícita alcanza 100 % de exactitud balanceada por ventanas y 53.36 % por unidades nuevas. El modelo que utiliza solo una señal débil obtiene 55 % y 57 %. La comparación utiliza divisiones diferentes, no un intervalo de confianza de la diferencia. Los identificadores se introdujeron deliberadamente para ilustrar la memorización; en datos reales las huellas pueden estar ocultas. La simulación no mide el rendimiento de un detector de estrés hídrico real.

![Evaluación por ventanas y por unidades](figuras/08-grupos.png)

## 17. Implementación reproducible y comprobaciones

Trabaja con `numpy.ndarray` y comprueba dimensiones antes de multiplicar. Para un lote de $n$ filas, `X @ W + b` debe tener forma `(n, d_out)`. Comprueba que los valores son finitos, que la salida tiene rango adecuado y que los parámetros se actualizan únicamente durante entrenamiento. Fija semillas para repetir experimentos, no para elegir retrospectivamente la que produce mejor métrica. En el laboratorio D se implementan las operaciones básicas con NumPy; en E y F se reutiliza `MLPRegressor` y `MLPClassifier` de Scikit-learn para ejemplos adicionales. PyTorch será introducido sistemáticamente después; en la clase actual no se requiere instalarlo. Guarda en un experimento real arquitectura, escalas, semilla, versión de bibliotecas, división de unidades y parámetros. La red no es solo el arreglo de pesos: también incluye las transformaciones de entrada y salida.

**Ejemplo 16.** Si $X$ tiene 10 filas de tres sensores, $W$ debe tener dimensión $3\times5$ para generar cinco activaciones. Un sesgo `(5,)` funciona; uno `(10,)` no representa un sesgo por unidad y puede producir error o broadcasting no deseado. Para clasificación binaria la salida de una capa de tamaño uno tiene forma `(10,1)`. Restar etiquetas de forma `(10,)` generaría una matriz `(10,10)` por broadcasting, no diez errores. Convierte etiquetas a `(10,1)` antes de calcular BCE. Una comprobación de formas evita una falla silenciosa que puede producir una función objetivo completamente diferente.

## 18. Laboratorios y proyecto integrador

En [laboratorio](laboratorio.ipynb) encontrarás seis prácticas: A perceptrón y XOR, B activaciones y propagación, C aproximación y profundidad, D MLP NumPy y gradientes, E enfriamiento, F dependencia. Repite A cambiando el orden de ejemplos; compara la cantidad de actualizaciones sin confundirla con el límite teórico. En C cambia la malla y relaciona la cota de error con el número de unidades. En D modifica la anchura usando solo una validación separada del entrenamiento y una prueba nueva. En E registra los errores en °C y examina si la predicción cumple el límite físico. En F documenta la independencia de grupos. El proyecto consiste en representar la respuesta de dos sensores a una interacción no lineal, comparar una regresión logística, una transformación física y una MLP, y explicar qué sucede al reservar unidades completas. Reporta supuestos, semilla, diagrama de arquitectura, número de parámetros, métricas, resultados negativos y limitaciones. No se exige un resultado superior: se exige una comparación válida. Resuelve [ejercicios](ejercicios.ipynb) y consulta [soluciones](soluciones.ipynb) después. La [evaluación](evaluacion.md) se califica sobre 20.

## 19. Formulario y errores frecuentes

| Concepto | Fórmula o criterio |
|---|---|
| Neurona | $z=w^Tx+b$, $h=a(z)$ |
| Perceptrón | $\tilde w\gets\tilde w+\eta y\tilde x$ si margen no positivo |
| Cota de errores | $M\leq (R/\gamma)^2$ con separación estricta |
| Capa por filas | $H_l=a_l(H_{l-1}W_l+b_l)$ |
| Parámetros | $\sum_l(d_{l-1}+1)d_l$ |
| ReLU | $r(z)=\max(0,z)$ |
| BCE estable | $\log(1+e^z)-yz$ |
| Softmax | $p_k=e^{z_k}/\sum_j e^{z_j}$ |
| Error interpolación | $\|f-g\|_\infty\leq \|f''\|_\infty h^2/8$ |

Errores frecuentes: confundir una capa oculta con una capa de salida, usar una activación lineal en todas las capas y esperar fronteras curvas, interpretar logits como probabilidades, confundir exactitud del entrenamiento con generalización, afirmar que la aproximación universal garantiza aprendizaje, omitir los sesgos al contar parámetros, olvidar la normalización dimensional, usar la prueba para decidir cuándo detener el entrenamiento, tratar ventanas correlacionadas como unidades independientes, atribuir significado físico a cada peso. Para diagnosticar una implementación comienza con un caso de una sola observación y calcula todos los valores a mano. Luego compara un lote con la evaluación separada de sus filas. Finalmente usa una prueba de gradiente cuando la función sea diferenciable. Si la pérdida no desciende, primero verifica el código, las escalas y las etiquetas antes de aumentar la red.

## 20. Glosario y cierre

**Preactivación:** transformación afín antes de aplicar la activación. **Activación:** valor no lineal de una unidad. **Capa oculta:** transformación intermedia no observada directamente. **Logit:** puntuación previa a la transformación probabilística. **Anchura:** número de unidades de una capa. **Profundidad:** número de capas según convención explícita. **Región afín:** conjunto donde el patrón ReLU permanece fijo. **Surrogate:** aproximación computacional de una relación física. **Parámetro:** peso o sesgo entrenable; **hiperparámetro:** decisión externa como ancho o tasa. **Backpropagation:** aplicación organizada de la regla de la cadena para calcular derivadas.

Antes de seguir, explica por escrito por qué una red puede representar XOR, por qué una red totalmente afín no puede hacerlo, qué distingue la demostración de existencia de la convergencia de un algoritmo y por qué la prueba debe usar unidades independientes. Si puedes resolver esos puntos y calcular una propagación a mano, estás listo para la Clase 37: entrenamiento de redes neuronales y backpropagation.
