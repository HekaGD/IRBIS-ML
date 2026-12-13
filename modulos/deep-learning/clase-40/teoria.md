# Clase 40 — Redes neuronales recurrentes: RNN, LSTM y GRU

Módulo III · Unidad 16 · Nivel universitario · 12–14 horas orientativas.

## 0. Ruta de aprendizaje

En la clase 39 aprendimos a reconocer patrones locales mediante convoluciones. Ahora estudiaremos sistemas cuya respuesta depende de una historia: un oscilador, una señal de un sensor o una secuencia de observaciones de un proceso biológico. El propósito no es solo usar una biblioteca, sino entender cómo una representación interna resume el pasado y cómo se ajusta mediante optimización. Recupera la regla de la cadena de la clase 37, el análisis espectral de la clase 7 y la validación por unidades de la clase 35. El texto principal es Zhang y colaboradores, capítulos 9 y 10; las aplicaciones físicas y deducciones ampliadas son propias.

Al finalizar podrás construir una RNN matricial, derivar sus gradientes, analizar la estabilidad de una recurrencia, distinguir las compuertas de LSTM y GRU, calcular parámetros, organizar lotes de secuencias y evaluar una predicción autónoma. Primero resuelve los ejemplos en papel; después ejecuta [laboratorio](laboratorio.ipynb), completa [ejercicios](ejercicios.ipynb) y contrasta con [soluciones](soluciones.ipynb). Reserva la [evaluación](evaluacion.md) para el final.

## 1. Secuencias, causalidad y estados

Una secuencia $x_1,\ldots,x_T$ no es necesariamente un conjunto de observaciones intercambiables. El orden contiene información: dos trayectorias pueden tener la misma media y distribución marginal y, sin embargo, una aumentar mientras otra disminuye. Un modelo de predicción causal usa solo información disponible en el instante de decisión. En probabilidades, la regla de la cadena permite escribir

$$p(x_{1:T})=p(x_1)\prod_{t=2}^T p(x_t\mid x_{1:t-1}).$$

La factorización no presupone independencia; cada término condiciona al pasado. Un modelo de Markov de orden $k$ sustituye ese historial por los últimos $k$ valores. Un modelo con estado latente utiliza una representación $h_t$ que se actualiza al recibir $x_t$. Si la dinámica física tiene estado completo, puede ser Markoviana en posición y velocidad aunque la posición por sí sola no lo sea. La RNN busca aprender una representación útil, no necesariamente las variables físicas verdaderas.

**Ejemplo 1.** Dos masas tienen la misma posición $x=0$ pero velocidades $+1$ y $-1$ m/s. Para un intervalo pequeño $\Delta t=0.01$ s, sus posiciones siguientes son aproximadamente $+0.01$ y $-0.01$ m. La posición instantánea es insuficiente para una predicción determinista. Una historia de dos posiciones permite aproximar la velocidad, pero el ruido de medición afecta esa estimación.

En clasificación de una secuencia completa (por ejemplo un pulso ya registrado) podemos usar toda la ventana. Para detección en línea no debemos acceder a muestras futuras, aunque estén disponibles en el archivo de datos. Esta diferencia define dos problemas estadísticos distintos.

## 2. Recurrencia lineal como sistema dinámico

Estudiemos primero un estado escalar con entrada externa:

$$h_t=a h_{t-1}+b x_t.$$

Sustituyendo repetidamente encontramos

$$h_t=a^t h_0+b\sum_{j=1}^{t}a^{t-j}x_j.$$

La respuesta al impulso es una potencia de $a$. Si $|a|<1$ el efecto de una perturbación pasada decrece; si $|a|>1$ puede crecer sin límite; $a$ negativo produce alternancia de signo. Para $0<a<1$ y muestreo uniforme $\Delta t$, la constante de decaimiento equivalente es $\tau=-\Delta t/\ln a$. Esto recuerda la respuesta libre de un circuito RC, pero en una red entrenada el coeficiente se estima en función de una pérdida y no debe identificarse automáticamente con una constante física.

**Ejemplo 2.** Con $h_0=0$, $a=0.5$, $b=1$, entradas $(1,2,3)$ producen $h=(1,2.5,4.25)$. Si invertimos el orden obtenemos $(3,3.5,2.75)$. Una media no distingue las secuencias, pero la recurrencia sí. Si $a=0.9$ y $\Delta t=0.01$ s, $\tau\approx0.0949$ s.

![Respuesta al impulso de distintas recurrencias](figuras/01-recurrencia.png)

En dimensión mayor escribimos en convención de vectores columna $h_t=A h_{t-1}+B x_t$. La solución es $A^th_0+\sum_{j=1}^t A^{t-j}Bx_j$. En una matriz diagonalizable, cada autovalor controla un modo. El radio espectral menor que uno garantiza decaimiento asintótico en dimensión finita, pero una matriz no normal puede tener crecimiento transitorio. No confundas autovalores con valores singulares: estos últimos controlan la amplificación de norma en un solo paso. La matriz de transición de un modelo no lineal varía con la trayectoria.

## 3. RNN sencilla y propagación hacia adelante

Usamos filas para observaciones como en clase 37. Sean $X_t\in\mathbb R^{B\times d}$, $H_t\in\mathbb R^{B\times m}$ y salida $O_t\in\mathbb R^{B\times q}$. Los pesos $W\in\mathbb R^{d\times m}$, $U\in\mathbb R^{m\times m}$, $V\in\mathbb R^{m\times q}$ permanecen iguales en todos los tiempos:

$$Z_t=X_tW+H_{t-1}U+\mathbf1 b^T,\qquad H_t=\tanh Z_t,$$
$$O_t=H_tV+\mathbf1 c^T.$$

Los estados iniciales suelen ser cero; pueden también aprenderse o venir de una observación previa. El mismo estado se procesa paso a paso, de modo que el coste de una capa recurrente crece linealmente con la longitud de la secuencia. Una RNN es una composición profunda desenrollada en el tiempo, con pesos compartidos. En una red de capas recurrentes apiladas, el estado de la primera capa sirve de entrada a la siguiente en cada instante; profundidad espacial y profundidad temporal son nociones diferentes.

**Ejemplo 3.** Una neurona con $W=1$, $U=0.5$, $b=0$, $h_0=0$ y entradas $(1,0)$ genera $h_1=\tanh(1)\approx0.7616$ y $h_2=\tanh(0.3808)\approx0.3634$. El estado conserva parte de una entrada que ya no está presente. Si se reinicia a cero antes del segundo instante se pierde la dependencia.

## 4. Arquitecturas de salida, parámetros y costo

En many-to-one usamos el último estado válido o una agregación temporal para producir una etiqueta de la secuencia completa. En many-to-many alineado generamos una salida por instante (por ejemplo temperatura a un paso). En una tarea autoregresiva, una salida se usa como entrada futura. Estas decisiones son independientes del tipo de celda. Para regresión usamos salida afín, para clasificación binaria un logit con BCE y para clases múltiples logits con entropía cruzada.

Con un sesgo por bloque afín, una RNN simple tiene $m(d+m+1)$ parámetros recurrentes y $q(m+1)$ de lectura. LSTM requiere cuatro bloques y GRU tres. PyTorch usa dos vectores de sesgo por bloque, correspondientes a entrada y recurrencia, por lo que los conteos son $g m(d+m+2)+q(m+1)$ con $g=1,4,3$ respectivamente. No es necesario que cada instante tenga parámetros propios. El coste dominante por secuencia es de orden $T m(d+m)$ por bloque, más el costo de lectura. Guardar estados y activaciones para el backward requiere memoria proporcional a $TBm$ por bloque, además de pesos y gradientes.

**Ejemplo 4.** Con entrada escalar, estado 16 y lectura escalar, PyTorch usa $16(1+16+2)+17=321$ parámetros para RNN, $4(304)+17=1233$ para LSTM y $3(304)+17=929$ para GRU. Igual ancho no significa igual número de parámetros. Una comparación justa debe explicar si controla ancho, parámetros, tiempo o presupuesto de búsqueda.

## 5. Pérdida temporal y máscaras

Sea $M_{tb}$ una máscara de validez (uno para un paso observado, cero para padding). Para un error cuadrático con medio factor y suma sobre salidas, definimos

$$J=\frac{1}{2N}\sum_{t,b} M_{tb}\|O_{tb}-Y_{tb}\|^2,\qquad N=\sum_{t,b}M_{tb}.$$

El adjunto de salida $D_t$ contiene $M_{tb}(O_{tb}-Y_{tb})/N$ en cada fila. Con longitudes iguales $N=TB$. Si solo interesa la salida final, la máscara de pérdida puede seleccionar el último instante válido. No confundas máscara de pérdida con máscara de actualización del estado: para una secuencia corta seguida de padding, el estado puede seguir cambiando aunque no haya pérdida. Usa el índice del último estado válido, una secuencia empaquetada o una regla explícita de conservación del estado. Si se usa clasificación por mayoría a nivel de unidad, el peso de las unidades puede diferir del peso por token; el objetivo debe concordar con el estimando científico.

**Ejemplo 5.** Dos secuencias tienen longitudes 2 y 4, con pérdidas válidas $(1,3)$ y $(2,2,2,6)$. El promedio por instante es $16/6=2.667$; el promedio por secuencia es $(2+3)/2=2.5$. Si el objetivo es tratar por igual a dos sensores, el segundo criterio puede ser preferible. No se deben contar los ceros artificiales del padding como observaciones reales.

## 6. BPTT: derivación matricial

Backpropagation through time (BPTT) aplica la regla de la cadena al grafo desenrollado. Definimos $E_t=\partial J/\partial Z_t$ y usamos la convención fila. La contribución al estado proviene de la lectura presente y de la recurrencia siguiente:

$$\frac{\partial J}{\partial H_t}=D_tV^T+E_{t+1}U^T.$$

La derivada de tanh es $1-\tanh^2z$. Por tanto, con $E_{T+1}=0$,

$$E_t=(D_tV^T+E_{t+1}U^T)\odot(1-H_t^2).$$

Dado que el diferencial de la transformación afín contiene $X_t\,dW+H_{t-1}\,dU+\mathbf1\,db^T$, el producto interno de Frobenius con $E_t$ genera las contribuciones a los gradientes. Sumarlas es imprescindible porque un peso se utiliza en todos los instantes. Así:

$$\nabla_W J=\sum_t X_t^T E_t,\qquad \nabla_U J=\sum_t H_{t-1}^T E_t,$$
$$\nabla_b J=\sum_t E_t^T\mathbf1,\quad \nabla_V J=\sum_t H_t^TD_t,\quad \nabla_c J=\sum_t D_t^T\mathbf1.$$

La derivada respecto a la entrada es $E_tW^T$ y la del estado inicial es $E_1 U^T$. La división por el número de términos válidos ya está incorporada en $D_t$; no vuelvas a dividir los gradientes. Si se añade penalización cuadrática, suma su derivada una sola vez por parámetro, no por instante. Para obtener una implementación general, el adjunto que viene de la siguiente capa también se agrega antes de multiplicar por la derivada local.

**Ejemplo 6.** En una recurrencia lineal con $x=(1,2,0)$, $h_0=0$, $a=0.5$, se tiene $h_3=a^2+2a=1.25$. Para $J=(h_3-2)^2/2$, el gradiente es $(h_3-2)(2a+2)=-2.25$. Si solo derivaras el último uso de $a$, perderías el camino que atraviesa el estado anterior. Comprueba este cálculo con el ejercicio 3.

![Gradientes de BPTT y adjuntos por instante](figuras/02-bptt.png)

El laboratorio B verifica 33 parámetros mediante diferencias finitas centrales, obteniendo error relativo $3.83\times10^{-11}$. Es una comprobación local de la implementación, no una prueba formal de su corrección en todas las configuraciones. Las diferencias finitas se utilizan para diagnóstico, no para entrenamiento de redes grandes, porque su coste aumenta con cada parámetro.

## 7. Productos de Jacobianos y memoria

Con vectores columna, el Jacobiano local es $J_t=\operatorname{diag}(1-h_t^2)U^T$ bajo nuestra convención de pesos. Para un retardo de $k$,

$$\frac{\partial h_t}{\partial h_{t-k}}=J_tJ_{t-1}\cdots J_{t-k+1}.$$

La norma espectral es submultiplicativa, de modo que si todos los factores tienen norma a lo sumo $c<1$, la norma del producto queda acotada por $c^k$. Es una condición suficiente de desvanecimiento, no necesaria. Si los factores tienen norma mayor que uno no se deduce necesariamente explosión: la dirección que se amplifica puede cambiar entre pasos. Tanh saturada produce derivadas cercanas a cero y puede dificultar el aprendizaje a largo plazo. La inicialización ortogonal puede ayudar a controlar la parte lineal, pero no elimina el efecto de las activaciones.

**Ejemplo 7.** Una ruta escalar con retención $0.9$ pierde casi toda su influencia después de 80 pasos: $0.9^{80}\approx0.0002185$. Con $0.99$ conserva $0.4475$. Si el intervalo de muestreo se reduce a la mitad, la misma duración física implica el doble de pasos; el mismo factor por paso representa una memoria física diferente.

![Productos escalares de Jacobianos](figuras/03-gradientes.png)

## 8. BPTT truncado y clipping

Para una señal muy larga, BPTT completo puede ser costoso. Dividimos la secuencia en bloques contiguos de longitud $K$ y transmitimos el valor del estado entre bloques, pero detenemos el grafo de derivación en las fronteras. En PyTorch esto corresponde a `detach()` del estado (y de la celda LSTM). El forward puede conservar información de antes del bloque, pero el gradiente del bloque no asigna crédito a operaciones anteriores. Esto introduce sesgo respecto al gradiente completo. Reiniciar el estado a cero es una decisión diferente y destruye el valor de memoria. Si los bloques pertenecen a unidades distintas, reiniciar es necesario para evitar contaminar una secuencia con otra.

Clipping global de norma usa $g'=g\min(1,c/\|g\|)$ para $g\ne0$. Controla la magnitud de actualizaciones grandes, conserva la dirección del gradiente previo al optimizador y no reconstruye gradientes desaparecidos. Con Adam la actualización final puede tener otra norma por su reescalado adaptativo.

**Ejemplo 8.** Para $g=(3,4)$ y límite $c=2$, obtenemos $(1.2,1.6)$. Si el gradiente es $(0.00001,0)$, no se modifica. Una serie de normas constantemente recortadas puede indicar una tasa excesiva, escala inadecuada o dinámica inestable. Registra las normas antes de recortar y no uses clipping como sustituto del diagnóstico.

## 9. LSTM: memoria aditiva y compuertas

La Long Short-Term Memory añade un estado de celda $C_t$ y un estado visible $H_t$. Con matrices concatenadas $S_t=[X_t,H_{t-1}]$, escribimos

$$I_t=\sigma(S_tW_i+b_i),\quad F_t=\sigma(S_tW_f+b_f),\quad O_t=\sigma(S_tW_o+b_o),$$
$$G_t=\tanh(S_tW_g+b_g),$$
$$C_t=F_t\odot C_{t-1}+I_t\odot G_t,\qquad H_t=O_t\odot\tanh C_t.$$

Aquí $O_t$ es compuerta de salida, no el logit de lectura de las secciones anteriores. Las sigmoides producen factores entre cero y uno. La compuerta de olvido modula la memoria previa; la de entrada escribe información; la de salida decide qué parte del contenido exponer. La celda puede acumular magnitudes mayores que uno, mientras que el estado oculto está acotado en valor absoluto por uno. Las compuertas no son reglas manuales: son funciones aprendidas de la entrada y estado previo.

**Ejemplo 9.** Si $c_{t-1}=2$, $f=0.9$, $i=0.25$, $g=-0.8$, $o=0.5$, entonces $c_t=1.8-0.2=1.6$ y $h_t=0.5\tanh(1.6)\approx0.4608$. Una celda puede almacenar un valor grande mientras la lectura permanece pequeña. El significado de una coordenada no está determinado por el nombre de la compuerta.

## 10. Ruta directa del gradiente en LSTM

Al mantener las compuertas fijas, el diferencial directo de $C_t$ respecto a $C_{t-1}$ es $\operatorname{diag}(F_t)$. Desenrollando, la contribución directa tras $k$ pasos es el producto elemento a elemento de las compuertas de olvido. Si las compuertas son cercanas a uno, esa ruta conserva gradientes mejor que una sucesión de tanh saturadas. Pero el Jacobiano total incluye caminos a través de $H_{t-1}$, los pesos de las compuertas y la derivada de la lectura. No se puede afirmar que todo gradiente de una LSTM sea exactamente el producto de los factores de olvido, ni que sea inmune a problemas de optimización.

Para derivar el backward local considera adjuntos entrantes $u_h,u_c$ del estado visible y de celda. La operación $H=O\odot\tanh C$ aporta $u_h\odot\tanh C$ a la compuerta de salida, y el adjunto de celda se actualiza a $v_c=u_c+u_h\odot O\odot(1-\tanh^2 C)$. De $C=F\odot C_{prev}+I\odot G$ se obtienen adjuntos $v_c\odot C_{prev}$ para $F$, $v_c\odot G$ para $I$, $v_c\odot I$ para $G$ y $v_c\odot F$ para la celda previa. Cada uno atraviesa su activación y transformación afín; las cuatro contribuciones a $S$ deben sumarse. Esta estructura es exactamente la regla de la cadena estudiada antes, ahora con ramas multiplicativas.

**Ejemplo 10.** Un recuerdo unitario con $f=0.97$ y ninguna escritura posterior queda reducido a $0.97^{25}\approx0.467$. Con un sesgo inicial de olvido $b_f=2$ y otras contribuciones nulas, $f=\sigma(2)\approx0.881$. Un sesgo favorable no garantiza una memoria de cientos de pasos; las entradas y estados modifican las compuertas durante el entrenamiento.

![Escritura y retención prescritas en celda y estado](figuras/04-compuertas.png)

## 11. GRU: actualización y reinicio

La Gated Recurrent Unit combina el estado oculto y la memoria. Usamos la convención de Zhang en la que $Z_t$ representa retención:

$$R_t=\sigma(X_tW_r+H_{t-1}U_r+b_r),\quad Z_t=\sigma(X_tW_z+H_{t-1}U_z+b_z),$$
$$\tilde H_t=\tanh(X_tW_h+(R_t\odot H_{t-1})U_h+b_h),$$
$$H_t=Z_t\odot H_{t-1}+(1-Z_t)\odot\tilde H_t.$$

Cuando $Z$ es próximo a uno el estado anterior domina; cuando es próximo a cero domina el candidato. $R$ regula el uso del estado anterior para construir el candidato. No confundas las dos compuertas: reiniciar el candidato no borra necesariamente la memoria si la actualización conserva el estado. Algunos textos usan $z$ para el peso del candidato; traduce la ecuación, no el nombre. PyTorch conserva la convención de retención pero aplica el reset después de la transformación recurrente del candidato, incluyendo su sesgo recurrente. Estas dos formulaciones no son algebraicamente idénticas en general. Si implementas una celda propia y comparas pesos con una biblioteca, comprueba el orden de compuertas, sesgos y posición del reset.

**Ejemplo 11.** Con $h_{prev}=-0.5$, $z=0.8$ y candidato $0.7$, el resultado es $-0.4+0.14=-0.26$. Si $z=0$, el resultado es $0.7$. Si ambos estados inicial y candidato pertenecen a $[-1,1]$, la interpolación permanece en ese intervalo. La LSTM no impone esa cota a su celda interna.

## 12. Comparación, capacidad y tarea de memoria

RNN simple tiene menor costo y puede aprender dependencias relevantes cuando el horizonte es moderado o la dinámica es favorable. LSTM aporta memoria separada, GRU simplifica esa arquitectura. Los tres modelos comparten pesos a lo largo del tiempo y, a diferencia de una convolución temporal de longitud fija, pueden recibir secuencias de longitud variable. Una red bidireccional combina información pasada y futura; es válida para análisis retrospectivo de una señal completa, no para una predicción causal que debe emitirse antes de observar el futuro. Una salida bidireccional en el último índice tampoco resume necesariamente ambas direcciones completas; utiliza estados finales adecuados.

El laboratorio F compara tres celdas con ancho 16, 1600 secuencias independientes de 35 pasos y un símbolo inicial que determina la etiqueta. El resto es ruido independiente. Se reservan 1000 secuencias para entrenamiento, 300 para validación y 300 para prueba. Se utiliza Adam, clipping y selección por BCE de validación. Las tres celdas alcanzaron exactitud balanceada 1 en prueba en una ejecución, con 321, 1233 y 929 parámetros respectivamente. No se concluye que una arquitectura sea siempre mejor ni que la tarea mida toda la capacidad de memoria. Aumentar el horizonte, variar amplitud del símbolo o probar múltiples semillas constituyen extensiones razonables.

![Curvas de validación y prueba de la tarea de memoria](figuras/08-memoria.png)

**Ejemplo 12.** Si una tarea consiste en detectar el signo de la primera muestra y se conoce explícitamente ese mecanismo, un clasificador que lee esa muestra es un control trivial perfecto. Si una red compleja falla frente a ese control, la dificultad está en el aprendizaje de la dependencia, no en una ausencia de información en los datos. Si todas las redes aciertan, no hay evidencia de ventaja relativa en exactitud para esa configuración.

## 13. Predicción de un paso y rollout autónomo

Un modelo autoregresivo estima $x_{t+1}$ a partir de valores previos. Durante entrenamiento podemos alimentar observaciones verdaderas (teacher forcing en modelos secuenciales generativos); durante predicción autónoma algunas entradas proceden de las propias salidas. El error puede propagarse y cambiar la distribución de estados que visita el modelo. No confundas error de un paso usando mediciones reales con error a horizonte largo sin mediciones. En un sistema lineal con transición $A$, una perturbación inicial $e_0$ se propaga como $A^t e_0$; si hay error de modelo en cada paso, aparece una suma de términos propagados. Un error local pequeño puede acumularse considerablemente incluso si la dinámica es estable.

**Ejemplo 13.** Para $x_{t+1}=x_t+1$ y un predictor $\hat x_{t+1}=x_t+0.98$, el error absoluto de un paso es 0.02. Tras 100 pasos autónomos desde el mismo inicio el error es 2. El RMSE por horizonte y el error acumulado responden a preguntas distintas. En forecasting real, toda transformación y selección del modelo debe hacerse sin consultar datos posteriores al origen de predicción.

## 14. Aplicación: oscilador amortiguado y modelo AR(2)

Para $x(t)=Ae^{-\alpha t}\cos(\omega t+\phi)$, al muestrear en intervalos $\Delta t$, las dos raíces complejas de la recurrencia son $r_\pm=e^{(-\alpha\pm i\omega)\Delta t}$. El polinomio característico es $(z-r_+)(z-r_-)=z^2-2e^{-\alpha\Delta t}\cos(\omega\Delta t)z+e^{-2\alpha\Delta t}$. Obtenemos la ley exacta sin ruido:

$$x_{k+2}=2e^{-\alpha\Delta t}\cos(\omega\Delta t)x_{k+1}-e^{-2\alpha\Delta t}x_k.$$

La posición no es Markov de primer orden, pero el par de posiciones consecutivas determina la evolución ideal. Una RNN puede representar esta dinámica con estado suficiente; no es necesario usar una red grande cuando la ley física es conocida. El ajuste por mínimos cuadrados a posiciones ruidosas introduce ruido también en los regresores, lo cual puede sesgar los coeficientes. No se trata simplemente de ruido aditivo en la respuesta independiente del diseño.

**Ejemplo 14.** Para $\alpha=0.22$ s$^{-1}$, $\omega=2.8$ rad/s y $\Delta t=0.05$ s, los coeficientes son aproximadamente $1.95877$ y $-0.97824$. En el laboratorio D, ajustando 24 trayectorias ruidosas, obtenemos $1.78084$ y $-0.80273$. El módulo de las raíces estimadas es menor que el verdadero, de modo que el ajuste amortigua demasiado rápido. Ocho trayectorias se reservaron para prueba y ocho para posibles estudios de validación (no se ajustaron hiperparámetros en esta práctica).

![Predicción autónoma de una trayectoria reservada](figuras/05-oscilador.png)

![Error por horizonte temporal](figuras/06-horizonte.png)

El RMSE de un paso fue 0.02465, mientras el rollout autónomo obtuvo 0.26789. Con los coeficientes físicos verdaderos y las mismas dos observaciones iniciales ruidosas, el RMSE autónomo fue 0.02451. La referencia física tiene ventaja deliberada: conoce el mecanismo generador. No se compararon directamente una LSTM y un AR(2) en este experimento. La conclusión es que un diagnóstico de horizonte es indispensable, no que una red recurrente sea inferior al AR(2).

## 15. Secuencias de longitud irregular y preprocesamiento

En mediciones acústicas y biológicas, la tasa de muestreo, longitud y disponibilidad de las observaciones varían. Una RNN estándar actualiza su estado una vez por muestra, no una vez por segundo. Si los intervalos son irregulares, incorporar $\Delta t$ como entrada, usar una representación continua o construir un modelo físico con transición dependiente del tiempo puede ser necesario. Interpolar una señal antes de dividir los datos puede usar información futura inadvertidamente. Debemos indicar si el procesamiento es causal, si se aplican filtros bidireccionales y si las ventanas se solapan.

Ajusta medias y desviaciones usando únicamente entrenamiento. Para un evento acústico, una secuencia puede contener amplitudes, energía en bandas o espectrogramas resumidos; cada canal debe tener unidades o una normalización definida. Evita una normalización por ventana que elimine precisamente la amplitud absoluta si esta es la variable física de interés. Cuando el silencio es información, no lo confundas con padding; usa una máscara independiente de los valores.

**Ejemplo 15.** Una ventana de 128 muestras a 20 kHz dura 6.4 ms. Una segunda de 128 muestras a 40 kHz dura 3.2 ms. Aunque las formas de los tensores son idénticas, representan distintas escalas temporales. Remuestrear con filtrado antialiasing o proporcionar la frecuencia de muestreo son decisiones físicas, no solo informáticas.

## 16. Generalización por unidades y prevención de fugas

Si hay veinte ventanas por planta, la unidad experimental es la planta, no necesariamente cada ventana. Ventanas de la misma planta comparten sensores, condiciones y posibles huellas individuales. Una división aleatoria por ventanas permite memorizar esa identidad sin recuperar el tratamiento. En el laboratorio E, un KNN de control con huellas sintéticas independientes de la etiqueta logró exactitud balanceada 1 por ventanas y 0.56 de media en validación agrupada. El diagnóstico no es un ensayo de una RNN; ilustra una fuga que cualquier modelo flexible puede aprovechar. El número de unidades, no el de ventanas, determina la evidencia independiente para inferencias sobre plantas nuevas.

![Comparación de divisiones por ventanas y unidades](figuras/07-grupos.png)

**Ejemplo 16.** Con 40 plantas, veinte ventanas cada una, se separan 24/8/8 plantas para entrenamiento, validación y prueba. Todas las ventanas de cada planta quedan en la misma partición. Si se desea predecir tiempos futuros dentro de una planta conocida, se define una segunda evaluación cronológica con un intervalo de separación suficiente para evitar que ventanas de entrada y objetivos se solapen entre particiones. Las dos evaluaciones responden a objetivos diferentes y no se deben mezclar sus métricas.

## 17. Implementación con PyTorch

El laboratorio F reutiliza PyTorch opcional de clase 38, en CPU. Con `batch_first=True`, el tensor de entrada tiene forma `(B,T,d)`, la salida de `nn.GRU` o `nn.RNN` tiene forma `(B,T,m)` para una capa unidireccional, y los estados finales tienen forma `(num_layers,B,m)`. LSTM devuelve además la celda final. Para una secuencia sin padding:

```python
from torch import nn
rnn = nn.GRU(1, 16, batch_first=True)
head = nn.Linear(16, 1)
# x: tensor (B,T,1)
# states, h_final = rnn(x)
# logits = head(states[:, -1]).squeeze(-1)
```

En clasificación binaria usa `BCEWithLogitsLoss` directamente con logits y etiquetas flotantes. Para inferencia aplica sigmoide cuando requieras probabilidades, no antes de la pérdida. El entrenamiento debe ejecutar `zero_grad`, forward, loss, backward, clipping opcional y `step` en ese orden. Para validación utiliza `eval` y `no_grad`; guarda una copia del mejor checkpoint, no una referencia mutable. Registra versiones, semillas, formas de entrada y duración de la secuencia. No se necesita una GPU para estas prácticas. Si ya instalaste PyTorch, reutiliza el entorno de la clase 38; si no, las primeras cinco prácticas se pueden ejecutar sin él.

## 18. Laboratorios y proyecto

A: comprueba respuesta al impulso y orden de entradas. B: implementa forward y BPTT; cambia el ancho y verifica gradientes. C: analiza decaimiento de rutas y compuertas prescritas; explica qué parte del Jacobiano se ha omitido. D: reproduce el oscilador y aumenta ruido o duración, manteniendo trayectorias de prueba intactas. E: compara particiones y reporta los cinco folds agrupados. F: ejecuta RNN, LSTM y GRU; compara parámetros, curvas y error reservado. En una extensión opcional, utiliza horizontes 10, 35 y 100, selecciona hiperparámetros con validación y repite cinco semillas. No elijas la mejor semilla por prueba. El proyecto requiere un control físico, documentación de causalidad, métricas por horizonte o unidad y discusión de límites. Consulta la rúbrica de evaluación.

## 19. Formulario y errores frecuentes

- Recurrencia lineal: $h_t=a^th_0+\sum_{j=1}^t a^{t-j} b x_j$.
- RNN: $H_t=\tanh(X_tW+H_{t-1}U+b)$; BPTT suma gradientes por tiempo.
- LSTM: $C_t=F_t\odot C_{t-1}+I_t\odot G_t$; GRU: $H_t=Z_t\odot H_{t-1}+(1-Z_t)\odot\tilde H_t$.
- No confundir ruta directa con Jacobiano total; clipping con solución del desvanecimiento; `detach` con reiniciar el estado; igualdad de ancho con igualdad de parámetros; predicción de un paso con rollout; ruido independiente con unidades independientes.
- Un resultado perfecto en un generador sintético no valida automáticamente un detector físico. Las compuertas no son mediciones directas de memoria biológica. El estado latente puede no ser identificable.

## 20. Cierre y autoevaluación

Explica sin código por qué una RNN es profunda en el tiempo, por qué la memoria puede desaparecer y cómo una ruta aditiva mejora la propagación. Deduce los gradientes de una RNN sencilla con un objetivo final y compara la estructura con las ecuaciones de LSTM. Distingue clasificación retrospectiva de detección causal, y diseña una evaluación independiente. Si todavía confundes las convenciones de GRU, vuelve a la ecuación de mezcla y verifica los límites $z=0$ y $z=1$. Si el modelo predice bien un paso pero falla a largo horizonte, analiza dinámica, ruido y distribución de entradas antes de añadir capas. En la clase siguiente estudiaremos conexiones residuales y redes de grafos, donde compartir parámetros y acumular adjuntos por múltiples rutas volverán a ser esenciales.
