# Clase 39 — Redes neuronales convolucionales (CNN): convolución, filtros y pooling

**Módulo III · Unidad 15 · 12–14 horas sugeridas.** Prerrequisitos: álgebra lineal, optimización, backpropagation y regularización (clases 5–12 y 36–38). Lecturas base: Prince, capítulo 10, §§10.1–10.3; Zhang et al., capítulo 7, §§7.1–7.5. Las deducciones, ejemplos y experimentos de física que acompañan estas lecturas son desarrollos didácticos originales. Usaremos índices desde cero y la convención de tensores NCHW (lote, canales, altura, anchura).

## 0. Ruta de aprendizaje

Al terminar deberías poder calcular una salida convolucional a mano, distinguirla de la convolución matemática, predecir las dimensiones de todos los tensores y justificar la reducción de parámetros frente a una red densa. También debes poder derivar el backward de un kernel compartido, distinguir equivariancia de invariancia y reconocer cuándo el submuestreo compromete una medición. La meta no consiste en memorizar nombres de capas: queremos saber qué supuesto físico o estadístico representa cada operación.

Distribuye el trabajo en cuatro horas de lectura y deducciones, dos de ejemplos, cuatro de laboratorio y dos de ejercicios y evaluación. Realiza las prácticas A–E con NumPy y SciPy; la práctica F usa PyTorch CPU opcional, ya introducido en la clase anterior. Si no está instalado, el notebook ofrece un control analítico que no requiere esa biblioteca. Al finalizar, relaciona los resultados con la óptica de Fourier y diseña una evaluación por unidades experimentales. No tomes las cifras de una simulación como evidencia experimental de laboratorio real.

## 1. Del MLP a una red convolucional

En una capa densa, cada neurona recibe todas las coordenadas de la entrada. Una imagen de 256 por 256 píxeles tiene 65 536 características incluso si solo medimos una intensidad por píxel. Conectar estas características a 1024 neuronas necesita más de 67 millones de pesos. Pero en una imagen física, un borde no suele requerir conocer todos los píxeles: se identifica mediante diferencias locales. Además, si desplazamos una discontinuidad unos píxeles, su definición física no cambia. Es razonable aplicar la misma regla de detección en posiciones diferentes.

Esta idea introduce dos restricciones en la arquitectura: **localidad**, porque cada salida depende de una región limitada, y **compartición de parámetros**, porque la misma combinación de pesos se aplica en múltiples posiciones. Estas restricciones reducen el espacio de funciones que podemos representar y constituyen un sesgo inductivo. Si las relaciones locales y la repetición espacial son realmente útiles, pueden favorecer la eficiencia estadística. Si el objetivo requiere conocer posiciones absolutas, quizá sean insuficientes. No todo problema admite la misma simetría: la posición de una grieta respecto al soporte de una viga, por ejemplo, puede importar tanto como la presencia de la grieta.

Una CNN es una red formada principalmente por capas convolucionales, funciones no lineales y operaciones de cambio de resolución. Una convolución por sí sola es lineal respecto a la entrada si no tiene sesgo; con sesgo es afín. Las activaciones permiten combinar detectores elementales y construir representaciones no lineales, exactamente como vimos en la Clase 36.

**Ejemplo resuelto 1.** Para una imagen monocanal de 32 por 32 y una salida con 16 mapas del mismo tamaño, una capa densa tendría $(1024+1)16384=16\,793\,600$ parámetros. Una capa convolucional de 16 filtros de 3 por 3 necesita $16(9+1)=160$. La reducción no es gratuita: hemos restringido la conectividad y obligado a que todas las posiciones utilicen los mismos pesos. Ambas capas producen el mismo número de salidas, pero no representan la misma familia de transformaciones.

## 2. Convolución discreta y correlación cruzada

En procesamiento de señales, la convolución discreta de dos secuencias es

$$ (x*k)[n]=\sum_{m\in\mathbb Z}x[n-m]k[m]. $$

Un sistema lineal e invariante en el tiempo queda determinado por su respuesta al impulso bajo las condiciones habituales de existencia de la suma. Si la señal se descompone en impulsos desplazados, la linealidad y la invariancia permiten reconstruir la respuesta como la suma ponderada de respuestas desplazadas. Esta es la razón por la cual la convolución es tan natural en la física: representa la acción de un filtro lineal. Para señales reales, la correlación cruzada que se usa en CNN se puede escribir

$$ y[i]=\sum_{a=0}^{k-1}w[a]x[i+a]. $$

En este caso, se recorre una ventana de izquierda a derecha sin invertir los pesos. En dos dimensiones, con un filtro de altura $k_h$ y anchura $k_w$:

$$ y[i,j]=\sum_{a=0}^{k_h-1}\sum_{b=0}^{k_w-1}w[a,b]x[i+a,j+b]. $$

La salida de una convolución matemática en modo válido coincide con la correlación con el kernel invertido en ambos ejes. Para kernels simétricos ambas coinciden; para filtros de derivada pueden tener signo opuesto. Cuando se aprenden pesos libremente, la inversión es una reparametrización y no cambia la familia de filtros representables. Pero al transferir un filtro conocido de física a una biblioteca, la convención sí es decisiva.

**Ejemplo resuelto 2.** Para $x=(1,3,2,5)$ y $w=(2,-1)$, las correlaciones válidas son $2(1)-3=-1$, $2(3)-2=4$, $2(2)-5=-1$. Al invertir el kernel tenemos $(-1,2)$ y obtenemos $(5,1,8)$. Por tanto, no basta con decir que ambos procedimientos son idénticos.

**Ejemplo resuelto 3.** El laboratorio A utiliza una matriz de 3 por 3 con valores del 1 al 9 en orden de filas y un kernel de filas $(1,2)$ y $(-1,0)$. En la primera ventana, el producto interno es $1+4-4+0=1$. En la siguiente es $2+6-5=3$. El resultado completo de correlación es de filas $(1,3)$ y $(7,9)$; la convolución invertida da $(11,13)$ y $(17,19)$.

![Correlación y convolución con los mismos datos](figuras/01-correlacion.png)

## 3. Filtros físicos, derivadas y respuesta en frecuencia

Un filtro de promedio de tres muestras tiene pesos $(1/3,1/3,1/3)$. Su suma es uno, por lo que preserva una señal constante en el interior. En cambio, un filtro de primera diferencia tiene suma cero y anula constantes. Si $x_i=f(ih)$ con paso espacial $h$, la diferencia centrada $(x_{i+1}-x_{i-1})/(2h)$ aproxima la derivada primera; por expansión de Taylor el término dominante del error es de orden $h^2$ si existen las derivadas requeridas. El kernel tiene dimensiones de inverso de longitud; un filtro aprendido no necesariamente mantiene esta interpretación dimensional.

En dos dimensiones, el Laplaciano discreto de cinco puntos aproxima la suma de derivadas segundas con el kernel

$$ \frac{1}{h^2}\begin{pmatrix}0&1&0\\1&-4&1\\0&1&0\end{pmatrix}. $$

Para una malla rectangular con pasos diferentes hay que usar factores distintos en cada eje. No conviene aplicar un Laplaciano isotrópico a píxeles que representan resoluciones físicas diferentes sin considerar esa geometría. El operador Sobel combina diferencia y suavizado; su versión horizontal detecta cambios a lo largo de la coordenada horizontal, es decir, resalta bordes aproximadamente verticales. Los filtros de borde pueden amplificar ruido de alta frecuencia. Un filtro suave reduce parte del ruido, pero también puede borrar una estructura pequeña.

Si la entrada es una onda compleja $x[n]=e^{i\omega n}$, sustituir en la correlación produce $y[n]=e^{i\omega n}\sum_a w[a]e^{i\omega a}$. La suma define una respuesta en frecuencia; con la convención de convolución aparece el signo negativo en el exponente. El módulo indica la ganancia de cada frecuencia, y la fase indica su desplazamiento. Un filtro de promedio de longitud dos tiene módulo $|\cos(\omega/2)|$, que se anula en Nyquist. No constituye, sin embargo, un paso bajo ideal.

**Ejemplo resuelto 4.** Para una señal constante de 4 V, el promedio devuelve 4 V y la diferencia devuelve cero, salvo efectos de borde. Si el paso de una malla es 0.01 m y se mide un incremento de 0.2 V entre muestras separadas 0.02 m, la diferencia centrada estima 10 V/m. Un kernel de enteros sin dividir por la separación no representa directamente esa derivada.

![Respuesta de filtros a una apertura cuadrada con ruido](figuras/02-filtros.png)

## 4. Padding y condiciones de frontera

Una ventana válida no puede extenderse más allá de la entrada. Para mantener una resolución deseada podemos agregar valores ficticios a ambos lados: el padding. Con padding cero suponemos una extensión nula; con extensión circular conectamos extremos; con reflexión reproducimos valores interiores según una convención concreta; con réplica repetimos el valor extremo. Estas alternativas son distintas condiciones de frontera y pueden introducir resultados incompatibles con el fenómeno si se eligen sin criterio.

Si observamos una muestra uniforme de intensidad no nula, una diferencia en el borde de la imagen con padding cero no implica la presencia de una interfaz física. El filtro detecta la transición hacia los ceros artificiales. Una simulación periódica admite naturalmente padding circular, pero la periodicidad sería incorrecta para una cámara con bordes independientes. En una señal temporal causal tampoco conviene utilizar datos futuros: un padding apropiado y una ventana orientada hacia el pasado permiten evitar esa fuga. Padding simétrico no es sinónimo de causalidad.

**Ejemplo resuelto 5.** Entrada $(2,2,2)$, kernel $(-1,0,1)$, padding de un cero a ambos lados. Las salidas son $(2,0,-2)$: dos bordes artificiales. Usando extensión periódica todas las salidas son cero. La diferencia surge únicamente de la extensión elegida y no de cambios en los datos reales.

## 5. Stride, dilatación y dimensiones de salida

El stride $s$ especifica la distancia entre inicios de ventanas. La dilatación $d$ separa las posiciones muestreadas dentro del kernel. Un filtro con $k$ elementos y dilatación $d$ cubre una extensión efectiva

$$ k_{\mathrm{ef}}=1+d(k-1). $$

Si una entrada tiene longitud $n$, padding izquierdo $p_L$ y derecho $p_R$, el último inicio válido $is$ debe cumplir $is+k_{\mathrm{ef}}\leq n+p_L+p_R$. Los índices comienzan en cero, por lo que la cantidad de valores de $i$ es

$$ n_{\mathrm{out}}=1+\left\lfloor\frac{n+p_L+p_R-d(k-1)-1}{s}\right\rfloor. $$

Se requiere que la extensión efectiva no supere la entrada extendida. En dos dimensiones aplicamos la fórmula por separado. Si no hay divisibilidad exacta, las últimas posiciones pueden quedar sin visitar; no debemos redondear al entero más cercano. Para stride uno y kernel efectivo impar, un padding simétrico de $(k_{\mathrm{ef}}-1)/2$ conserva la dimensión. Para tamaño par puede requerirse padding asimétrico. Las bibliotecas pueden definir modos de padding especiales, pero debemos comprobar la fórmula y no depender de una palabra como `same` sin conocer sus restricciones.

**Ejemplo resuelto 6.** Para entrada 28 por 28, filtro 3 por 3, padding 1 y stride 2, la dimensión es $1+\lfloor(28+2-3)/2\rfloor=14$. Si además la dilatación es dos, el filtro efectivo mide cinco y la salida es 13 por 13. El número de pesos sigue siendo nueve por par de canales: la dilatación cambia las posiciones muestreadas, no cuántos coeficientes se entrenan.

## 6. Campos receptivos y composición de capas

El campo receptivo teórico de una salida es el conjunto de coordenadas de la entrada que podrían influir en ella. Conviene calcular la extensión de su caja delimitadora y el salto entre centros de campos vecinos. Sea $r_l$ la extensión y $j_l$ el salto en unidades de la entrada. Inicialmente $r_0=j_0=1$. La capa siguiente agrega $d_l(k_l-1)$ desplazamientos separados por $j_{l-1}$, de manera que

$$ r_l=r_{l-1}+d_l(k_l-1)j_{l-1},\qquad j_l=s_l j_{l-1}. $$

La dilatación puede dejar huecos en esa caja: una extensión de cinco no significa que se utilicen las cinco coordenadas. La fórmula tampoco describe el peso estadístico de cada coordenada, denominado campo receptivo efectivo en otro sentido. Cerca del borde parte del campo cae fuera de la imagen. Para ubicar el centro, si la coordenada inicial es cero y el centro inicial $c_0=0$, se puede propagar $c_l=c_{l-1}+[d_l(k_l-1)/2-p_{L,l}]j_{l-1}$. Los saltos se multiplican aunque el tamaño de salida no sea exactamente divisible.

**Ejemplo resuelto 7.** Las capas del laboratorio B tienen kernels 3, 3, 3 y 2, strides 1, 2, 1 y 2, dilataciones 1, 1, 2 y 1. Los campos son 1, 3, 5, 13 y 15 incluyendo la entrada. Los saltos son 1, 1, 2, 2 y 4. Una entrada de longitud 32 pasa por tamaños 32, 32, 16, 16 y 8 para los paddings allí utilizados. El campo final de 15 muestras puede ser insuficiente para distinguir oscilaciones lentas de periodo mayor que ese intervalo. La arquitectura debe relacionarse con la escala física.

![Campos receptivos, saltos y longitudes del laboratorio B](figuras/03-geometria.png)

## 7. Submuestreo y aliasing

Un stride mayor que uno es una forma de decimación. Si la frecuencia original de muestreo es $f_s$, conservar una muestra de cada $s$ produce una nueva frecuencia $f_s/s$. Para señales bandalimitadas, recuperar la información sin aliasing requiere que la señal se limite a frecuencias inferiores a la nueva frecuencia de Nyquist antes de decimar. El aliasing ocurre porque dos ondas cuyas frecuencias difieren en múltiplos de la frecuencia de muestreo se vuelven indistinguibles en los puntos muestreados. Para cosenos también importa la equivalencia entre frecuencias positivas y negativas.

Un kernel convolucional entrenado con stride dos podría aprender un filtro antialiasing, pero no existe una garantía automática. Max pooling es no lineal y puede introducir nuevas componentes espectrales. Incluso average pooling no es un filtro ideal. En imágenes la frecuencia se expresa en ciclos por píxel; en señales temporales, en hercios si conocemos el intervalo de muestreo. Reducir dimensiones sin registrar la frecuencia efectiva puede volver incomparables resultados entre experimentos. En algunos casos conviene filtrar explícitamente y después reducir la resolución, o mantener una representación de alta resolución.

**Ejemplo resuelto 8.** Con 1000 Hz de muestreo, un stride 4 deja 250 Hz. Una onda de 180 Hz aparece como una de 70 Hz en las muestras retenidas, pues $180-250=-70$ y el coseno es par. La información de frecuencia original no puede recuperarse de esas muestras por sí solas. El laboratorio B verifica el mismo fenómeno para frecuencias normalizadas 0.36 y 0.14 al reducir por dos.

![Dos frecuencias diferentes se vuelven indistinguibles tras decimar](figuras/04-aliasing.png)

## 8. Canales y parámetros compartidos

Una imagen RGB contiene tres canales; una medición multiespectral puede tener muchos más. En un tensor de entrada $X$ de forma $B\times C_{in}\times H\times W$, un filtro ordinario combina todos los canales de entrada para construir un canal de salida. Los pesos tienen forma $C_{out}\times C_{in}\times k_h\times k_w$. Usaremos índices $n,o,c,i,j,a,b$ para lote, canal de salida, canal de entrada, fila, columna y desplazamientos internos. Con padding ya aplicado, el cálculo general es

$$ Y_{noij}=b_o+\sum_{c,a,b}K_{ocab}X^p_{nc,\,i s_h+a d_h,\,j s_w+b d_w}. $$

Cada filtro incluye un único sesgo para todo su mapa de salida. Los canales pueden representar cantidades físicas distintas; una CNN aprende combinaciones numéricas y no garantiza consistencia dimensional. Normalizar cada sensor usando estadísticos del entrenamiento puede ser útil, pero también debemos conservar la posibilidad de reconstruir magnitudes físicas en sus unidades originales.

El número de parámetros es $C_{out}(C_{in}k_hk_w+1)$ con sesgo. El costo aproximado por imagen, en multiplicaciones-acumulaciones (MAC), es $H_{out}W_{out}C_{out}C_{in}k_hk_w$. No confundas parámetros con costo: cada peso se reutiliza muchas veces. La memoria de activaciones también puede dominar durante el entrenamiento. En capas agrupadas, los canales se dividen en grupos; cada filtro solo conecta con su grupo. En una capa de profundidad (depthwise) con multiplicador uno hay un filtro por canal de entrada y no se mezclan canales. Una capa 1 por 1 posterior puede mezclarlos. Es una arquitectura diferente, no simplemente una implementación más rápida de cualquier convolución densa.

**Ejemplo resuelto 9.** Para tres canales de entrada y dieciséis de salida, filtros 3 por 3 y salida 32 por 32, tenemos 448 parámetros con sesgo y 442 368 MAC por imagen. Cambiar la resolución a 64 por 64 conserva 448 parámetros pero cuadruplica las MAC. Un kernel 1 por 1 para los mismos canales necesita 64 parámetros y puede mezclar sensores sin mezclar posiciones.

## 9. Backpropagation de una capa convolucional

Recuperamos la regla de la cadena de la Clase 37. Definimos el adjunto de salida $U_{noij}=\partial J/\partial Y_{noij}$. Como cada peso se usa en todas las ventanas, el gradiente es una suma sobre lote y posiciones:

$$ \frac{\partial J}{\partial K_{ocab}}=\sum_{n,i,j}U_{noij}X^p_{nc,\,i s_h+a d_h,\,j s_w+b d_w}. $$

Para el sesgo, cada salida contiene el mismo término $b_o$, luego

$$ \frac{\partial J}{\partial b_o}=\sum_{n,i,j}U_{noij}. $$

El gradiente respecto a la entrada puede expresarse mediante un operador adjunto. Para cada salida, distribuimos su adjunto a las coordenadas de su ventana multiplicado por los pesos. Cada coordenada de entrada acumula todas las contribuciones que recibe. Formalmente, con $\delta$ de Kronecker:

$$ \frac{\partial J}{\partial X^p_{ncuv}}=\sum_{o,i,j,a,b}U_{noij}K_{ocab}\delta_{u,i s_h+a d_h}\delta_{v,j s_w+b d_w}. $$

Esta expresión es válida para padding cero al recortar el adjunto de la entrada extendida. Otros paddings requieren acumular las contribuciones de los índices replicados o reflejados. La convolución transpuesta es el adjunto lineal de una operación de convolución (con convenciones correspondientes), no una inversa garantizada. Una activación ReLU posterior añade una multiplicación elemento a elemento por su máscara de derivadas. No divides nuevamente por el tamaño de lote si el adjunto ya incorpora la normalización de la pérdida.

**Ejemplo resuelto 10.** Con entrada $(1,2,4)$, kernel $(3,-1)$ y sesgo cero, la salida es $(1,2)$. Para adjuntos $(2,-3)$, el gradiente del primer peso es $2(1)-3(2)=-4$ y el segundo $2(2)-3(4)=-8$. El adjunto de entrada es $(6,-2-9,3)=(6,-11,3)$; el sesgo recibe $-1$. La segunda coordenada participa en dos ventanas y ambas contribuciones deben sumarse. El laboratorio C verifica todos los gradientes mediante diferencias finitas: errores relativos $3.73\times10^{-11}$ para entrada, $2.36\times10^{-11}$ para pesos y $2.28\times10^{-11}$ para sesgos. También coincide con autograd de PyTorch en doble precisión.

![Entrada, salida y adjunto de una convolución multicanal](figuras/05-backward.png)

## 10. Pooling local y global

Pooling reduce o agrega activaciones dentro de una región. Average pooling calcula una media; max pooling selecciona el máximo. No tienen parámetros entrenables en sus variantes ordinarias. Para una ventana con $m$ elementos, average pooling reparte el adjunto de salida uniformemente, $u/m$, sobre las entradas. Max pooling envía todo el adjunto a un índice máximo elegido. En caso de empate, el máximo no es diferenciable en general; una biblioteca selecciona una convención. Si las ventanas se superponen, se acumulan las contribuciones como en convolución.

En max pooling con padding, hay que evitar que ceros añadidos se conviertan artificialmente en máximos de valores negativos. El promedio puede incluir o excluir el padding según la implementación. Las dimensiones se calculan de forma análoga a la ventana convolucional, con las convenciones de redondeo de cada capa. No presupongas que max pooling equivale siempre a seleccionar los píxeles más significativos físicamente: los picos pueden ser impulsos espurios. En imágenes con ruido impulsivo, un máximo podría propagar precisamente el ruido. La media puede ocultar un evento breve. La elección depende del costo de perder ese evento y de la naturaleza de la señal.

**Ejemplo resuelto 11.** Para el bloque de filas $(1,4)$ y $(2,3)$, el máximo es cuatro y la media 2.5. Si el adjunto de salida es ocho, el gradiente del máximo vale ocho en la posición superior derecha y cero en las demás; el gradiente de la media vale dos en las cuatro posiciones. No es posible recuperar los cuatro valores originales a partir de una sola salida.

Global average pooling (GAP) promedia cada mapa completo y convierte un tensor de forma $B\times C\times H\times W$ en $B\times C$. Así se puede conectar un clasificador de pocas dimensiones y, si los mapas son equivariantes bajo una transformación que permuta posiciones, el promedio será invariante. Esto no significa que toda CNN con GAP sea invariante a todas las transformaciones geométricas.

## 11. Equivariancia, invariancia y simetrías

Sea $T_\tau x[i]=x[i-\tau]$ el desplazamiento entero de una señal infinita. La correlación de stride uno satisface

$$ C_K(T_\tau x)[i]=\sum_a K[a]x[i+a-\tau]=T_\tau(C_Kx)[i]. $$

Esta es la equivariancia: al desplazar la entrada, la salida se desplaza de la misma forma. Una función invariante satisface en cambio $F(T_\tau x)=F(x)$. La demostración se conserva en un dominio periódico, pero en una imagen finita con extensión cero aparecen efectos de borde. El stride restringe los desplazamientos que pueden corresponder exactamente a desplazamientos enteros en la nueva rejilla. Un desplazamiento impar antes de stride dos no tiene en general una representación como desplazamiento entero después del submuestreo. Las activaciones puntuales preservan la equivariancia que ya posea su entrada; no corrigen problemas de fronteras o rejillas.

**Ejemplo resuelto 12.** Para $(1,5,2,4,0,3,8,6)$, max pooling con stride dos da $(5,4,3,8)$. Tras desplazar circularmente una posición a la derecha, la entrada pasa a $(6,1,5,2,4,0,3,8)$ y la salida a $(6,5,4,8)$. No son permutaciones por desplazamiento circular de la misma salida. La práctica D verifica también la equivariancia exacta de una correlación circular y la invariancia de su media. La norma de la diferencia de las dos salidas pooling allí fue 11.2144, sin pretender ser una medida universal de robustez.

![Correlación circular y sensibilidad de pooling al desplazamiento](figuras/06-pooling.png)

## 12. Arquitecturas de clasificación y salidas espaciales

Una CNN de clasificación suele alternar convoluciones, activaciones y reducciones de resolución. Los primeros filtros detectan patrones locales y las capas posteriores integran regiones más extensas. Sin embargo, no existe una obligación matemática de que cada filtro aprendido corresponda a una parte reconocible. Una capa densa tras aplanar todos los mapas distingue posiciones absolutas; una capa GAP elimina buena parte de esa información. Para segmentación o estimación de campos físicos, necesitamos una salida espacial, y el uso indiscriminado de GAP destruiría las coordenadas requeridas.

**Ejemplo resuelto 13.** Entrada de 24 por 24 monocanal; convolución 1→8 de tamaño 3 con padding uno; max pooling 2 con stride dos; convolución 8→16 de tamaño 3 con padding uno; GAP y clasificador 16→2. Las formas espaciales son 24, 24, 12, 12, 1. Los parámetros suman $8(9+1)+16(8\cdot9+1)+2(16+1)=1282$. La capa GAP no tiene pesos. La MLP de entrada 576, capa 32 y dos logits necesita 18 530 parámetros. La comparación controla el conjunto de datos y la pérdida, no iguala la capacidad, el costo ni las simetrías de ambas redes.

## 13. Implementación en PyTorch y diagnóstico

Para una clasificación de dos clases utilizaremos logits de forma lote por dos y etiquetas enteras. `CrossEntropyLoss` aplica internamente log-softmax; no se añade softmax antes de esa pérdida. El código principal es:

```python
from torch import nn
model = nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
    nn.MaxPool2d(2), nn.Conv2d(8, 16, 3, padding=1),
    nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
    nn.Linear(16, 2)
)
```

En entrenamiento, llamar a `optimizer.zero_grad()`, calcular pérdida, `backward()` y después `step()`. Durante validación usar `model.eval()` y desactivar el registro de gradientes. El modelo de ejemplo no tiene dropout ni normalización, pero el hábito de cambiar el modo es importante. Comprueba las formas con un lote pequeño; registra rangos de intensidades y verifica que no existan NaN. Si la precisión de entrenamiento no supera un control simple, revisa etiquetas, escalado y capacidad antes de aumentar indiscriminadamente la profundidad. La comparación con autograd del laboratorio C separa un posible error de derivación de un problema de optimización.

## 14. Óptica de Fourier: difracción de una apertura

En aproximación de Fraunhofer y bajo iluminación coherente, la amplitud compleja en el plano de observación es proporcional a la transformada de Fourier de la apertura, evaluada en frecuencias espaciales adecuadas. Omitimos prefactores físicos y escalas del sistema óptico para construir una simulación discreta adimensional. Para una apertura rectangular ideal de lados $a,b$, la amplitud separable es proporcional a $ab\,\mathrm{sinc}(af_x)\mathrm{sinc}(bf_y)$, usando $\mathrm{sinc}(u)=\sin(\pi u)/(\pi u)$. La intensidad es el módulo cuadrado. Una apertura más ancha en una dirección produce un lóbulo central más estrecho en la dirección conjugada. Si desconocemos la distancia y la longitud de onda, no podemos traducir directamente los índices FFT a dimensiones físicas de un detector.

Trasladar la apertura multiplica la transformada por una fase de módulo uno. Por ello, en una simulación periódica con DFT, la intensidad permanece idéntica. Este resultado es una limitación de identificabilidad: la información de posición absoluta no está contenida en el módulo de Fourier. No se puede recuperar con una CNN información que el operador de observación ha eliminado, salvo añadiendo información previa o mediciones adicionales. La traslación del patrón en el detector, simulada en la práctica F, es una transformación distinta de la traslación de la apertura.

**Ejemplo resuelto 14.** Una apertura rectangular de anchura doble que su altura tiene primer cero en frecuencia horizontal a la mitad del correspondiente cero vertical. En el laboratorio E se comparan aperturas de 14 por 24 y 24 por 14 píxeles. Tras trasladar circularmente una apertura, la diferencia máxima de intensidad no normalizada fue $5.82\times10^{-11}$, atribuible al redondeo numérico. Las gráficas emplean una escala logarítmica transformada para mostrar lóbulos débiles; no se debe confundir esa visualización con la intensidad lineal que alimenta el modelo.

![Aperturas sintéticas y sus patrones de difracción](figuras/07-difraccion.png)

## 15. Experimento de clasificación de difracción

El laboratorio F genera 100 aperturas rectangulares sintéticas con dos orientaciones y dimensiones variables. Cada una tiene cuatro registros con ruido, fondo y desplazamiento del patrón. Se normaliza cada intensidad por su máximo ideal antes de simular la lectura. Se asignan aperturas enteras al entrenamiento, validación y prueba en proporción 60/20/20, con ambas clases representadas por igual. El objetivo es distinguir orientaciones en nuevas aperturas, no reconocer registros repetidos de las mismas aperturas. Los hiperparámetros se fijan didácticamente y se selecciona el checkpoint por entropía cruzada de validación; el conjunto de prueba no se usa para elegir época.

**Ejemplo resuelto 15.** Se obtuvieron 240 registros de entrenamiento, 80 de validación y 80 reservados. La CNN obtuvo 100 % de exactitud balanceada de prueba y la MLP 93.75 %, con 1282 y 18 530 parámetros respectivamente. Las épocas seleccionadas por validación fueron 65 y 51. La CNN tiene aproximadamente 14.45 veces menos parámetros; el mayor costo por posición puede, aun así, afectar su tiempo de cálculo. El resultado pertenece a una sola semilla y un generador simplificado. Una comparación rigurosa requeriría múltiples semillas, otros tamaños de apertura, desalineación, ruido no gaussiano, calibración del detector y datos reales. No concluimos que cualquier CNN supere cualquier MLP.

![Curvas de validación y evaluación reservada de CNN y MLP](figuras/08-cnn.png)

## 16. CNN unidimensionales para señales físicas

Los mismos principios se aplican a señales de vibración o emisiones acústicas. Una entrada de forma lote por sensores por muestras se procesa con `Conv1d`. Los filtros pueden aprender detectores de transitorios o de oscilaciones locales. Conviene relacionar su longitud con la frecuencia de adquisición: a 192 kHz, 192 muestras representan 1 ms; a 48 kHz representan 4 ms. Dos sensores con diferente tasa de muestreo no poseen automáticamente campos receptivos comparables. Un preprocesamiento con transformada de Fourier de tiempo corto produce espectrogramas que pueden tratarse con Conv2d; no obstante, un desplazamiento en tiempo y otro en frecuencia tienen significados físicos distintos. Las simetrías admitidas por la arquitectura deben contrastarse con el fenómeno.

**Ejemplo resuelto 16.** Si un evento dura 2 ms a 100 kHz, cubre aproximadamente 200 muestras. Un detector con campo receptivo de 15 muestras abarca solo 0.15 ms. Para integrar el evento completo necesitamos ampliar la extensión mediante más capas, kernels más anchos o dilatación, y verificar que el submuestreo no elimine sus componentes espectrales. No basta con aumentar arbitrariamente el número de canales.

## 17. Evaluación experimental y errores de interpretación

Las ventanas extraídas de una grabación comparten condiciones instrumentales, ruido y huellas individuales. Si el objetivo es generalizar a nuevas unidades, debemos dividir por unidad antes de extraer o asignar ventanas; cualquier aumento de datos queda limitado al entrenamiento. Una rotación puede conservar la clase de una imagen de un objeto, pero en el experimento de orientación una rotación de 90 grados cambia la etiqueta. Incluir esa transformación sin modificar la etiqueta destruiría la señal. El diseño de aumentos debe preservar el significado físico y respetar las magnitudes que se intentan estimar.

Documenta el tamaño de píxel, intervalo temporal, canales y transformaciones. Comprueba el comportamiento ante cambios de fondo o escala y realiza comparaciones con filtros físicos simples, por ejemplo autocorrelación direccional. Considera la calibración de las probabilidades antes de utilizarlas como evidencias de un estado físico. En clasificación de eventos raros reporta sensibilidad y falsas alarmas, no solamente exactitud. Para datos provenientes de diferentes instrumentos, separa también campañas de adquisición si eso corresponde a la pregunta de generalización. Un modelo que memoriza el patrón de un equipo puede rendir muy bien sin aprender la física buscada.

## 18. Laboratorios y proyecto integrador

En el [laboratorio](laboratorio.ipynb) se incluyen seis prácticas: A correlación y filtros; B tamaños, campos receptivos y aliasing; C backward multicanal; D pooling y simetrías; E difracción; F CNN en PyTorch. Los resultados almacenados corresponden a la ejecución en CPU. Puedes modificar semillas, stride y ruido, pero guarda los resultados originales para comparar. Realiza los [ejercicios](ejercicios.ipynb) antes de consultar las [soluciones](soluciones.ipynb).

Proyecto: construye un detector de orientaciones de difracción o un detector de pulsos acústicos sintéticos. Define un modelo de observación, unidades independientes y partición reproducible. Compara una CNN pequeña con un filtro o descriptor físico y una MLP. Registra dimensiones, campo receptivo, parámetros, MAC aproximadas, curvas de validación y métricas de prueba. Evalúa una transformación que preserve la etiqueta y otra que no la preserve; explica por qué. Propón al menos una prueba de cambio de distribución. Entrega código y una memoria que distinga simulación, teoría y evidencia real. La rúbrica y examen están en [evaluación](evaluacion.md).

## 19. Formulario y errores frecuentes

- Correlación válida: $y[i]=\sum_a w[a]x[i+a]$; convolución requiere inversión del kernel bajo esta convención.
- Extensión: $k_{ef}=d(k-1)+1$; salida: $1+\lfloor(n+p_L+p_R-k_{ef})/s\rfloor$.
- Campo receptivo: $r_l=r_{l-1}+d_l(k_l-1)j_{l-1}$; salto: $j_l=s_lj_{l-1}$.
- Parámetros de convolución ordinaria: $C_{out}(C_{in}k_hk_w+1)$.
- Gradiente de peso: sumar adjunto multiplicado por la entrada correspondiente en todas las ventanas.
- Equivarianza: transformación de entrada induce transformación correspondiente de salida; invariancia: salida no cambia.

Errores típicos: confundir correlación con convolución para un filtro asimétrico; olvidar sumar sobre canales; usar una dimensión de salida redondeada en lugar de piso; confundir reducción de parámetros con reducción de MAC; declarar invariancia exacta a desplazamientos para toda CNN; aplicar pooling sin examinar aliasing; interpretar ruido como borde; mezclar ventanas de una unidad entre entrenamiento y prueba; aplicar softmax antes de una pérdida desde logits. Si un resultado no coincide con tu cálculo, prueba primero una matriz pequeña y una operación aislada.

## 20. Cierre y autoevaluación

La CNN incorpora hipótesis de localidad y compartición de pesos. Sus operaciones pueden interpretarse mediante filtros, transformaciones lineales, operadores adjuntos y geometría de muestreo. Las activaciones permiten aprender representaciones no lineales; pooling y stride modifican la resolución y la sensibilidad a transformaciones. Es fundamental escoger los supuestos de simetría de acuerdo con la pregunta física.

Antes de avanzar, explica sin consultar apuntes por qué un filtro de suma cero anula constantes, cómo se calcula una salida con dilatación, por qué el backward suma contribuciones y cómo una señal pierde información al reducir su frecuencia de muestreo. Distingue la invariancia ideal del caso con bordes y stride. Si puedes reconstruir las fórmulas y justificar la división experimental, procede a la evaluación. En la siguiente clase estudiaremos redes recurrentes y el tratamiento de dependencias temporales mediante RNN, LSTM y GRU. Consulta las [referencias](referencias.md) para profundizar en las lecturas originales.
