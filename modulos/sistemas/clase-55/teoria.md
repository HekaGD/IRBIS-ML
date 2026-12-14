# Clase 55 — Optimización computacional

**IRBIS ML · Módulo VI · Unidad 31 · Nivel universitario**

## 0. Ruta de aprendizaje

Tiempo sugerido: 14 horas (5 de teoría, 2 de ejercicios, 4 de laboratorio, 2 de proyecto y 1 de evaluación). Requisitos: álgebra lineal, SVD (Clase 08), cálculo y optimización, redes neuronales, inferencia probabilística y arquitectura de sistemas (Clase 54). El objetivo no consiste simplemente en hacer más pequeño un archivo de pesos, sino en identificar qué recurso limita la ejecución y modificar el modelo sin perder las propiedades científicas que justifican su uso. Al terminar podrás deducir errores de representación, diseñar un cuantizador, distinguir poda de aceleración real, derivar el objetivo de destilación, formular un benchmark justo y seleccionar una configuración bajo restricciones simultáneas de precisión física, memoria y latencia. Consulta [Referencias](referencias.md) para las lecturas precisas. Las deducciones y experimentos son ampliaciones didácticas originales.

## 1. El problema de optimización del sistema

Un modelo parametrizado por $\theta$ tiene una pérdida estadística $\mathcal R(\theta)$, pero desplegarlo añade costes de almacenamiento $M$, latencia $T$, energía $E$ y tráfico $Q$. Denotemos por $c$ una configuración: arquitectura, precisión, lote, formato de datos y estrategia de ejecución. Podemos plantear

$$\min_c T(c)\quad\text{sujeto a }\mathcal R(c)\le R_0+\delta,\quad M(c)\le M_0,\quad E(c)\le E_0.$$

Los límites deben ser especificados antes de evaluar la prueba final. El error $\mathcal R$ puede ser RMSE de temperatura en kelvin, residuo de una ecuación diferencial, error de energía o tasa de detección de un evento. No tiene sentido comparar una predicción en kelvin con una pérdida adimensional sin declarar la escala. Si se modifican dos recursos a la vez no es posible atribuir la mejora a uno de ellos sin experimentos de ablación.

**Ejemplo 1.** Un predictor térmico tarda 20 ms y tiene RMSE de 0.20 K. El instrumento tolera 0.25 K y una decisión cada 15 ms. Un modelo A de 11 ms y 0.23 K es admisible; B de 8 ms y 0.31 K no lo es. Un sistema C de 14 ms y 0.18 K también es admisible. A y C ofrecen compromisos distintos; no se debe maximizar la velocidad ignorando la tolerancia. Estas cifras son hipotéticas.

## 2. Representación de números reales

Un flotante binario normal tiene forma $x=(-1)^s 2^{e-b}(1+f/2^m)$, donde $s$ es signo, $e$ el exponente codificado, $b$ el sesgo y $m$ los bits explícitos de fracción. Los exponentes extremos se reservan para cero, subnormales, infinitos y NaN según el formato. En una binada $[2^k,2^{k+1})$ la separación es $2^{k-m}$. Por tanto, aumentar el exponente aumenta también la separación absoluta. Cerca de 1, epsilon de máquina es $2^{-m}$, mientras que la unidad de redondeo al más cercano es $u=2^{-m-1}$.

| Formato | Exponente | Fracción | Epsilon cerca de 1 | Menor normal positivo |
|---|---:|---:|---:|---:|
| FP64 | 11 | 52 | $2^{-52}$ | $2^{-1022}$ |
| FP32 | 8 | 23 | $2^{-23}$ | $2^{-126}$ |
| FP16 | 5 | 10 | $2^{-10}$ | $2^{-14}$ |
| BF16 | 8 | 7 | $2^{-7}$ | $2^{-126}$ |

BF16 no es idéntico a FP16: tiene mayor rango dinámico y menos resolución. FP8 designa una familia; E4M3 y E5M2 tienen asignaciones distintas de bits y convenciones de valores especiales. No extrapoles sus límites sin identificar la variante. INT8 representa enteros, no flotantes de ocho bits. El menor subnormal FP16 es $2^{-24}$, si el hardware conserva subnormales. Algunos caminos de ejecución los redondean a cero.

**Ejemplo 2.** En FP16 la separación inmediatamente por encima de 1 es $1/1024\approx0.00097656$. El número $1+10^{-4}$ redondea a 1, por lo que $(1+10^{-4})-1$ devuelve cero: error relativo 100 %. En FP32 esa perturbación es representable aproximadamente. El laboratorio A reproduce la transición para muchos incrementos.

![Cancelación y precisión de punto flotante](figuras/01-precision.png)

## 3. Propagación de redondeo y estabilidad

Para operaciones correctamente redondeadas cuyo resultado permanece en rango normal, $\operatorname{fl}(a\circ b)=(a\circ b)(1+\delta)$ con $|\delta|\le u$. Si multiplicamos $n$ factores de redondeo, la expansión del producto produce términos de todos los órdenes. La cota geométrica $|(1+\delta_1)\cdots(1+\delta_n)-1|\le\gamma_n=nu/(1-nu)$ vale si $nu<1$. Aplicándola a una suma secuencial obtenemos una cota absoluta del orden de $\gamma_{n-1}\sum_i |x_i|$. Dividir por $|\sum_i x_i|$ revela que una suma con cancelación puede tener error relativo muy grande aunque cada operación sea precisa.

El condicionamiento describe sensibilidad del problema; la estabilidad describe el algoritmo. Para $f(x)=a-b$, el condicionamiento relativo ante perturbaciones independientes está acotado por $(|a|+|b|)/|a-b|$. Aumentar precisión ayuda al redondeo, pero no elimina el mal condicionamiento físico ni el ruido del sensor (Clase 52). Alternativas: reescribir expresiones, escalar variables, usar sumas por pares o compensadas, y acumular en mayor precisión. El algoritmo de Welford para varianza evita restar dos cantidades grandes casi iguales. No todas estas mejoras son necesarias para cada carga, pero deben considerarse antes de reducir bits.

**Ejemplo 3.** Si $a=1000.01$ y $b=1000$, la diferencia es 0.01; el factor de sensibilidad aproximado es 200001. Con perturbaciones relativas de $10^{-6}$ el error relativo puede alcanzar 0.2. En una simulación de energía total casi constante, la deriva pequeña puede ser imposible de detectar si se almacenan ambos valores con precisión demasiado baja. Reporta error absoluto también cuando la referencia se acerca a cero.

## 4. Entrenamiento de precisión mixta

El entrenamiento requiere productos de matrices, propagación de gradientes y actualización de parámetros. El producto puede ejecutarse con operandos FP16/BF16 y acumuladores FP32 en implementaciones compatibles. Mantener pesos maestros FP32 evita perder incrementos pequeños al sumar actualizaciones al peso; mantener estados de Adam en FP32 evita degradar momentos. Algunas implementaciones ya conservan los parámetros originales en FP32 con autocast, sin otra copia maestra explícita. La política exacta depende del framework y del optimizador.

Sea $L$ una pérdida escalar y $S>0$ un factor de escala constante durante el paso. Por linealidad, $\nabla_\theta (SL)=S\nabla_\theta L$. Si calculamos el gradiente escalado y dividimos por $S$ antes de aplicar el optimizador, obtenemos el gradiente original en aritmética exacta. En punto flotante se amplía el rango utilizable hacia magnitudes pequeñas; un factor excesivo produce overflow. El escalado dinámico debe detectar gradientes no finitos, omitir el paso y reducir la escala. El clipping de gradientes se hace después del desescalado. BF16 suele necesitar menos gestión de underflow por su rango, aunque no elimina los errores de mantisa. Las derivadas segundas de PINNs son especialmente sensibles y pueden requerir FP32 o FP64 incluso si otras capas se aceleran.

**Ejemplo 4.** Para $g=10^{-10}$, la conversión directa FP16 da cero. Multiplicar por 1024 produce $1.024\times10^{-7}$, que redondea aproximadamente a $1.1921\times10^{-7}$; dividir en FP32 produce $1.1642\times10^{-10}$. Es preferible a cero en este caso, pero aún tiene 16.4 % de error. El escalado no crea precisión ilimitada.

![Escalado de gradientes diminutos](figuras/02-escalado.png)

## 5. CUDA y el modelo de ejecución

CUDA organiza el cómputo de GPU en una rejilla de bloques de hilos; cada bloque puede compartir memoria local y sincronizar sus hilos. Una GPU NVIDIA ejecuta grupos llamados warps (32 hilos). Las ramas divergentes dentro de un warp pueden requerir ejecutar caminos distintos bajo máscaras de actividad. El host lanza kernels; el dispositivo puede ejecutarlos de manera asíncrona con respecto al host. Diferentes streams pueden solapar tareas cuando se respetan dependencias y existen recursos. No se deduce el rendimiento del número de hilos por sí solo: registros, memoria compartida, ocupación y ancho de banda limitan el rendimiento.

Un kernel ilustrativo, no compilado aquí, para $y_i=ax_i+b_i$:

```cpp
__global__ void axpy(int n, float a, const float* x, const float* b, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a*x[i] + b[i];
}
// Lanzamiento: axpy<<<(n+255)/256,256>>>(n,a,x,b,y);
```

Se presuponen punteros válidos a memoria del dispositivo y $n>0$. Una aplicación completa debe reservar/copiar memoria, comprobar errores CUDA y sincronizar antes de leer resultados. Los índices consecutivos favorecen accesos coalescentes cuando los datos son contiguos y alineados. Para matrices, el tiling reutiliza subbloques en memoria rápida; un mosaico mayor puede aumentar reutilización y también presión sobre recursos. En PyTorch una multiplicación tensorial utiliza kernels existentes, no equivale a escribir un kernel propio. La prueba E mide operaciones a través del framework de forma opcional.

**Ejemplo 5.** Para $N=1000$ y bloques de 256 hilos, el techo entero da cuatro bloques, 1024 hilos lógicos. 24 hilos quedan fuera del dominio y deben ser descartados por la condición. Un lanzamiento sin esa condición puede acceder fuera de los límites. El cálculo tiene aproximadamente dos FLOP por elemento si FMA cuenta como dos; lee dos float y escribe uno, por lo que la intensidad ideal es $2/12=1/6$ FLOP/B, ignorando caché y el escalar reutilizado.

## 6. Fusión de kernels y tráfico de memoria

Consideremos $z=\operatorname{ReLU}(ax+b)$ para vectores de $N$ elementos FP32 y escalares. Si se materializan las tres operaciones por separado, cada etapa lee y escribe un tensor de $4N$ bytes: $Q=24N$ bytes. Una implementación fusionada ideal solo lee $x$ y escribe $z$, $Q=8N$. El ahorro es de tres veces en ese modelo de tráfico, no necesariamente tres veces en latencia. Los temporales pueden permanecer en caché; el compilador puede haber fusionado operaciones automáticamente. El coste de lanzamiento también disminuye, mientras que el kernel fusionado puede aumentar registros, reducir ocupación o dificultar la reutilización de un temporal.

Por la cota Roofline de la Clase 54, $T\ge\max(F/R_{\max},Q/\beta)$. Si domina memoria, reducir $Q$ tiene efecto potencial. Si domina cómputo, el ahorro de tráfico no reduce la cota aritmética. Es necesario medir el camino completo y detectar qué parte es realmente limitante.

**Ejemplo 6.** Para $N=10^6$, ancho de banda efectivo hipotético de 100 GB/s, las cotas por tráfico son 0.24 y 0.08 ms respectivamente. Si el tiempo de control no solapado es 0.5 ms, la relación ideal de tiempos pasa a $(0.24+0.5)/(0.08+0.5)=1.276$. La aceleración aparente de los datos no se traslada directamente al sistema.

## 7. Cuantización uniforme: formulación afín

Sea $x$ una variable real en $[a,b]$ con $a<b$ y códigos enteros $q_{\min}$ a $q_{\max}$. Para una rejilla de $2^B$ niveles, el paso nominal es $s=(b-a)/(q_{\max}-q_{\min})$. El punto cero es $z=\operatorname{clip}(\operatorname{round}(q_{\min}-a/s),q_{\min},q_{\max})$. Es habitual elegir rangos que incluyen cero. Cuantizar y reconstruir significa

$$q=\operatorname{clip}(\operatorname{round}(x/s)+z,q_{\min},q_{\max}),\qquad \hat x=s(q-z).$$

El redondeo de $z$ puede desplazar levemente los extremos reales de la rejilla. Para cuantización simétrica usamos $q_{\max}=2^{B-1}-1$, $q_{\min}=-q_{\max}$, $z=0$ y $s=A/q_{\max}$ con $A=\max|x|$ o un límite calibrado. Un tensor nulo requiere tratamiento especial para evitar división por cero. Si $x$ está dentro de la rejilla, el error de redondeo tiene magnitud no mayor que $s/2$. Fuera de ella domina la saturación. No debe confundirse la representación discreta con la cuantización física de niveles de energía.

**Ejemplo 7.** Para rango simétrico $[-1.27,1.27]$ en INT8, $s=0.01$. $x=0.376$ se representa con $q=38$, $\hat x=0.38$ y error 0.004. Para $x=1.5$, se satura en 127 y el error es −0.23. La primera magnitud respeta $s/2$; la segunda no. Si usamos 4 bits simétricos, solo hay 15 niveles efectivos, pues se excluye el código −8.

## 8. Error de cuantización, calibración y escalas

Si la fracción dentro de cada celda está aproximadamente distribuida de modo uniforme y no existe clipping, el error $e=\hat x-x$ tiene media aproximadamente cero y varianza

$$\mathbb E[e^2]=\frac1s\int_{-s/2}^{s/2}e^2\,de=\frac{s^2}{12}.$$

La hipótesis no siempre vale: datos concentrados cerca de cero, correlación con los pesos, o distribuciones multimodales pueden invalidarla. Un límite menor reduce $s$ pero incrementa el término de saturación $\mathbb E[(|x|-A)^2\mathbf1_{|x|>A}]$. La calibración utiliza muestras representativas de operación, no el conjunto de prueba final. La escala global es fácil de almacenar; escalas por canal o bloque adaptan mejor rangos heterogéneos y requieren metadatos y kernels compatibles. En sistemas científicos conviene reservar eventos raros, regímenes extremos y fallos de sensores: calibrar solo condiciones normales puede borrar señales relevantes.

**Ejemplo 8.** Para $A=1$, INT8 tiene $s=1/127$ y RMSE de redondeo uniforme $s/\sqrt{12}\approx0.00227$. Si un único valor extremo lleva el máximo a 10, el RMSE estimado aumenta diez veces. Recortar el extremo puede mejorar la mayoría de datos pero destruir información física. En el laboratorio B, el percentil 99 empeora el RMSE total porque los extremos contribuyen mucho a la pérdida cuadrática; no se selecciona un método universal a partir de un único ensayo.

![Bits, clipping y error de reconstrucción](figuras/03-cuantizacion.png)

## 9. Multiplicación cuantizada y propagación a la salida

Para una capa $y=Wx+b$, aproximemos $W=s_w(Q_w-Z_w)$ y $x=s_x(q_x-z_x)$, usando inicialmente escalas escalares. La salida sin sesgo es

$$y_i\approx s_ws_x\sum_j(Q_{w,ij}-Z_w)(q_{x,j}-z_x).$$

Los productos pueden acumularse en INT32 si la cota de acumulación cabe en ese tipo. El sesgo se representa en la escala del acumulador o se suma tras descomprimir. Si necesitamos salida cuantizada, la reescala se hace con $(s_ws_x)/s_y$ y se satura otra vez. En un kernel real puede usarse una implementación de multiplicador entero de punto fijo. Con escalas por fila se usa $s_{w,i}$ en lugar de $s_w$. Para cuantización solo de pesos, el cálculo puede descomprimir bloques a flotante y ejecutar GEMM convencional.

Sean $\hat W=W+\Delta W$ y $\hat x=x+\Delta x$. Por expansión, $\hat W\hat x-Wx=\Delta Wx+W\Delta x+\Delta W\Delta x$. Tomando norma subordinada se obtiene

$$\|\Delta y\|\le\|\Delta W\|\|x\|+\|W\|\|\Delta x\|+\|\Delta W\|\|\Delta x\|.$$

El último término es de segundo orden. La sensibilidad depende de las normas y de la orientación de las perturbaciones; un error pequeño de pesos no garantiza una salida exacta. Una red de muchas capas puede amplificar errores por productos de normas de Jacobianos.

**Ejemplo 9.** Con $q_w=(10,-20)$, $q_x=(3,4)$, $s_w=0.02$, $s_x=0.1$, puntos cero nulos, el acumulador es $30-80=-50$, y la salida −0.1. Para códigos simétricos INT8, $n=4096$ productos de módulo máximo 16129 suman como máximo 66 064 384, por debajo de $2^{31}-1$. Un acumulador INT8 sería insuficiente.

![Error por canal de una capa con escalas heterogéneas](figuras/04-canales.png)

## 10. PTQ y QAT

La cuantización postentrenamiento (PTQ) toma pesos existentes y determina escalas a partir de los pesos y, si corresponde, activaciones de calibración. Se prueba primero por su menor coste de ingeniería. Puede ser estática (escalas de activación fijadas) o dinámica (escalas determinadas durante ejecución). En QAT, el entrenamiento simula cuantización en el forward: el modelo adapta pesos a los errores de redondeo. El operador round es constante por tramos, de modo que su derivada ordinaria es cero casi en todas partes y no existe en los saltos. Una estimación de paso directo (STE) reemplaza esa derivada por una aproximación; por ejemplo, uno dentro del rango y cero fuera. No es el gradiente exacto de la función escalonada.

La identidad `x + (quantize_dequantize(x)-x).detach()` en PyTorch produce el valor cuantizado en forward y gradiente identidad respecto de x (sin considerar dependencias de la escala). La alternativa enmascarada anula gradientes en saturación. El entrenamiento con fake quantization aún usa operaciones de punto flotante; exportar a un runtime que realmente use los códigos es una fase separada. Validar en el objetivo físico, no solo en pérdida de entrenamiento. En caso de operadores no compatibles, conversiones entre tipos pueden anular el ahorro teórico. Si el modelo se usa para estimar derivadas, hay que verificar esas derivadas, pues una predicción cercana punto a punto no garantiza una derivada cercana.

## 11. Poda no estructurada y estructurada

Una máscara binaria $M$ produce $W'=M\odot W$. Seleccionar los pesos de menor módulo minimiza $\|W-W'\|_F^2$ entre máscaras con un número fijo de ceros: el error es la suma de cuadrados eliminados, por lo que elegir los mínimos es óptimo para ese objetivo. No minimiza necesariamente la pérdida del modelo. Una expansión de Taylor de la pérdida al eliminar el peso $w_i$ es $\Delta L\approx -g_iw_i+\tfrac12 H_{ii}w_i^2$. Cerca de un mínimo, el gradiente puede ser pequeño y el término de curvatura distingue pesos con magnitudes similares. Las interacciones fuera de la diagonal se pierden con esta aproximación.

Poda no estructurada produce ceros arbitrarios; una matriz densa con ceros sigue ocupando el mismo espacio y ejecutando operaciones densas. Poda estructurada elimina neuronas, canales, cabezas o bloques completos, y puede reducir dimensiones reales. Debe ajustarse la capa siguiente, las conexiones residuales y normalizaciones. La dispersión N:M impone un patrón local; por ejemplo, conservar dos de cada cuatro pesos puede aprovechar hardware compatible. Reentrenar después de podar puede recuperar calidad; al hacerlo, mantener la máscara evita que reaparezcan pesos eliminados. El patrón más compacto no siempre es el de menor latencia.

**Ejemplo 10.** Matriz $[0.2,-0.05,1,-0.4]$: al podar dos pesos por módulo eliminamos 0.2 y −0.05. El error cuadrático es $0.04+0.0025=0.0425$. Si el componente −0.05 representa una sensibilidad crucial para un evento raro, esta máscara puede degradar la tarea pese a su error de pesos bajo.

## 12. Almacenamiento disperso y umbral de utilidad

Para matriz $m\times n$ FP32 con $k$ elementos no nulos, CSR con índices de 32 bits necesita aproximadamente $4k+4k+4(m+1)$ bytes. Comparando con $4mn$, el formato disperso ahorra memoria cuando $2k+m+1<mn$. En densidad $d=k/(mn)$, la condición es $d<(1-(m+1)/(mn))/2$. Este cálculo omite alineación, cabeceras y buffers. Para pesos INT8 e índices de 32 bits el umbral es más estricto. Aunque CSR ahorre memoria, acceder a índices irregulares, reunir operandos y perder vectorización puede hacerlo más lento que GEMM denso. La aceleración necesita evaluar el patrón y el kernel en el dispositivo.

**Ejemplo 11.** Una matriz 1000×1000 FP32 ocupa 4 MB. Con 20 % de no nulos, CSR ocupa $8(200000)+4(1001)=1604004$ B, cerca de 1.60 MB. Con 60 % de no nulos ocupa 4.804 MB, más que densa. Una representación N:M o por bloques puede reducir índices, pero no es válido suponer que toda matriz podada admite ese patrón.

## 13. Factorización de bajo rango

Por la descomposición singular $W=U\Sigma V^T$, la aproximación $W_r=U_r\Sigma_rV_r^T$ minimiza la norma de Frobenius del error entre matrices de rango a lo sumo $r$ (teorema de Eckart–Young). Por ortogonalidad, $\|W-W_r\|_F^2=\sum_{j>r}\sigma_j^2$, y $\|W-W_r\|_2=\sigma_{r+1}$. Si $x$ tiene media cero y covarianza identidad, $\mathbb E\|(W-W_r)x\|^2=\operatorname{tr}((W-W_r)^T(W-W_r))$. Para entradas correlacionadas aparece su covarianza dentro de la traza; entonces una SVD de pesos no es necesariamente óptima en predicción. Esto conecta con la reducción de dimensionalidad y los modos físicos dominantes.

Almacenar dos matrices de tamaños $m\times r$ y $r\times n$ requiere $r(m+n)$ parámetros, absorbiendo los valores singulares en uno de los factores. Evaluarlas secuencialmente requiere aproximadamente $2r(m+n)$ FLOP por muestra frente a $2mn$. El rango debe ser menor que $mn/(m+n)$ para reducir el recuento. Dos kernels y una activación temporal introducen sobrecoste, por lo cual la relación FLOP no garantiza velocidad.

**Ejemplo 12.** Para $m=n=512$ y $r=32$, hay 32768 pesos en lugar de 262144, exactamente un octavo. Si la matriz tiene rango 32 exacto, no se introduce error matemático, aunque sí redondeo. El laboratorio C usa un operador aproximadamente de rango seis; la factorización reproduce mucho mejor su salida que eliminar arbitrariamente gran parte de los pesos. El laboratorio E mide otra matriz de rango 32 exacto.

![Poda frente a bajo rango en un operador sintético](figuras/05-compresion.png)

## 14. Destilación de conocimiento

Sea un profesor fijo con logits $z^t$ y estudiante con logits $z^s$. Definimos $p_i^{(T)}=\exp(z_i^t/T)/\sum_j\exp(z_j^t/T)$ y $q_i^{(T)}$ análogamente para el estudiante. La temperatura $T$ es adimensional y no se interpreta como temperatura física. Para $T>1$ las probabilidades se suavizan y revelan relaciones entre clases. Combinamos etiquetas observadas con el profesor:

$$L=(1-\alpha)\operatorname{CE}(y,q^{(1)})+\alpha T^2D_{KL}(p^{(T)}\|q^{(T)}).$$

Derivemos la contribución suave. La parte dependiente del estudiante es $-\sum_i p_i\log q_i$. De $\log q_i=z_i/T-\log\sum_j\exp(z_j/T)$ obtenemos $\partial L_{KL}/\partial z_k=(q_k-p_k)/T$. Para temperatura grande, las probabilidades centradas se aproximan por $1/K+(z_i-\bar z)/(KT)$; la diferencia es de orden $1/T$. El gradiente sin escalar es entonces de orden $1/T^2$; multiplicar por $T^2$ evita que se vuelva innecesariamente pequeño en ese régimen. No garantiza igualdad exacta de escalas para cualquier temperatura. El profesor puede transmitir sus errores; contrastar con datos independientes y controlar su coste de entrenamiento. En regresión física se puede destilar campos, gradientes, distribuciones predictivas o invariantes, pero cada objetivo requiere validación separada.

**Ejemplo 13.** Profesor con logits (2,1,0): a $T=1$, las probabilidades son aproximadamente (0.665,0.245,0.090); a $T=2$, (0.506,0.307,0.186). La tercera clase gana información relativa frente al objetivo duro (1,0,0). En el laboratorio D se construye un profesor probabilístico fijo que genera datos sintéticos; dos estudiantes lineales comparten inicialización y presupuesto de optimización. La destilación reduce KL respecto a ese profesor en el ensayo, sin afirmar que una red pequeña iguale a cualquier profesor real.

![Destilación frente a aprendizaje con etiquetas duras](figuras/06-destilacion.png)

## 15. Benchmarking computacional y estadística

Comparar métodos exige fijar dispositivo, software, número de hilos, tipo, forma, lote, entradas, criterio de calidad y frontera temporal. Calentar antes de medir para inicializar kernels, caché y compilación. Registrar por separado cold start, latencia de operación con datos residentes y latencia extremo a extremo. CUDA es asíncrono; un cronómetro del host sin sincronizar puede medir solo el despacho. Los eventos CUDA son otra opción para tiempo del dispositivo. Sincronizar cada llamada cambia el grado de solapamiento; medir throughput de un stream puede exigir sincronizar únicamente al inicio y al final de un conjunto de operaciones.

Reportar mediana, p95, número de repeticiones y dispersión; con pocas muestras un percentil extremo tiene incertidumbre alta. En mediciones pareadas alternar orden de configuraciones o usar bloques aleatorizados para evitar confundir calentamiento térmico con el método. Separar múltiples ejecuciones y semillas para evaluar robustez. Para comparar errores predictivos, utilizar ejemplos pareados y, cuando haya dependencia temporal, remuestrear ensayos completos. Un benchmark de FLOP/s no sustituye un benchmark de aplicación. Una diferencia estadísticamente detectable tampoco implica importancia práctica. Documenta la instrumentación de potencia si mides energía; aquí no se midió.

**Ejemplo 14.** Si 128 observaciones se procesan en 0.8 ms, el throughput de cómputo es $128/0.0008=160000$ observaciones/s. Si la adquisición del lote espera 12 ms, la latencia de una observación no es 0.8 ms. La Clase 54 explica esa diferencia. En el laboratorio E se comparan tiempos de CPU para dos representaciones equivalentes, no tiempos de calibración o de transferencia; la prueba GPU es opcional y no se ejecutó en el entorno de preparación.

![Benchmark real en CPU](figuras/07-benchmark.png)

## 16. Presupuesto de LLM, metadatos y limitaciones de Amdahl

Para $P$ pesos, $b$ bits por código y un bloque de $g$ pesos con una escala de $s_b$ bits, el tamaño empaquetado ideal (si $P$ es múltiplo de $g$) es $P(b+s_b/g)/8$ bytes. En general se usa techo para bloques y para el empaquetado. Puntos cero, alineación, cabeceras y buffers añaden memoria. La caché KV de un transformer para lote $B$, $L$ capas, longitud de contexto $n$, $h_{kv}$ cabezas de clave/valor y dimensión $d_h$, con $b_{kv}$ bytes por elemento, ocupa aproximadamente $2BLnh_{kv}d_hb_{kv}$ bytes. El 2 cuenta K y V. Reducir los bits de pesos no implica reducir esta caché ni activaciones.

**Ejemplo 15.** Para mil millones de pesos INT4 y escalas FP16 por bloque de 64, el coste es 0.53125 GB decimales frente a 2 GB en FP16: compresión de 3.765 veces, no cuatro. Una caché KV de lote 1, 32 capas, 4096 tokens, ocho cabezas KV de dimensión 128 y FP16 necesita $2\cdot32\cdot4096\cdot8\cdot128\cdot2=536870912$ B = 512 MiB. El presupuesto final debe incluir además el runtime. Si el 65 % del tiempo mejora cuatro veces y se añade 3 % de overhead respecto al tiempo original, $T'/T=0.35+0.65/4+0.03=0.5425$, aceleración de 1.843, no cuatro.

## 17. Optimización multiobjetivo y aplicación científica

Una configuración $a$ domina $b$ si no es peor en todos los costes considerados y es estrictamente mejor en al menos uno. La frontera de Pareto conserva configuraciones no dominadas. Puede cambiar al incorporar consumo, latencia p95 o incertidumbre. Una suma ponderada de costes requiere escalas y preferencias justificadas y no recupera necesariamente zonas no convexas de la frontera. La selección por restricciones resulta natural en ciencia: por ejemplo, error máximo tolerable de frecuencia, energía, o violación de una condición de contorno. Una PINN comprimida puede mantener RMSE bajo y perder exactitud del residuo si sus derivadas se degradan. Deben comprobarse también estabilidad en rollout y conservación de invariantes en modelos dinámicos.

**Ejemplo 16.** Configuraciones con pares (latencia normalizada, error) A=(1,0.02), B=(0.7,0.025), C=(0.75,0.05), D=(0.5,0.09). B domina C; A, B y D son no dominadas. Si el error permitido es 0.04 y se minimiza latencia, B es elegida. Si existe incertidumbre en las estimaciones, una diferencia de 0.001 puede no justificar la decisión; repite mediciones. El laboratorio F usa una frontera hipotética, no resultados de un LLM.

![Coste de escalas y frontera de Pareto ilustrativa](figuras/08-pareto.png)

## 18. Laboratorios y proyecto integrador

Ejecuta [Laboratorio](laboratorio.ipynb) en orden: A, precisión y escalado; B, cuantización y calibración; C, poda y bajo rango; D, destilación; E, benchmark; F, presupuesto y Pareto. Compara los números con las salidas guardadas, especialmente las dependientes del hardware. A–C y F son experimentos analíticos o sintéticos; E mide CPU, y CUDA es opcional. D utiliza PyTorch CPU si está disponible. No se requieren descargas ni dependencias nuevas si se dispone del entorno de las clases anteriores. Los tiempos de una única máquina no son extrapolables. Las figuras están disponibles aun sin ejecutar los notebooks.

Proyecto: selecciona un operador de predicción de sensores, como un clasificador de estados físicos o un modelo térmico de una clase previa. Define tolerancia de error antes de comprimir. Separa ensayos por condición física en entrenamiento, calibración, validación y prueba. Compara línea base FP32, al menos dos anchos de cuantización y una estrategia estructural (poda o bajo rango). Si entrenas un estudiante, conserva la división de datos y compara con uno de igual tamaño sin destilación. Mide memoria teórica y real del formato, latencia mediana y p95 con lote 1 y lote mayor, y métricas de calidad por régimen. Incluye tres semillas cuando haya entrenamiento. Documenta hardware, entorno, ejecución, incertidumbre y límites. Si solo simulaste cuantización, declara que el benchmark no mide INT8 nativo. Presenta frontera de Pareto y elige una configuración con criterios explícitos. No se exige superar la línea base.

## 19. Formulario, glosario y errores frecuentes

| Concepto | Expresión |
|---|---|
| Unidad de redondeo | $u=2^{-m-1}$ |
| Escalado | $\nabla(SL)=S\nabla L$ |
| Cuantización afín | $q=\operatorname{clip}(\operatorname{round}(x/s)+z)$ |
| Descuantización | $\hat x=s(q-z)$ |
| Varianza uniforme | $s^2/12$ sin clipping |
| CSR FP32 | $8k+4(m+1)$ B |
| Bajo rango | $r(m+n)$ pesos, error cuadrado $\sum_{j>r}\sigma_j^2$ |
| Destilación | $(1-\alpha)CE+\alpha T^2 KL$ |
| Peso por bloque | $P(b+s_b/g)/8$ B ideal |
| Amdahl con overhead | $S=1/(1-f+f/s+o)$ |

Glosario: **autocast**, política de selección de tipo de operación; **underflow**, pérdida de magnitudes diminutas; **clipping**, saturación fuera de rango; **STE**, gradiente sustituto; **GEMM**, multiplicación de matrices general; **warp**, unidad de agrupación de hilos CUDA; **kernel**, rutina ejecutada en el dispositivo, no función kernel de SVM; **throughput**, resultados por segundo; **p95**, percentil 95 de latencia; **Pareto**, conjunto no dominado. Evita confundir bits de almacenamiento con precisión de acumulación, ceros con operaciones omitidas, calidad de profesor con verdad física, RAM del sistema con VRAM, tamaño de checkpoint con memoria máxima de inferencia y throughput con latencia. Los números de este capítulo son ejemplos propios salvo las definiciones fundamentadas en las fuentes indicadas.

## 20. Cierre y autoevaluación

Explica por qué FP16 y BF16 pueden comportarse de forma diferente aun teniendo la misma longitud. Deduce el cuantizador afín y su cota de error, especifica cuándo falla la aproximación uniforme y justifica la escala de la acumulación. Demuestra el ahorro de una matriz de bajo rango, contrástalo con CSR y describe la necesidad de kernels dispersos. Deduce el gradiente de destilación y la motivación del factor $T^2$. Diseña una comparación CPU/GPU que no confunda despacho asíncrono con tiempo de ejecución. Resuelve [Ejercicios](ejercicios.ipynb) antes de consultar [Soluciones](soluciones.ipynb); realiza [Evaluación](evaluacion.md) y registra tus resultados de forma privada. La siguiente clase será Despliegue: llevaremos un modelo validado a un servicio o dispositivo local, con contratos de entrada/salida y pruebas reproducibles.
