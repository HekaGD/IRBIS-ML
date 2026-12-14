# Clase 54 — Arquitectura de ML Systems

**IRBIS ML · Módulo VI · Unidad 30 · Nivel universitario**

## 0. Ruta de aprendizaje

Tiempo sugerido: 14 horas (4 de teoría y deducciones, 2 de problemas, 4 de laboratorio, 3 de proyecto y 1 de evaluación). Requisitos: álgebra matricial, programación científica, optimización, redes densas, evaluación de modelos y elementos de probabilidad. Recuperaremos conceptos físicos de energía, potencia y transporte, pero aplicados ahora a sistemas que ejecutan algoritmos de aprendizaje automático. El objetivo no es memorizar modelos comerciales de procesadores sino explicar por qué un algoritmo matemáticamente correcto puede ser inviable por restricciones de memoria, tiempo, datos o energía.

Al finalizar podrás caracterizar cargas de entrenamiento e inferencia, elaborar un presupuesto de memoria, derivar cotas de rendimiento, distinguir CPU y aceleradores, identificar cuellos de botella, diseñar mediciones reproducibles y argumentar una arquitectura para un instrumento científico. Consulta [Referencias](referencias.md) para las lecturas exactas de Reddi. Las derivaciones, ejemplos y laboratorios son desarrollos propios; las máquinas hipotéticas no representan especificaciones comerciales. Los experimentos no requieren GPU.

## 1. Del algoritmo al sistema

Un modelo es una función parametrizada $f_\theta$; un sistema de ML es la composición de adquisición, transformación, cómputo, transporte, almacenamiento y decisiones que hacen útil esa función. Por ejemplo, un clasificador de señales acústicas recibe muestras digitalizadas, aplica un filtro, construye características, genera probabilidades y almacena un evento. Cada componente puede introducir errores, retrasos y consumo. La exactitud del clasificador en un conjunto independiente es necesaria pero insuficiente para validar el instrumento. Si el dispositivo pierde la mitad de las señales por saturación, la exactitud sobre las señales retenidas puede ocultar el fallo físico.

Reddi organiza el análisis de un nodo mediante los ejes datos, algoritmo y máquina (D–A–M). No son etapas independientes: reducir la frecuencia de muestreo modifica los datos y puede limitar la frecuencia física recuperable; cambiar la red modifica el algoritmo y su uso de memoria; sustituir un procesador modifica las prestaciones y restricciones del sistema. Considera un presupuesto múltiple: exactitud, tiempo de respuesta, capacidad, potencia, coste, privacidad y reproducibilidad. Una solución es factible si satisface todas las restricciones pertinentes, no solo la que posee el indicador más alto.

**Ejemplo 1.** Un detector de impulsos con ventana de 100 ms y tiempo de cálculo de 5 ms no responde a un evento que exige decisión en 20 ms si necesita acumular la ventana completa después del inicio del evento. Reducir el cómputo a 1 ms tampoco resuelve ese requisito. Debemos revisar el esquema causal, el solapamiento, la latencia de adquisición y el modelo de decisión. Distingue el instante físico del evento del instante de llegada del dato al software.

## 2. Ciclo de vida y propagación de restricciones

El ciclo de vida comprende definición del problema, adquisición y preparación, desarrollo, evaluación, despliegue y mantenimiento. Es un lazo: las observaciones de producción pueden exigir una nueva calibración o revisión de la hipótesis. Al definir el objetivo debemos especificar población, condiciones experimentales, coste de errores y referencia de comparación. En física, las condiciones ambientales y la incertidumbre instrumental también forman parte del contrato de entrada. Versionar el modelo sin versionar calibración y transformaciones no permite reconstruir el resultado.

La separación de entrenamiento, validación y prueba debe considerar la unidad experimental. Para señales de un mismo ensayo, las ventanas vecinas suelen estar correlacionadas; una separación aleatoria de ventanas puede colocar casi el mismo evento en entrenamiento y prueba. Es preferible reservar ensayos, especímenes o periodos completos según el objetivo de generalización. La transformación se ajusta únicamente con entrenamiento y se aplica posteriormente sin volver a ajustar. Una evaluación puede combinar sensibilidad, falsos positivos por hora, calibración y p95 de latencia, con intervalos obtenidos por ensayos independientes.

**Ejemplo 2.** Un sensor de 32 canales, frecuencia de 2 kHz por canal y 16 bits por muestra produce $32(2000)(2)=128000$ B/s. En un día continuo se obtienen 11.0592 GB decimales, antes de marcas temporales, cabeceras y redundancia. Si solo almacenamos características, disminuye el volumen pero perdemos información para reanalizar señales; la política de retención debe decidir qué segmentos crudos conservar. No confundas tasa de bits con tasa de bytes ni duración de adquisición con tiempo de procesamiento.

## 3. Ley de tiempo y unidades computacionales

Sea $N$ la cantidad de muestras procesadas, $c$ el trabajo aritmético por muestra (FLOP/muestra) y $R$ la tasa efectiva (FLOP/s) bajo la carga definida. La relación dimensional presentada por Reddi se escribe

$$T=N\,c/R.$$

Se puede interpretar como $T=W/R$, donde $W=Nc$ es trabajo total. Si $R=W/T$ se obtiene retrospectivamente, la relación es una identidad; para predecir tiempos debemos estimar $R$ independientemente, incluyendo o separando esperas. Una multiplicación y una suma se cuentan como dos FLOPs en este curso, incluso si una instrucción FMA ejecuta ambas. FLOP mide trabajo, FLOP/s mide tasa; no son intercambiables. Los prefijos GB y TFLOP son decimales; MiB y GiB son binarios. Una reducción de operaciones no implica una reducción proporcional de tiempo, porque $R$ puede disminuir si el nuevo algoritmo usa peor el hardware.

**Ejemplo 3.** Procesar $2\times10^6$ muestras con $5\times10^6$ FLOP por muestra supone $10^{13}$ FLOP. A 2 TFLOP/s sostenidos se obtienen 5 s de cómputo. Si hay 3 s de carga y sincronización seriales, el total es 8 s. Si se duplica solo la tasa de cómputo, resulta 5.5 s, una aceleración de 1.45, no de 2. El modelo exige separar tiempos no solapados; sumar tiempos que se ejecutan simultáneamente los contaría dos veces.

## 4. Cargas de entrenamiento e inferencia

Una inferencia transforma entradas en salidas con parámetros fijos. El entrenamiento ejecuta propagación directa, cálculo de pérdida, propagación inversa y actualización. Una capa densa $Y=XW+b$ con $X\in\mathbb R^{B\times d}$ y $W\in\mathbb R^{d\times h}$ tiene $Bdh$ multiplicaciones y $Bh(d-1)$ sumas en el producto. En la convención aproximada de dos FLOPs por MAC: $F_{\rm fwd}\simeq2Bdh$. Si $G=\partial L/\partial Y$, la regla de la cadena produce $\partial L/\partial W=X^TG$ y $\partial L/\partial X=GW^T$. Cada producto tiene aproximadamente el mismo trabajo. Si se requieren ambas derivadas, la parte dominante de entrenamiento es $6Bdh$, sin incluir optimizador, sesgos, pérdidas, activaciones ni otros operadores. Para la primera capa a menudo no se requiere el gradiente de entrada. No extiendas automáticamente ese factor a toda arquitectura.

**Ejemplo 4.** Con $B=64,d=128,h=512$, el forward cuesta aproximadamente 8 388 608 FLOP y el conjunto forward y dos gradientes unos 25 165 824 FLOP. La memoria de $X$ en FP32 es $64\cdot128\cdot4=32768$ B (32 KiB), mientras que $W$ ocupa 256 KiB. Una inferencia de lote uno conserva el tamaño de pesos pero reduce mucho el trabajo, por lo que la intensidad aritmética puede caer. El entrenamiento no es simplemente una inferencia más larga.

## 5. CPU: control, vectorización y paralelismo

Una CPU generalista combina núcleos, ejecución escalar y vectorial, registros, cachés, predicción de saltos y control de instrucciones. Resulta apropiada para adquisición, lógica irregular, preprocesamiento, operaciones pequeñas y coordinación. SIMD ejecuta operaciones sobre varias componentes de un vector mediante una instrucción, mientras que varios núcleos pueden trabajar sobre tareas independientes. NumPy delega operaciones densas a rutinas compiladas, habitualmente BLAS. Un bucle Python que invoca una rutina por fila añade despacho, interpretación y posibles asignaciones; una sola operación matricial reduce ese coste y permite optimizar accesos.

La concurrencia de hilos no implica escalamiento lineal: dos hilos pueden competir por caché o ancho de banda; bibliotecas que ya crean hilos pueden sobresuscribir recursos si se ejecutan desde muchos procesos. La ley de Amdahl aparece aun dentro de un núcleo si una fracción no puede vectorizarse. Un benchmark de una CPU requiere fijar número de hilos, dtype, dimensiones, contigüidad y versiones de biblioteca. El laboratorio C utiliza un hilo BLAS y compara resultados con tolerancias. Los tiempos son mediciones del entorno de ejecución, no garantías de rendimiento en tu equipo.

![Microbenchmark de vectorización](figuras/03-vectorizacion.png)

## 6. GPU y aceleradores especializados

Una GPU combina muchos recursos de cálculo con un modelo de ejecución orientado a paralelismo de datos. En SIMT los hilos se agrupan para emitir instrucciones de forma coordinada; divergencias de flujo de control pueden reducir la utilización. Un kernel es una función lanzada sobre el dispositivo. Los datos suelen residir en memoria del dispositivo; transferirlos desde el host y sincronizar introduce gastos adicionales. Un gran número de hilos ayuda a ocultar latencias mediante trabajo independiente, pero no aumenta mágicamente el ancho de banda. Tensor Cores u otras unidades matriciales aceleran patrones específicos y precisiones compatibles; sus cifras máximas no describen operaciones arbitrarias.

Una TPU utiliza, entre otros recursos, unidades matriciales de organización sistólica: valores se desplazan por una red de elementos de proceso, favoreciendo la reutilización. FPGA reconfigura circuitos para una aplicación; ASIC fija una especialización y puede conseguir eficiencia a costa de flexibilidad. Un SoC puede integrar CPU, acelerador, memoria y periféricos. La elección depende de capacidad, rendimiento sostenido, software, disponibilidad y estabilidad de la carga. Una GPU potente no sustituye un circuito de adquisición temporalmente determinista, ni un microcontrolador pequeño es adecuado para cualquier entrenamiento.

**Ejemplo 5.** Supón que el cálculo CPU tarda 2 ms y el mismo cálculo en un acelerador tarda 0.3 ms, pero transferencias y lanzamiento suman 2.1 ms. El tiempo total del acelerador es 2.4 ms: es más lento para ese caso. Si los datos permanecen en el dispositivo durante diez operaciones equivalentes y el gasto fijo se paga una sola vez, el tiempo idealizado es 5.1 ms frente a 20 ms. La condición decisiva es la frontera de medición y la posibilidad real de reutilizar datos.

## 7. Jerarquía de memoria y localidad

Registros, cachés, SRAM local, memoria principal y almacenamiento poseen distintas capacidades, latencias y anchos de banda. La localidad temporal significa reutilizar un dato antes de expulsarlo de un nivel rápido; la espacial significa acceder a direcciones próximas. Una matriz almacenada por filas permite que elementos consecutivos de una fila se encuentren contiguos. NumPy representa una vista mediante forma y strides; con FP64 cada elemento ocupa 8 B. Una vista que selecciona cada segunda columna tiene stride de 16 B en ese eje. La copia contigua puede permitir transferencias y reducciones más eficientes, pero exige una operación adicional y memoria temporal. El coste de la copia debe incluirse si ocurre en cada inferencia.

La capacidad de memoria responde a si un conjunto de tensores cabe simultáneamente; el ancho de banda responde a cuánto se puede transportar por unidad de tiempo. Una capa puede caber y sin embargo estar limitada por transferencias repetidas. Una caché reduce el tráfico a memoria externa solo si conserva datos que se reutilizan; contar todos los accesos lógicos como transferencias DRAM sería incorrecto. Un contador de hardware o un perfilador puede medir los bytes realmente transferidos. En el laboratorio se comparan vistas de igual contenido, no se pretende medir directamente ancho de banda DRAM ni inferirlo de bytes lógicos.

![Efecto de la localidad](figuras/04-localidad.png)

**Ejemplo 6.** Una matriz FP64 de $2048\times2048$ ocupa $2^{22}\cdot8=32$ MiB. Una vista de ese tamaño sobre una matriz con el doble de columnas comparte un buffer de 64 MiB; `view.nbytes` cuenta 32 MiB lógicos, no la memoria completa retenida. Una copia requiere otros 32 MiB mientras exista el buffer original. Por eso `nbytes` no mide el RSS total del proceso.

## 8. Presupuesto de memoria del modelo

Sean $P$ parámetros almacenados con $b_w$ bytes por parámetro. Los pesos ocupan $Pb_w$. Entrenamiento con Adam FP32 clásico: parámetros, gradientes y dos momentos, cada uno de 4 B por parámetro, suman $16P$ B si coexisten. A ello se agregan activaciones guardadas para backpropagation, estados escalares, buffers, workspace, allocator y memoria del entorno. Un lote $B$ aumenta generalmente activaciones de una red densa de manera proporcional a $B$; no multiplica la cantidad de pesos. Las variantes de Adam, precisión mixta y checkpointing pueden cambiar el presupuesto. Algunas implementaciones mantienen una copia maestra FP32; no se puede asumir que convertir pesos a 16 bits reduzca a la mitad toda la memoria.

**Ejemplo 7.** Para la MLP del laboratorio, $W=128(512)+512^2+512(10)=332800$ pesos; sesgos $512+512+10=1034$, luego $P=333834$. Los pesos FP32 ocupan $1335336$ B. La contabilidad de entrenamiento da $16P=5341344$ B, aproximadamente 5.094 MiB. Con lote 256 y activaciones aproximadas $4B(128+512+512+10)$, se añaden 1.135 MiB. El total estimado es 6.229 MiB, no una medición de VRAM. Antes de desplegar, mide el pico de memoria con el framework real y comprueba el margen para variaciones de forma.

![Presupuesto de memoria por lote](figuras/02-memoria.png)

## 9. Intensidad aritmética y modelo Roofline

Para un kernel definimos trabajo $F$ en FLOP y tráfico $Q$ en bytes en una frontera específica. Intensidad $I=F/Q$. Si el máximo aritmético compatible con la precisión es $R_{\max}$ y el ancho de banda de esa frontera es $\beta$, necesariamente $T\ge F/R_{\max}$ y $T\ge Q/\beta$. Bajo solapamiento ideal se obtiene la cota

$$T\ge\max(F/R_{\max},Q/\beta),\qquad R=F/T\le\min(R_{\max},\beta I).$$

La intersección es $I_*=R_{\max}/\beta$, con unidades FLOP/B. Si $I<I_*$, el techo de ancho de banda es menor; si $I>I_*$, el techo aritmético es menor. Estas son cotas, no garantías de saturación. Dependencias, latencia, tamaño de problema, mezcla de instrucciones y transferencias pueden situar el rendimiento por debajo de ambos techos. Para medir intensidad no se pueden mezclar tráfico L1 con ancho de banda de memoria externa.

**Ejemplo 8.** Para una máquina hipotética de 10 TFLOP/s y 250 GB/s: $I_*=40$ FLOP/B. Con $I=0.5$, el techo es 125 GFLOP/s; para $I=64$, es 10 TFLOP/s. Si duplicamos el pico sin cambiar ancho de banda, el primer caso conserva la misma cota. Si duplicamos ancho de banda, el techo del primer caso aumenta a 250 GFLOP/s. La mejora más útil depende de la posición del kernel y del tiempo que consume dentro del sistema.

![Roofline de máquina hipotética](figuras/05-roofline.png)

## 10. Reutilización en productos de matrices

Considera $C=AB$ con matrices cuadradas de dimensión $n$ y elementos FP32. Si cada entrada se lee una vez y la salida se escribe una vez, $Q=12n^2$ B y $F\simeq2n^3$ FLOP, por lo que $I\simeq n/6$. Es una idealización de tráfico mínimo para esa operación sin leer un C previo; no presupone que las matrices quepan en caché. Un producto vector-matriz de lote uno, en cambio, usa cada peso una vez; para matrices grandes y vectores pequeños en comparación, $I\simeq2/4=0.5$ FLOP/B. Al aumentar el lote reutilizamos la matriz de pesos para varias muestras y la intensidad puede crecer. No toda inferencia puede agrupar muestras debido a tiempos de respuesta o dependencias temporales.

El tiling divide matrices en bloques que caben en memoria rápida. Para bloques $t\times t$ de A, B y C en FP32 una contabilidad mínima de almacenamiento es $12t^2$ B; $t=32$ requiere 12 KiB, mientras que $t=64$ exige 48 KiB. En hardware real deben considerarse múltiples bloques residentes, alineación y doble buffering. La fusión de operaciones puede eliminar materialización de tensores intermedios, pero no cambia necesariamente el trabajo matemático. Distingue mejoras algorítmicas de mejoras en la implementación.

**Ejemplo 9.** Para $n=384$, la intensidad ideal es 64 FLOP/B, a la derecha de $I_*=40$ de la máquina de ejemplo. Para $n=96$, vale 16 FLOP/B y el techo es 4 TFLOP/s. Si el tráfico real es el doble de la estimación, las intensidades se reducen a 32 y 8 FLOP/B; el primer producto pasa al lado limitado por ancho de banda. Por eso un cálculo de mínimo tráfico no basta para identificar el cuello de botella real.

## 11. Pipeline de datos y solapamiento

La adquisición y el preprocesamiento pueden alimentar el cálculo a través de colas. Si tres recursos independientes procesan lotes en orden con tiempos constantes $t_1,t_2,t_3$, sin gastos adicionales, el primero termina en $\sum_jt_j$. Después de llenar la tubería, cada lote finaliza cada $\max_j t_j$ en el caso ideal. Para $N$ lotes:

$$T_{\rm serial}=N\sum_jt_j,\quad T_{\rm pipe}=\sum_jt_j+(N-1)\max_jt_j.$$

La deducción puede realizarse mediante recurrencia de finalización $F_{ij}=t_j+\max(F_{i-1,j},F_{i,j-1})$, con fronteras cero. La condición asegura que la etapa j esté libre y el lote i haya terminado la anterior. Una cola finita y variabilidad pueden producir bloqueo o inanición de etapas. La simulación asume almacenamiento intermedio suficiente; no significa que una implementación real con tres hilos logre el solapamiento. El prefetch puede consumir memoria y competir con otras tareas de adquisición.

**Ejemplo 10.** Con 5, 8 y 3 ms para 40 lotes, el tiempo secuencial es 640 ms y el ideal solapado 328 ms, aceleración 1.951. El cuello de botella es preprocesamiento (8 ms). Acelerar la tercera etapa a 1 ms reduce el llenado en 2 ms pero no cambia la cadencia estacionaria. Acelerar la segunda a 4 ms desplaza el cuello a lectura (5 ms). La optimización debe dirigirse al límite activo.

![Diagrama temporal del pipeline](figuras/01-pipeline.png)

## 12. Latencia, throughput y colas

Latencia es el tiempo de una solicitud individual, medido entre dos instantes bien definidos. Throughput es cantidad completada por unidad de tiempo; puede medirse para un servidor saturado o bajo la demanda observada. En una ventana con $N$ solicitudes completadas y duración $T$, $X=N/T$. El p95 es un cuantil de latencia: 95% de la distribución estimada queda aproximadamente debajo de ese valor. Una media puede esconder colas largas. Un objetivo de servicio (SLO) es una meta cuantitativa; un SLA es un acuerdo que puede incorporar consecuencias. En el laboratorio usamos un umbral didáctico p95 de 20 ms.

Ley de Little: para un sistema estable observado durante suficiente tiempo, el número medio en el sistema $L$ satisface $L=\lambda W$ si las definiciones de llegada, salida y permanencia son coherentes. No exige exponenciales. Se obtiene dividiendo el área bajo el número de solicitudes presentes por el tiempo; cada solicitud contribuye su permanencia, salvo correcciones de frontera que desaparecen asintóticamente. Si las llegadas superan de forma persistente la capacidad y no se descartan solicitudes, la cola crece y no existe estado estacionario. La latencia de un kernel no informa por sí misma del tiempo de espera.

**Ejemplo 11.** Una estación recibe 500 solicitudes/s y la permanencia media es 8 ms. Entonces $L=500(0.008)=4$ solicitudes en promedio, incluyendo las atendidas. Si se duplica la tasa sin aumentar capacidad y la cola se vuelve inestable, no podemos seguir usando el resultado estacionario para pronosticar un L finito. Un promedio pequeño tampoco garantiza cumplir un p95 exigente.

## 13. Agrupación de solicitudes y latencia de adquisición

Un modelo de servicio para lotes es $s(B)=s_0+cB$: gasto fijo de lanzamiento y trabajo marginal. La capacidad bajo demanda continua es $B/s(B)$. Para llegadas periódicas separadas por $\Delta$, si el servidor está libre y espera lotes completos, la primera solicitud espera $(B-1)\Delta$; la última espera cero. Promediando la progresión aritmética, la espera media de agrupación es $(B-1)\Delta/2$. El tiempo de servicio se añade a todas; con tráfico irregular hay además colas y puede ser necesario un timeout. En señales con ventanas solapadas, distinguir ventanas por segundo de muestras por segundo es obligatorio. Mayor capacidad no implica necesariamente mayor throughput observado: el sistema puede estar limitado por demanda.

**Ejemplo 12.** $s(B)=1+0.15B$ ms, $\Delta=2$ ms. Para $B=8$, $s=2.2$ ms y la latencia de la primera solicitud es 16.2 ms; para $B=16$ llega a 33.4 ms. Con estas llegadas el p95 calculado en laboratorio cumple 20 ms hasta B=8 entre los tamaños probados. La capacidad de B=8 es 3636 solicitudes/s, pero la demanda es solo 500/s. El throughput finito de la simulación puede diferir ligeramente de 500 por la elección de la ventana temporal; no es una medición del servidor en saturación.

![Latencia según lote](figuras/06-latencia.png)

![Capacidad frente a throughput](figuras/07-throughput.png)

## 14. Escalamiento y ley de Amdahl

Si una fracción $f$ del tiempo original no se paraleliza y el resto se reparte idealmente entre $p$ recursos, el tiempo es $T_p=T_1[f+(1-f)/p]$. Entonces $S_p=T_1/T_p=1/[f+(1-f)/p]$ y la eficiencia $\eta_p=S_p/p$. Cuando $p\to\infty$, $S\to1/f$ si $f>0$. Es escalamiento fuerte: trabajo fijo. En escalamiento débil aumentamos el trabajo con el número de recursos; evaluamos si el tiempo permanece constante, no confundimos ambas métricas. El modelo no incluye costes de comunicación, sincronización, desequilibrio ni cambios de caché. La ley puede fallar como predicción si se altera la carga.

**Ejemplo 13.** Con $f=0.05$ y $p=8$, $S=1/(0.05+0.95/8)=5.926$ en el caso ideal. Si añadimos a una tarea de 100 s el coste $0.8\log_2(p)$ s, obtenemos 19.275 s y $S=5.188$. La eficiencia es 0.649. No sería correcto afirmar que ocho nodos multiplican ocho veces el rendimiento. El laboratorio extiende el cálculo a 64 nodos y muestra la pérdida de eficiencia.

## 15. Nodo, rack y flota

El volumen II de Reddi distingue escalas físicas donde surgen límites diferentes: dentro del nodo, memoria y enlaces; en un rack, potencia y refrigeración; entre nodos, comunicación; en una flota, tolerancia a fallos y coordinación. El paralelismo de datos replica el modelo y reparte lotes; para mantener coherencia debe agregar gradientes. El paralelismo de modelo reparte parámetros o capas, y puede exigir transferencias intermedias. La elección depende de memoria, velocidad de enlace y dependencias de cómputo. La comunicación simplificada de un mensaje de $Q$ bytes por un enlace de ancho $\beta$ y latencia fija $\alpha$ cuesta $\alpha+Q/\beta$. Un colectivo real tiene topología, varios pasos, contención y protocolos; no lo representamos aquí como un único mensaje exacto.

**Ejemplo 14.** Transferir 100 MB por un enlace hipotético de 10 GB/s tiene cota de 10 ms de serialización; con latencia fija 50 µs, el modelo da 10.05 ms. Si el cálculo que precede a la transferencia dura 5 ms, la comunicación ya supera al cómputo. Solapar puede ayudar si no hay dependencias; aumentar la capacidad aritmética no resuelve por sí solo el enlace. Las especificaciones de red suelen estar en bits/s: verifica la conversión a bytes/s.

## 16. Energía, potencia y restricciones físicas

La energía consumida es $E=\int P(t)dt$. Para potencia constante, $E=PT$; 1 Wh = 3600 J. A la energía del acelerador pueden añadirse CPU, memoria, almacenamiento, redes y refrigeración. El límite térmico puede reducir frecuencia sostenida: un benchmark breve puede capturar ráfagas que no se mantienen durante entrenamiento. Mover datos consume energía, por lo que la reutilización puede beneficiar tanto tiempo como energía. La energía por predicción exige dividir energía de una ventana por inferencias completadas en esa misma ventana y declarar si se resta consumo en reposo. Una fuente con mayor potencia nominal no implica consumo real constante igual a esa potencia.

**Ejemplo 15.** Un nodo supuesto de 200 W realiza la tarea de 100 s: $E=20000$ J = 5.556 Wh. Ocho nodos de 200 W durante 19.275 s consumen 30840 J = 8.567 Wh. Se reduce el tiempo casi cinco veces, pero aumenta energía 54.2%. Esto no es una medición del sistema de laboratorio; ilustra el conflicto entre objetivos. Si la aplicación exige 25 s, ocho nodos serían factibles dentro de los tamaños probados; para elegir se requiere comparar los demás límites de memoria, energía y coste.

![Escalamiento y energía estimada](figuras/08-escalamiento.png)

## 17. Benchmarking y diseño del experimento científico

La evaluación de sistemas exige una frontera clara: kernel aislado, modelo completo o pipeline extremo a extremo. Un benchmark debe informar forma, dtype, lotes, hardware, versión de software, estado térmico, hilos, calentamiento, repeticiones, estadísticos y criterios de exactitud. En CPU `perf_counter` mide tiempo de pared. En GPU, las operaciones pueden ser asíncronas y medir sin sincronización puede registrar solo el lanzamiento; los eventos del dispositivo y la sincronización explícita permiten medir otra frontera. No uses esa técnica como sustituto de la medición completa de entrada a salida. Compara algoritmos con la misma tarea y calidad objetivo; si una implementación pierde precisión, el resultado de rendimiento debe acompañarse de esa pérdida.

**Ejemplo 16.** En C comprobamos igualdad numérica y medimos siete repeticiones después de calentar las rutinas. La mediana de un bucle por filas se divide por la de `A@v` para obtener el speedup local. El intervalo P10–P90 es descriptivo de la dispersión y no un intervalo de confianza del parámetro poblacional. Repite el experimento en sesiones independientes si deseas estimar incertidumbre. Si el objetivo es inferencia en línea, cronometra también conversión de datos, transferencia, preprocesamiento y salida. Un perfil debe revelar el componente limitante y sugerir una intervención cuya hipótesis pueda refutarse mediante mediciones nuevas.

## 18. Laboratorios y proyecto integrador

Ejecuta el [Laboratorio](laboratorio.ipynb). A simula la adquisición de sensores y el pipeline; B construye presupuestos de parámetros y memoria; C mide vectorización y localidad en CPU; D calcula el roofline de una máquina hipotética; E estudia latencia y capacidad mediante llegadas periódicas; F modela escalamiento y energía. Los experimentos A, B, D, E y F son simulaciones o estimaciones explícitas. El bloque C no mide GPU ni consumo eléctrico. Las ocho figuras están disponibles sin ejecutar Python; al ejecutar los cuadernos en local puedes regenerarlas. `threadpoolctl` viene normalmente con scikit-learn en el entorno de IRBIS ML.

Proyecto: diseña el perfil de recursos de un detector de eventos de señales físicas. Escoge un problema realista (vibraciones, emisiones acústicas o temperatura), define frecuencia, número de canales y retención. Genera datos sintéticos y utiliza una referencia sencilla (umbral o regresión) junto a una MLP pequeña o un clasificador. Reserva ensayos completos, establece la calidad mínima, mide latencias de adquisición y cálculo por separado, compara lotes de 1 a 32, y presenta memoria estimada y pico medido si dispones de instrumento. No se exige GPU. Si la utilizas, separa tiempos host/dispositivo y documenta precisión. Presenta tres configuraciones con el mismo criterio de calidad, identifica cuello de botella mediante evidencias y formula una recomendación condicionada por restricciones. No uses un precio o consumo hipotético como medición; etiqueta todas las estimaciones. Entrega notebook, tablas, gráficas y una discusión reproducible de limitaciones.

## 19. Formulario, glosario y errores frecuentes

- Trabajo $F$ en FLOP, tasa $R$ en FLOP/s, tráfico $Q$ en B, ancho $\beta$ en B/s: $T=F/R$ cuando la tasa es efectiva; $I=F/Q$.
- Cota roofline: $R\le\min(R_{\max},\beta I)$; intensidad crítica $I_*=R_{\max}/\beta$.
- Densa: $P=dh+h$, forward $\simeq2Bdh$ FLOP; Adam FP32 clásico $16P$ B de estados persistentes y gradientes coexistentes.
- Pipeline ideal: $T=\sum t_j+(N-1)\max t_j$; latencia incluye espera; throughput = completados/tiempo.
- Amdahl: $S_p=1/[f+(1-f)/p]$ sin gastos; eficiencia $S_p/p$; energía $E=\int P(t)dt$.
- Glosario: kernel (operación ejecutable), SIMD (una instrucción, varios datos), SIMT (hilos coordinados), cache (memoria rápida de reutilización), stride (distancia en bytes entre elementos de un eje), batch (lote), workspace (memoria temporal), SLA (acuerdo de servicio), p95 (cuantil de latencia), acelerador (hardware especializado), escalamiento fuerte (trabajo fijo), goodput (trabajo útil por unidad de tiempo según la definición adoptada).
- Errores: confundir FLOP y FLOP/s, GB y GiB; asumir que el pico es sostenido; considerar solo pesos; omitir transferencias y calentamiento; comparar modelos con diferente calidad; medir una llamada GPU asíncrona sin sincronizar; confundir una simulación con benchmark; omitir la latencia de adquirir una ventana; comparar un lote saturado con tráfico real; suponer que menos tiempo implica menos energía.

## 20. Cierre y autoevaluación

Antes de continuar, explica cómo derivar el roofline por análisis dimensional, por qué una matriz con la misma cantidad de elementos puede tener distinto coste de acceso, cómo reconocer el recurso que limita una tubería, y por qué una CPU puede ser preferible a una GPU en un problema pequeño. Relaciona las restricciones de memoria, tiempo y calidad con las hipótesis de un experimento físico. Resuelve los diez [Ejercicios](ejercicios.ipynb), contrasta tus razonamientos con [Soluciones](soluciones.ipynb) y realiza la [Evaluación](evaluacion.md). El material disponible no implica aprobación. En la clase 55 estudiaremos optimización computacional: precisión mixta, cuantización, poda, destilación y benchmarking, sobre la base de estas restricciones.
