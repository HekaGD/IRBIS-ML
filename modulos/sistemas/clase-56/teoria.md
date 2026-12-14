# Clase 56 — Despliegue

**IRBIS ML · Módulo VI · Unidad 32 · Nivel universitario**

## 0. Ruta de aprendizaje

Tiempo sugerido: 14 horas (4 teoría, 2 ejercicios, 4 laboratorio, 3 proyecto, 1 evaluación). Requisitos: regresión (21), selección de modelos (35), Transformers (42–43), incertidumbre (53), arquitectura (54) y optimización (55). El objetivo es transformar un predictor verificable en un servicio que respete un contrato científico y computacional. Al terminar podrás formular ese contrato, construir una API con validación, calcular recursos y latencias, comparar inferencia local y remota, diseñar una ventana de adquisición y evaluar la viabilidad de un modelo entero en un dispositivo embebido. Usaremos un sustituto térmico sintético, un detector de vibraciones y simulaciones de colas y energía. Ninguno debe utilizarse como controlador de seguridad o instrumento certificado. Las referencias de Reddi y documentación complementaria están en [Referencias](referencias.md); las deducciones y experimentos son propios.

## 1. Del predictor al servicio científico

Un modelo entrenado es una función parametrizada $f_\theta:\mathcal X\to\mathcal Y$. Durante el entrenamiento se optimiza una pérdida sobre datos históricos. Durante el despliegue la función se evalúa sobre entradas que llegan de otro sistema, posiblemente en tiempos irregulares. Su calidad ya no depende exclusivamente del error estadístico: también depende de que las unidades, escalas, frecuencia de adquisición y preprocesamiento coincidan con los que definieron el problema. Una red capaz de estimar una temperatura a 0.1 K no ofrece esa precisión si el servicio recibe grados Celsius donde espera kelvin. La interfaz debe distinguir la magnitud física, su unidad, rango admisible, resolución y protocolo de adquisición.

La función que realmente sirve el sistema es $g_\theta=Q\circ f_\theta\circ P$, donde $P$ transforma la entrada bruta y $Q$ convierte la salida en la representación publicada. La versión de $g$ incluye el preprocesamiento, no solamente los parámetros. Sean $P_a$ y $P_b$ dos transformaciones. Incluso con pesos idénticos, $f_\theta(P_a(x))\ne f_\theta(P_b(x))$ en general. Si $f_\theta$ es Lipschitz con constante $K$, entonces $\|f_\theta(P_a(x))-f_\theta(P_b(x))\|\le K\|P_a(x)-P_b(x)\|$. La cota muestra por qué cambios de calibración pueden propagarse. Un test de paridad comprueba puntos conocidos, no una garantía uniforme sobre todo el dominio.

**Ejemplo 1.** Un sensor de desplazamiento produce 5 mm y una regresión entrenada en metros estima $F=kx$, con $k=200$ N/m. La salida correcta es $200(0.005)=1$ N; usar 5 como entrada devuelve 1000 N. No se trata de un error de entrenamiento: es un fallo del contrato. Una entrada válida sintácticamente puede ser científicamente inválida.

## 2. Artefactos, normalización y paridad

Un artefacto reúne parámetros, estructura, transformaciones y metadatos de identificación. Para un modelo lineal entrenado con normalización, definimos $z_j=(x_j-\mu_j)/s_j$ con $s_j>0$ obtenido únicamente de entrenamiento. Entonces

$$\hat y=b+\sum_{j=1}^d w_j\frac{x_j-\mu_j}{s_j}=\tilde b+\sum_j\tilde w_jx_j,$$

$$\tilde w_j=w_j/s_j,\qquad \tilde b=b-\sum_j w_j\mu_j/s_j.$$

La equivalencia es algebraica; la precisión finita puede producir diferencias pequeñas. Guardar medias y escalas evita recalcularlas sobre una sola solicitud o sobre el lote de prueba. La tolerancia de comparación debe incluir error absoluto y relativo, por ejemplo $|a-b|\le\epsilon_a+\epsilon_r|b|$. Usar solamente error relativo es problemático cerca de cero. El hash de un archivo permite detectar corrupción o modificación frente a un valor confiable, no demostrar que el artefacto proviene de un autor legítimo. Para esto último se necesitan firmas y una cadena de confianza. Evita deserializar objetos ejecutables no confiables, por ejemplo pickle recibido de un tercero.

**Ejemplo 2.** Con $\mu=20$, $s=5$, $w=3$ y $b=300$ K, para $x=25$ resulta $z=1$ y $\hat y=303$ K. La forma plegada es $\tilde w=0.6$, $\tilde b=288$ K. Si se recalcula $\mu=25$ en la solicitud, la salida se altera a 300 K. En el laboratorio A se ajusta un modelo térmico de dos variables y se verifica el JSON contra el modelo en memoria. La ley sintética es $T=293.15+0.8P+0.15T_a$, con P en W y Ta en °C, los coeficientes con unidades K/W y K/°C. No representa una ley universal de conducción; es una aproximación afín en un rango establecido. Las observaciones de ajuste incluyen ruido; la prueba de paridad y la prueba de error frente a la ley generadora son distintas.

![Residuos en una muestra independiente](figuras/01-paridad.png)

## 3. Arquitectura de una API

Una API define reglas de comunicación entre procesos. El cliente conoce una ruta, método, estructura de entrada y formato de respuesta, no la implementación interna. Para HTTP una lectura de estado suele utilizar GET y una predicción con cuerpo JSON puede usar POST. POST no implica que la operación modifique necesariamente el estado, ni garantiza idempotencia. La ruta `/v1/predict` fija una versión del contrato; el campo de versión del modelo identifica la revisión de parámetros utilizada. Ambas versiones evolucionan de manera independiente. Un cliente puede necesitar un resultado reproducible aunque se actualice el servidor.

La separación de responsabilidades útil es transporte → validación → transformación → inferencia → posprocesamiento → respuesta. El servidor no debe aceptar rutas de archivos, expresiones Python o comandos como si fueran valores científicos. Los errores deben ser explícitos: 400 para una solicitud incorrecta según contrato, 422 para fallos de validación en el ejemplo FastAPI, 429 para limitación de tasa cuando se implementa, 503 cuando el servicio no está disponible. Un 200 indica procesamiento correcto desde la perspectiva del protocolo; no certifica exactitud física. Una bandera fuera de dominio o una negativa a predecir puede ser preferible a una extrapolación silenciosa.

**Ejemplo 3.** La entrada `{"power_w":5,"ambient_c":20}` representa 5 W y 20 °C; la ley generadora devuelve 300.15 K. Si `power_w` es negativo, el servicio de esta clase rechaza la entrada, aunque un modelo algebraico podría calcular un número. Un JSON sin la temperatura ambiente no se completa con cero porque ese valor tendría significado físico.

## 4. Validación científica con FastAPI

FastAPI traduce modelos de entrada y salida en esquemas que pueden documentarse mediante OpenAPI. Pydantic permite validar los rangos y tipos antes de ejecutar el predictor. Nuestro `servicio/app.py` define `Entrada` con potencia de 0 a 10 W y ambiente de 0 a 40 °C; rechaza campos adicionales, valores no finitos y cadenas como sustitutos de números. La comprobación de dominio no garantiza que los datos sean representativos: una combinación de variables dentro del hiperrectángulo podría ser rara o físicamente imposible. Si el experimento impone correlaciones o restricciones, deben añadirse explícitamente.

El endpoint `/health` informa que el proceso pudo cargar el artefacto; en producción se separa liveness (proceso vivo) de readiness (puede admitir solicitudes). La comprobación de readiness podría incluir disponibilidad del modelo, espacio de memoria y dependencias, sin realizar una inferencia pesada cada segundo. No conviene devolver secretos, rutas del sistema o detalles de excepciones al cliente. Los registros pueden incluir una identificación de solicitud, duración, revisión del modelo y un código de error, no necesariamente datos científicos crudos.

**Ejemplo 4.** El laboratorio B comprueba seis casos: salud, predicción válida y cuatro entradas inválidas. `TestClient` ejecuta la aplicación ASGI en proceso y verifica contratos sin una conexión de red real. Una prueba de integración posterior debe levantar un servidor, enviar peticiones reales, comprobar timeouts y realizar una carga controlada. No confundir las dos pruebas.

## 5. Puesta en marcha local y entorno aislado

En Windows, desde la raíz del repositorio, abre PowerShell. El curso base no cambia sus dependencias; crea un entorno aparte para el servicio (Python 3.12). Los archivos del servicio están incluidos en la actualización. Si utilizas otra ubicación, ajusta la ruta:

```powershell
cd D:\IRBIS-ML\IRBIS-ML\modulos\sistemas\clase-56\servicio
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Abre `http://127.0.0.1:8000/docs` en el navegador. En otra terminal ejecuta:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/predict -ContentType 'application/json' -Body '{"power_w":5,"ambient_c":20}'
```

Detén Uvicorn con Ctrl+C. No expongas el servicio a Internet: no implementa autenticación, TLS, rate limiting ni aislamiento multiusuario. La interfaz de loopback es suficiente para aprender. Para ejecutar la prueba ASGI del notebook en el entorno del curso, instala opcionalmente las dependencias indicadas en `servicio/requirements.txt` en un kernel de laboratorio separado que también tenga NumPy, SciPy y Matplotlib. El notebook omite la prueba ASGI si no detecta FastAPI y httpx. No se requiere Docker ni GPU para las otras prácticas.

## 6. Contenedores y reproducibilidad

Una imagen de contenedor contiene el sistema de archivos de la aplicación y sus dependencias; un contenedor es una instancia en ejecución. A diferencia de una máquina virtual completa, un contenedor comparte el kernel del sistema anfitrión que lo ejecuta (en Windows Docker Desktop puede usar una VM Linux). El aislamiento es útil pero no equivale a una frontera de seguridad absoluta. Nuestro Dockerfile usa una imagen base Python, instala dependencias con versiones directas fijadas, copia código y modelo y cambia a un usuario sin privilegios. El puerto expuesto en Dockerfile es informativo; para publicar un puerto se usa `-p`. La imagen base `python:3.12-slim` es una etiqueta mutable y las dependencias transitivas no están fijadas con hashes, de modo que no prometemos reproducibilidad bit a bit. Una entrega de producción debe fijar digest, lockfile completo, plataforma, escaneo de vulnerabilidades y procedencia.

Desde la carpeta `servicio`, si ya tienes Docker Desktop funcionando:

```powershell
docker build -t irbis-ml-termico:56 .
docker run --rm --name irbis56 -p 127.0.0.1:8000:8000 irbis-ml-termico:56
```

El servidor dentro del contenedor escucha en `0.0.0.0`, pero la publicación del puerto en el anfitrión se restringe a loopback. Prueba las mismas solicitudes de la sección anterior. No ejecutes simultáneamente el servidor local en ese puerto. El ejemplo de Docker se entrega sin construcción ejecutada en este entorno. No montes archivos privados ni credenciales en el contenedor. Docker no añade automáticamente acceso a una GPU; requeriría runtime y controladores compatibles.

**Ejemplo 5.** Dos imágenes con igual etiqueta pueden tener diferentes capas si la etiqueta base se actualizó entre construcciones. Si ambas tienen idénticos digest de imagen, identifican el mismo contenido para la plataforma seleccionada. La igualdad del entorno tampoco demuestra identidad de tiempos de ejecución en diferentes procesadores.

## 7. Serialización y presupuesto de latencia

El tiempo extremo a extremo puede descomponerse como $T=T_{net}+T_{parse}+T_{queue}+T_{pre}+T_{infer}+T_{post}+T_{resp}$. Esta suma representa etapas seriales de una solicitud; con concurrencia el tiempo de varias solicitudes no es la suma de sus tiempos individuales. Para un mensaje de $Q$ bytes y ancho de banda efectivo $B$ en B/s, el coste mínimo de transferencia es $Q/B$. Una latencia de propagación y establecimiento de conexión se añade como término fijo $\tau$. La codificación JSON facilita interoperabilidad, pero enviar una matriz grande de números como texto puede aumentar bytes y coste de parseo. Para arreglos densos, un protocolo binario con forma, tipo y endianidad declarados puede ser más eficiente. Es necesario comprobar los límites de tamaño antes de asignar memoria.

**Ejemplo 6.** Enviamos 250 kB (250000 bytes) sobre un enlace efectivo de 5 MB/s (5000000 B/s). La transferencia ideal dura 50 ms. Si el coste fijo es 20 ms y el cálculo 12 ms, el mínimo serial es 82 ms sin contar colas ni respuesta. Un SLO de 50 ms no es viable bajo esas hipótesis. El laboratorio B mide serialización local de diferentes tamaños; las cifras no incluyen red ni servidor HTTP.

![Medición local del coste de serialización](figuras/02-serializacion.png)

## 8. Teoría de colas: capacidad y estabilidad

Sea $\lambda$ la tasa de llegadas (solicitudes/s), $\mu$ la tasa media de servicio y $\rho=\lambda/\mu$. Para una estación M/M/1, llegadas Poisson, tiempos exponenciales independientes, FIFO, una estación y capacidad de espera ilimitada, las probabilidades estacionarias verifican $p_n\lambda=p_{n+1}\mu$. Por recurrencia $p_n=p_0\rho^n$. La normalización de la serie geométrica exige $\rho<1$ y da $p_0=1-\rho$. La media del número de solicitudes es

$$L=(1-\rho)\sum_{n=0}^{\infty}n\rho^n=\frac{\rho}{1-\rho}.$$

Aplicamos la ley de Little $L=\lambda W$ en estado estacionario; entonces $W=1/(\mu-\lambda)$. Como el servicio medio es $1/\mu$, la espera media es $W_q=W-1/\mu$. La distribución del tiempo de sistema es exponencial con tasa $\mu-\lambda$: condicionado a $n$ solicitudes presentes, una llegada necesita $n+1$ servicios exponenciales (por la propiedad sin memoria); la transformada de Laplace de esa mezcla es $(\mu-\lambda)/(s+\mu-\lambda)$. Por tanto $P(W\le t)=1-e^{-(\mu-\lambda)t}$. No confundir el tiempo aleatorio con su media. Si hay lotes, prioridades, tiempos deterministas o múltiples estaciones, estas fórmulas ya no describen directamente el servicio.

**Ejemplo 7.** Con $\mu=100$ s⁻¹ y $\lambda=80$ s⁻¹, la utilización es 0.8, el tiempo medio total 50 ms, el de servicio 10 ms y el de espera 40 ms. El p95 es $-\ln(0.05)/20=0.1498$ s. Una media de 50 ms no garantiza que el 95 % de las solicitudes cumplan 100 ms.

![Percentil 95 de la simulación de cola](figuras/03-colas.png)

## 9. SLO, goodput y admisión

Un SLI es una métrica observada; un SLO es su objetivo. Por ejemplo, el porcentaje de solicitudes válidas que obtienen respuesta correcta antes de 100 ms debe ser al menos 95 % durante una ventana definida. No se debe excluir del denominador solicitudes que fallaron o fueron descartadas, salvo que el contrato describa claramente una población distinta. La disponibilidad y la latencia son diferentes: un servidor puede responder siempre, pero demasiado tarde. El goodput expresa el número de solicitudes por unidad de tiempo que satisfacen los criterios de utilidad. En nuestro M/M/1 con salidas siempre correctas, $G=\lambda[1-e^{-(\mu-\lambda)d}]$ para plazo $d$. Aunque la tasa bruta crece con $\lambda$, $G$ tiende a cero al acercarse a la saturación bajo este modelo. En la práctica, la cola se acota y se rechazan solicitudes, se escala capacidad o se reduce carga; contabilizar los rechazos es indispensable.

**Ejemplo 8.** Para $d=0.1$ s y p95 objetivo, necesitamos $1-e^{-(100-\lambda)0.1}\ge0.95$, es decir $\lambda\le100+\ln(0.05)/0.1\approx70.04$ s⁻¹. Con 90 solicitudes/s, sólo $1-e^{-1}\approx63.2\%$ cumplen el plazo. Goodput esperado: 56.9 solicitudes/s. El laboratorio C simula el fenómeno; no es un benchmark del servidor real.

![Goodput de una estación sintética](figuras/04-goodput.png)

## 10. Batching, concurrencia y selección del runtime

La agrupación permite compartir costes fijos de lanzamiento y lectura de pesos. En un modelo simple de servicio de lote $T_b=a+bN$, throughput $R=N/(a+bN)$, cuyo límite es $1/b$. Derivando con respecto a $N$ continuo obtenemos $R'=a/(a+bN)^2>0$, pero cada solicitud espera que el lote se forme y el tiempo de servicio aumenta. Si las llegadas son periódicas con intervalo $1/\lambda$, la primera de un lote de N espera $(N-1)/\lambda$ y la media de formación es $(N-1)/(2\lambda)$. En tráfico aleatorio no hay garantía de ese plazo, por lo que un temporizador de batching limita la espera adicional de formación, no la cola previa al servicio. Para cómputo CPU intensivo, declarar una función `async` no la hace paralela; un bucle CPU puede bloquear el event loop si se ejecuta allí. Procesos múltiples pueden aprovechar núcleos pero duplicar pesos. Hilos y procesos deben medirse bajo la carga objetivo. Runtimes como ONNX Runtime o motores específicos pueden optimizar inferencia si soportan los operadores y precisiones; exportar no certifica equivalencia.

**Ejemplo 9.** Con $a=2$ ms, $b=0.5$ ms y N=8, el servicio dura 6 ms y el throughput ideal de lotes continuos es 1333 solicitudes/s. Con llegadas periódicas de 100/s, la primera espera 70 ms de formación. Para un plazo de 50 ms, reducir el lote o aplicar un timeout es necesario. Comparar sólo los 6 ms de cálculo sería engañoso.

## 11. Inferencia local y LLM

La inferencia local reduce dependencia de red y permite conservar datos crudos en el equipo, pero no garantiza privacidad si se registran o sincronizan datos. La elección de runtime depende de arquitectura, formatos soportados, memoria y tipo de dispositivo. En LLM, prefill procesa el contexto inicial, decode produce tokens autoregresivos secuencialmente. El tiempo hasta primer token (TTFT) y el tiempo entre tokens (TPOT) describen experiencias diferentes. Una aproximación del tiempo total con N tokens generados es $T\approx TTFT+(N-1)TPOT$ si el TPOT es estable. A diferencia de un clasificador térmico, el coste de generación depende de longitud de contexto y salida. Recupera la caché KV de la clase 55: $M_{KV}=2BLnd_hh_{KV}b$, con n tokens, L capas, B secuencias y b bytes por elemento. Un modelo puede caber al cargar pesos y quedarse sin memoria al alargar el contexto. No se ejecuta un LLM real en esta clase; el objetivo es diseñar mediciones con prompts fijos, semilla cuando aplique, latencia, tokens/s, memoria máxima y calidad. Para operación local usa únicamente modelos y archivos de procedencia conocida y limita acceso a archivos del usuario.

**Ejemplo 10.** TTFT=0.8 s, TPOT=0.04 s y N=100 dan 4.76 s. Los 25 tokens/s corresponden al decode estacionario, no al promedio extremo a extremo. Si el modelo tiene 7 mil millones de pesos a 4 bits, sólo los pesos ideales consumen 3.5 GB decimales; escalas, caché y buffers incrementan el presupuesto.

## 12. Edge AI y adquisición de señales

Edge AI designa inferencia cerca de la fuente de datos: estaciones, gateways o dispositivos móviles. TinyML es el caso de recursos embebidos severamente limitados, típicamente microcontroladores. No son sinónimos. En una señal $x[n]=x(n/f_s)$, la duración de una ventana de N muestras es aproximadamente $N/f_s$, y la separación de frecuencias de la DFT es $\Delta f=f_s/N$. La observación de una ventana completa impone una latencia de adquisición; usar un salto H menor que N incrementa la frecuencia de predicción, no elimina el tiempo necesario para obtener el primer segmento. Para una señal limitada en banda la condición ideal de muestreo requiere $f_s>2f_{max}$; un filtro antialias previo al ADC es necesario en sistemas reales. El RMS $\sqrt{N^{-1}\sum x_n^2}$ caracteriza magnitud, mientras que el cociente espectral $\sum_{k\in B}|X_k|^2/\sum_{k\ne0}|X_k|^2$ permite detectar energía relativa en una banda. Para señales reales y DFT unilateral, los factores de duplicación en frecuencias interiores deben tratarse consistentemente; el laboratorio utiliza un cociente de bins unilateral como característica, no un estimador físico exacto de energía total.

**Ejemplo 11.** Con 100 Hz, N=100 y H=25, la ventana tarda 1 s en llenarse, el paso de actualización es 0.25 s y la resolución de bins es 1 Hz. Tres ejes de 16 bits generan $100\times3\times2=600$ B/s sin cabeceras. Enviar tres características FP32 cada 0.25 s usa 48 B/s sin cabeceras. No se garantiza conservar toda la información de la señal al reducirla. En el laboratorio D distinguimos dos regímenes de frecuencia simulados; la separación perfecta no equivale a una validación en maquinaria real.

![Distribución de una característica de vibración](figuras/05-edge.png)

## 13. Inferencia entera para microcontroladores

Una capa sin sesgo tiene $y_j=\sum_i x_iw_{ij}$. Para cuantización simétrica $x\approx s_xq_x$, $w\approx s_wq_w$, por lo que $y_j\approx s_xs_w\sum_i q_{x,i}q_{w,ij}$. Es importante acumular en un tipo más ancho. Si cada código está en [-127,127], entonces $|A_j|\le d\cdot127^2$. Un int32 con máximo $2^{31}-1$ puede almacenar el peor caso para $d\le\lfloor(2^{31}-1)/127^2\rfloor$ si no hay sesgo adicional. Un sesgo se cuantiza con escala $s_xs_w$ y se incorpora al acumulador con su propio margen. Para llevar la salida a otra escala $s_y$, se calcula $q_y\approx\operatorname{clip}(\operatorname{round}(A_js_xs_w/s_y))$; la implementación real suele aproximar la relación mediante multiplicadores enteros y desplazamientos. Requerimos comprobar la convención de rango, punto cero, redondeo y saturación del runtime destino. La emulación NumPy usa int32 y desquantiza a flotante, no es firmware compilado.

**Ejemplo 12.** Sea $q_x=(10,-20)$, $q_w=(3,4)$, $s_x=0.1$, $s_w=0.02$. El acumulador vale $30-80=-50$, salida $-50(0.002)=-0.1$. Si $s_y=0.01$, se obtiene código -10. Con 12 entradas la cota del acumulador es 193548, dentro de int32. El laboratorio E comprueba errores de salida y coincidencia argmax en ejemplos reservados.

![Errores de inferencia entera emulada](figuras/06-tinyml.png)

## 14. Presupuesto de Flash, SRAM y latencia

La memoria Flash suele contener programa y pesos persistentes; SRAM contiene activaciones, pila, ventanas, arena de tensores y estructuras temporales. No se suman como si fueran intercambiables. Si un firmware dispone de SRAM útil $M$, la condición de viabilidad aproximada es $M_{window}+M_{arena}+M_{stack}+M_{other}\le M$, donde se debe considerar alineación y fragmentación. La memoria máxima de una red no es la suma de todas las activaciones si el runtime reutiliza buffers, ni necesariamente la máxima activación aislada si existen conexiones residuales con varias activaciones simultáneas. El planificador de memoria y el perfil real determinan la cifra. Una ventana doble para adquisición concurrente duplica su almacenamiento, y un buffer circular puede reducir copias pero requiere sincronización correcta con interrupciones o DMA. Los operadores de la red deben existir en la biblioteca destino (por ejemplo LiteRT para microcontroladores); el tamaño pequeño de los pesos no asegura compatibilidad.

**Ejemplo 13.** SRAM útil 24 KiB, arena 12 KiB y pila/reserva 4 KiB. Quedan 8192 B. Para tres ejes int16, $N\le\lfloor8192/6\rfloor=1365$ muestras en una ventana, o 682 en doble buffer. Si el hardware necesita otros 2 KiB, recalcula. Flash debe comprobarse por separado. La figura usa una reserva fija ilustrativa, no datos de un dispositivo medido.

![Presupuesto ilustrativo de SRAM](figuras/07-sram.png)

## 15. Energía y ubicación de la inferencia

La energía por evento es $E=\int P(t)dt$. Para inferencia local con potencia activa $P_c$ y duración $t_c$, $E_c=P_ct_c$. En el modelo remoto, $E_r=P_{radio}Q/B+P_{idle}t_0$, donde Q es el total de bytes de ida y vuelta, B el ancho efectivo y $t_0$ tiempo fijo durante el cual el equipo espera. No se incluye energía del servidor remoto, ni energía de adquisición común, ni activación de radio, retransmisiones o cola de espera. Si $E_c>P_{idle}t_0$, la condición $E_r<E_c$ se reduce a $B>P_{radio}Q/(E_c-P_{idle}t_0)$. Si el denominador es no positivo, el remoto no puede ganar bajo esas hipótesis. Para latencia se compara $t_c$ con $t_0+Q/B$, lo cual da $B>Q/(t_c-t_0)$ cuando $t_c>t_0$. Los dos umbrales no son iguales. La evaluación de energía de todo el sistema debe incluir red, servidor y refrigeración si el alcance exige esos costes.

**Ejemplo 14.** Para Q=1100 B, $t_0=0.052$ s, $t_c=0.09$ s, $P_c=0.35$ W, $P_{radio}=0.4$ W y $P_{idle}=0.03$ W, el umbral de latencia es 28947 B/s y el energético local 14696 B/s. A 20000 B/s, la opción remota consume menos energía del dispositivo pero tarda 107 ms frente a 90 ms local. Con red indisponible, la remota no funciona salvo que exista una ruta de fallback. El laboratorio F usa estos valores hipotéticos.

![Latencia estimada según ubicación de inferencia](figuras/08-local.png)

## 16. Calidad, fallos y diseño de pruebas

Separar tres capas de validación: unidad (función de transformación), integración (artefacto + API) y sistema (servidor real, red y cliente). La prueba científica debe conservar datos independientes, medir error, incertidumbre y comportamiento fuera del rango. La prueba de rendimiento debe especificar hardware, software, tamaño de entrada, concurrencia, calentamiento, duración, p50/p95/p99 y proporción de fallos. Si se miden tiempos con GPU, sincronizar los eventos apropiados y distinguir transferencias. No incluir una descarga de modelo en una medición caliente si se reporta sólo tiempo de inferencia; sí incluirla cuando el objetivo es tiempo de arranque. Para un sistema sensor, el retardo de adquisición debe aparecer en el presupuesto extremo a extremo. La autenticación, autorización, TLS, límites de solicitud, control de dependencias, secretos y revisión del registro de datos son requisitos de una exposición pública. Un fallo de modelo no se resuelve siempre con reintentos; pueden amplificar la carga. Usar plazos acotados y evitar reintentar entradas inválidas.

**Ejemplo 15.** De 1000 solicitudes elegibles, 20 fallan, 40 responden fuera de plazo y 940 son correctas y a tiempo. El SLI de utilidad es 94%, no 940/980. Si el intervalo fue 10 s, goodput=94/s. El servicio no cumple un objetivo del 95%. El proyecto debe definir cómo contabiliza solicitudes no válidas y no confundirlas con fallos del modelo.

## 17. Diseño de un servicio científico completo

Para un laboratorio de Física, especificar primero una decisión: estimar temperatura, detectar anomalías de una señal o reconstruir un parámetro. Identificar la magnitud observable y el equipo de medición; después definir los recursos y la arquitectura. Un predictor que recibe datos sintéticos no está validado frente a instrumentación real. Se requiere calibración, evaluación de cambios de dominio, rangos físicos y un procedimiento de intervención humana. Para monitorización térmica el modelo puede responder con temperatura y versión; si se dispone de incertidumbre validada, agregar intervalo con su significado (predictivo o de parámetro). No inventar intervalos de confianza a partir del error de entrenamiento. La elección entre servicio local, gateway o servidor central exige comprobar red, recursos, privacidad, plazo y mantenimiento. Una solución híbrida puede enviar sólo características o eventos y conservar una ventana bruta local para diagnóstico, sujeto a política de conservación. Antes de cambiar modelo o versión, conservar casos de referencia, medir paridad y definir rollback. El módulo continúa en la clase 57 con MLOps y responsabilidad.

**Ejemplo 16.** Un detector de vibración debe avisar en 300 ms desde el inicio de un evento. Con una ventana de 1 s, el primer resultado de una adquisición recién iniciada no cumple ese objetivo aunque el cálculo dure 2 ms. En régimen continuo la detección depende de la posición del evento en la ventana y del umbral. Reducir N a 25 a 100 Hz baja duración a 250 ms y empeora separación espectral a 4 Hz. Es necesario reevaluar el detector y el plazo con eventos que empiezan en tiempos aleatorios, no sólo cambiar el tamaño de ventana.

## 18. Laboratorios y proyecto integrador

Abre [Laboratorio](laboratorio.ipynb). A reproduce el ajuste y compara el artefacto JSON; B valida la API en proceso y mide serialización; C simula un servidor M/M/1; D extrae características espectrales; E emula un modelo int8 y calcula recursos SRAM; F compara ubicación de inferencia mediante hipótesis de latencia y energía. Se conservan ocho figuras para lectura sin ejecutar Python. Los datos son sintéticos; la semilla está fijada por bloque. Las mediciones temporales varían entre equipos. Los archivos `servicio/app.py`, `servicio/modelo.json`, `servicio/requirements.txt`, `servicio/Dockerfile` y `servicio/.dockerignore` son recursos del proyecto. Los comandos Windows se ejecutan localmente, no en GitHub Pages. Pages sólo publica el libro estático; no aloja la API Python. El notebook no ejecuta Docker ni abre puertos. Los experimentos clásicos necesitan NumPy, SciPy y Matplotlib; FastAPI y httpx son opcionales para B.

Proyecto integrador: construye un servicio de predicción para un fenómeno térmico o de vibraciones. Define unidades, rango, versión de modelo, error tolerable y SLO. Separa datos por ensayo físico o simulación, entrena y guarda artefacto, valida paridad con una muestra independiente, prueba como mínimo cinco casos erróneos y uno válido. Levanta Uvicorn en loopback y compara tiempos con distintos tamaños de solicitud. Si tienes Docker, construye la imagen y comprueba paridad entre entornos. Si tienes microcontrolador, reporta SRAM/Flash real y latencia de extremo a extremo; si no, utiliza una estimación documentada. Contrasta la calidad frente a una referencia simple. Presenta tablas con supuestos, limitaciones y plan de recuperación. No es obligatorio usar un LLM, Docker o GPU para aprobar el proyecto; en su ausencia distingue claramente lo implementado de lo estimado.

## 19. Formulario, glosario y errores frecuentes

- Contrato: unidades, dominio, transformación, versión y forma de respuesta. Artefacto: parámetros y metadatos del predictor.
- Latencia serial: $T=\sum_jT_j$; transmisión: $T_{net}\approx\tau+Q/B$.
- M/M/1: $\rho=\lambda/\mu<1$, $L=\rho/(1-\rho)$, $E[W]=1/(\mu-\lambda)$, $p_q=-\ln(1-q)/(\mu-\lambda)$.
- Goodput: solicitudes útiles por segundo; SLI: medición; SLO: objetivo; p95: cuantil 0.95, no promedio.
- Batching: $R=N/(a+bN)$; primer resultado de una ventana requiere aproximadamente $N/f_s$.
- TinyML: $A=\sum_iq_{x,i}q_{w,i}$, $y\approx s_xs_wA$; Flash: almacenamiento persistente; SRAM: memoria de trabajo.
- Edge: procesamiento próximo a la fuente; runtime: software que ejecuta operadores; TTFT: tiempo hasta primer token; TPOT: tiempo por token posterior.
- Energía: $E=P t$ para potencia constante. No confundir GB y GiB ni bit y byte.
- Errores frecuentes: recalcular normalización en producción, confundir una imagen Docker con un entorno perfectamente reproducible, medir únicamente el kernel, confundir 200 con resultado físicamente correcto, abrir un puerto sin autenticación, estimar SRAM sólo a partir de pesos, presentar un simulador como benchmark de hardware.

## 20. Cierre y autoevaluación

Explica sin consultar el código cómo se conserva el contrato entre entrenamiento e inferencia. Deduce la distribución estacionaria M/M/1 y el límite de admisión para un SLO. Calcula un acumulador entero y determina un presupuesto de SRAM. Justifica cuándo enviar datos crudos y cuándo extraer características localmente. Explica qué verifica TestClient y qué queda pendiente al probar un servicio real. Completa [Ejercicios](ejercicios.ipynb), consulta después [Soluciones](soluciones.ipynb) y realiza [Evaluación](evaluacion.md). No se registra aprobación por disponer del material. Próxima clase: MLOps e IA responsable, donde gestionaremos versiones, seguimiento, monitoreo, reproducibilidad y gobernanza.
