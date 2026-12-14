# Clase 57 — MLOps e IA responsable

**IRBIS ML · Módulo VI · Unidad 33 · Nivel universitario**

## 0. Ruta de aprendizaje

Tiempo sugerido: 14 horas (4 de teoría, 3 de deducciones y problemas, 4 de laboratorio, 2 de proyecto y 1 de evaluación). Requisitos: inferencia estadística (clases 17–20), evaluación de modelos (35), incertidumbre (53), arquitectura, optimización y despliegue (54–56). La fuente principal es Reddi, volúmenes I y II, capítulos 14–15 y 12–16 respectivamente, con selecciones precisas en [Referencias](referencias.md). Las deducciones y ejemplos de esta clase son desarrollos didácticos propios. Trabajaremos con un modelo térmico sintético, no con datos de un instrumento real.

Al terminar podrás diseñar un registro de experimentos, reconocer fallos silenciosos, formalizar cambios de distribución, construir monitores estadísticos y criterios de publicación, distinguir equidad de igualdad de métricas y deducir la garantía de un mecanismo de privacidad diferencial. El objetivo no es aprender una colección de marcas de software, sino comprender por qué un resultado de laboratorio válido puede convertirse en una predicción inválida cuando cambia el sistema donde se ejecuta. Las herramientas concretas deben servir a una hipótesis verificable, no sustituirla.

## 1. Del despliegue a las operaciones

MLOps reúne prácticas de desarrollo, entrega, operación y mantenimiento de sistemas que aprenden de datos. A diferencia de una función tradicional con comportamiento fijado por su código, un predictor depende también de su muestra de entrenamiento, la transformación de las características y la distribución futura. La pérdida esperada en producción a tiempo $t$ es

$$R_t(f)=\int \ell(y,f(x))\,dP_t(x,y).$$

Aunque $f$ permanezca congelado, $R_t$ puede cambiar si cambia $P_t$. El código HTTP 200 confirma que una solicitud se procesó; no confirma que el resultado represente el fenómeno físico. Un monitor de latencia y otro de calidad responden preguntas distintas. El operador debe poder reconstruir qué modelo, transformación, dato y condiciones físicas dieron origen a cada predicción, sin guardar información personal innecesaria.

**Ejemplo 1.** Un sensor de potencia $P$ alimenta un predictor $\hat T=293.15+0.8P$ (K), con pendiente en K/W. Si una modificación del aislamiento cambia la pendiente verdadera a 1.05 K/W, a 6 W el error sistemático es $(1.05-0.8)6=1.5$ K. La API puede seguir respondiendo en 20 ms. La continuidad informática no garantiza la continuidad de la ley física. Ante una alarma, comprueba primero calibración y unidades antes de atribuir el fenómeno a una degradación del algoritmo.

## 2. Linaje de datos, modelos y experimentos

Sea $D$ la versión de datos brutos, $S$ el conjunto de identificadores de partición, $P_\eta$ la transformación con estado ajustado $\eta$, $c$ la revisión del código, $e$ el entorno y $s$ la semilla. Un entrenamiento es una transformación $\theta=A(D,S,P_\eta,c,e,s)$. El artefacto que se publica contiene al menos $(\theta,\eta)$, contrato de unidades, versión, dominio de aplicación y evidencia de validación. Un registro almacena además hashes, parámetros, métricas, descripción de la muestra y su procedencia. No confundir un nombre de archivo con una identidad inmutable. Si los datos no se pueden distribuir, conserva identificadores, permisos, procedimientos de acceso y controles de integridad sin publicar los registros privados.

Un hash criptográfico identifica una secuencia de bytes. SHA-256 produce 256 bits, normalmente escritos mediante 64 dígitos hexadecimales. Una modificación pequeña produce normalmente otro resumen. El hash no es una firma y no demuestra autoría: si un atacante puede reemplazar tanto archivo como manifiesto, puede reemplazar sus hashes. Se necesita una raíz de confianza, firma o registro autenticado cuando importa la procedencia. Serializar JSON con orden estable y codificación explícita ayuda a comparar ejecuciones; la representación de números y las versiones de librerías también forman parte del contrato.

**Ejemplo 2.** Dos entrenamientos con 300 observaciones y la misma semilla producen el mismo registro en el laboratorio A. Al cambiar una temperatura de entrenamiento en 0.5 K se modifica el hash de datos. El RMSE sobre 100 mediciones reservadas es 0.11992 K para la ejecución inicial. Que el resumen coincida no demuestra que no haya fuga de datos: una partición metodológicamente incorrecta también puede ser reproducible.

![Regresión térmica y evaluación reservada](figuras/01-linaje.png)

## 3. Reproducibilidad y partición científica

Distingue repetibilidad bajo el mismo entorno, reproducción independiente del resultado y robustez ante cambios razonables del protocolo. Fijar una semilla controla una parte del azar, pero no asegura equivalencia entre arquitecturas de hardware, reducciones paralelas o versiones de bibliotecas. Registra versiones, número de hilos, precisión, datos, pasos de entrenamiento y criterios de parada; comprueba resultados con tolerancias relativas y absolutas acordes con la escala física.

Para una serie temporal, una partición aleatoria de ventanas solapadas puede incluir el mismo pulso físico en entrenamiento y prueba. Divide por ensayo, espécimen, instrumento o bloque temporal antes de extraer características. Ajusta el escalador exclusivamente con entrenamiento, elige hiperparámetros con validación y evalúa al final sobre una prueba que no intervino en decisiones. Si se reutiliza la prueba para seleccionar modelos, deja de ser una estimación independiente. La prueba de una nueva versión debe representar también el dominio de operación, incluyendo escenarios raros relevantes.

**Ejemplo 3.** 1000 muestras consecutivas se convierten en ventanas de 100 con paso 10. Dos ventanas vecinas comparten 90 muestras. Aunque sus filas sean distintas, no son observaciones independientes. Separa el registro bruto por experimentos; si usas un corte temporal, descarta ventanas que cruzan el límite y considera una separación adicional según la autocorrelación física.

## 4. Contratos de características y paridad

Sea $z=(x-\mu_0)/\sigma_0$ la normalización ajustada durante entrenamiento y $\hat y=b+wz$. Si producción recalcula media y desviación, obtiene $\tilde z=(x-\mu_1)/\sigma_1$ y la discrepancia exacta es

$$\tilde y-\hat y=w\left[\frac{x-\mu_1}{\sigma_1}-\frac{x-\mu_0}{\sigma_0}\right].$$

Si $\sigma_1=\sigma_0$, el error se reduce a $-w(\mu_1-\mu_0)/\sigma_0$, independiente de la entrada. Este fallo es un desacuerdo entre entrenamiento e inferencia (training-serving skew), no necesariamente un cambio en el fenómeno. El contrato debe fijar tipo, unidad, rango, tratamiento de faltantes, instante de disponibilidad y estado ajustado. En una consulta histórica, usa únicamente características disponibles antes de la predicción; conocer una medición posterior equivale a introducir información futura.

**Ejemplo 4.** $\mu_0=4$ W, $\sigma_0=1$ W, $\mu_1=7$ W, $w=0.8$ K. El sesgo es $-2.4$ K. El laboratorio B aproxima esa situación: el RMSE frente a la ley sin ruido es 0.00119 K con estado congelado y 2.38014 K si se reajusta el escalador. La solución es recuperar la transformación publicada, no entrenar automáticamente otro modelo. Una prueba de paridad debe utilizar entradas fijas y comparar todas las etapas, no solo la respuesta final.

![Efecto del cambio incorrecto de normalización](figuras/02-paridad.png)

## 5. Pipeline de integración y publicación

Representa las dependencias mediante un grafo dirigido acíclico: validar datos → construir características → entrenar → evaluar → registrar candidato → aprobar → publicar → monitorear. Cada nodo tiene entradas, salidas, versión y criterio de éxito. Un nodo que recibe los mismos artefactos debería producir resultados equivalentes dentro de la tolerancia declarada. El caché solo es válido si su clave incluye todas las dependencias relevantes. La integración continua (CI) ejecuta comprobaciones cuando cambia código; la entrega o despliegue continuo (CD) automatiza pasos de publicación según autorizaciones; el entrenamiento continuo (CT) produce candidatos ante nuevas observaciones. CT no implica CD. Una puerta de publicación separa generación de candidatos y autorización de uso. Pruebas unitarias comprueban funciones; pruebas de integración verifican la ruta completa; pruebas de regresión verifican que no empeoren casos previamente aprobados.

**Ejemplo 5.** Define requisitos simultáneos: error de paridad menor o igual que $10^{-8}$ K, RMSE ≤0.3 K, p95 ≤100 ms y revisión aprobada. Un candidato de 0.2 K y 80 ms puede pasar; otro de 0.8 K y 40 ms no. Una suma ponderada de métricas permitiría compensar una violación de seguridad por una mejora de latencia; la intersección de restricciones evita tal compensación. En el laboratorio F se implementa la puerta con un diccionario de comprobaciones explícitas.

## 6. Distribución conjunta y clases de cambio

La factorización $p(x,y)=p(y|x)p(x)=p(x|y)p(y)$ distingue mecanismos. En cambio de covariables varía $p(x)$, manteniendo $p(y|x)$; en cambio de etiquetas (bajo su hipótesis estricta) cambia $p(y)$ y permanece $p(x|y)$; en deriva de concepto cambia $p(y|x)$. En sistemas reales pueden coexistir varios cambios. Las distribuciones marginales no determinan una distribución conjunta. Dos sistemas con idéntica potencia de entrada pueden tener distinta temperatura condicional si cambia el aislamiento. La comparación de histogramas de entrada no puede detectar por sí sola ese cambio. En cambio de covariables, bajo soporte compartido y $p_0(x)>0$ donde $p_1(x)>0$,

$$R_1(f)=\int \ell(y,f(x))\frac{p_1(x)}{p_0(x)}p_0(x,y)\,dxdy=\mathbb E_0[w(X)\ell].$$

Es una identidad de importancia, no una garantía de que los pesos se estimen bien. Cuando el soporte nuevo queda fuera del anterior, no existen observaciones históricas suficientes para estimar el riesgo sin hipótesis adicionales. Pesos extremos elevan la varianza; se puede investigar recorte, reportando el sesgo introducido.

**Ejemplo 6.** Dos zonas de potencia tienen errores cuadráticos medios 0.01 y 0.09 K². Si las frecuencias pasan de (0.8,0.2) a (0.2,0.8), el MSE pasa de 0.026 a 0.074 K² aun cuando la ley condicional y los errores por zona no cambien. No todo cambio de covariables es benigno; depende de cómo varía el error dentro del dominio.

![Cambio de distribución de potencia](figuras/03-distribucion.png)

## 7. Medidas estadísticas de deriva

Para variables continuas unidimensionales, Kolmogorov–Smirnov compara funciones de distribución empíricas:

$$D_{n,m}=\sup_x|\hat F_n(x)-\hat G_m(x)|.$$

Toma valores entre 0 y 1; es sensible a cambios de ubicación y forma. Bajo la hipótesis nula de muestras independientes de una misma distribución continua, una aproximación asintótica al umbral bilateral del 5 % es $1.36\sqrt{(n+m)/(nm)}$. No es aplicable sin ajustes a ventanas solapadas, observaciones autocorrelacionadas o pruebas elegidas después de ver los datos. Para distribuciones discretizadas, la divergencia KL es $D_{KL}(p\|q)=\sum_i p_i\ln(p_i/q_i)$. Puede divergir cuando $q_i=0<p_i$. Jensen–Shannon utiliza $m=(p+q)/2$:

$$JS(p,q)=\tfrac12D_{KL}(p\|m)+\tfrac12D_{KL}(q\|m),\quad 0\le JS\le\ln2.$$

Con logaritmo natural la unidad es nat; su raíz cuadrada es una distancia métrica, no la propia divergencia. Fija bordes de histogramas usando una referencia, incluye colas y documenta suavizado. Monitorear cada marginal puede pasar por alto cambios de correlación; usa también métodos multivariados o características físicamente informadas.

**Ejemplo 7.** $p=(0.8,0.2)$, $q=(0.2,0.8)$, $m=(0.5,0.5)$. Por simetría $JS=0.8\ln1.6+0.2\ln0.4=0.192745$ nats. El valor no indica automáticamente una pérdida de exactitud ni determina su causa. El laboratorio C muestra KS mediano 0.0455 antes del cambio de covariables y 0.5545 después.

![Estadísticos de deriva por ventana](figuras/04-drift.png)

## 8. Significación, potencia y falsas alarmas

Un valor p es la probabilidad, bajo la hipótesis nula y el protocolo de prueba, de un resultado al menos tan extremo como el observado; no es la probabilidad de que la hipótesis nula sea cierta. Con muestras enormes, cambios irrelevantes pueden resultar significativos. Combina magnitud física mínima relevante con evidencia estadística. Para $m$ pruebas válidas, la desigualdad de la unión da $P(\cup A_i)\le\sum P(A_i)$, de donde Bonferroni usa nivel $\alpha/m$ por prueba para controlar el error familiar. No requiere independencia; sí requiere valores p válidos para cada prueba. Bajo independencia, la probabilidad de al menos un falso positivo con nivel $\alpha$ individual es $1-(1-\alpha)^m$. El monitoreo continuo sin horizonte fijo requiere métodos secuenciales o calibración del tiempo hasta alarma.

**Ejemplo 8.** 20 monitores independientes a 5 % generan una probabilidad de al menos una falsa alarma de $1-0.95^{20}=0.6415$. Para controlar el error familiar al 5 % en esas 20 pruebas, Bonferroni usa 0.0025. Si los datos provienen de ventanas solapadas, estima la distribución de los estadísticos con bloques representativos, no supongas independencia temporal. Un umbral operativo debe contemplar también la capacidad del equipo para revisar alertas.

## 9. Residuos físicos, calidad y detección secuencial

El residual $r=y-\hat y$ conserva las unidades de la medición. Su media detecta sesgo, el RMSE incluye sesgo y dispersión mediante $E[r^2]=\operatorname{Var}(r)+E[r]^2$. Con etiquetas retrasadas, une cada predicción con su etiqueta por identificador y tiempo; reporta cobertura de etiquetas y evita interpretar únicamente los resultados disponibles como una muestra representativa. Si conocemos leyes físicas, monitoriza también residuos independientes de las etiquetas, como divergencia de flujo o conservación de energía. Un residual pequeño no demuestra que la solución sea única ni que represente todas las condiciones de contorno.

El CUSUM unilateral busca un cambio persistente de media. Para observaciones estandarizadas $z_t$, usa $S_t=\max(0,S_{t-1}+z_t-k)$, con alarma cuando $S_t>h$. En un modelo normal de varianza 1, el logaritmo del cociente de verosimilitudes entre media $\delta$ y media 0 es $\delta z-\delta^2/2$. Dividiendo por $\delta>0$ aparece $z-\delta/2$, que explica la elección $k=\delta/2$. El reinicio a cero elimina evidencia acumulada en sentido contrario. El umbral $h$ regula el compromiso entre falsas alarmas y retraso; se calibra bajo un proceso de referencia. Para medias de ventanas independientes de tamaño $n$, con desviación $\sigma$ conocida, $z=\bar r/(\sigma/\sqrt n)$; si hay dependencia, esa varianza puede estar subestimada.

**Ejemplo 9.** Para $z=(0.1,1.0,1.5,2.0,3.0)$, $k=0.5$, $h=4$, el estado evoluciona a $(0,0.5,1.5,3,5.5)$. La alarma ocurre en la quinta ventana. En el laboratorio D, $k=0.5,h=5$ detectan el cambio en la ventana 15 (índice desde cero). Es un resultado de una simulación, no una estimación de la tasa de falsas alarmas a largo plazo.

![Degradación del error tras cambiar la ley física](figuras/05-residuos.png)

![CUSUM de residuos normalizados](figuras/06-cusum.png)

## 10. Observabilidad, SLI, SLO e incidentes

Un SLI es un indicador cuantificado, como fracción de solicitudes correctas o porcentaje con latencia menor que un límite. El SLO fija un objetivo durante una ventana. Un presupuesto de error es la fracción tolerada de fallos. Define el denominador: ¿solicitudes válidas, todas las solicitudes o minutos de disponibilidad? Para un servicio científico se necesitan capas de infraestructura (memoria, temperatura, latencia), datos (faltantes, unidades, frescura), calidad (residuos, cobertura, error por cohortes) y seguridad (fallos de integridad, accesos no autorizados). Registra trazas con identificador de petición y versión, sin guardar contenido sensible por defecto. Una alarma debe conducir a una acción y tener responsable. Al investigar, preserva evidencia, contiene el fallo, recupera una versión conocida y documenta el análisis causal; evita castigar a quien comunica fallos.

**Ejemplo 10.** Un SLO de 99.9 % para 100000 solicitudes válidas permite 100 fallos en la ventana. Si se observan 60 fallos durante el primer décimo de la ventana, se consumió 60 % del presupuesto. La tasa de consumo relativa es 6; no significa que los fallos restantes estén garantizados. Si se trata de un sistema de control físico peligroso, un límite de seguridad no puede sustituirse por un presupuesto estadístico de fallos tolerables.

## 11. Actualización gradual y reversión

En blue-green se mantienen dos entornos y se conmuta el tráfico después de validar; facilita reversión, pero requiere capacidad adicional. En canary una fracción de tráfico recibe la versión candidata y se amplía solo si cumple criterios. En shadow se replica tráfico para observar predicciones sin que la respuesta candidata controle la acción real; sus costes y tratamiento de datos deben contabilizarse. Las diferencias entre grupos de tráfico pueden confundirse con diferencias de modelo: asigna aleatoriamente cuando sea apropiado o estratifica por instrumento y régimen. Un rollback debe revertir modelo, normalización, esquema y cualquier dependencia incompatible. Mantén una ruta segura de abstención si incluso la versión anterior deja de ser válida.

**Ejemplo 11.** Un canary recibe 5 % de 20000 solicitudes: aproximadamente 1000. Con una regresión de fallo del 2 %, se esperan 20 fallos candidatos; el valor real es aleatorio. Una comparación con el modelo vigente exige un grupo de control y estimación de incertidumbre. Si no aparece un evento raro, no se demuestra su ausencia. Para sucesos independientes con cero fallos en $n$ ensayos, el límite superior unilateral 95 % es $1-0.05^{1/n}\approx3/n$.

## 12. Cuándo reentrenar y cuándo no hacerlo

El deterioro puede deberse a sensor, dato, código, infraestructura o fenómeno. Si el origen es una unidad equivocada, reentrenar absorbería una corrupción en vez de resolverla. Antes de actualizar, compara con datos verificados, inspecciona cambios de versión, descarta alteraciones del contrato y estima beneficios y costes. Bajo un modelo hipotético de obsolescencia lineal, supón que el coste por unidad de tiempo aumenta como $a t$ desde la última actualización; cada entrenamiento cuesta $C$. Para un intervalo $T$ el coste medio es

$$J(T)=\frac{C+\int_0^T at\,dt}{T}=\frac CT+\frac{aT}{2}.$$

La derivada es $-C/T^2+a/2$. Para $C,a>0$, el mínimo es $T^*=\sqrt{2C/a}$ y la segunda derivada $2C/T^3$ es positiva. Si $C$ tiene unidad monetaria, $a$ tiene unidad monetaria/tiempo²; la raíz tiene unidad de tiempo. No es una regla universal: cambios abruptos, riesgos irreversibles o disponibilidad de etiquetas requieren decisiones distintas.

**Ejemplo 12.** $C=200$ unidades monetarias y $a=4$ unidades monetarias/día² producen $T^*=10$ días y coste medio 40 unidades/día. Un límite físico de seguridad podría exigir detener la operación mucho antes. El criterio económico nunca reemplaza una restricción de seguridad.

## 13. IA responsable y evaluación por cohortes

La IA responsable traduce objetivos de seguridad, equidad, privacidad, transparencia y responsabilidad en requisitos comprobables durante todo el ciclo de vida. No es una única métrica universal. Define qué personas o sistemas pueden sufrir daños, cuál es el objetivo legítimo, cómo se obtuvieron etiquetas y si el objetivo medido representa el fenómeno de interés. Una variable proxy puede introducir sesgo. En Física, una comparación por cohortes puede distinguir instrumentos o sitios de adquisición; para aplicaciones humanas intervienen además derechos, contexto social y procedimientos de revisión. No extrapoles resultados de sensores sintéticos a afirmaciones sobre justicia social.

Para clasificación binaria, sea $A$ el grupo, $Y$ la verdad y $\hat Y$ la decisión. La paridad demográfica exige igualdad de $P(\hat Y=1|A)$. Igualdad de oportunidad exige igualdad de TPR; equalized odds exige igualdad de TPR y FPR. Paridad predictiva exige igualdad de PPV. Por Bayes, si $\pi=P(Y=1|A)$,

$$PPV=\frac{TPR\,\pi}{TPR\,\pi+FPR(1-\pi)}.$$

Si TPR y FPR son comunes y positivos, y $\pi$ difiere, el PPV difiere. Derivando respecto a $\pi$ se obtiene $TPR\,FPR/[TPR\pi+FPR(1-\pi)]^2>0$. Por ello ciertas exigencias pueden ser incompatibles, salvo casos especiales. Declara el criterio y su motivación; no selecciones automáticamente el que maximice la apariencia de igualdad.

**Ejemplo 13.** Con TPR=0.8, FPR=0.1, prevalencias 0.2 y 0.6, PPV son 0.6667 y 0.9231, respectivamente. Las tasas de selección son 0.24 y 0.52. El laboratorio E construye matrices de confusión exactas de 1000 casos por grupo. Equalized odds se cumple en esas matrices; paridad demográfica y predictiva no. En muestras reales añade intervalos de incertidumbre, especialmente con denominadores pequeños; una tasa indefinida no debe reemplazarse automáticamente por cero.

![Métricas comparadas por cohortes sintéticas](figuras/07-cohortes.png)

## 14. Calibración, explicabilidad y abstención

Una predicción probabilística calibrada satisface idealmente $P(Y=1|\hat p=q)=q$. Esto no garantiza exactitud individual ni causalidad. El Brier score es $n^{-1}\sum_i(p_i-y_i)^2$. Se puede estimar error de calibración agrupando predicciones, pero el resultado depende del número de bins y la muestra. Para una regresión, evalúa cobertura y ancho de intervalos; una cobertura alta con intervalos arbitrariamente amplios aporta poca utilidad. Una política de abstención acepta solo entradas dentro de un dominio o con suficiente evidencia. Evalúa conjuntamente cobertura $P(aceptar)$ y riesgo condicionado a aceptación. Un predictor que rechaza todos los casos no tiene utilidad ni permite estimar su riesgo aceptado. Explicaciones locales por gradiente o perturbación describen sensibilidad del modelo, no necesariamente mecanismos causales; verifica coherencia física y estabilidad de las explicaciones.

**Ejemplo 14.** De 1000 predicciones se aceptan 800 y 16 son erróneas: cobertura 80 %, riesgo selectivo 2 %. Si se rechazan todos los casos de un instrumento nuevo, la métrica global puede mejorar mientras se excluye esa población completa. Reporta tasas de rechazo por cohorte y un procedimiento humano de atención o medición alternativa.

## 15. Seguridad, integridad y límites de confianza

La superficie de riesgo incluye adquisición, datos, dependencias, artefactos, servicio, credenciales y actuadores. Distingue confidencialidad (quién puede leer), integridad (quién puede modificar), disponibilidad (quién puede usar) y autenticidad (quién produjo el recurso). Aplica permisos mínimos, separación entre desarrollo y producción, revisión de dependencias, firmas cuando corresponda, validación de formatos y restricciones de recursos. No cargues artefactos serializados de origen no confiable que puedan ejecutar código. Usa formatos de datos simples cuando sean adecuados y verifica firmas desde una fuente confiable. Los secretos no deben entrar en Git ni en imágenes públicas. El modelo no debe tener control ilimitado de un actuador: emplea límites físicos, parada independiente y revisión humana de acciones críticas. La robustez incluye cambios ambientales legítimos, entradas malformadas y fallos de infraestructura; no implica invulnerabilidad a cualquier ataque.

Para evaluar un control, documenta activo, amenaza, impacto, probabilidad, detección, responsable y riesgo residual. Los hashes de un ZIP como el de esta clase son comprobaciones de integridad, no una auditoría de seguridad del repositorio. Evita probar amenazas en servicios de terceros sin autorización. En incidentes, limita accesos y conserva los registros necesarios sin difundir información confidencial.

## 16. Privacidad diferencial: deducción del mecanismo de Laplace

La privacidad no se reduce a ocultar identificadores; los resultados agregados o modelos pueden revelar información. Para un mecanismo aleatorio $M$ y conjuntos adyacentes $D,D'$, la privacidad diferencial pura exige para todo evento medible $B$:

$$P(M(D)\in B)\le e^\varepsilon P(M(D')\in B).$$

La adyacencia define la contribución protegida. Para reemplazar una observación de un conjunto fijo de $n$ números en $[0,1]$, la sensibilidad global de la media es $\Delta=1/n$. Publica $M(D)=\bar x+Z$, $Z\sim Lap(0,b)$, $b=\Delta/\varepsilon$. El cociente de densidades en $z$ es

$$\frac{p_D(z)}{p_{D'}(z)}=\exp\left(\frac{|z-\bar x'|-|z-\bar x|}{b}\right)\le\exp\left(\frac{|\bar x-\bar x'|}{b}\right)\le e^\varepsilon.$$

La desigualdad triangular inversa permite la primera cota; integrar en $B$ demuestra la garantía. El ruido tiene esperanza cero y varianza $2b^2$, de modo que $RMSE=\sqrt2\Delta/\varepsilon$. El presupuesto menor protege más bajo esta definición, pero eleva el error. La composición secuencial básica suma los presupuestos de publicaciones, incluso adaptativas si cada mecanismo cumple su garantía condicional. El posprocesamiento que solo utiliza la salida privada no añade pérdida de privacidad. Estos teoremas no autorizan publicar datos sensibles sin gobernanza. En producción usa implementaciones revisadas, aleatoriedad adecuada, acotación validada y contabilidad del presupuesto; simular histogramas no certifica privacidad.

**Ejemplo 15.** Con $n=100$, $\varepsilon=1$, $b=0.01$, el RMSE teórico del ruido es 0.014142. El laboratorio F obtiene 0.013763 con 10000 muestras simuladas. Cinco publicaciones a $\varepsilon=0.2$ tienen cota acumulada 1 por composición básica. Con adyacencia por usuario que aporta múltiples registros la sensibilidad puede ser mayor; no reutilices la fórmula sin cambiar la hipótesis.

![Error de utilidad del mecanismo de Laplace](figuras/08-privacidad.png)

## 17. Gobernanza, sostenibilidad y protocolo científico

Documenta el sistema mediante ficha de datos, ficha del modelo y registro de cambios: propósito, población o dominio, exclusiones, unidades, versiones, resultados desagregados, limitaciones, aprobación, responsable y fecha de revisión. Conserva resultados negativos y no permitas alterar retrospectivamente criterios para que un candidato apruebe. Define cuándo la salida es orientativa y cuándo se debe recurrir a una medición independiente. La gobernanza incluye revisión de impacto y mecanismos de corrección; no equivale a declarar que un sistema cumple toda normativa. Esta clase no hace una certificación jurídica.

Recupera la física de energía: $E=\int P(t)dt$, y si la potencia media es constante, $E=P\Delta t$. Distingue potencia del dispositivo y consumo de instalación; las emisiones estimadas dependen del factor de emisión y del límite del inventario. Compara modelos con la misma unidad funcional (por ejemplo, inferencias que satisfacen calidad y latencia), no solo por número de parámetros. Registra consumo, frecuencia de entrenamiento y duración de vida útil; no atribuyas ahorro energético a una compresión que no se ha medido.

**Ejemplo 16.** Una tarea de 2 h a potencia media de 0.25 kW consume 0.50 kWh. Un factor hipotético de 0.4 kg CO₂e/kWh da 0.20 kg CO₂e operacionales, excluyendo fabricación y otros equipos. Si una actualización reduce energía de inferencia 0.002 Wh por solicitud y entrenarla cuesta 500 Wh, se necesitarían 250000 solicitudes para compensar solo esa energía. No es una estimación de una instalación real; mide potencia y carga antes de decidir.

## 18. Laboratorios y proyecto integrador

Ejecuta [Laboratorio](laboratorio.ipynb). A: registro reproducible y mutación de datos; B: paridad de características; C: cambios de distribución y KS/JS; D: error y CUSUM; E: cohortes y métricas incompatibles; F: ruido de Laplace y puerta de publicación. Los ocho PNG son salidas de estos experimentos. Todos funcionan en CPU con NumPy, SciPy, Matplotlib y scikit-learn. No requieren servicios de pago, servidor remoto ni GPU. Los ejemplos no utilizan datos de personas. El registro y puerta son prototipos locales, no una plataforma de MLOps instalada. Ejecuta desde el directorio de la clase para regenerar figuras; si solo quieres estudiar, utiliza las salidas guardadas.

Proyecto: diseña el ciclo de vida de un predictor de temperatura o de un clasificador de vibración. Genera ensayos con diferentes instrumentos, separa entrenamiento, validación y prueba por ensayo; simula tres regímenes (estable, cambio de covariables y cambio físico) y un error de unidades. Reserva un conjunto de referencia para calibrar alertas antes de la prueba. Guarda manifiesto, configuración, hashes, parámetros del escalador y resultados; construye prueba de paridad, comparación de dos candidatos y puerta de publicación con al menos una condición física, una estadística y una operativa. Incluye procedimiento de rollback, revisión humana y abstención fuera de dominio. Evalúa tres semillas, reporta falsas alarmas por ventana y retraso de detección, error por régimen y cohortes, y limitaciones. No es necesario desplegarlo en internet. No utilices predicciones para controlar equipamiento real sin validación independiente. Entrega notebook reproducible, ficha del modelo, gráficas y registro de decisiones.

## 19. Formulario, glosario y errores frecuentes

- Riesgo de producción: $R_t=E_t[\ell]$; importance weighting $w=p_1/p_0$ bajo hipótesis de covariables y soporte.
- KS: $\sup|F-G|$; JS: promedio de KL respecto a la mezcla; no confundir distancia con divergencia.
- CUSUM: $S_t=\max(0,S_{t-1}+z_t-k)$; calibra $h$ para la dependencia temporal y horizonte.
- Bayes: $PPV=TPR\pi/[TPR\pi+FPR(1-\pi)]$; cohortes con distintas prevalencias pueden diferir en PPV.
- Privacidad diferencial: sensibilidad global $\Delta$, escala Laplace $\Delta/\varepsilon$, RMSE $\sqrt2\Delta/\varepsilon$; especifica adyacencia y composición.
- SLI: indicador; SLO: objetivo; CI: integración; CD: entrega/despliegue; CT: entrenamiento continuo; linaje: relación rastreable de artefactos; rollback: reversión coherente; drift: cambio de distribución; skew: desacuerdo de transformaciones.

Errores habituales: declarar reproducibilidad por fijar una semilla; tratar un hash como firma; ajustar escaladores con datos futuros; concluir deriva de concepto por observar solo entradas; seleccionar umbrales con la prueba; confundir un p-valor con tamaño del efecto; usar exactitud agregada para ocultar cohortes; interpretar ruido como garantía de privacidad; declarar seguridad por aprobar pruebas finitas; reentrenar sin investigar fallos de calibración. Evita todos estos atajos en el proyecto.

## 20. Cierre y autoevaluación

Explica sin mirar el código por qué una API puede estar disponible y fallar científicamente. Deduce la ecuación de paridad, la reponderación de riesgo, el CUSUM normal y el mecanismo de Laplace. Compara los resultados por régimen y justifica por qué el error de concepto requiere etiquetas o conocimiento físico independiente. Demuestra con Bayes la incompatibilidad de métricas del ejemplo y explica las hipótesis del cálculo energético. Resuelve los diez [Ejercicios](ejercicios.ipynb), consulta después las [Soluciones](soluciones.ipynb) y realiza la [Evaluación](evaluacion.md). No se presume aprobación por disponer del material. En la clase 58 abordaremos metodología de investigación: hipótesis, revisión de literatura, diseño experimental, validez y reproducibilidad científica.
