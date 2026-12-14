# Clase 59 — Proyecto científico final

**IRBIS ML · Módulo VI · Unidad 35 · Nivel universitario**

## 0. Ruta de aprendizaje

Tiempo sugerido: 20 horas (4 de teoría, 5 de reproducción y auditoría de laboratorios, 3 de ejercicios, 6 de proyecto independiente y 2 de evaluación y defensa). Las horas son orientativas dentro del programa de 720 horas, no una acreditación. Requisitos: álgebra lineal, cálculo, inferencia, regresión, redes neuronales, PINNs, problemas inversos, benchmarking y metodología (clases 05–58). Esta clase es el cierre integrador, no un resumen de las anteriores. El objetivo es diseñar, ejecutar, analizar y comunicar una investigación reproducible, que pueda ser refutada y mejorada por otros investigadores.

El proyecto resuelto analiza el enfriamiento de un cuerpo mediante modelos físicos y neuronales. Todos los datos son simulados y las unidades son explícitas. No se afirma haber medido un cuerpo real. Este caso se elige por su sencillez instrumental, solución analítica no lineal y posibilidad de estudiar identificabilidad, incertidumbre, extrapolación y despliegue. El estudiante puede realizar otro problema físico justificando una dificultad comparable. Consulta [Referencias](referencias.md), reproduce [Laboratorio](laboratorio.ipynb), resuelve [Ejercicios](ejercicios.ipynb) y utiliza [Evaluación](evaluacion.md) al terminar.

## 1. Problema científico y protocolo previo

La pregunta debe vincular una magnitud observada con un objetivo verificable. Preguntaremos: ¿en qué medida una corrección neuronal de una ley de enfriamiento mejora la predicción de trayectorias nuevas respecto de modelos físicos ajustados, bajo condiciones de flujo de aire conocidas? La variable de respuesta es el exceso de temperatura sobre el ambiente, no la etiqueta arbitraria de un régimen. El estimando primario es la reducción media del RMSE por trayectoria independiente frente al modelo de Newton con flujo de aire. Establecemos como margen práctico ilustrativo 0.20 K. El margen no surge de una norma instrumental: en un estudio real se justificaría por calibración, coste o aplicación.

Hipótesis estadística primaria: $H_0: E[D_i]\le 0$ frente a $H_1:E[D_i]>0$, donde $D_i$ es la diferencia de RMSE referencia menos candidato seleccionado. Una segunda pregunta es si $E[D_i]>0.20$ K. El experimento didáctico usa un intervalo bilateral y no declara una prueba confirmatoria preinscrita real. Las demás métricas son diagnósticos secundarios: error inicial, incremento térmico espurio, cobertura conformal, desempeño OOD, memoria y latencia. La selección se hace por validación, no por el valor p de la prueba. Registraremos también resultados desfavorables. La evidencia sintética permite comprobar algoritmos bajo hipótesis conocidas, no establecer que la física de un dispositivo real obedezca al generador.

**Ejemplo 1.** Si una referencia obtiene RMSE 0.60 K en una corrida y el candidato 0.43 K, $D=0.17$ K. El resultado favorece al candidato pero está por debajo del margen 0.20 K. No debe confundirse un cambio detectable con uno suficientemente útil.

## 2. Balance de energía y escala física

Suponemos un cuerpo de temperatura interna aproximadamente uniforme $T$, ambiente constante $T_a$, capacidad térmica $C=mc_p$ y flujo de calor saliente. La primera ley, sin aporte de potencia ni trabajo, es $C\dot T=-\dot Q$. En convección lineal, $\dot Q=hA(T-T_a)$. Definiendo $d=T-T_a$ y $k=hA/C$,

$$\dot d=-kd,\qquad d(0)=d_0,\qquad d(t)=d_0 e^{-kt}.$$

$C$ tiene unidades J/K, $h$ W/(m² K), $A$ m² y $k$ s⁻¹. La aproximación de temperatura uniforme debe verificarse en sistemas reales, por ejemplo con número de Biot $Bi=hL_c/\lambda$ suficientemente pequeño ($\lambda$ es conductividad). No imponemos que el coeficiente de convección sea universal. La velocidad de flujo $v$ modifica el intercambio térmico y puede depender de geometría y régimen hidrodinámico. En el proyecto modelamos $k$ mediante parámetros efectivos, no inferimos $h$ independientemente de $C/A$. Si el ambiente cambia, $\dot d=\dot T-\dot T_a$, por lo cual la solución exponencial no se aplica sin modificaciones.

**Ejemplo 2.** Con $m=0.10$ kg, $c_p=900$ J/(kg K), $h=30$ W/(m² K), $A=0.030$ m², $C=90$ J/K y $k=0.010$ s⁻¹. El tiempo característico es $1/k=100$ s; después de ese tiempo queda $e^{-1}$ de la diferencia inicial. Para $d_0=30$ K quedan 11.04 K.

## 3. Ampliación no lineal y solución exacta

En un cuerpo caliente las pérdidas no tienen por qué ser lineales. La radiación real depende de temperaturas absolutas elevadas a la cuarta potencia: $\epsilon\sigma A(T^4-T_a^4)$. Al expandir $(T_a+d)^4-T_a^4$ aparecen términos lineales, cuadráticos, cúbicos y cuárticos. Utilizaremos una aproximación efectiva de dos términos, que no equivale a una ley radiativa completa:

$$\dot d=-kd-\gamma d^2,\quad k>0,\ \gamma\ge 0.$$

La dimensión de $\gamma$ es K⁻¹ s⁻¹. Para $d>0$, hacemos $w=1/d$, por lo que $\dot w=-\dot d/d^2=kw+\gamma$. Multiplicamos por $e^{-kt}$ y obtenemos $(e^{-kt}w)'=\gamma e^{-kt}$. Integrando desde cero:

$$w(t)=\frac{e^{kt}}{d_0}+\frac{\gamma}{k}(e^{kt}-1).$$

Invertimos:

$$d(t)=\frac{d_0e^{-kt}}{1+(\gamma d_0/k)(1-e^{-kt})}.$$

La fórmula recupera Newton cuando $\gamma=0$ y tiene límite $d_0/(1+\gamma d_0t)$ cuando $k\to0$. Para $d_0\ge0$ y parámetros positivos, la solución es no negativa y monótona; no cambia de signo. En la implementación usamos `expm1` para evitar cancelación cuando $kt$ es pequeño. Esto conecta el modelo físico con las clases 50, 51 y 55. La adimensionalización $u=d/d_0$, $s=kt$ produce $du/ds=-u-\eta u^2$ con $\eta=\gamma d_0/k$, que compara las contribuciones no lineales y lineales iniciales.

**Ejemplo 3.** Con $d_0=30$ K, $k=0.02$ s⁻¹, $\gamma=0.0002$ K⁻¹ s⁻¹ y $t=50$ s, $\eta=0.3$ y $d=30e^{-1}/[1+0.3(1-e^{-1})]=9.28$ K (aprox.). Newton predice 11.04 K; la diferencia de 1.76 K es física en este modelo, no ruido numérico.

## 4. Generación de datos y unidades independientes

El generador usa $k(v)=0.010+0.012v+0.004\sin(\pi v)+b_i$ en unidades de s⁻¹, donde $v$ se expresa numéricamente en m/s respecto a una escala de 1 m/s y $b_i\sim N(0,0.0007^2)$ s⁻¹ representa variabilidad de la corrida. Fijamos $\gamma=0.00020$ K⁻¹ s⁻¹. El ruido de lectura es $\epsilon_{ij}\sim N(0,0.20^2)$ K. Se conoce $d_0\in[15,45]$ K sin error para el ejercicio. Esto es una simplificación fuerte: un sensor real mediría también la condición inicial con incertidumbre. Los modelos reciben tiempo, velocidad y exceso inicial; no reciben $b_i$ ni el valor verdadero de $k$. El término sinusoidal es una elección artificial para estudiar error de especificación; no representa una correlación experimental de convección.

Cada corrida posee una trayectoria de 31 valores entre 0 y 120 s, a intervalos de 4 s. Se generan 64 corridas de entrenamiento, 20 de validación, 24 de calibración, 24 de prueba ID y 24 de prueba OOD. Las primeras cuatro usan $v\in[0,1]$ m/s; OOD usa $[1.15,1.60]$ m/s. Los grupos se generan independientemente y no se dividen aleatoriamente por fila. La variación entre corridas hace que las lecturas dentro de una trayectoria no constituyan 31 réplicas independientes del mecanismo.

![Trayectorias sintéticas](figuras/01-datos.png)

**Ejemplo 4.** El entrenamiento contiene $64\times31=1984$ registros. Si evaluamos la generalización a cuerpos nuevos, 24 trayectorias de prueba significan 24 unidades independientes y 744 lecturas. Un bootstrap de 744 lecturas rompería la dependencia dentro de cada corrida.

En un experimento real, aleatoriza el orden de velocidades y temperaturas, registra lote, instrumento, masa, geometría, humedad y ambiente, calibra el termómetro y repite ciclos completos. Si varias corridas comparten un mismo cuerpo y quieres generalizar a cuerpos nuevos, la unidad de partición debe ser el cuerpo, no la corrida. Conserva el dato bruto y registra exclusiones previas al análisis.

## 5. Métodos físicos de referencia

Construimos tres referencias de complejidad creciente. Newton global ajusta un único $k$. Newton-v introduce $k=a+bv$. Cuadrático usa esa dependencia lineal y un coeficiente $\gamma$ común. Todos se ajustan con los mismos grupos y variables observadas, por mínimos cuadrados no lineales:

$$\hat p=\arg\min_{p\in\mathcal P}\sum_i\sum_j(y_{ij}-f_p(t_j,v_i,d_{0i}))^2.$$

El dominio $\mathcal P$ impone límites positivos; la optimización usa SciPy `least_squares`, con escalamiento por Jacobiano. Para ruido gaussiano independiente condicionado al estado, la suma de cuadrados corresponde a máxima verosimilitud si la varianza es constante y conocida. Aquí existe además una variación latente de $k_i$ por corrida, de modo que la función objetivo es un ajuste operativo, no la verosimilitud marginal exacta. Un modelo jerárquico sería una extensión más apropiada para inferir variabilidad de parámetros.

**Ejemplo 5.** Para una sola lectura exacta $d(50)=11.04$ K y $d_0=30$ K en Newton, $\hat k=-\ln(11.04/30)/50\simeq0.020$ s⁻¹. Con varias lecturas, el ajuste logarítmico puede alterar la estructura del ruido aditivo, especialmente cerca de cero. Preferimos ajustar en K. Los datos negativos por ruido no se logaritman ni se eliminan selectivamente.

En la ejecución, Newton global ajusta $k\simeq0.02140$ s⁻¹; Newton-v estima $a=0.01542$, $b=0.01402$; el cuadrático obtiene $a=0.01149$, $b=0.01419$, $\gamma=0.0001931$. El parámetro efectivo $a$ no es el valor generador exacto de cada corrida; el modelo lineal no incluye el término sinusoidal. La física proporciona una hipótesis útil, no un privilegio de acertar.

## 6. Problema inverso, sensibilidad e identificabilidad

Sea $r(p)=f_p-y$ el vector de residuos. Linealizando alrededor de $p_0$: $r(p_0+\delta p)\approx r_0+J\delta p$, con $J_{ji}=\partial f_j/\partial p_i$. Al minimizar la norma cuadrática de esta aproximación resulta $J^TJ\delta p=-J^Tr_0$. Si $J$ es de rango deficiente existen perturbaciones que casi no cambian la predicción; si es mal condicionado, pequeñas perturbaciones de datos pueden alterar mucho el parámetro. Debemos escalar las columnas antes de interpretar un número de condición, pues $k$ y $\gamma$ tienen unidades distintas. No basta con que el optimizador converja.

Para tiempos pequeños $d(t)\approx d_0-(kd_0+\gamma d_0^2)t$. Las dos derivadas de sensibilidad son aproximadamente $-d_0t$ y $-d_0^2t$; con un único $d_0$ son proporcionales a primer orden. Por ello conviene variar $d_0$ y medir tiempos suficientes. Para Newton, $\partial d/\partial k=-td_0e^{-kt}$ alcanza máximo absoluto cuando $t=1/k$, pues la derivada de $te^{-kt}$ es $e^{-kt}(1-kt)$. Si los tiempos son demasiado tempranos o tardíos, la información sobre $k$ es pequeña. La elección de sensores y condiciones experimentales puede valer más que una arquitectura neuronal compleja.

![Superficie de pérdida del problema inverso](figuras/02-inverso.png)

**Ejemplo 6.** Para $d_0=30$ K y una pendiente inicial de $-0.78$ K/s, se cumple $30k+900\gamma=0.78$. Los pares $(0.026,0)$ y $(0.020,0.0002)$ son indistinguibles por esa única pendiente. Las trayectorias completas o diferentes $d_0$ aportan información adicional. El laboratorio estima en una corrida $k\simeq0.02062$ frente a 0.02153 verdadero, con $\gamma\simeq0.000288$; el número de condición del Jacobiano escalado es 35.8. La buena predicción no garantiza recuperación exacta de ambos parámetros.

## 7. Modelo de aprendizaje automático libre

La red MLP recibe $x=(t,v,d_0)$ y aprende $d/30$ (el factor 30 K es una escala fija). Estandarizamos las entradas con media y desviación calculadas exclusivamente sobre entrenamiento: $z_j=(x_j-\mu_j)/s_j$. La arquitectura de dos capas ocultas de 24 neuronas con tanh produce

$$h_1=\tanh(W_1^Tz+b_1),\quad h_2=\tanh(W_2^Th_1+b_2),\quad \hat d=30(W_3^Th_2+b_3).$$

El entrenamiento minimiza una pérdida cuadrática con penalización L2, mediante L-BFGS de Scikit-learn (no Adam). Se utilizan tres inicializaciones fijadas y el mismo presupuesto máximo de 250 iteraciones. Las semillas exploran dependencia del optimizador, no sustituyen nuevos datos experimentales. No se ajusta la arquitectura con la prueba. No se espera que la red satisfaga la condición inicial o la conservación energética sin una restricción explícita.

**Ejemplo 7.** La arquitectura 3–24–24–1 tiene $(3\cdot24+24)+(24\cdot24+24)+(24\cdot1+1)=721$ parámetros. Sus pesos y sesgos FP32 requieren 2884 bytes idealizados, excluyendo escaladores y runtime. No debemos confundir esos bytes con el tamaño real de un JSON o de la memoria del proceso.

## 8. Arquitectura híbrida con condición inicial exacta

En vez de aprender el fenómeno desde cero, usamos el modelo cuadrático $d_b$ y una corrección neuronal $N_\theta$:

$$d_h(t,v,d_0)=d_b(t,v,d_0)+e(t,d_0)N_\theta(t,v,d_0),$$

$$e(t,d_0)=d_0(t/60)e^{-t/60},$$

con tiempo en segundos y escala de 60 s. En $t=0$, $e=0$, $d_b=d_0$, por lo tanto $d_h(0)=d_0$ exactamente para cualquier parámetro finito. Para una MLP tanh con pesos finitos, su salida es acotada; la corrección decae asintóticamente a cero. No se garantiza $d_h\ge0$ ni $\dot d_h\le0$ en cada punto. Este híbrido no es una PINN entrenada con un residual diferencial: impone una condición dura y aprende correcciones a partir de datos. Sería posible añadir una pérdida por residual físico o una parametrización de tasa positiva, pero no se atribuyen aquí resultados a esos modelos no ejecutados.

Ajustamos la red residual al objetivo $z=(y-d_b)/e$ solo para $e>2$ K. Minimizar el error de $z$ equivale a minimizar el error de temperatura ponderado por $1/e^2$ sobre los puntos incluidos, no a minimizar exactamente la MSE térmica completa. Se evita la división por cero y se conserva la condición inicial; también se cambia la ponderación y se excluyen algunas mediciones tempranas. El criterio común de validación es RMSE en K sobre las trayectorias completas. La comparación es entre procedimientos, no una ablación que aísla únicamente la arquitectura.

**Ejemplo 8.** En $t=60$ s y $d_0=30$ K, $e=30/e\simeq11.04$ K. Una salida residual de 0.05 añade 0.552 K. En $t=0$ añade exactamente cero. Si se usara una corrección constante sin envolvente, ese término alteraría la condición inicial.

## 9. Selección, ablación y controles

La validación permite elegir hiperparámetros y semillas. El criterio se fija antes de la prueba. Comparamos referencias, red libre e híbrido. El experimento arroja RMSE de validación (K) 1.908, 0.881, 0.639, 0.380 y 0.364 respectivamente. Se selecciona el híbrido (semilla 60); la red libre utiliza 59. Las tres semillas híbridas obtienen aproximadamente 0.401, 0.364 y 0.377 K. La dispersión muestra que la inicialización importa. No es un intervalo de confianza sobre desempeño general porque todas ven las mismas corridas.

![Comparación en validación](figuras/03-validacion.png)

**Ejemplo 9.** Si comparas 100 redes sobre una prueba y reportas la mejor, has convertido la prueba en validación. Una nueva prueba independiente sería necesaria. Si dos modelos son prácticamente equivalentes dentro de un margen fijado, puede preferirse el más simple por identificabilidad y coste; no cambiamos retrospectivamente el criterio de este ejercicio.

Una ablación rigurosa adicional compararía envolventes diferentes, arquitectura y presupuesto idénticos, ajuste residual ponderado frente al directo, y entrenamiento en varios conjuntos de corridas. Prueba que una reducción aparente no se deba exclusivamente a usar una referencia ajustada previamente. Documenta también si aparecen advertencias de convergencia; aumentar el presupuesto no prueba haber alcanzado un mínimo global.

## 10. Incertidumbre predictiva conformal por trayectoria

Queremos un intervalo para futuras mediciones, no solo para la media latente. Con el predictor ya fijado, calculamos en cada trayectoria de calibración el puntaje $s_i=\max_j|y_{ij}-\hat y_{ij}|$. Sean $m$ trayectorias intercambiables y una futura trayectoria de la misma población. Ordenamos $m$ puntajes y elegimos $q=s_{(\lceil(m+1)(1-\alpha)\rceil)}$ si el índice no supera $m$; en caso contrario usamos infinito. Por intercambiabilidad, el rango del puntaje futuro entre $m+1$ puntajes es uniforme sin empates (con empates, la cota conservadora se mantiene). Así, la probabilidad marginal de que el futuro puntaje no exceda $q$ es al menos $1-\alpha$. Equivalentemente, todos los valores de la futura malla temporal están simultáneamente dentro de $[\hat y_j-q,\hat y_j+q]$ con esa cobertura marginal.

No es un intervalo de confianza para el parámetro $k$, ni cobertura condicional para cada velocidad, ni una garantía sobre el continuo entre instantes. Si los grupos de calibración y futuros dejan de ser intercambiables, la demostración no aplica. Los intervalos pueden ser muy anchos; una buena cobertura no implica utilidad. Debe reportarse ancho junto a cobertura y dominio.

**Ejemplo 10.** Con $m=24$, $\alpha=0.1$, el índice es $\lceil25\cdot0.9\rceil=23$. En la ejecución $q=1.37617$ K, de modo que una predicción de 8 K tiene banda [6.624, 9.376] K. Cobertura nominal 90 %, granularidad finita de rango 1/25. No confundas cobertura 100 % de una prueba pequeña con certeza.

![Banda simultánea conformal](figuras/04-cobertura.png)

## 11. Prueba reservada, métricas y extrapolación

El error de predicción en la prueba ID se mide por $RMSE=\sqrt{\frac1{nm}\sum_{i,j}(y_{ij}-\hat y_{ij})^2}$. También calculamos RMSE por trayectoria y luego promediamos diferencias para el estimando primario; esas dos operaciones no son equivalentes debido a la concavidad de la raíz. El RMSE en observaciones mezcla ruido de lectura y error de predicción. Los datos simulados permiten contrastar además con el estado latente, pero no se usa para seleccionar modelos. Verificamos en validación condición inicial e incrementos positivos en la malla. Ninguna de esas pruebas demuestra que el híbrido conserve energía o sea monótono fuera de ella.

| Modelo | RMSE ID (K) | RMSE OOD (K) |
|---|---:|---:|
| Newton | 1.7612 | 1.8098 |
| Newton-v | 0.6584 | 2.0492 |
| Cuadrático | 0.5017 | 1.9553 |
| MLP | 0.4407 | 2.3628 |
| Híbrido | 0.4306 | 1.8400 |

![Generalización dentro y fuera de dominio](figuras/05-generalizacion.png)

**Ejemplo 11.** La reducción de RMSE ID del híbrido frente a Newton-v es $100(1-0.4306/0.6584)=34.6$ %. Fuera del dominio, Newton global obtiene un RMSE ligeramente menor que el híbrido. No elegimos Newton usando OOD después de haber visto esa prueba. El modelo híbrido cubre 24 de 24 corridas ID y 2 de 24 OOD. La caída de cobertura ilustra el fallo del supuesto de intercambiabilidad. Si se desea ampliar el dominio, se necesitan nuevas corridas de calibración y prueba.

## 12. Comparación pareada y relevancia científica

Para cada corrida de prueba, $D_i=RMSE_{Newton-v,i}-RMSE_{h,i}$. El bootstrap no paramétrico remuestrea corridas completas con reemplazo, formando 10 000 medias $\bar D^*$. El intervalo percentil se obtiene de sus cuantiles 2.5 % y 97.5 %. La incertidumbre estimada es condicional al predictor entrenado y al proceso de generación, no incluye reentrenar el modelo con datos nuevos. Con 24 grupos es un intervalo aproximado; la cobertura real depende de la distribución de diferencias. Para cuantificar variabilidad del entrenamiento completo, harían falta réplicas de datasets y reajustes, o un diseño experimental externo.

![Bootstrap por trayectorias](figuras/06-bootstrap.png)

**Ejemplo 12.** La diferencia media observada es 0.2461 K, con intervalo bootstrap [0.1458,0.3488] K. Excluye cero bajo el procedimiento ilustrativo, pero contiene 0.20 K: no permite afirmar que la mejora supere el margen práctico fijado. El criterio primario y la relevancia práctica deben discutirse por separado. No se modifican los umbrales a posteriori. No es una demostración experimental real; es un resultado de la simulación especificada.

## 13. Serialización, paridad y contrato de inferencia

Un modelo publicado debe preservar transformaciones y unidades. Serializamos el modelo seleccionado en JSON: versión, parámetros físicos, medias, escalas, matrices, sesgos, ancho conformal y dominio. No se usa deserialización arbitraria de objetos. La inferencia usa NumPy y las mismas ecuaciones que el entrenamiento. El contrato rechaza datos no finitos, tamaños incorrectos y entradas fuera de rango. Por simplicidad el ejemplo no implementa HTTP, autenticación o concurrencia, y el archivo JSON se construye en memoria. La clase 56 proporciona la extensión FastAPI. La respuesta debe indicar que la banda se refiere a las mediciones de la malla y que no es aplicable al uso OOD.

**Ejemplo 13.** Una predicción a $v=1.4$ m/s pertenece al diagnóstico OOD, pero el servicio la rechaza porque su contrato admite $0\le v\le1$. No se recorta a 1 m/s silenciosamente. La paridad máxima obtenida en la prueba ID es aproximadamente $3.55\times10^{-15}$ K. Esto verifica equivalencia numérica, no veracidad física.

El hash SHA-256 del JSON permite detectar cambios accidentales si se compara con una huella confiable. No autentica por sí solo un artefacto malicioso. En producción se necesitarían esquema formal, firma, dependencias transitivas fijadas, pruebas negativas, límites de recursos y control de versiones.

## 14. Rendimiento, recursos y optimización

Medimos inferencia de lotes de 1, 16, 64, 256 y 512 entradas en CPU con cinco calentamientos y 25 repeticiones por tamaño, un hilo de BLAS. Reportamos mediana por lote y tiempo por predicción. Se incluyen validación y conversiones NumPy, no carga desde disco, adquisición o red. El artefacto JSON ocupa 15 851 bytes en la ejecución. Los resultados de tiempo dependen del sistema, de la versión de bibliotecas y del ruido del sistema operativo; no son garantías de latencia.

![Benchmark por tamaño de lote](figuras/07-benchmark.png)

**Ejemplo 14.** Para un lote de 512 con mediana 154 μs, el coste medio por predicción es 0.30 μs, pero la latencia del lote sigue siendo 154 μs más espera de acumulación y transporte. Si una aplicación mide una señal cada 4 s, optimizar exclusivamente esa latencia podría carecer de utilidad. Antes de cuantizar o podar, analiza si el cuello de botella real está en sensores, almacenamiento o inferencia. Conserva el modelo clásico como alternativa si cumple la tolerancia. No se midió energía eléctrica ni GPU.

## 15. Monitoreo y mantenimiento científico

Un predictor que funciona informáticamente puede dejar de representar el sistema físico. Simulamos una intervención no anunciada aumentando $k$ en 0.006 s⁻¹ a partir de la observación 20. El sistema recibe un punto a 60 s, $v=0.5$ m/s y $d_0=30$ K. Definimos el residual firmado $r=\hat d-y$. Con media de referencia estimada en diez observaciones y escala al menos 0.20 K, usamos $z=(r-\bar r_0)/s_0$ y CUSUM unilateral $S_j=\max(0,S_{j-1}+z_j-0.5)$. Al superar 5 se emite una alarma didáctica. No se ha calibrado su longitud media de corrida bajo control ni su robustez a autocorrelación. El evento detectado exige investigar el sensor y el régimen antes de reentrenar.

![Monitoreo de residuos](figuras/08-monitoreo.png)

**Ejemplo 15.** Para $S_0=0$ y residuos normalizados 0.4, 2.1, 3.0, 2.0, las sumas son 0, 1.6, 4.1 y 5.6. La alarma ocurre en la cuarta observación. En el laboratorio la primera alarma aparece en el índice 20, justo al introducir el cambio pronunciado. No garantiza detección inmediata para cambios pequeños. Si el sensor no proporciona etiquetas reales a tiempo, monitorear entradas solo ofrece una señal indirecta.

## 16. Interpretación integrada y limitaciones

El resultado positivo ID favorece el uso de conocimiento físico junto con una red, pero no demuestra que cualquier arquitectura híbrida sea superior. La mejora frente a Newton global combina dos efectos: incorporación del flujo de aire y aproximación de la no linealidad. La comparación frente al cuadrático aísla mejor el valor de la corrección, aunque no constituye una ablación completa. El cambio de distribución OOD revela que las restricciones iniciales no garantizan extrapolación. El diseño usa condiciones iniciales exactas, ambiente constante, ruido gaussiano y un generador conocido; un equipo real puede tener sensores retardados, pérdidas radiativas, masa desconocida, variación ambiental y error de medición de velocidad. Ningún intervalo de este estudio cuantifica todos esos riesgos.

**Ejemplo 16.** Si un sensor posee una constante de tiempo de 5 s, su lectura puede obedecer $\dot T_s=(T-T_s)/5$. En ese caso, confundir $T_s$ con $T$ introduce una dinámica adicional y sesga la estimación de $k$. Una mejora de la red podría estar compensando el instrumento en vez de recuperando la ley térmica. Diseña un experimento de calibración del sensor antes de interpretar los parámetros como constantes físicas.

## 17. Protocolo e informe final reproducible

Entrega un informe IMRaD: introducción con pregunta, fundamento y antecedentes verificables; métodos con esquema del aparato o generador, unidades, datos, partición, modelos, presupuesto, criterios y análisis; resultados con figuras, tablas y valores de incertidumbre; discusión con mecanismos plausibles, resultados negativos, restricciones de uso y alternativas. Separa conclusiones sustentadas de hipótesis nuevas. Incluye un resumen, palabras clave, referencias y disponibilidad de código y datos. No inventes DOI, mediciones ni citas. Para una revisión de literatura registra bases consultadas, términos de búsqueda, filtros y fechas, evalúa fuentes primarias y distingue entre una revisión narrativa y una sistemática. La biblioteca IRBIS ML es punto de partida, no una revisión bibliográfica exhaustiva del problema.

El paquete reproducible debe permitir regenerar los datos desde una semilla (o leer datos abiertos con licencia y procedencia), rehacer particiones, entrenar, evaluar y exportar gráficas. Guarda versiones de Python y paquetes, hashes, semillas, comandos, métricas por unidad y cambios de código. Prepara una ficha del modelo con dominio, propósito, exclusiones y contacto responsable. No publiques datos personales ni registros confidenciales. Si una hipótesis falla, conserva el resultado y explica qué experimento sería necesario para mejorar la evidencia.

## 18. Laboratorios y proyecto integrador

Abre el [Laboratorio](laboratorio.ipynb) y reproduce A–F. A comprueba la ecuación y genera datos agrupados; B calibra referencias y reconstruye parámetros; C entrena redes y selecciona por validación; D estima incertidumbre, compara y evalúa OOD; E comprueba paridad, contrato y coste; F simula un incidente de deriva. Los ocho PNG se regeneran localmente. El estudio no necesita GPU, red, API externa ni datos privados. Las salidas de referencia son ilustrativas; tiempos y detalles numéricos cambian con el entorno.

**Proyecto independiente (obligatorio para concluir académicamente):** elige un fenómeno como enfriamiento, oscilaciones, difusión, señales acústicas o dinámica de un sensor. Formula una pregunta verificable, al menos dos referencias (una física), un candidato de ML y una hipótesis con margen práctico. Reserva unidades completas, calcula incertidumbre, evalúa un régimen OOD y una ablación, y registra al menos tres semillas si el entrenamiento es aleatorio. No se exige ganar frente a la física clásica. Entrega un protocolo fechado antes de evaluar la prueba, notebook reproducible, datos y procedencia, informe de 6–10 páginas, ficha de modelo y defensa de 10–15 min. Si empleas únicamente simulaciones, titula las conclusiones como tales. El proyecto de referencia no sustituye el trabajo independiente; reproduce primero sus resultados y después cambia el problema o una hipótesis sustancial. Usa la rúbrica de [Evaluación](evaluacion.md).

## 19. Formulario, glosario y errores frecuentes

- Balance: $C\dot d=-hAd$; modelo ampliado: $\dot d=-kd-\gamma d^2$; $k=hA/C$.
- Parámetros efectivos: magnitudes de un modelo aproximado, no necesariamente constantes microscópicas identificables.
- Jacobiano $J_{ji}=\partial f_j/\partial p_i$; condición escalada: indicador local de sensibilidad.
- Condición dura: $d_h=d_b+eN_\theta$ con $e(0)=0$; residual físico es otro mecanismo distinto.
- RMSE: raíz de la media de errores cuadrados; mejora pareada: $D_i=L_{ref,i}-L_{cand,i}$.
- Conformal por grupo: $q=s_{(\lceil(m+1)(1-\alpha)\rceil)}$; intercambiabilidad: invariancia de distribución frente a permutación de grupos.
- ID: dentro de distribución; OOD: fuera de distribución; abstención: rechazo justificado de una predicción fuera de contrato.
- Paridad: equivalencia numérica de dos implementaciones; hash: huella de bytes, no prueba de calidad.
- CUSUM: suma acumulada unilateral de residuos normalizados.
- Evita fuga por ajuste de escalador con prueba, intervalos calculados con prueba, búsqueda de la mejor semilla según prueba, confundir los 31 instantes con réplicas independientes, o extrapolar desde una prueba sintética a una población real.

## 20. Cierre del programa y autoevaluación

Antes de defender el proyecto, deduce la solución no lineal sin consultar el notebook, explica cuándo dos parámetros son no identificables, demuestra la condición inicial del híbrido y deriva la cobertura conformal por rangos. Explica por qué el resultado OOD no se puede ocultar y por qué el bootstrap debe conservar grupos. Reproduce la paridad y documenta un fallo de contrato. Resuelve los diez ejercicios, contrasta después las [Soluciones](soluciones.ipynb) y presenta tu proyecto independiente. El programa ha desarrollado 59 clases y 35 unidades: la disponibilidad de los materiales no acredita dominio ni aprobación. Registra tus resultados y evaluaciones de manera privada, mantén tu repositorio y convierte el proyecto final en una investigación que pueda recibir crítica y repetición. Los contenidos del curso son un punto de partida para formación continua, no un título oficial.
