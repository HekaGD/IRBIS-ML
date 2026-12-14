# Clase 58 — Metodología de investigación

**IRBIS ML · Módulo VI · Unidad 34 · Nivel universitario**

## 0. Ruta de aprendizaje

Tiempo sugerido: 14 horas (4 teoría, 2 ejercicios, 4 laboratorio, 3 protocolo de investigación y 1 evaluación). Requisitos: probabilidad e inferencia (clases 13–20), evaluación (35), problemas inversos (52), incertidumbre (53) y MLOps (57). El propósito no es memorizar nombres de métodos: es diseñar una investigación en la que la conclusión se desprenda de evidencia obtenida de manera controlada. Se estudiarán un problema físico de medición y un problema de predicción, manteniendo explícita la diferencia entre ambos. Consulta [Referencias](referencias.md) para la lectura selectiva de Rauf y Casella–Berger. Las deducciones, ejemplos y protocolos de ML son ampliaciones didácticas propias; todos los datos computacionales son simulados.

Al terminar podrás formular una pregunta verificable, definir un estimando, diseñar experimentos con unidades independientes, justificar tamaños muestrales, estimar incertidumbres, comparar modelos sin fuga, y presentar una conclusión reproducible que distinga evidencia de especulación. La clase 59 usará el protocolo resultante como punto de partida.

## 1. Del fenómeno a la pregunta investigable

Una investigación comienza por una discrepancia entre lo que se sabe y lo que se necesita saber. El fenómeno no es todavía una pregunta. Decir «aplicar IA a sensores» no identifica qué relación se estudiará, en qué población, con qué mediciones ni frente a qué alternativa. Una pregunta operacional especifica el sistema, el dominio, la intervención o predictor, el resultado y las condiciones de comparación. El objeto de investigación no debe confundirse con la herramienta: la red neuronal es un método, mientras que el proceso físico o la capacidad de inferirlo es el objeto.

En un estudio descriptivo se busca caracterizar una magnitud; en uno predictivo se busca estimar una salida aún no observada; en uno explicativo se intenta identificar mecanismos o relaciones causales. Un ajuste con RMSE bajo no establece causalidad. Por ejemplo, una correlación entre temperatura ambiental y consumo puede desaparecer si ambos dependen de la hora. Un estudio de simulación puede probar propiedades de un algoritmo bajo una ley generadora conocida, pero no validar automáticamente dicha ley en la naturaleza.

**Ejemplo 1.** Pregunta: ¿cuánto disminuye el error de estimación de temperatura de un sensor al incorporar una corrección de calibración, en dispositivos no usados para ajustar la corrección, entre 290 y 330 K? Definimos como resultado la diferencia de RMSE por dispositivo entre el sensor sin corregir y corregido. Un resultado positivo favorece la corrección. La pregunta incluye un comparador y una población; no supone que la corrección sea mejor. Si todos los dispositivos son del mismo lote, la conclusión debe limitarse a ese lote o justificarse una extensión.

## 2. Literatura, brecha y protocolo previo

La revisión bibliográfica delimita antecedentes, teoría, métodos y evidencia contradictoria. Comienza por términos de búsqueda que combinen magnitud física, instrumento, algoritmo y resultado. Registra bases consultadas, fechas, términos, filtros y motivos de exclusión. Una revisión narrativa no debe llamarse sistemática si no aplicó un protocolo reproducible de selección. Una matriz de extracción puede contener referencia, fenómeno, unidades, tamaño muestral independiente, comparación, métricas, incertidumbre, código y limitaciones. No confundir número de artículos con calidad de evidencia; resultados sobre simulación y resultados de laboratorio tienen alcances diferentes.

Una brecha defendible no es «nadie ha usado esta red». Puede ser falta de validación en instrumentos independientes, carencia de estimación de incertidumbre, desconocimiento del régimen en que falla un método o coste excesivo del procedimiento de referencia. Distingue objetivos de tareas: «estimar el error fuera de muestra» es un objetivo; «programar en Python» es una tarea.

Antes de observar el conjunto de prueba, redacta un protocolo con hipótesis, estimando, criterios de inclusión, exclusión por fallo instrumental, tamaño, métrica primaria, análisis, manejo de datos faltantes y controles. Las modificaciones posteriores pueden ser científicamente razonables, pero deben quedar fechadas y distinguirse de las decisiones previas. Un análisis exploratorio genera hipótesis; no adquiere carácter confirmatorio simplemente por presentar un valor p.

## 3. Variables, estimandos y modelos de medición

Un estimando es una cantidad de la población o del sistema que deseamos conocer, no el algoritmo utilizado para estimarla. Para comparar dos procedimientos sobre los mismos dispositivos, sea $D_i=L_{A,i}-L_{B,i}$, donde la pérdida $L$ se define antes de medir. El estimando es $\Delta=E[D_i]$ respecto a la población objetivo. El estimador muestral es $\widehat\Delta=n^{-1}\sum_i D_i$. Un parámetro físico como una constante elástica tiene unidades y significado diferente de un peso neuronal. La variable observada depende del instrumento, su resolución y la relación de calibración.

Un modelo de medición simple es $Y=X+b+\epsilon$, donde $X$ es la magnitud verdadera, $b$ un sesgo fijo y $\epsilon$ un error aleatorio de media cero. Repetir la medición reduce la varianza de la media si los errores son independientes, pero no elimina $b$. En particular,

$$E[\bar Y-X]=b,\qquad \operatorname{MSE}(\bar Y)=b^2+\sigma^2/n.$$

La identidad se obtiene al expandir $(b+\bar\epsilon)^2$ y usar $E[\bar\epsilon]=0$. No es suficiente reportar una desviación estándar pequeña: un instrumento preciso puede ser inexacto.

**Ejemplo 2.** Un termómetro con sesgo de 0.3 K y ruido de 0.2 K produce, con 25 repeticiones, incertidumbre aleatoria de la media $0.2/5=0.04$ K. Su RMSE respecto a la verdad es $\sqrt{0.09+0.0016}=0.303$ K. Aumentar las repeticiones cien veces no corrige el sesgo. Se necesita una referencia trazable o un procedimiento de calibración.

![Sesgo y precisión en mediciones simuladas](figuras/01-medicion.png)

## 4. Propagación de incertidumbre

Supongamos que una cantidad se obtiene de $Z=g(X_1,\ldots,X_p)$. Una expansión de Taylor en torno al vector medio $\mu$ proporciona

$$g(X)=g(\mu)+\nabla g(\mu)^T(X-\mu)+O(\|X-\mu\|^2).$$

Al centrar y calcular la esperanza del cuadrado del término lineal resulta

$$u_Z^2\approx \nabla g^T\Sigma\nabla g=\sum_i g_i^2 u_i^2+2\sum_{i<j}g_i g_j\operatorname{Cov}(X_i,X_j).$$

Los términos cruzados no desaparecen si la fuente de error es compartida, como una calibración común. La aproximación local requiere incertidumbres suficientemente pequeñas y derivadas regulares. Si el denominador puede aproximarse a cero o la respuesta es muy no lineal, conviene propagar distribuciones mediante simulación y estudiar cuantiles, evitando interpretar automáticamente $\pm 2u$ como intervalo de 95%.

**Ejemplo 3.** Para $R=V/I$, con $V=5$ V, $I=0.02$ A, $u_V=0.02$ V, $u_I=0.0002$ A independientes, $R=250$ ohm. Las derivadas son $1/I=50$ ohm/V y $-V/I^2=-12500$ ohm/A. Por tanto $u_R=\sqrt{1^2+2.5^2}=2.693$ ohm. Una correlación positiva de 0.5 añade $2(50)(-12500)(0.5)(0.02)(0.0002)=-2.5$ ohm cuadrados y reduce la incertidumbre a $\sqrt{4.75}=2.179$ ohm. El signo depende de las derivadas.

![Propagación lineal frente a Monte Carlo](figuras/02-incertidumbre.png)

## 5. Causalidad, aleatorización y factores de confusión

Sea $Y_i(1)$ el resultado potencial de una unidad bajo intervención y $Y_i(0)$ bajo control. El efecto medio es $\tau=E[Y(1)-Y(0)]$. No podemos observar los dos resultados potenciales de una misma unidad en el mismo instante. Si la asignación $A$ es aleatoria e independiente de ambos resultados potenciales, con consistencia y ausencia de interferencia, entonces $E[Y\mid A=1]=E[Y(1)]$ y $E[Y\mid A=0]=E[Y(0)]$. Su diferencia identifica $\tau$. Sin aleatorización u otras hipótesis de identificación, la diferencia observada mezcla efecto y selección.

**Ejemplo 4.** Dos grupos de sensores se comparan utilizando uno nuevo en la mañana y uno antiguo por la tarde. Si la humedad cambia según hora, la diferencia mezcla instrumento y ambiente. Alternar al azar la asignación a horas, bloquear por día y usar una referencia simultánea disminuye la confusión. No se debe «corregir» una variable que sea consecuencia de la intervención sin estudiar la estructura causal, pues podría eliminar parte del efecto de interés.

La aleatorización controla confusión en expectativa, no garantiza igualdad exacta en muestras pequeñas. El bloqueo agrupa unidades similares y aleatoriza dentro del bloque. La replicación repite la intervención en unidades independientes; una medición repetida sobre la misma unidad no constituye automáticamente una réplica independiente.

## 6. Diseño factorial y efectos de interacción

En un diseño de dos factores a dos niveles, codificamos $a,b\in\{-1,+1\}$. Con el modelo $Y=\beta_0+\beta_A a+\beta_B b+\beta_{AB}ab+\epsilon$, las cuatro columnas de la matriz de diseño son ortogonales si todas las combinaciones se replican por igual. Para $r$ réplicas independientes por celda, $X^TX=4rI$. La solución de mínimos cuadrados es

$$\widehat\beta=(X^TX)^{-1}X^Ty=\frac{1}{4r}X^Ty.$$

El efecto principal de A es la diferencia entre medias marginales de nivel alto y bajo, $2\widehat\beta_A$. El contraste de interacción como diferencia de diferencias es $4\widehat\beta_{AB}$. Una interacción significa que el efecto de un factor depende del nivel del otro, de modo que optimizar cada uno por separado puede conducir a una solución equivocada.

**Ejemplo 5.** Si las medias de las celdas $(--),(+-),(-+),(++)$ son 10, 14, 12 y 22 K, obtenemos $\widehat\beta_0=14.5$, $\widehat\beta_A=3.5$, $\widehat\beta_B=2.5$, $\widehat\beta_{AB}=1.5$. El efecto de A con B bajo es 4 K y con B alto 10 K. La diferencia de diferencias es 6 K. Si cada celda tiene una sola observación, el modelo saturado no deja grados de libertad residuales para estimar ruido; se requieren réplicas o hipótesis adicionales.

![Interacción factorial estimada](figuras/03-factorial.png)

## 7. Bloques, ANOVA y diseño fraccional

Para errores independientes normales con varianza común, el residuo $e=y-X\widehat\beta$ es ortogonal al espacio de columnas de $X$. Sea $H=X(X^TX)^{-1}X^T$ el proyector. Entonces $RSS=y^T(I-H)y$. Comparando modelos anidados con rangos $p_0,p_1$, la diferencia de sumas de cuadrados mide la contribución de las columnas nuevas. Bajo la hipótesis nula y las condiciones del modelo, los proyectores ortogonales producen variables chi-cuadrado independientes, de donde

$$F=\frac{(RSS_0-RSS_1)/(p_1-p_0)}{RSS_1/(n-p_1)}\sim F_{p_1-p_0,n-p_1}.$$

Un bloque puede agregarse con variables indicadoras y una categoría de referencia. No se debe incluir un intercepto junto con una indicadora de cada bloque: introduce dependencia lineal. En un diseño fraccional se ejecutan menos combinaciones a costa de confundir efectos. Por ejemplo, en $2^{3-1}$ con $c=ab$, la columna C es idéntica a AB; no podemos estimar independientemente sus coeficientes. Para estudiar una interacción relevante es preferible un diseño que la separe.

**Ejemplo 6.** Para $n=40$, $p_0=3$, $p_1=4$, $RSS_0=38$ y $RSS_1=20$, se obtiene $F=18/(20/36)=32.4$. La mejora puede ser estadísticamente clara, pero debe interpretarse también en unidades físicas. Revisa heterocedasticidad, independencia y residuos; si la unidad experimental es un bloque, no uses cada observación como independiente sin modelar la dependencia.

## 8. Independencia y pseudorreplicación

En instrumentación y series temporales es habitual guardar miles de muestras de pocos dispositivos. Si $Y_{ij}=\mu+B_i+\epsilon_{ij}$ con $B_i\sim(0,\sigma_B^2)$ y $\epsilon_{ij}\sim(0,\sigma_e^2)$ independientes, dos observaciones del mismo grupo tienen covarianza $\sigma_B^2$. Para $g$ grupos de tamaño $m$,

$$\operatorname{Var}(\bar Y)=\frac{\sigma_B^2}{g}+\frac{\sigma_e^2}{gm}.$$

Se deduce escribiendo la media como suma de medias de grupo. La correlación intraclase es $\rho=\sigma_B^2/(\sigma_B^2+\sigma_e^2)$ y el efecto de diseño es $1+(m-1)\rho$. El tamaño efectivo para esa media se aproxima por $gm/[1+(m-1)\rho]$, no constituye una fórmula universal para toda métrica o modelo.

**Ejemplo 7.** Diez sensores con 100 muestras cada uno y $\rho=0.2$ producen efecto de diseño 20.8 y tamaño efectivo 48.1 para la media. Reportar 1000 unidades independientes exageraría la información disponible. Un intervalo por bootstrap debe remuestrear los sensores completos si son las unidades independientes. Si el tiempo está correlacionado dentro de sensores, no dividir al azar las ventanas entre entrenamiento y prueba.

![Cobertura con y sin agrupación](figuras/04-grupos.png)

## 9. Hipótesis y potencia estadística

Un contraste controla la probabilidad de rechazar una hipótesis nula bajo su distribución. Sea $D_i$ la diferencia pareada de dos métodos. Si las diferencias independientes son normales con media $\Delta$ y desviación $\sigma_D$, para varianza conocida

$$Z=\frac{\bar D}{\sigma_D/\sqrt n}\sim N(0,1)\quad(H_0:\Delta=0).$$

Bajo una alternativa de tamaño $\delta$, $Z\sim N(\sqrt n\delta/\sigma_D,1)$. Para un contraste bilateral, la potencia exacta con varianza conocida es $1-\Phi(z_{1-\alpha/2}-\lambda)+\Phi(-z_{1-\alpha/2}-\lambda)$, con $\lambda=\sqrt n\delta/\sigma_D$. Ignorando la cola opuesta en la planificación de un efecto positivo, despejamos

$$n\approx\left(\frac{(z_{1-\alpha/2}+z_{1-\beta})\sigma_D}{\delta}\right)^2.$$

**Ejemplo 8.** Para detectar una mejora de 0.2 K con desviación pareada 0.4 K, $\alpha=0.05$ y potencia 0.8, $n\approx(2.802\times2)^2=31.4$, redondeado a 32 unidades. Si la varianza es desconocida usa potencia t no central o simulación, normalmente requiere algo más. El tamaño se fija antes de examinar el resultado; el efecto mínimo científicamente importante y la desviación deben justificarse con literatura o piloto independiente.

![Curvas de potencia teóricas](figuras/05-potencia.png)

## 10. Intervalos, tamaños de efecto y equivalencia

Si $\sigma_D$ es desconocida y las diferencias son normales, la independencia de la media y la varianza muestral implica que $(\bar D-\Delta)/(s_D/\sqrt n)$ sigue una distribución t de $n-1$ grados de libertad. Invirtiendo el evento central de probabilidad $1-\alpha$ obtenemos

$$IC_{1-\alpha}=\bar D\pm t_{1-\alpha/2,n-1}s_D/\sqrt n.$$

En el sentido frecuentista, el 95% describe el procedimiento bajo repeticiones, no una probabilidad posterior para un parámetro fijo. El valor p es una probabilidad de resultados al menos tan incompatibles con la nula bajo sus hipótesis, no la probabilidad de que la nula sea verdadera. El tamaño de efecto físico puede expresarse en K, N, J o unidades adimensionales; un efecto estandarizado pareado es $d_z=\bar D/s_D$.

**Ejemplo 9.** Con $n=25$, $\bar D=0.24$ K, $s_D=0.4$ K, el error estándar es 0.08 K y el intervalo de 95% es $0.24\pm2.064(0.08)=[0.075,0.405]$ K. Excluye cero pero incluye mejoras inferiores a 0.2 K. No demuestra que la mejora exceda 0.2 K. Para equivalencia con margen $\pm\Delta_0$, dos pruebas unilaterales al 5% equivalen (en este caso) a exigir que el IC bilateral de 90% esté contenido en esos márgenes. No rechazar igualdad no demuestra equivalencia.

## 11. Multiplicidad, exploración y decisiones

Si realizamos $m$ contrastes independientes con nulas verdaderas a nivel $\alpha$, la probabilidad de al menos un falso rechazo es $1-(1-\alpha)^m$. Sin independencia, la desigualdad de la unión da una cota $m\alpha$. Bonferroni controla el error familiar comparando cada valor p con $\alpha/m$. Holm ordena los valores p y compara secuencialmente con $\alpha/(m-j+1)$, deteniéndose al primer no rechazo. Benjamini–Hochberg controla la tasa esperada de falsos descubrimientos bajo condiciones de independencia o dependencia positiva apropiadas; no controla lo mismo que el error familiar.

**Ejemplo 10.** Para 10 contrastes independientes al 5%, el riesgo familiar es $1-0.95^{10}=0.4013$. Bonferroni usa 0.005. Si probamos 50 arquitecturas y reportamos solo la de menor error sobre el conjunto final, también surge selección optimista, incluso sin valores p. Debe reservarse un conjunto final no utilizado para elegir modelos, y distinguir análisis exploratorios de confirmatorios.

## 12. Validación de ML y fugas de información

Para estimar la generalización a nuevas unidades, el conjunto de prueba debe emular esa situación. Dividir aleatoriamente filas no es equivalente a dividir dispositivos, pacientes, parcelas, trayectorias o experimentos. En series temporales se debe respetar la dirección temporal y, cuando haya ventanas solapadas, considerar una separación que impida compartir muestras crudas. El preprocesamiento, imputación, selección de variables y calibración deben ajustarse solo en el entrenamiento de cada partición.

En validación cruzada anidada, la partición exterior estima rendimiento del procedimiento completo; la interior elige hiperparámetros utilizando solo el conjunto exterior de entrenamiento. No se deben seleccionar hiperparámetros con la media exterior y luego reportar esa misma media como estimación independiente. Si además hay un test final, se consulta una sola vez al finalizar. El objetivo de una comparación es una diferencia respecto a un baseline pertinente, no demostrar que el modelo complejo funciona en ausencia de alternativas.

**Ejemplo 11.** Se generan 12 dispositivos, cada uno con un identificador codificado por una firma instrumental y 100 ventanas. El objetivo tiene un desplazamiento específico de dispositivo. Un KNN puede memorizar ese desplazamiento si encuentra ventanas del mismo dispositivo en entrenamiento. El laboratorio E ilustra la diferencia con GroupKFold. Esto no significa que toda validación aleatoria sea mala: si la población objetivo son ventanas futuras independientes de dispositivos ya calibrados, la pregunta es distinta.

![Validación aleatoria frente a grupos](figuras/06-validacion.png)

## 13. Comparación pareada de modelos e incertidumbre

Sea $L_A(i)$ y $L_B(i)$ la pérdida de dos modelos en la misma unidad de prueba. La varianza de su diferencia es $\sigma_A^2+\sigma_B^2-2\operatorname{Cov}(L_A,L_B)$. La comparación pareada controla la dificultad compartida de cada unidad, y puede ser más precisa que dos evaluaciones independientes. Para unidades independientes, el bootstrap pareado remuestrea índices $i$ completos y calcula la diferencia de medias en cada muestra. Los cuantiles 2.5 y 97.5% dan un intervalo percentil aproximado, no una garantía exacta para muestras pequeñas o distribuciones muy sesgadas.

**Ejemplo 12.** Si las pérdidas de A son (2,3,4) y de B (1,2.5,3), las diferencias son (1,0.5,1), media 0.833. La desviación muestral es 0.289, error estándar 0.167. No se trata de seis observaciones independientes, sino tres diferencias. En ML no uses automáticamente los folds como réplicas independientes: sus entrenamientos se solapan. Es preferible comparar en unidades de prueba reservadas y reportar variabilidad de entrenamiento entre semillas aparte.

![Bootstrap pareado por unidad](figuras/07-comparacion.png)

## 14. Métricas físicas y validación de modelos

La métrica primaria debe responder a la pregunta científica. Para regresión, $RMSE=\sqrt{n^{-1}\sum_i (y_i-\hat y_i)^2}$ conserva unidades y penaliza errores grandes; MAE es más robusta. Un error relativo resulta inestable cuando el valor verdadero es cercano a cero. En clasificación reporta sensibilidad, especificidad, prevalencia, calibración y matriz de confusión cuando sean pertinentes. Para campos físicos, además del error puntual considera normas espaciales con pesos de cuadratura, conservación, condiciones iniciales y de frontera y error fuera del dominio. No confundas un residual de ecuación con discrepancia experimental.

**Ejemplo 13.** Para errores de temperatura (0.1, -0.2, 0.9) K, MAE=0.4 K y RMSE=$\sqrt{0.86/3}=0.535$ K. Si la tolerancia de seguridad es 0.5 K, una de tres predicciones la viola. La media no describe por sí sola los extremos. En un proyecto de osciladores evalúa también la deriva de energía y error de fase. El método con menor RMSE puede violar una ley física, de modo que la decisión requiere restricciones y no solo ordenar una tabla.

## 15. Ablación y controles experimentales

Una ablación elimina o modifica un componente para estimar su contribución bajo condiciones comparables. Si el modelo completo incorpora normalización, una pérdida física y más parámetros, quitar los tres simultáneamente no identifica qué componente mejora el resultado. Mantén mismo presupuesto, datos, particiones, semillas, métrica y procedimiento de selección; reporta interacciones cuando sean posibles. Un control positivo demuestra que la instrumentación detecta un fenómeno conocido; uno negativo ayuda a detectar señales espurias. Una prueba con etiquetas permutadas puede revelar fugas, aunque un resultado cercano al azar no garantiza que no existan otras.

**Ejemplo 14.** En el oscilador, compara: regresión física, MLP sin residual, MLP con residual y MLP con residual más normalización. Ajusta todos en las mismas condiciones iniciales y evalúa en trayectorias completas reservadas. Si el modelo físico es mejor con pocos datos, reporta ese resultado. Para atribuir diferencias a la regularización física debes controlar también la capacidad y el procedimiento de optimización. No manipules el conjunto de prueba hasta lograr el resultado deseado.

## 16. Validez, incertidumbre y límites de transferencia

La validez interna pregunta si el efecto se atribuye correctamente al procedimiento estudiado. La validez de constructo pregunta si la magnitud medida representa aquello que se afirma medir. La validez externa pregunta a qué unidades, lugares, intervalos de tiempo y condiciones se generaliza. La validez estadística considera si el análisis respeta tamaño, dependencia, distribución y multiplicidad. No basta una precisión alta para validar las cuatro.

**Ejemplo 15.** Una red clasifica estados de vibración con 98% de exactitud en señales sintéticas. Si la frecuencia de un régimen está fija por el simulador, el modelo puede aprender esa diferencia trivial, no una característica general de fallas. Para validar con instrumentos reales se necesita calibración, dispositivos reservados, condiciones de operación variadas, etiquetas verificadas e incertidumbre. Una simulación permite experimentar con verdad conocida, detectar fallos de implementación y estudiar sensibilidad, pero sus parámetros deben justificarse antes de extrapolar.

## 17. Comunicación científica y trazabilidad

La estructura IMRaD (introducción, métodos, resultados y discusión) permite separar motivación, procedimiento, evidencia e interpretación. La introducción delimita brecha y objetivo; métodos detalla población, instrumento, calibración, unidades, particiones, versiones y análisis; resultados reporta métricas e intervalos incluidos resultados negativos; discusión contrasta evidencia con hipótesis, explica limitaciones y evita extrapolaciones no verificadas. El resumen debe contener objetivo, método, principales resultados cuantitativos y alcance, sin afirmaciones no respaldadas. Las figuras deben indicar ejes, unidades, leyenda, naturaleza de bandas de incertidumbre y número de unidades.

**Ejemplo 16.** En un experimento simulado de calibración, se estimó una reducción pareada media de error y un intervalo de confianza. La redacción correcta es «en los dispositivos simulados, bajo la ley generadora y el ruido establecidos, el procedimiento redujo el error medio; se requiere validación en hardware». No escribir «se demostró la eficacia universal». Conserva datos originales inmutables, un diccionario de variables, código, semillas, entorno y manifiestos. Documenta licencias y permisos; no publiques mediciones personales o confidenciales. Distingue reproducir resultados con los mismos datos y replicarlos con nuevos datos.

![Sensibilidad del tamaño muestral y efecto](figuras/08-sensibilidad.png)

### 17.1. Interpretación cuantitativa de los experimentos

Los resultados reproducidos con semilla 58 se resumen a continuación. Las cifras se redondean para evitar atribuir a un experimento aleatorio más precisión de la que posee.

| Experimento | Resultado | Interpretación |
|---|---|---|
| A | Incertidumbre de resistencia: 2.179 Ω (lineal), 2.175 Ω (Monte Carlo) | Acuerdo local para ruido pequeño |
| B | Diferencia de diferencias estimada: 5.783 K; F=54.675 | Interacción detectable en el modelo simulado |
| C | Cobertura ingenua 33.175%; agrupada 95.30% | La independencia asumida determina la validez del intervalo |
| D | Potencia normal 80.743%; simulada 80.524% | Verificación de la planificación bajo varianza conocida |
| D | FWER sin ajuste 64.146%; Bonferroni 4.884% | El control familiar requiere considerar todas las pruebas |
| E | RMSE medio 0.527 (filas), 2.248 (sensores nuevos) | Cambiar la unidad reservada cambia la pregunta estimada |
| F | Mejora media 0.138 K; IC t [0.065, 0.211] K | Evidencia de mejora en el escenario simulado, no garantía de alcanzar 0.2 K |

En C las 4000 repeticiones son estudios independientes simulados, no observaciones adicionales dentro de un estudio. La incertidumbre Monte Carlo de la cobertura agrupada es aproximadamente $\sqrt{0.953(1-0.953)/4000}=0.00335$. Una diferencia de pocas décimas porcentuales respecto a 95% es por tanto esperable. En E los seis resultados por partición no son seis experimentos independientes: no se utiliza una prueba t sobre ellos. En F el intervalo bootstrap percentil es [0.071, 0.207] K; el procedimiento resamplea unidades completas, manteniendo el emparejamiento. El ejemplo utiliza pérdidas simuladas directamente, no dos redes efectivamente entrenadas.

### 17.2. Plantilla de protocolo para la clase 59

Completa este esquema antes de entrenar el primer modelo. Identificador del estudio y versión del protocolo; pregunta y población objetivo; objetivo principal y secundarios; hipótesis nula y alternativa con dirección justificada; estimando y unidades; fuente de datos y referencia de medición; reglas de inclusión y exclusión; unidad experimental, dependencias, aleatorización y bloqueo; supuestos físicos y dominio; efecto mínimo relevante y cálculo de tamaño; partición reservada; baseline y presupuesto; métrica primaria y restricciones; análisis de incertidumbre y multiplicidad; código y entorno; criterios de publicación y limitaciones. Si el tamaño viable no alcanza la potencia objetivo, declara la investigación exploratoria o modifica el diseño justificadamente, no el efecto mínimo después de ver los resultados. Un piloto permite comprobar el instrumento, estimar dispersión, detectar saturación y decidir si el protocolo es viable, pero si sus resultados determinan el diseño, no debe tratarse como prueba confirmatoria independiente.

En el informe final añade una tabla de amenazas a la validez con cuatro columnas: amenaza, mecanismo, control propuesto y evidencia del control. Por ejemplo, deriva instrumental, sesgo temporal, mediciones de referencia periódicas y gráfico de residuos por día. La evidencia de que un control funcionó debe registrarse, no solamente anunciarse. Una conclusión que no supera los criterios establecidos también aporta conocimiento: puede delimitar el régimen útil de un algoritmo o demostrar que una referencia física sencilla es suficiente. La honestidad metodológica es parte del resultado científico.

## 18. Laboratorios y proyecto integrador

Ejecuta [Laboratorio](laboratorio.ipynb) en orden. A: calibración y propagación; B: factorial; C: pseudorreplicación; D: potencia y multiplicidad; E: fuga entre dispositivos; F: comparación pareada y planificación. Las ocho figuras son reproducibles, las semillas se fijan y no se descargan datos. Los experimentos ilustran principios, no miden propiedades de dispositivos reales. Registra versiones y cualquier modificación.

Proyecto: plantea una investigación sobre señales físicas, por ejemplo estimación de rigidez de osciladores a partir de series temporales. Formula pregunta, estimando, hipótesis y efecto mínimo relevante. Diseña simulación con unidades independientes, ruido y variación de parámetros; define referencias físicas, tratamiento de fallos, partición por trayectoria y métrica primaria. Compara dos métodos, usa validación agrupada y reporta incertidumbre pareada en un conjunto final reservado. Incluye un protocolo de validación experimental futura, sin inventar mediciones. Entrega matriz bibliográfica, protocolo, notebook y un informe IMRaD. Consulta [Evaluación](evaluacion.md) para rúbrica.

## 19. Formulario, glosario y errores frecuentes

- Sesgo y varianza: $MSE=b^2+\sigma^2/n$ para media con sesgo fijo y errores iid.
- Propagación local: $u_g^2=\nabla g^T\Sigma\nabla g$.
- Factorial equilibrado: $\widehat\beta=X^Ty/(4r)$; interacción diferencia de diferencias $4\beta_{AB}$.
- Efecto de diseño: $1+(m-1)\rho$; varianza de la media agrupada $\sigma_B^2/g+\sigma_e^2/(gm)$.
- Potencia normal: $n\approx[(z_{1-\alpha/2}+z_{1-\beta})\sigma/\delta]^2$; redondear hacia arriba.
- Intervalo t pareado: $\bar D\pm t_{1-\alpha/2,n-1}s_D/\sqrt n$.
- Estimando: cantidad objetivo; estimador: función de datos. Confusión: mezcla de relaciones por causas comunes. Pseudorreplicación: tratar mediciones dependientes como independientes. Fuga: uso indebido de información que no estaría disponible al predecir. Ablación: comparación controlada de componentes. Prerregistro: documentación previa de decisiones confirmatorias.

Errores comunes: confundir hipótesis con afirmación probada; afirmar causalidad desde correlación; optimizar sobre la prueba; tratar ventanas como dispositivos; interpretar p como probabilidad de la hipótesis; reportar solo mejoras favorables; usar intervalos sin indicar unidad de remuestreo; ocultar resultados negativos; comparar tiempos sin controlar hardware; presentar resultados sintéticos como observaciones reales.

## 20. Cierre y autoevaluación

Explica la diferencia entre error de medición y error predictivo, entre unidad experimental y observación, y entre potencia y valor p. Deduce la varianza agrupada y el contraste factorial. Diseña una prueba que pueda refutar tu propia hipótesis. Resuelve los diez [Ejercicios](ejercicios.ipynb) antes de consultar [Soluciones](soluciones.ipynb). Realiza la evaluación individual y registra resultados de manera privada. La próxima clase integrará todo el programa mediante un proyecto científico final; la publicación de estos materiales no implica aprobación académica.
