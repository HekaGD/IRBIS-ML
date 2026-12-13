# Clase 35 — Evaluación y selección de modelos

Módulo II · Unidad 11 · Evaluación científica de aprendizaje automático

## 0. Ruta de aprendizaje

Tiempo orientativo: 12–14 horas. Repasar las clases 16–20 (inferencia), 21–30 (modelos supervisados) y 31–34 (preprocesamiento y agrupamiento). Al terminar debes poder diseñar una evaluación antes de entrenar, elegir una métrica coherente con una pregunta física, calcular incertidumbre y distinguir una mejora real de una ventaja producida por fuga de información. Estudia primero los apartados 1–8 y resuelve los ejemplos a mano; después ejecuta A–C. Estudia 9–17 junto con D–F y completa el proyecto y la evaluación sin consultar las soluciones. Las fuentes primarias son ESL, capítulo 7, y Bhatia §9.12. Las derivaciones de pérdidas propias, decisión, validación anidada y dependencia experimental son ampliaciones didácticas.

## 1. ¿Qué error queremos estimar?

Un algoritmo de aprendizaje es un procedimiento $\mathcal A$ que transforma una muestra de entrenamiento $D$ en una función $f_D$. Una función entrenada y el procedimiento que la genera son objetos diferentes. Sea $P$ la población objetivo de pares $(X,Y)$, y sea $L(y,f(x))$ una pérdida especificada de antemano. El riesgo condicional es

$$R(D)=E_{(X,Y)\sim P}[L(Y,f_D(X))\mid D].$$

La esperanza es sobre una observación nueva independiente de $D$. El riesgo esperado del procedimiento es $\bar R_n=E_{D\sim P^n} R(D)$. Si el entrenamiento cambia al adquirir otras muestras, también cambia el riesgo condicional. Una validación cruzada estima más directamente el rendimiento de un procedimiento entrenado con una fracción de la muestra que el de un único modelo final. ESL §§7.1, 7.12 discute esta diferencia. La distribución de despliegue importa: un detector probado en un sensor y una temperatura no queda certificado para todos los dispositivos o temperaturas.

**Ejemplo 1.** Dos calibraciones realizadas en días distintos producen riesgos condicionales de 0.04 y 0.16 N². Si los dos días fueran equiprobables, el riesgo esperado sería 0.10 N²; el RMSE correspondiente sería 0.316 N, no el promedio de los RMSE (0.30 N). Si conservamos solamente el primer instrumento calibrado, el riesgo objetivo cambia. La raíz cuadrada no conmuta con la esperanza. Antes de comparar modelos hay que fijar si interesa una calibración ya entrenada o una estrategia que volveremos a aplicar.

El riesgo empírico de entrenamiento $\hat R_{train}=n^{-1}\sum L(y_i,f_D(x_i))$ generalmente es optimista porque los parámetros fueron elegidos para reducirlo. Una prueba independiente con $m$ observaciones estima $R(D)$ mediante una media de pérdidas. Condicional a $D$, si el test es i.i.d., la media es insesgada y su varianza es $\operatorname{Var}(L\mid D)/m$. No se necesita que el modelo sea lineal para este argumento. Si las observaciones de prueba están correlacionadas, aparecen términos de covarianza y esa fórmula deja de ser válida.

## 2. Optimismo de entrenamiento y complejidad

En regresión lineal con diseño fijo, $y=f+\varepsilon$, $E\varepsilon=0$, $\operatorname{Cov}(\varepsilon)=\sigma^2 I$, y predicciones $\hat y=Hy$ con matriz sombrero simétrica idempotente de rango $p$, comparemos la pérdida en $y$ y en una réplica independiente $y^*=f+\varepsilon^*$ en los mismos puntos. Por expansión:

$$E\|y-Hy\|^2=\|(I-H)f\|^2+\sigma^2(n-p),$$

$$E\|y^*-Hy\|^2=\|(I-H)f\|^2+\sigma^2(n+p).$$

La primera igualdad usa $\operatorname{tr}((I-H)^2)=n-p$; la segunda usa independencia de los ruidos y $\operatorname{tr}(H^2)=p$. Su diferencia dividida por $n$ es $2\sigma^2p/n$. Es optimismo para nuevas respuestas en las mismas entradas, no una corrección universal para datos desplazados o un modelo seleccionado tras buscar miles de variables. Para un suavizador lineal fijo no necesariamente idempotente, la diferencia general es $2\sigma^2\operatorname{tr}(H)/n$, por cancelación de los términos $\operatorname{tr}(H^TH)$.

**Ejemplo 2.** Con $n=100$, $p=10$, $\sigma=0.5$ N, el optimismo teórico es 0.05 N². Una pérdida media de entrenamiento de 0.225 N² en un modelo lineal correcto corresponde en esperanza a 0.275 N² en nuevas respuestas. No confundas el ajuste residual dividido por $n-p$ con una validación externa. ESL §§7.4–7.6 desarrolla los grados efectivos de libertad y penalizaciones de complejidad. En Ridge la traza del suavizador es $\sum_j s_j^2/(s_j^2+\lambda)$ si la penalización se escribe sin factor $n$ y se considera solo el diseño penalizado; añadir un intercepto no penalizado aporta un grado de libertad bajo centrado adecuado.

## 3. Regresión: métricas con unidades físicas

Sea $e_i=y_i-\hat y_i$. MAE es $n^{-1}\sum|e_i|$, MSE es $n^{-1}\sum e_i^2$ y RMSE es la raíz del MSE. MAE y RMSE tienen unidades de la respuesta; MSE las tiene al cuadrado. El error medio firmado $\bar e$ cuantifica desplazamiento sistemático, no magnitud: errores positivos y negativos pueden cancelarse. La identidad $\mathrm{MSE}=\bar e^2+n^{-1}\sum(e_i-\bar e)^2$ separa sesgo empírico y dispersión, sin confundirse con la descomposición sesgo-varianza de estimadores repetidos. El RMSE penaliza más los errores grandes, lo cual es apropiado si el costo crece cuadráticamente. Para estimar una media condicional se usa pérdida cuadrática; para una mediana condicional, absoluta (clase 30). Si los sensores tienen precisiones diferentes, se pueden predefinir pesos con sentido metrológico; no deben optimizarse para mejorar artificialmente la métrica reportada.

$$R^2=1-\frac{\sum_i (y_i-\hat y_i)^2}{\sum_i(y_i-\bar y_{test})^2}.$$

Fuera de muestra $R^2$ puede ser negativo. Es indefinido si las respuestas de prueba son constantes; algunas bibliotecas devuelven valores convencionales, que no deben interpretarse como evidencia estadística. La media del test sirve para normalizar $R^2$, no es un predictor disponible antes de observarlo. Comparar además con una constante ajustada sobre entrenamiento. MAPE es problemática cuando la magnitud cruza cero o se mide respecto a un origen arbitrario (por ejemplo °C). En un oscilador se deben estudiar fase, frecuencia, conservación de energía y residuos temporales además del error punto a punto.

**Ejemplo 3.** $y=(1,2,3)$ N, $\hat y=(0,2,5)$ N. Los residuos son $(1,0,-2)$, MAE=1 N, MSE=5/3 N², RMSE=1.291 N y $R^2=1-5/2=-1.5$. El error firmado es −1/3 N. El modelo falla incluso frente a la referencia de la media de prueba. Un modelo con menor MAE puede tener mayor RMSE si produce unos pocos errores extremos.

![Regresión de Hooke y residuos en prueba](figuras/04-regresion.png)

En C la ley simulada es $F=20x+0.3$ N. Grados 1, 3 y 12 producen RMSE dentro de rango de 0.1127, 0.1211 y 0.1215 N; fuera del intervalo sus errores frente a la ley verdadera son 0.0910, 0.2966 y 482.61 N. El último ajuste crece fuera de escala en la gráfica, cuyo eje está acotado a 10 N para visualizar las mediciones. Una métrica de interpolación no certifica extrapolación. Los valores verdaderos se conocen solamente por ser una simulación; en laboratorio real necesitamos mediciones de referencia independientes.

## 4. Matriz de confusión y clases raras

Fijemos como positivo el fenómeno que queremos detectar. La matriz con filas verdaderas y columnas predichas es $[[TN,FP],[FN,TP]]$. Exactitud (accuracy) = $(TP+TN)/N$; sensibilidad (recall o TPR) = $TP/(TP+FN)$; especificidad = $TN/(TN+FP)$; precisión positiva (PPV) = $TP/(TP+FP)$. No confundir precisión positiva con precisión instrumental. La tasa de falsas alarmas FPR = $FP/(FP+TN)$, distinta de la fracción de alarmas falsas $1-PPV$. Balanced accuracy = $(TPR+TNR)/2$ en binario; F1 = $2TP/(2TP+FP+FN)$. Derivación: $2PR/(P+R)$ y sustitución de las fracciones da la última expresión. F1 no incorpora directamente TN, y puede favorecer un detector con un costo inadecuado si no se consideran las consecuencias. Una métrica con denominador cero no está definida; indicar convención y número de casos en vez de esconder la falta de una clase.

**Ejemplo 4.** En 1000 eventos hay 20 positivos. Un detector que siempre dice negativo obtiene 98 % de exactitud, sensibilidad 0 y especificidad 1; su balanced accuracy es 0.5. Otro obtiene TP=16, FN=4, FP=49, TN=931: exactitud 94.7 %, sensibilidad 80 %, especificidad 95 %, precisión 16/65=24.62 %, F1=32/85=0.3765 y balanced accuracy 87.5 %. La exactitud ordinaria elige el detector inútil para encontrar positivos. Ninguna de estas métricas por sí sola define el objetivo físico.

En multiclase se calcula cada clase frente al resto; macro promedia clases por igual, weighted pondera por soporte, micro agrega los conteos. En una clasificación de una etiqueta por observación, micro-F1 coincide con accuracy: el total de FP y FN es el número de errores, y TP el número de aciertos. Una clase minoritaria puede desaparecer bajo weighted-F1. Reporta la matriz, soporte y macro-recall para visualizar qué estados se confunden. Bhatia §9.12 presenta los conteos y F-measure; ampliamos aquí su aplicación a clases raras y costos.

## 5. Decisión según costos y prevalencia

Supongamos probabilidades calibradas $p=P(Y=1\mid x)$ y costos $C_{FP}, C_{FN}>0$, aciertos con costo cero. Predecir 1 tiene riesgo condicional $C_{FP}(1-p)$; predecir 0, $C_{FN}p$. Elegimos 1 cuando

$$p\geq\tau=\frac{C_{FP}}{C_{FP}+C_{FN}}.$$

No hay motivo general para usar 0.5. Una prevalencia $\pi$ y tasas $t=TPR, f=FPR$ producen el costo medio $C_{FN}\pi(1-t)+C_{FP}(1-\pi)f$. La recta de isocosto en ROC tiene pendiente $C_{FP}(1-\pi)/(C_{FN}\pi)$. Así un mismo clasificador puede operar en puntos distintos según el contexto. El umbral se selecciona en datos de desarrollo, nunca maximizando el resultado de prueba. Si las probabilidades no están calibradas, el umbral analítico puede fallar; se puede seleccionar empíricamente mediante validación y comprobar posteriormente el costo.

**Ejemplo 5.** En un detector de fallas, perder una falla cuesta 20 unidades y una falsa alarma 1: $\tau=1/21=0.04762$. Con posterior 0.10 el costo esperado de avisar es 0.90 y el de no avisar es 2. Se debe avisar, aunque la clase positiva sea menos probable. La decisión es una minimización de riesgo, no una afirmación de certeza. El laboratorio A con prevalencia 5 % y 15 000 eventos reservados obtiene costo 0.6965 con umbral 0.5 y 0.3137 con umbral de Bayes. Disminuyen FN de 518 a 118, a costa de aumentar FP de 88 a 2346. El costo de las alarmas debe incluir tiempo de inspección y consecuencias reales, no elegirse después de ver la métrica.

![Matriz de confusión y costo en validación](figuras/01-costos.png)

## 6. ROC, AUC y Precision–Recall

Variar el umbral de un score $s(x)$ produce pares $(FPR,TPR)$. La curva ROC cuantifica discriminación; no requiere que $s$ sea probabilidad. AUC es el área bajo la curva y tiene interpretación de ranking:

$$\mathrm{AUC}=P(s(X^+)>s(X^-))+\tfrac12 P(s(X^+)=s(X^-)).$$

Para justificarlo en el caso continuo, condicionar en la puntuación negativa $s^-$; integrar $P(s^+>s^-\mid s^-)$ contra la distribución negativa equivale a integrar TPR cuando el umbral recorre esa distribución. La regla de medio crédito corresponde a empates y a la interpolación trapezoidal de la ROC empírica. En muestras, contar los pares de positivos y negativos ordenados da la misma estimación; los pares no son independientes porque reutilizan observaciones. Una AUC de 0.5 indica rendimiento medio de ranking equivalente al azar, no necesariamente ausencia de cualquier patrón.

**Ejemplo 6.** Scores positivos 0.8, 0.4; negativos 0.4, 0.1. Hay tres victorias estrictas y un empate; AUC=(3+0.5)/4=0.875. Una transformación estrictamente creciente conserva los órdenes y los empates y, por tanto, conserva AUC, aunque el umbral numérico o calibración cambien.

Precision–Recall representa PPV en función de TPR. Por Bayes:

$$\mathrm{PPV}=\frac{\pi\,TPR}{\pi\,TPR+(1-\pi)FPR}.$$

**Ejemplo 7.** Con TPR=0.8, FPR=0.05 y prevalencia 0.5, PPV=0.9412; con prevalencia 0.01, PPV=0.1391. En ambos casos las coordenadas ROC son iguales. El nivel de referencia PR de un ranking aleatorio sin estructura es la prevalencia. La precisión puede caer drásticamente en eventos raros aunque AUC permanezca alta. Average precision (AP) es $\sum_j (R_j-R_{j-1})P_j$ al recorrer los umbrales en orden de recall creciente, una suma escalonada que no es necesariamente el área trapezoidal PR. Reportar qué definición se utiliza.

![Curvas ROC y PR con distintas prevalencias](figuras/02-roc-pr.png)

En B, para prevalencias 0.5 y 0.05 la AUC observada fue 0.9216 y 0.9236, mientras AP cayó de 0.9207 a 0.5481. Las diferencias pequeñas de AUC son atribuibles a muestras finitas con las mismas distribuciones condicionales. Para una señal física rara, compara a prevalencia comparable y reporta la región operativa de FPR, no solo el área total.

## 7. Calibración y pérdidas probabilísticas

Calibración binaria significa $E[Y\mid p]=p$. Entre las predicciones cercanas a 0.7, aproximadamente 70 % deberían ser positivas. No implica necesariamente discriminación: asignar a todos la prevalencia puede ser calibrado y no discriminar. Un diagrama de fiabilidad agrupa probabilidades, compara medias de predicción y proporciones de positivos; indicar tamaño de grupos y estrategia de agrupación. El ECE empírico depende de los bins, de la muestra y de la convención; no es una prueba completa de calibración.

La puntuación Brier es $n^{-1}\sum(p_i-y_i)^2$. Si la probabilidad verdadera condicional es $q$, su pérdida esperada es

$$E[(p-Y)^2\mid x]=(p-q)^2+q(1-q).$$

Se deduce expandiendo $p^2-2pE[Y]+E[Y^2]$ y completando el cuadrado. La mínima pérdida se obtiene en $p=q$: es una regla propia estricta. La pérdida logarítmica también es propia, porque $-q\ln p-(1-q)\ln(1-p)=H(q)+D_{KL}(q\Vert p)$. Por la no negatividad de KL se minimiza en la verdadera probabilidad. Log-loss penaliza con fuerza los errores muy confiados; las implementaciones suelen recortar valores extremos para evitar infinito y deben declarar esa convención. Una probabilidad 0 o 1 equivocada tiene pérdida logarítmica teórica infinita.

**Ejemplo 8.** Con $q=0.8$, Brier esperado para $p=0.8$ es 0.16; para $p=0.99$, 0.1961. Log-loss esperado es 0.5004 frente a 0.9291. Ambos clasifican positivo con umbral 0.5. Una calibración sigmoidal ajusta pendiente e intercepto del score usando datos independientes; la isotónica ajusta una función monótona flexible y puede sobreajustar con pocos ejemplos. El conjunto de calibración no debe ser el test; si calibramos dentro de CV, el calibrador también se entrena exclusivamente dentro de los folds permitidos.

![Calibración de posterior y sobreconfianza](figuras/03-calibracion.png)

En B, transformar el posterior correcto mediante $\sigma(3\operatorname{logit}(p))$ conserva exactamente AUC=0.92210 pero aumenta Brier de 0.09129 a 0.10462 y log-loss de 0.29636 a 0.48746. Una salida que parece segura no es mejor por ser extrema.

## 8. Diseño de una prueba independiente

La división debe representar la unidad sobre la que queremos generalizar. Un ensayo con plantas tiene tratamientos asignados por planta, no por ventana. Si cada planta produce múltiples registros, reservar ventanas de la misma planta evalúa nuevas ventanas de unidades conocidas; reservar plantas evalúa nuevas unidades. Si se desea generalizar a otros laboratorios, el conjunto externo debe incluir laboratorios no usados. Para series temporales, entrenar en el pasado y probar en el futuro; evitar solapamiento de ventanas entre bloques y considerar un espacio de exclusión temporal si hay autocorrelación. Una división estratificada conserva aproximadamente las proporciones de clase; no garantiza independencia. Para unidades con etiqueta constante se puede estratificar primero unidades y luego expandir sus índices a ventanas (laboratorio E). Para unidades mixtas, diseñar folds con soporte suficiente para todas las métricas y nunca romper el grupo.

**Ejemplo 9.** Veinte plantas, diez por tratamiento, cada una con 50 ventanas. Si se reserva cada ventana con probabilidad 0.2, la probabilidad de que una planta no aparezca en entrenamiento es $0.2^{50}$, prácticamente cero. Es una evaluación de unidades conocidas, aunque se tengan 200 ventanas de prueba. Una división por planta reserva, por ejemplo, cuatro plantas completas, dos por clase. La muestra independiente para inferencia es entonces de cuatro unidades, no doscientas; esa evaluación sería muy imprecisa. Planifica más plantas, no solo más ventanas.

Separar también los roles: entrenamiento ajusta parámetros, validación selecciona estructura y umbral, test estima rendimiento de una decisión congelada. Un test repetidamente consultado se convierte en validación. Los datasets externos no son garantía de independencia si se comparten registros, sujetos o procedimientos de normalización calculados globalmente. Guardar hashes, identificadores de grupo, fechas y reglas de exclusión ayuda a auditar.

## 9. Validación cruzada y agregación

En K-fold se divide el conjunto en $K$ bloques. Para cada bloque $V_j$, entrenamos el procedimiento en $D\setminus V_j$ y evaluamos $L_i$ para sus observaciones. Para una pérdida aditiva, la estimación pooled es

$$\widehat R_{CV}=\frac1n\sum_{j=1}^K\sum_{i\in V_j} L(y_i,f_{-j}(x_i)).$$

Equivale al promedio de errores de fold ponderado por tamaño. Una media simple coincide si todos tienen el mismo tamaño. En balanced accuracy se puede combinar la matriz total y después calcular recalls, o promediar métricas por fold; son estimandos distintos cuando la composición cambia. Para AUC, agrupar scores fuera de fold mezcla modelos con escalas potencialmente distintas, de modo que conviene reportar AUC por fold con soporte suficiente y especificar la agregación. Las métricas no lineales no se intercambian con promedios. RMSE pooled es la raíz del MSE pooled, no promedio de RMSE. CV con K grande entrena con más datos pero aumenta costo y puede producir estimaciones correlacionadas; LOOCV no es universalmente superior. ESL §7.10 explica estas limitaciones.

**Ejemplo 10.** Dos folds de tamaños 20 y 80 con MSE 1 y 4 N². El MSE pooled es 3.4 N² y el RMSE 1.844 N. La media no ponderada de MSE sería 2.5; la media ponderada de RMSE es 1.8. Si el objetivo es rendimiento por unidad y los tamaños de ventana difieren, primero promedia por unidad en lugar de ponderar las plantas grandes por número de ventanas.

## 10. Fuga de información y pipelines

Una transformación que aprende de datos, aunque no use etiquetas, debe ajustarse solo con las observaciones del fold de entrenamiento. Esto incluye escalado, PCA, imputación, selección de características, parámetros de detección y sobremuestreo. Si se seleccionan variables correlacionadas con todas las etiquetas, el conjunto de validación ya influyó en las variables que se evaluarán. ESL §7.10.2 ilustra la gravedad del problema incluso cuando la señal es nula. Pipeline encadena transformadores y estimador de forma que cada clon ajusta las estadísticas dentro de su conjunto de entrenamiento. No arregla automáticamente errores anteriores al pipeline: un espectro calculado con ventanas solapadas entre conjuntos o una variable que codifica el tratamiento no se vuelve válido por envolverlo en Pipeline.

**Ejemplo 11.** 160 mediciones y 1500 variables de ruido independientes de etiquetas balanceadas. Se escogen 20 variables con mayor asociación y se calcula CV. En 20 experimentos del laboratorio D la media de balanced accuracy es 0.78375 si la selección usa todas las etiquetas, y 0.50406 si SelectKBest se ajusta dentro de cada fold. La primera cifra no es evidencia de señal. Las características seleccionadas se ven favorecidas por fluctuaciones que involucran las etiquetas de validación. Un control de permutación debe repetir toda la selección dentro de los folds y permutar en el nivel correcto de unidad experimental, no solo permutar predicciones finales.

![Fuga y optimismo al seleccionar el mejor modelo](figuras/05-fuga.png)

## 11. Optimismo al seleccionar hiperparámetros

Sea $\hat S_j=S_j+\epsilon_j$ una estimación de desempeño con $E\epsilon_j=0$. Si elegimos el máximo entre $M$ configuraciones, $E[\max_j\hat S_j]\geq\max_j E[\hat S_j]$, pues el máximo es siempre al menos cada valor individual. Si todos tienen igual desempeño y errores independientes no degenerados, la desigualdad es estricta para $M>1$. Esto no implica que toda búsqueda mejore el modelo; el máximo combina mérito y fluctuación favorable. La dependencia entre configuraciones modifica la magnitud del sesgo, no elimina la necesidad de una evaluación externa.

**Ejemplo 12.** Cincuenta configuraciones con rendimiento verdadero 0.7 y ruido gaussiano de desviación 0.035. En 10 000 repeticiones didácticas la mejor validación tiene media 0.77872 y la prueba independiente de la configuración ganadora 0.69965. Aun si la validación individual era insesgada, seleccionar el máximo destruye esa propiedad. Si se reportan 50 contrastes al 5 % sin corrección, bajo independencia y nulidad conjunta la probabilidad de algún falso rechazo es $1-0.95^{50}=0.9231$ (clase 18). Selección y contraste son problemas relacionados, pero no idénticos.

## 12. Validación cruzada anidada

En el bucle externo se reserva un bloque de unidades que no participa en ninguna decisión. En el conjunto restante, el bucle interno compara candidatos, incluyendo preprocesamiento, modelo, regularización y, si corresponde, calibración y umbral. Se reentrena la configuración ganadora en todo el entrenamiento externo y se predice el bloque externo una única vez. Repetir para todos los bloques. Así evaluamos la estrategia de selección, no el rendimiento optimista del candidato ganador interno. Los ganadores pueden variar. Si después de mirar el resultado externo cambiamos el espacio de búsqueda y reportamos el mejor resultado de múltiples experimentos, ese bucle externo también se vuelve desarrollo; se requeriría una evaluación verdaderamente nueva.

**Ejemplo 13.** Seis folds externos sobre 48 plantas sintéticas (8 plantas externas por fold), cuatro folds internos sobre las 40 restantes. Ocho candidatos: logística, SVM, KNN y Random Forest, dos configuraciones por familia. Con refit, cada fold externo requiere 8×4+1=33 entrenamientos principales; en total 198, sin contar el ajuste final para despliegue. Se verifica que ninguna planta esté en dos conjuntos de un mismo split y que ambas clases estén presentes. Los resultados externos son 0.7031, 0.7188, 0.6250, 0.5625, 0.7500 y 0.6719; pooled 0.671875. Media interna ganadora: 0.68802. Logística ganó cinco veces, KNN una. No se concluye que logística sea universalmente superior ni que los seis números sean réplicas independientes. La búsqueda anidada estima el procedimiento con 40 unidades de entrenamiento, no el rendimiento exacto de un ajuste con 48.

![Validación interna y externa por unidades](figuras/06-anidada.png)

## 13. Búsqueda, presupuestos y reglas de selección

Grid search evalúa todas las combinaciones predefinidas y puede ser costoso. Para hiperparámetros positivos que afectan escalas (C, gamma, lambda) usar rangos aproximadamente logarítmicos suele ser más razonable que incrementos lineales. Random search cubre muchos valores distintos de cada coordenada con un presupuesto fijo; no promete el óptimo global. Optimización bayesiana construye un modelo del objetivo y decide dónde evaluar después; el objetivo de validación es ruidoso, y una búsqueda adaptativa sigue necesitando test externo. La regularización L1/L2 de la clase 22 cambia la función entrenada: ajustar lambda y después medir sobre el mismo conjunto de selección es optimista. Una estrategia de presupuesto comparable debe declarar número de ajustes, semillas y coste de entrenamiento/inferencia; modelos con requisitos de latencia o energía incompatibles con el instrumento pueden quedar fuera aun con buena métrica. Definir una regla de desempate, por ejemplo preferir modelo más simple si las diferencias son físicamente irrelevantes. La regla de un error estándar es heurística, no contraste de igualdad. Si un candidato presenta warnings de convergencia, comprobar tolerancias y factibilidad en vez de elegir solo su score.

## 14. Intervalos de incertidumbre del rendimiento

Para un clasificador fijo y $m$ decisiones Bernoulli i.i.d., $\hat a=\sum I_i/m$, $\operatorname{Var}(\hat a)=a(1-a)/m$. Un intervalo Wilson al nivel $1-\alpha$ se obtiene invirtiendo el contraste score $|\hat a-a|\leq z\sqrt{a(1-a)/m}$: al elevar al cuadrado y resolver la desigualdad cuadrática,

$$\frac{\hat a+z^2/(2m)\ \pm\ z\sqrt{\hat a(1-\hat a)/m+z^2/(4m^2)}}{1+z^2/m}.$$

**Ejemplo 14.** 36 aciertos en 40 unidades independientes, $\hat a=0.9$, intervalo Wilson 95 % aproximadamente [0.769,0.960]. No significa que el parámetro tenga probabilidad posterior 95 % de estar en el intervalo. Si son 40 ventanas de una misma planta, el intervalo binomial carece de justificación. Para una métrica compleja, remuestrear unidades independientes con reemplazo y recalcular el estadístico; mantener todas las ventanas y predicciones pareadas juntas. El bootstrap percentil es aproximado y puede fallar con pocas unidades, distribuciones discretas o clases escasas. Si el diseño fija números por tratamiento, considerar bootstrap estratificado por tratamiento. En F, las unidades tienen iguales tamaños y el estadístico es diferencia media de acierto; se remuestrean unidades intercambiables para la mezcla objetivo, con distribuciones de dificultad idénticas por clase. Este remuestreo estima incertidumbre de prueba de dos detectores fijos, no variabilidad de reentrenar algoritmos. ESL §7.11 trata bootstrap en evaluación y sus limitaciones.

![Incertidumbre por remuestreo de ventanas y unidades](figuras/07-incertidumbre.png)

## 15. Comparaciones pareadas y significación

Cuando ambos modelos predicen las mismas observaciones, las diferencias de pérdida $d_i=L_A-L_B$ conservan el emparejamiento. Una comparación independiente perdería la covarianza entre modelos. Para decisiones binarias, McNemar se basa en discordantes: $n_{01}$ casos donde A falla y B acierta y $n_{10}$ donde A acierta y B falla. Bajo igualdad de probabilidades discordantes e independencia de unidades, condicional a $n_{01}+n_{10}=m_d$, $n_{01}\sim\operatorname{Binomial}(m_d,1/2)$. El p-valor bilateral exacto se calcula con una prueba binomial. No usarlo directamente en ventanas correlacionadas ni en folds con conjuntos de entrenamiento solapados. Comparar procedimientos reentrenados requiere un diseño que recoja la variabilidad del entrenamiento; un t-test ingenuo sobre K scores de CV trata erróneamente los folds como independientes. No se presentan aquí correcciones de varianza de CV como garantías exactas.

**Ejemplo 15.** Dos clasificadores fijos obtienen 12 discordancias a favor de B y 4 a favor de A entre 100 unidades. Diferencia de accuracy=(12−4)/100=0.08. El p-valor exacto bilateral es $2\sum_{k=0}^4 {16\choose k}/2^{16}=0.07681$. No se rechaza al 5 %, pero tampoco se demuestra equivalencia. Para afirmar equivalencia se debe definir previamente un margen de relevancia y utilizar un procedimiento apropiado (clase 18). Un aumento estadísticamente significativo puede carecer de valor práctico, por ejemplo disminuir un error de 0.001 N cuando la resolución del instrumento es 0.1 N.

![Discordancias por unidad experimental](figuras/08-comparacion.png)

En F los detectores simulados alcanzan 78.625 % y 84 % de aciertos por ventana. La diferencia es 5.375 puntos. El bootstrap por ventanas da [3.75,7.125] puntos, por unidades [3.125,8.125] puntos. La segunda inferencia conserva dependencia. En cambio, al aplicar una regla de mayoría por unidad (empate a clase 0), solo hay una discordancia a favor de B, ninguna de A y McNemar exacto da p=1. No es contradicción: se comparan distintos estimandos, acierto medio de ventanas y acierto por decisión agregada de planta. Con pocas discordancias la potencia es baja.

## 16. Cambios de distribución y límites físicos

El riesgo depende de la población. En covariate shift cambia $p(x)$ pero permanece $p(y\mid x)$; en label shift cambia $p(y)$ con $p(x\mid y)$ fijo; en concept shift cambia la relación condicional. Las categorías son modelos ideales, no diagnósticos automáticos. La corrección de prevalencia de la clase 23 es apropiada solo bajo label shift. El cociente de densidades puede reponderar una evaluación bajo covariate shift si hay soporte común y pesos estimables; pesos enormes producen alta varianza. Si el instrumento no detecta una frecuencia, no podemos certificar su comportamiento allí mediante reponderación. Evalúa por rangos de temperatura, intensidad, sensores y días, junto con el número de unidades por estrato. Evita escoger retrospectivamente el subgrupo con mejor rendimiento y presentarlo como confirmación.

**Ejemplo 16.** Un detector calibrado con 50 % de eventos positivos entrega $p=0.8$; sus odds son 4. Con prevalencia de despliegue 0.1 y condicionales de clase idénticas, nuevas odds=$4\times(0.1/0.9)/(0.5/0.5)=4/9$, posterior=4/13≈0.30769. Sin cambio condicional la ROC teórica no se altera, pero la decisión de umbral y la calibración sí. Si cambió el sensor, esa corrección puede no ser válida.

## 17. Protocolo científico de evaluación

Para un experimento acústico de déficit hídrico: formular pregunta predictiva (estado de una planta nueva, no de una ventana ya conocida); definir unidad, criterios de referencia y cegamiento; registrar condiciones ambientales; separar plantas antes de ajustar transformaciones; especificar métrica primaria como balanced accuracy por unidad o costo de omitir un estado, acompañada de métricas probabilísticas cuando corresponda. Guardar una prueba externa si el número de unidades lo permite. Los hiperparámetros se eligen internamente, con un presupuesto fijo. Fijar regla de agregación de ventanas antes de examinar test, incluyendo manejo de silencio y eventos rechazados. Reportar matriz de confusión y resultados por unidades, intervalos y limitaciones. Evaluar cuatro familias sobre mismas particiones. Documentar versión de código, semilla, origen de datos y transformaciones. No confundir clasificación con causalidad: una correlación con tratamiento podría reflejar hora de medición, especie o lote. Si se pretende generalizar a nuevos días o equipos, el split debe reflejarlo. En trabajo real se necesita validación experimental, no los resultados sintéticos de esta clase.

## 18. Laboratorios y proyecto integrador

A: costos y matriz de confusión; B: ROC, PR, calibración; C: extrapolación y residuos; D: fuga y selección; E: cuatro familias con validación anidada; F: comparación pareada por unidades. Ejecuta [laboratorio](laboratorio.ipynb) y reproduce las ocho figuras; cambia una semilla y explica qué es invariante matemático y qué fluctúa. Después resuelve [ejercicios](ejercicios.ipynb) y consulta [soluciones](soluciones.ipynb) únicamente al terminar.

Proyecto de cierre: modifica la simulación E introduciendo un efecto de lote. Genera al menos ocho lotes independientes con ambas clases, compara logística, SVM, KNN y bosque. Evalúa por lote si el objetivo es generalizar a lotes nuevos. Compara con un baseline de prevalencia. Define antes la métrica y las ocho configuraciones, usa validación anidada, informa ganadores, métricas externas, matriz de confusión agregada, coste y límites. Añade una prueba de permutación a nivel de planta dentro de lote (solo si el diseño permite intercambiar etiquetas). No optimices usando esa prueba. Entrega código reproducible y un informe de dos páginas. Rúbrica adicional: diseño 5, implementación sin fuga 5, métricas y comparación 5, interpretación física y reproducibilidad 5. No reemplaza la evaluación formal.

## 19. Formulario y errores frecuentes

| Concepto | Expresión o regla |
|---|---|
| Riesgo | $E[L(Y,f_D(X))\mid D]$ |
| Optimismo lineal fijo | $2\sigma^2\operatorname{tr}(H)/n$ |
| RMSE | $\sqrt{\sum e_i^2/n}$ |
| Balanced accuracy | $(TPR+TNR)/2$ |
| F1 binario | $2TP/(2TP+FP+FN)$ |
| Umbral Bayes | $C_{FP}/(C_{FP}+C_{FN})$ |
| AUC | Probabilidad de orden correcto + medio crédito por empate |
| Brier | $\sum(p_i-y_i)^2/n$ |
| CV anidada | Selección interna; evaluación externa |
| Bootstrap agrupado | Remuestrear unidades, no ventanas |

Errores a evitar: usar accuracy sin considerar clases raras; llamar probabilidad a cualquier score; calibrar sobre test; elegir variables globalmente antes de CV; promediar RMSE como si fuera MSE; reportar el máximo de validación como resultado externo; usar desviación estándar de folds dividida por raíz de K como IC exacto; comparar modelos en distintos tests; confundir no significación con equivalencia; extrapolar métricas fuera de la población estudiada. En todas las métricas declarar denominadores, unidades y convención de agregación. Los intervalos deben corresponder al estimando y al diseño muestral.

## 20. Cierre del Módulo II

Hemos estudiado regresión, clasificación, SVM, kernels, árboles, ensambles, agrupamiento y PCA. La evaluación es el elemento común que convierte un algoritmo en una herramienta científica verificable. Antes de pasar a redes neuronales debes poder justificar qué se mide, sobre qué unidades y con qué incertidumbre. Un modelo complejo no corrige un protocolo inválido. Resuelve la [evaluación](evaluacion.md) y registra tu progreso cuando la hayas realizado. Consulta [referencias](referencias.md) para lecturas. La Clase 36 iniciará el Módulo III con perceptrón y redes neuronales multicapa; se reutilizarán los procedimientos de evaluación de esta clase.
