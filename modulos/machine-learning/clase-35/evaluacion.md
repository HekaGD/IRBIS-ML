# Evaluación — Clase 35

**Tiempo sugerido: 90 minutos. Total: 20 puntos.** Sin consultar la clave ni el notebook de soluciones. Calculadora y papel permitidos. Indica supuestos, unidades y pasos. Los casos son sintéticos. Registra la nota solo cuando hayas resuelto la evaluación.

## Parte A — Riesgo y regresión (4 puntos)

1. (2 puntos) Un ajuste OLS con diseño fijo tiene n=60, p=6, ruido independiente de desviación 0.4 N. Deduce la diferencia esperada entre MSE de entrenamiento y MSE en una réplica independiente de respuestas. Explica por qué no predice necesariamente error fuera del intervalo de diseño.
2. (2 puntos) En prueba las fuerzas reales son (2,4,6,8) N y las predicciones (3,3,7,6) N. Calcula MAE, RMSE y R². Indica qué métrica penaliza más errores grandes.

## Parte B — Clasificación y calibración (6 puntos)

3. (3 puntos) En 1000 eventos, TP=30, FN=10, FP=96, TN=864. Calcula exactitud, sensibilidad, especificidad, precisión, F1 y balanced accuracy. Compara con predecir siempre negativo.
4. (2 puntos) El costo de falso negativo es 15 y el de falso positivo 1. Deriva el umbral de Bayes. Con TPR=.75, FPR=.1 y prevalencia .04, calcula el costo esperado por observación.
5. (1 punto) Explica por qué una transformación monótona estricta de scores conserva AUC, pero no necesariamente Brier. Escribe la descomposición del Brier condicional.

## Parte C — Diseño experimental (6 puntos)

6. (3 puntos) 48 plantas, 24 por clase, 10 ventanas cada una. Se desea generalizar a plantas nuevas. Diseña seis folds externos y cuatro internos. Explica dónde ajustar PCA, escalado, modelo y umbral. Cuántas plantas hay en el test externo y en validación interna por fold. ¿Se pueden utilizar las ventanas externas para decidir el número de componentes?
7. (3 puntos) Se comparan 30 modelos sobre validación y se publica la mayor exactitud, sin test externo. Además, las variables se seleccionaron usando todas las etiquetas antes de CV. Identifica los dos sesgos, propone correcciones y explica qué riesgo estima el resultado de CV anidada.

## Parte D — Comparación e interpretación (4 puntos)

8. (2 puntos) Dos detectores fijos se comparan en 50 plantas independientes. B acierta cuando A falla en 9 plantas; A acierta cuando B falla en 1. Calcula diferencia de exactitud y p-valor bilateral exacto de McNemar. ¿Demuestra relevancia física?
9. (2 puntos) Un modelo tiene RMSE bajo en el intervalo de entrenamiento, pero mucho mayor fuera. Otro tiene AUC alta y baja precisión positiva al desplegarse en una población de baja prevalencia. Explica ambos resultados y propone una evaluación externa para cada caso.

---

## Clave y rúbrica — consultar después

1. $E\|y-Hy\|^2=\|(I-H)f\|^2+\sigma^2(n-p)$ y réplica $=\|(I-H)f\|^2+\sigma^2(n+p)$. Diferencia $2\sigma^2p/n=0.032$ N². Un punto por deducción, 0.5 por valor, 0.5 por distinguir mismo diseño y extrapolación.
2. Residuos (-1,1,-1,2); MAE=1.25 N; RMSE=$\sqrt{7/4}=1.3229$ N; TSS=20 y $R^2=1-7/20=0.65$. 0.5 cada cálculo, 0.5 por RMSE como mayor penalización relativa de extremos.
3. Exactitud=.894, sensibilidad=.75, especificidad=.90, PPV=30/126=.2381, F1=60/166=.36145, BA=.825. Siempre negativo da exactitud .96 pero BA=.5 y sensibilidad 0. 0.4 por cada una de seis métricas, 0.6 por comparación.
4. $1/(15+1)=.0625$, comparación de costos condicionales. Costo $15(.04)(.25)+(.96)(.1)=.246$. Un punto cada parte.
5. Conserva orden y empates; Brier esperado $(p-q)^2+q(1-q)$ se minimiza en q. 0.5 cada parte.
6. 8 plantas externas (4 por clase), 40 de desarrollo; 10 plantas de validación interna (5 por clase). Entrenar transformaciones y modelo solo en entrenamiento interno; seleccionar hiperparámetros/umbral dentro del desarrollo, refit en entrenamiento externo y evaluar una vez el test externo. No usar las externas para seleccionar componentes. 1 punto por números, 1 por flujo correcto, 1 por independencia.
7. Fuga de selección: repetir selección dentro de cada fold. Optimismo de máximo: bucle externo independiente. Riesgo del procedimiento de selección entrenado con tamaño del entrenamiento externo, no del ganador fijo ni garantía de despliegue. Un punto por cada elemento.
8. Diferencia $(9-1)/50=.16$. p bilateral $2(1+10)/2^{10}=.021484375$. Relevancia requiere margen físico y costos predefinidos; significación no basta. 0.5 por diferencia, 1 por p, 0.5 por interpretación.
9. El riesgo de interpolación no asegura extrapolación; reservar rango físico y condiciones nuevas. La precisión depende de prevalencia mediante Bayes; evaluar PR y costos con prevalencia objetivo, calibración y unidades independientes. Un punto cada caso.

## Proyecto adicional (no incluido en los 20 puntos)

Seguir el proyecto del apartado 18 de la teoría. Rúbrica independiente: diseño, implementación sin fuga, métricas y comparación, interpretación y reproducibilidad (5 puntos cada uno). La nota del curso no se modifica automáticamente.
