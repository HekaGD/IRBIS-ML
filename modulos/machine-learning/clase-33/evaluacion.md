# Evaluación — Clase 33

**Tiempo: 90 minutos. Puntaje: 20.** Resuelve las preguntas sin consultar la clave. Se valora el razonamiento, las dimensiones y la interpretación, no solo el resultado numérico.

1. (4 puntos) Para una mezcla con pesos 0.25 y 0.75, medias 0 y 4, varianzas 1 y 4: deduce esperanza y varianza total, distingue mezcla de suma de normales y explica el significado de cada término.
2. (4 puntos) Dos normales de media 0 y 2, varianza 1, pesos 0.4 y 0.6. Calcula responsabilidades para x=1 y x=0. Explica por qué la primera observación no tiene responsabilidades iguales. Usa logsumexp si programas.
3. (4 puntos) Deduce las actualizaciones de pesos, medias y covarianza de EM a partir de Q. Para x=(0,2) y responsabilidades de componente 1 (0.8,0.2), calcula sus tres parámetros. Explica qué sucede si la covarianza se vuelve singular.
4. (4 puntos) Demuestra monotonía mediante la identidad variacional y explica por qué no asegura un máximo global. Para n=100, d=2, K=2, covarianzas completas y log L=−180, calcula AIC y BIC; compara con K=3 y log L=−170.
5. (4 puntos) Diseña un procedimiento de análisis de señales de 20 plantas con ventanas repetidas. Distingue responsabilidad de densidad, selección de componentes de interpretación física y evaluación por ventanas de evaluación por unidades. Explica cómo ajustar escalador y GMM sin fuga de información.

## Clave y rúbrica (consultar después)

1. Media 3 (1 punto); varianza interna 3.25 y entre medias 3, total 6.25 (2); mezcla elige una componente, no suma variables (1).
2. En x=1 las densidades condicionales son iguales, por lo que posteriores son 0.4 y 0.6 (1.5); en x=0 el posterior de componente 1 es 0.4/(0.4+0.6 exp(−2))≈0.83125, el otro ≈0.16875 (1.5); explicación de prior (1).
3. Derivación por multiplicador para pesos y gradiente para media (1.5); derivación mediante precisión para covarianza (1); N=1, peso 0.5, media 0.4, varianza 0.64 (1); degeneración y diagnóstico (0.5).
4. Identidad de cota y KL, paso E ajusta, M eleva, verosimilitud no disminuye (2); no convexidad y singularidad (0.5); q=11 y 17, AIC=382 y 374, BIC≈410.657 y 418.288; AIC favorece K=3, BIC K=2 (1.5).
5. Reserva plantas completas y ajusta preprocesamiento solo en entrenamiento (1); selecciona K y estructura por validación/criterios en entrenamiento (1); diferencia posterior relativo y densidad (1); interpretación externa, ruido y dependencia (1).

## Proyecto complementario (formativo, rúbrica independiente /20)

Implementa el ejemplo 16 de la teoría. Entrega notebook reproducible y un informe breve. Puntaje: generador y unidades físicas (4), separación agrupada y ajuste sin fuga (4), selección documentada y diagnósticos de covarianza (4), figuras y métricas (4), interpretación de incertidumbre y limitaciones (4). No se presume aprobación de la clase.
