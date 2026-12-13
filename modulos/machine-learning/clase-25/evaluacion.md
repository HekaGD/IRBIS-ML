# Evaluación — Clase 25

Duración sugerida: 90 minutos. Puntaje: 20. Intenta resolver sin consultar la clave. Calculadora y Python permitidos en la parte computacional. No se presume aprobación por instalación.

## Problemas (20 puntos)

1. (4 puntos) Sea la consulta (0,0), A=(3,0) y B=(2,2). Calcula Manhattan y Euclídea. Indica el vecino según cada una y demuestra que las distancias cuadradas euclídeas no satisfacen la desigualdad triangular con un ejemplo unidimensional.
2. (4 puntos) Sea la covarianza de ruido Sigma con diagonal 1 y covarianza 0.8. Calcula las distancias de Mahalanobis cuadradas desde el origen a (1,1) y (1,-1). Explica qué modo es más ruidoso y por qué. Propón una solución si Sigma es singular.
3. (4 puntos) En una región hay 7 vecinos, 4 de clase positiva y 3 negativa. Deduce el posterior local a partir de las densidades de clase. Con costo de falso positivo 5 y falso negativo 2, determina la clase óptima. Explica por qué el voto no es una probabilidad calibrada garantizada.
4. (4 puntos) Para una distribución uniforme en un hipercubo, deduce el lado de una caja interior que cubre el 5 % del volumen en d=2 y d=100. Relaciona con k fijo y con la condición de consistencia. Indica qué hipótesis hacen falta para usar la intuición.
5. (4 puntos) Diseña una evaluación KNN de 30 plantas con 15 ventanas por planta y tratamiento fijo por planta. Describe particiones, escalado, ajuste de k y pesos, métrica ante desbalance y uso final de la prueba. Incluye una comprobación en Python de disyunción de grupos, con datos sintéticos.

## Clave y criterios

1. Manhattan A=3, B=4; Euclídea A=3, B=√8: gana B. En la recta, 0,1,2 dan distancia cuadrada 4 frente a 1+1=2. (2 puntos cálculos, 1 decisión, 1 contraejemplo.)
2. Autovalores 1.8 y 0.2. Distancias cuadradas 2/1.8 y 2/0.2: 1.1111 y 10. El modo común tiene más ruido, se penaliza menos. Contracción hacia identidad positiva; no invertir una matriz singular. (2 cálculos, 1 interpretación, 1 solución.)
3. Posterior 4/7 mediante cancelación de volumen y priors; umbral 5/7, por tanto clase negativa. Voto de muestra finita, sesgo por vecindad y dependencia pueden afectar calibración. (2 deducción, 1 decisión, 1 limitación.)
4. Lado 0.05^(1/d): aproximadamente 0.2236 y 0.9705. En alta dimensión se necesita un volumen amplio para cubrir suficientes vecinos. Para consistencia se requiere k creciente, k/n decreciente hacia cero, observaciones iid y dimensión euclídea finita; la caja interior uniforme es una ilustración, no la demostración general. (2 cálculos, 2 interpretación.)
5. Reservar plantas completas para prueba. CV agrupada dentro del resto, escalado ajustado en cada fold mediante Pipeline; elegir k, pesos y métrica usando validación. Balanced accuracy y sensibilidad, además de Brier si se estiman probabilidades. Comprobar `assert not set(g[tr]) & set(g[te])` para cada partición; medir prueba una sola vez. (1 partición, 1 pipeline, 1 métricas, 1 comprobación.)

## Proyecto adicional (rúbrica sobre 20, independiente del examen)

- Diseño físico y supuestos, 4.
- División reproducible por unidades y preprocesamiento sin fuga, 4.
- Comparación KNN y logística, búsqueda interna documentada, 4.
- Figuras, métricas y radios de vecindad, 4.
- Interpretación, límites y reproducibilidad, 4.

[Volver a teoría](teoria.md).
