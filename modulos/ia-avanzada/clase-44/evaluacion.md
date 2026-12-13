# Clase 44 — Evaluación y proyecto

**Evaluación individual (20 puntos, 90 minutos).** Justifica cada resultado y explicita las unidades de las pérdidas. No consultar las soluciones hasta terminar. Se permite calculadora; no se necesita PyTorch.

## Parte A. Reconstrucción y geometría (4 puntos)

1. Una matriz centrada de 50 observaciones y cinco características tiene valores singulares 10, 6, 3, 2, 1. Deriva el error óptimo de un AE lineal de rango dos y calcula SSE y MSE por entrada (2 puntos).
2. Explica con una matriz invertible no ortogonal por qué la reconstrucción no identifica coordenadas físicas únicas. Distingue compresión nominal y tamaño total del modelo (2 puntos).

## Parte B. Inferencia probabilística (6 puntos)

3. Para $z\sim N(0,1)$, $x\mid z\sim N(2z,1)$ y $x=3$, deriva marginal, media y varianza posterior (2 puntos).
4. Deduce la identidad entre evidencia, ELBO y KL posterior. Calcula ELBO con $q=N(0,1)$ en el caso anterior y la brecha (2 puntos).
5. Para $q=N(1,0.25)$ y prior normal estándar, calcula KL y sus derivadas respecto a media y logvarianza (2 puntos).

## Parte C. Optimización y generación (6 puntos)

6. Con media 0.4, logvarianza 0 y ruido fijo -0.5, calcula $z$ y gradientes de $J=(z-1)^2/2+KL$ respecto a media y logvarianza (2 puntos).
7. Una señal tiene 32 componentes, MSE 0.02, escala de likelihood 0.2 y KL 1.5. Calcula negativa de ELBO sin constante. Explica qué cambia si se utiliza MSE directamente (2 puntos).
8. Para distribuciones discretas real (0.5, 0.5) y generada (1, 0), calcula discriminador óptimo. Explica el colapso de modos y por qué el mínimo teórico de GAN no demuestra convergencia del entrenamiento (2 puntos).

## Parte D. Diseño experimental (4 puntos)

9. Propón un protocolo de validación de eliminación de ruido en mediciones por corridas de un oscilador; indica cómo medir conservación de eventos raros, cuándo ajustar preprocesamiento y cómo comparar con una referencia física (2 puntos).
10. Diseña una prueba independiente de generación del VAE que mida plausibilidad y cobertura de fases. Distingue media de likelihood, muestra completa y reconstrucción, y explica por qué los datos sintéticos no cuentan como mediciones reales (2 puntos).

## Clave y criterios de corrección

1. SSE=14, MSE=14/250=0.056. 1 punto por argumento de rango/SVD, 1 por valores y unidades.
2. 1 por transformación inversa del decoder; 1 por distinguir representación, parámetros y bits.
3. Marginal N(0,5); posterior N(1.2,0.2). 1 por marginal, 1 por posterior y derivación.
4. Evidencia = -0.5(log(10π)+9/5) ≈ -2.623657. ELBO = -0.5(log(2π)+13) ≈ -7.418939. Brecha ≈ 4.795282. 1 por identidad y sentido de desigualdad, 1 por cálculo.
5. KL≈0.818147; derivadas 1 y -0.375. 1 por KL y 1 por gradientes.
6. z=-0.1; gradiente media=-0.7; gradiente logvarianza=0.275. 1 por muestra, 1 por gradientes incluyendo KL.
7. SSE=0.64; término cuadrático=8; total 9.5. 1 por cálculo, 1 por escala.
8. D*=(1/3,1); 1 por óptimo, 1 por diferencia entre cobertura y dinámica de optimización.
9. 1 por separación por corrida y ajuste solo en entrenamiento; 1 por referencia física y métricas sensibles al evento.
10. 1 por métricas de plausibilidad y cobertura con muestras del prior; 1 por distinguir los tres procedimientos y no contar muestras sintéticas como evidencia independiente.

Meta orientativa: 14/20, sin registrar aprobación automáticamente.

## Proyecto integrador adicional (20 puntos)

Diseña un AE/DAE/VAE para señales sintéticas con parámetros físicos conocidos; conserva una prueba independiente. Si no dispones de PyTorch, implementa un AE lineal y un modelo latente lineal gaussiano como alternativa, aclarando sus limitaciones. Entrega notebook reproducible y discusión de resultados.

| Criterio | Puntos |
|---|---:|
| Modelo físico, unidades, hipótesis y corrupción | 4 |
| Implementación y comprobaciones numéricas | 4 |
| Separación por unidades y comparación con referencias | 4 |
| Evaluación de reconstrucción y generación; cobertura | 4 |
| Reproducibilidad, tres semillas y limitaciones | 4 |
| Total | 20 |
