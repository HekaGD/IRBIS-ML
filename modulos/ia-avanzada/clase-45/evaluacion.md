# Clase 45 — Evaluación y proyecto

**Evaluación individual: 20 puntos, 90 minutos.** Cada pregunta vale dos puntos. Justifica los pasos y las hipótesis; no se necesita PyTorch.

1. Para tres betas .2, .1, .25, deriva la marginal del proceso directo, calcula media y varianza si x0=4.
2. Con acumulado .2, calcula SNR nominal y KL terminal al prior para x0=2. ¿Por qué un acumulado pequeño no asegura normalidad exacta?
3. Para betas .2 y .25, x0=3, x2=1, deriva la precisión posterior y calcula media y varianza.
4. Descompón la negativa de ELBO en desajuste terminal, KL de transición y reconstrucción. Explica por qué la pérdida simple de ruido no es exactamente esa cota.
5. Para beta=.1, alpha=.9, acumulado=.4, x_t=1 y ruido predicho=.5, calcula media inversa. Con desviación .2 e innovación -1, calcula la muestra anterior.
6. Deduce el predictor óptimo de ruido a partir del score marginal y explica por qué la pérdida irreducible puede ser positiva.
7. Para q_t=N(0,2), x_t=1.2 y acumulado .25, calcula score, ruido óptimo y estimación limpia condicional.
8. Deriva la varianza estacionaria de OU con gamma=2 y D=.6. Para dt=.2, compara la varianza de equilibrio de Euler–Maruyama.
9. Un generador produce cuatro modos con pesos .5,.2,.2,.1; la población real tiene pesos iguales. Calcula TV y diseña dos métricas para evaluar dispersión y eventos fuera de modos.
10. Diseña una evaluación de un modelo de difusión para señales acústicas de plantas. Distingue tiempo físico, índice de difusión, reconstrucción y generación. Indica cómo separar unidades y evitar pseudorreplicación.

## Clave y criterios

1. A=.8·.9·.75=.54; media 4√.54≈2.9394, varianza .46. 1 por inducción, 1 por cálculos.
2. SNR=.25; KL=.5(.2·4-.2-ln .8)≈.41157. 1 por valores, 1 por explicar marginal de mezcla a tiempo finito.
3. Precisión .75/.25+1/.2=8; v=.125; m=(√.75/.25+3√.8/.2)/8≈2.1101. 1 por precisión, 1 por media y varianza.
4. 1 por tres términos correctos, 1 por ponderación dependiente de tiempo y tratamiento de t=1.
5. Media=(1-.1·.5/√.6)/√.9≈.9861; muestra ≈.7861. 1 por cada cálculo.
6. 1 por derivar gradiente de marginal bajo la integral, 1 por la esperanza condicional y varianza irreducible.
7. Score=-.6; ruido óptimo=.6√.75≈.51962; media=(1.2-.45)/.5=1.5. 1 por score, 1 por las dos estimaciones.
8. Varianza .3; Euler a=.6, innovación .24, varianza estacionaria .375. 1 por solución continua, 1 por discreta.
9. TV=.25; 1 por cálculo, 1 por métricas (varianza intramodo, distancia a centro, colas, espectro físico, etc.).
10. 1 por distinguir tiempos y tareas, 1 por separar plantas/corridas, ajustar solo en entrenamiento y no considerar sintéticas como réplicas reales.

Meta orientativa 14/20; no implica aprobación registrada.

## Proyecto integrador adicional (20 puntos)

Entrena una difusión pequeña o usa un score exacto de mezcla para comparar dos agendas de ruido. Usa un conjunto independiente, tres semillas y una referencia física. Evalúa muestras nuevas, no solo reconstrucción. Documenta el presupuesto y las decisiones antes de abrir la prueba.

| Criterio | Puntos |
|---|---:|
| Generador físico, unidades y agenda | 4 |
| Implementación y comprobación de marginal y posterior | 4 |
| Comparación con referencia, separación de datos | 4 |
| Cobertura, dispersión y estadística física | 4 |
| Reproducibilidad, semillas, interpretación y limitaciones | 4 |
| Total | 20 |
