# Clase 46 — Evaluación y proyecto

Tiempo orientativo: 90 minutos. Calificación sobre 20. Resolver sin consultar las claves. Justificar pasos, notación, supuestos y unidades. Se permite calculadora y NumPy para verificar, pero no sustituir deducciones.

| Pregunta | Puntaje |
|---|---:|
| 1. MDP y retorno | 4 |
| 2. Bellman y contracción | 4 |
| 3. TD, SARSA y Q-learning | 4 |
| 4. Gradiente de política | 4 |
| 5. Control y evaluación | 4 |

## Preguntas

1. Un oscilador observado únicamente por posición tiene estados físicos de posición y velocidad. Explica por qué la posición puede no ser Markov (1), formula estados, acciones y recompensa plausibles (2), calcula el retorno de recompensas -1, 2, 4 con gamma=.9 (1).
2. Dos estados alternan con recompensas de origen 2 y 0, gamma=.8. Deriva la ecuación matricial y calcula sus valores (2). Demuestra contracción del operador de optimalidad (1); calcula cota para residuo .002 (1).
3. Q=3, recompensa -1, gamma=.9, tasa .2, valores siguientes 2 y 5; la acción elegida vale 2. Calcula actualización SARSA (1), Q-learning (1), terminal (1) y explica diferencia entre off-policy y on-policy (1).
4. Bandido de dos acciones con medias .3,.9 y probabilidad sigmoide de la segunda. Deriva J y gradiente (2), evalúa en theta=0 (1), demuestra que un baseline independiente de la acción no cambia el gradiente esperado (1).
5. Para el modelo térmico de la teoría, T=20 y acción 2 sin ruido, calcula transición y recompensa (1). Explica por qué el retorno de entrenamiento no mide por sí solo generalización (1). Diseña comparación entre DQN y termostato con condiciones reservadas, métricas físicas y medidas de seguridad (2).

## Clave y rúbrica

1. Misma posición y distintas velocidades dan transiciones distintas. Estado (x,v), acción fuerza acotada, recompensa negativa de error de seguimiento y costo de acción. Retorno -1+1.8+3.24=4.04. Otorgar puntos por coherencia física, no por coincidir literalmente con esta formulación.
2. v0=2+.8v1, v1=.8v0; v0=2/.36=5.5556, v1=4.4444. Usar desigualdad de máximos y suma de filas de P para acotar por gamma norma infinito. Cota .002/.2=.01. Un punto por cada paso indicado.
3. SARSA=3+.2(-1+1.8-3)=2.56; Q=3+.2(-1+4.5-3)=3.1; terminal=2.2. SARSA usa siguiente acción muestreada; Q-learning usa máximo objetivo aunque conducta explore.
4. J=.3+.6p; gradiente .6p(1-p), en cero .15. E[b grad log pi]=b grad suma pi=0. Debe explicitar condición de independencia de la acción.
5. Transición sin redondear 21.3 °C (21.25 discretizada); r=-5.4. Entrenamiento incluye exploración y escenarios de ajuste; requiere política congelada, escenarios y semillas reservadas, error térmico y energía separados, límites externos y simulación. Un punto por cálculo, otro por diagnóstico, dos por diseño.

## Proyecto adicional (20 puntos, independiente de la evaluación)

Construye el controlador térmico descrito en la teoría. Cambia temperatura ambiente y peso energético; reserva una combinación para evaluación. Compara referencia dinámica exacta, termostato y agente tabular o DQN. Usa al menos cinco semillas para un método aprendido; registra presupuesto de interacciones, descuento y límites. Presenta figuras de política, retorno, error térmico, costo energético y violaciones de restricciones. No controlar hardware real.

| Criterio | Puntos |
|---|---:|
| Modelo físico, unidades y MDP explícito | 4 |
| Implementaciones y comprobaciones | 5 |
| Protocolo independiente y semillas | 4 |
| Análisis de resultados y limitaciones | 4 |
| Reproducibilidad, código y presentación | 3 |

No se presume aprobación por disponer del material. Registra tus resultados en progreso.md después de resolver.
