# Clase 58 — Evaluación

**Prueba individual: 90 minutos, 20 puntos.** Justifica hipótesis y unidades. Meta orientativa: 14/20. Clave separada al final de [Soluciones](soluciones.ipynb); consulta después de resolver.

| Pregunta | Puntos |
|---|---:|
| 1. Sensor con sesgo 0.2 K y ruido independiente de 0.4 K. Deduce RMSE de la media con 25 lecturas, límite y estrategia de calibración. | 4 |
| 2. Factorial 2×2 con medias (--),(+-),(-+),(++) iguales a 8,12,10,18 N. Calcula los cuatro coeficientes, diferencia de diferencias y explica la necesidad de réplicas. | 4 |
| 3. Doce dispositivos con 40 lecturas y correlación intraclase 0.25. Deduce efecto de diseño, n efectivo para la media y unidad de remuestreo. | 4 |
| 4. Planifica una prueba pareada con desviación 0.3 K, efecto mínimo 0.15 K, nivel 5% y potencia 80%. Luego calcula IC 95% si n=25, media 0.18 K y s=0.3 K. ¿Demuestra superar el efecto mínimo? | 5 |
| 5. Propón validación de dos modelos con dispositivos independientes: partición, preprocesamiento, métrica y comparación. | 3 |

## Rúbrica

1. Deducción 2, cálculo y límite 1, calibración 1. 2. Coeficientes 2, interacción 1, replicación 1. 3. Deducción 2, cálculo 1, unidad de remuestreo 1. 4. Potencia 2, IC 2, interpretación 1. 5. Partición 1, prevención de fuga 1, comparación pareada y límite 1.

## Proyecto integrador (20 puntos adicionales)

Diseña un protocolo reproducible de comparación de modelos científicos (sección 18). Incluye pregunta, estimando y efecto mínimo relevante; matriz bibliográfica con evidencia y límites; unidades independientes y justificación de tamaño muestral; control físico, calibración y criterios de exclusión; partición y métricas, código y semillas; intervalo de incertidumbre, resultados negativos y discusión IMRaD. Rúbrica: planteamiento 4, diseño 5, estadística 5, reproducibilidad 3, interpretación 3. No es obligatorio que el método de ML gane. No registrar aprobación sin completar la evaluación.
