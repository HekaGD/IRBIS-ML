# Clase 55 — Evaluación

**Prueba individual: 90 minutos, 20 puntos.** Resuelve sin consultar las soluciones. Explicita unidades y supuestos. Meta orientativa: 14/20. El proyecto se evalúa aparte.

| Pregunta | Puntos |
|---|---:|
| 1. Deriva la separación FP16 y BF16 cerca de 1. Predice el resultado de 1+0.0001. Calcula el gradiente recuperado al convertir 1024×10⁻¹⁰ a FP16 y dividir por 1024 en FP32. Explica el riesgo de overflow. | 4 |
| 2. Diseña INT8 simétrico para rango [−1,1]; cuantiza 0.37 y 1.5. Deduce cota de redondeo y varianza bajo error uniforme. | 4 |
| 3. Matriz FP32 512×512. Compara bytes densos y CSR con 25% de no nulos e índices de 32 bits. Calcula ahorro de parámetros de una factorización de rango 16. ¿Garantiza aceleración? | 4 |
| 4. Deduce el gradiente respecto a logits del estudiante de T² KL(profesor || estudiante). Justifica el factor T² y una precaución científica. | 4 |
| 5. Una tarea de 100 ms acelera 4× el 70% del tiempo y añade 4 ms de sobrecoste. Calcula la aceleración total y diseña un benchmark CPU/GPU justo, con control de calidad física. | 4 |

## Rúbrica

1. Espaciados 1, redondeo 1, cálculo 1, limitación 1.
2. Escala y códigos 2, cota y varianza 2.
3. Memoria 2, rango 1, interpretación 1.
4. Derivación 2, temperatura 1, validación 1.
5. Cálculo 2, protocolo 1, calidad 1.

La clave separada se encuentra al final del notebook de soluciones.

## Proyecto integrador (20 puntos adicionales)

Comprime un predictor de sensores según la sección 18. Rúbrica: formulación y tolerancias físicas 4; implementación de dos cuantizaciones y una estrategia estructural 5; comparación reproducible, particiones y tres semillas cuando corresponda 5; presupuesto y Pareto 3; interpretación y límites 3. No se requiere GPU. Si no hay kernel entero, identifica la simulación como tal. No se exige superar la línea base. Registra resultados de manera privada.
