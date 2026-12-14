# Clase 59 — Evaluación

**Prueba individual: 100 minutos, 20 puntos.** Sin consultar soluciones. Justifica supuestos, unidades y alcance. Meta orientativa: 14/20. La clave está al final del cuaderno de soluciones, separada de los ejercicios.

| Pregunta | Puntos |
|---|---:|
| 1. Deduce la solución de d' = −kd − γd² con d(0)=d₀, identifica unidades y recupera Newton. Calcula d(50) para d₀=30, k=0.02, γ=0.0002. | 5 |
| 2. Explica la no identificabilidad a partir de la pendiente inicial; propone un diseño que separe k y γ. Distingue parámetro efectivo de constante física. | 4 |
| 3. Diseña particiones por corridas, selección por validación y calibración conformal de 24 trayectorias al 90 %. Determina el orden y explica por qué OOD pierde la garantía. | 4 |
| 4. Interpreta una mejora pareada 0.246 K con IC [0.146,0.349] K y margen práctico 0.20 K; justifica remuestrear corridas. | 3 |
| 5. Diseña contrato de inferencia, prueba de paridad, benchmark y reacción ante deriva. Distingue seguridad operacional de precisión. | 4 |

## Rúbrica del examen

1: transformación y solución 3, unidades/límite 1, cálculo 1. 2: degeneración 2, diseño 1, interpretación 1. 3: particiones 1, orden y garantía 2, OOD 1. 4: interpretación 2, unidad 1. 5: contrato/paridad 2, benchmark 1, respuesta a deriva 1.

## Proyecto científico final (100 puntos independientes)

| Criterio | Puntos | Evidencia exigida |
|---|---:|---|
| Problema, revisión e hipótesis | 15 | Pregunta delimitada, referencias verificables, margen práctico justificado |
| Física y matemáticas | 20 | Ecuaciones, unidades, supuestos, deducciones y referencias clásicas |
| Diseño y datos | 15 | Unidades independientes, particiones, procedencia y controles |
| Implementación y comparación | 15 | Baselines, candidato ML, ablación, semillas y código ejecutable |
| Inferencia y validación | 15 | Métricas, incertidumbre por unidad, OOD, resultados negativos |
| Sistemas y responsabilidad | 10 | Contrato, paridad, recursos, límites y monitoreo |
| Informe y defensa | 10 | IMRaD, figuras legibles, disponibilidad, argumentación oral |

Entrega: protocolo previo fechado, repositorio reproducible, informe de 6–10 páginas, ficha del modelo y defensa de 10–15 minutos. Cada criterio se califica proporcionalmente a la evidencia presentada. No se exige superar un método clásico. Meta orientativa: 70/100 y sin errores críticos de fuga de datos, atribución de resultados simulados a mediciones o fabricación de referencias; estos errores requieren corrección antes de concluir. El proyecto de referencia no sustituye la investigación independiente. No se presume aprobación ni se otorga acreditación.
