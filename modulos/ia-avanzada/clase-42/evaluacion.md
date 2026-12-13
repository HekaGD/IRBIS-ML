# Evaluación — Clase 42

90 minutos · 20 puntos · meta orientativa 14/20. Justifica dimensiones, hipótesis y unidades. Resuelve sin consultar soluciones.

| Problema | Puntos | Consigna |
|---|---:|---|
| 1 | 4 | Deriva varianza del producto escalar bajo hipótesis independientes y explica escala. Calcula atención con una consulta, dos claves y valores escalares elegidos por ti. |
| 2 | 4 | Deriva los gradientes respecto a Q, K, V partiendo de O=AV. Explica la suma nula del adjunto de cada fila de logits. |
| 3 | 4 | Prueba equivariancia de self-attention e invariancia del promedio global. Construye máscara causal de cuatro posiciones, explica desplazamiento de etiquetas. |
| 4 | 4 | Deriva la transformación de desplazamiento sinusoidal. Cuenta parámetros de MHA d=64, cuatro cabezas y memoria float32 del mapa para n=1024. |
| 5 | 4 | Diseña un protocolo de predicción causal sobre señales de 30 plantas independientes, con Transformer y referencia física. Explica dos vías de fuga y por qué atención no prueba causalidad física. |

## Rúbrica y clave orientativa

1. 1 punto independencia y esperanza; 1 varianza d y escala raíz; 1 logits y pesos normalizados; 1 salida correcta y dimensiones.
2. 1 punto G_V, 1 G_A, 1 producto del Jacobiano softmax y suma cero, 1 G_Q y G_K.
3. 1 punto S'=PSPᵀ, 1 A'=PAPᵀ y O'=PO, 1 media invariante, 1 máscara triangular y objetivos desplazados.
4. 1 punto identidades trigonométricas, 1 matriz ortogonal, 1 MHA 16 640 parámetros con sesgos, 1 mapa de 16 MiB por capa y elemento del lote.
5. 1 punto partición por planta, 1 ventanas y preprocesamiento causales, 1 comparación y métrica por horizonte, 1 interpretación limitada de atención.

## Proyecto adicional (20 puntos independientes)

4 datos y particiones; 4 formulación matemática y unidades; 4 implementación y reproducción; 4 evaluación de horizontes, modelos y ablations; 4 diagnóstico de fuga, costo y limitaciones. Guarda código y semilla. No se presume que la clase disponible esté aprobada.
