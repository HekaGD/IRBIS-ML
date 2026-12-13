# Evaluación — Clase 43

90 minutos · 20 puntos · meta orientativa 14/20. Resuelve sin consultar soluciones. Indica supuestos y unidades.

| Problema | Puntos | Consigna |
|---|---:|---|
| 1 | 4 | Ejecuta dos fusiones BPE sobre el corpus `abab`, `abac`, `abab` (un símbolo por carácter, desempate lexicográfico). Explica representación reversible de bytes y separación entrenamiento/prueba. |
| 2 | 4 | Deriva NLL desde probabilidad conjunta. Calcula PPL si las probabilidades correctas son 0.5, 0.25, 0.5, 0.25. Explica desplazamiento de objetivos y máscara causal. |
| 3 | 4 | Para logits 2,1,0, calcula softmax a temperatura uno y top-p=0.8. Deriva la monotonía de entropía para logits fijos y distingue probabilidad de evidencia. |
| 4 | 4 | Cuenta parámetros LoRA para matriz 512 por 1024, r=8; deriva gradientes de ambos factores. Calcula memoria KV para 24 capas, 2048 tokens, 8 cabezas de 64 dimensiones, FP16. |
| 5 | 4 | Diseña un asistente para un manual experimental con recuperación, citas verificables y abstención. Define Recall@k, una métrica de soporte, partición de consultas y un control sin evidencia. |

## Rúbrica y clave orientativa

1. Un punto por conteos iniciales, un punto por cada fusión (ab, luego abab mediante par ab ab), un punto por reversibilidad y no ajustar en prueba. Tras primera fusión: ab ab, ab a c, ab ab; tras segunda: abab, ab a c, abab.
2. Un punto factorización; uno NLL y PPL (sqrt(8)=2.8284); uno etiquetas desplazadas; uno máscara causal.
3. Un punto probabilidades aproximadas 0.6652, 0.2447, 0.0900; uno top-p conserva dos con renormalización 0.7311 y 0.2689; uno derivada Var(z)/T³; uno limitación factual.
4. Un punto 12 288 frente a 524 288 parámetros; dos puntos gradientes cGAᵀ y cBᵀG; un punto 96 MiB de KV (solo caché).
5. Un punto fragmentos con identificadores y versiones; uno recuperación y Recall@k; uno soporte de afirmaciones y citas; uno prueba separada y abstención. No usar test para reajustar umbral.

## Proyecto adicional (20 puntos independientes)

4 puntos corpus y trazabilidad; 4 consultas y separación desarrollo/prueba; 4 implementación reproducible de dos métodos; 4 métricas de recuperación, cobertura y soporte; 4 análisis de fallos, privacidad, citas y limitaciones. Generador opcional, no necesario. No se presume que la clase disponible esté aprobada.
