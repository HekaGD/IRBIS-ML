# Clase 54 — Evaluación

**Prueba individual: 90 minutos, 20 puntos.** Justifica unidades, hipótesis y fronteras de medición. Meta orientativa 14/20. La clave está al final del cuaderno de soluciones; no consultarla durante la prueba.

| Pregunta | Puntos |
|---|---:|
| 1. Una estación adquiere 16 canales a 4 kHz y 24 bits por muestra sin relleno. Calcula bytes/s y almacenamiento de 6 horas en GB. Define una separación de datos que evite fuga y una métrica de rendimiento extremo a extremo. | 4 |
| 2. Una capa densa 256→1024 tiene sesgos, FP32, Adam clásico y lote 32. Calcula parámetros, memoria persistente y FLOP forward y de ambos gradientes. Indica dos componentes omitidos de memoria. | 4 |
| 3. Una máquina hipotética tiene 12 TFLOP/s y 300 GB/s. Deduce el roofline y clasifica dos cargas de intensidad 2 y 80 FLOP/B. Calcula sus cotas. Explica por qué el pico no garantiza rendimiento. | 5 |
| 4. Tres etapas tardan 4, 9, 2 ms. Calcula el tiempo serial y solapado de 50 lotes bajo hipótesis ideales. ¿Qué etapa conviene acelerar primero? Si el objetivo es una alerta individual en 10 ms, ¿basta la cadencia estacionaria? | 4 |
| 5. Una tarea dura 60 s en un nodo de 100 W. Con cuatro nodos y fracción serial 0.1, sin comunicación, calcula tiempo y energía. Discute el compromiso. | 3 |

## Rúbrica

1. Tasa 1, volumen 1, separación 1, métrica 1. 2. Parámetros 1, memoria 1, FLOPs 1, omisiones 1. 3. Deducción 2, punto de equilibrio y clasificación 1, valores 1, limitaciones 1. 4. Serial 1, tubería 1, cuello 1, latencia 1. 5. Tiempo 1, energía 1, interpretación 1.

## Proyecto integrador (20 puntos adicionales)

Perfil de recursos del detector de eventos de la sección 18. Rúbrica: definición física y calidad objetivo 4; presupuesto dimensional y memoria 4; benchmark controlado y comparación independiente 5; análisis de latencia/throughput, energía o restricciones 4; reproducibilidad y limitaciones 3. No es requisito tener GPU. No registrar aprobación sin realizar las pruebas.
