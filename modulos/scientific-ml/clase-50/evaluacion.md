# Clase 50 — Evaluación

**Prueba individual: 90 minutos, 20 puntos.** Justifica las deducciones, explicita unidades y no consultes las soluciones. Meta orientativa: 14/20. El proyecto se evalúa aparte.

| Pregunta | Puntos |
|---|---:|
| 1. Escribe la dinámica de fase de $m\ddot q+c\dot q+kq=0$, con m=1, c=0.4, k=2. Determina la estabilidad lineal y explica por qué q sola no es un estado completo. | 4 |
| 2. Deduce el factor de crecimiento de energía del oscilador unitario integrado por Euler explícito. Evalúa para h=0.1, N=100 y H inicial=1. Compara conceptualmente con Euler simpléctico. | 4 |
| 3. Deduce la sensibilidad directa y el adjunto para $z'=\theta z$ con z inicial=1, J=z(T)^2/2. Calcula el gradiente para T=2 y theta=-0.5. | 5 |
| 4. Demuestra la conservación de H para una HNN autónoma en coordenadas canónicas. Explica por qué una HNN no garantiza conservación de la energía verdadera al integrarla numéricamente. | 4 |
| 5. Diseña una prueba para detectar no identificabilidad de un campo ajustado a una única órbita. Indica separación de datos y dos métricas. | 3 |

## Rúbrica

1. Campo 1, polinomio y raíces 2, interpretación 1.
2. Deducción 2, valor numérico 1, explicación geométrica 1.
3. Sensibilidad 1, ecuación adjunta 1, integral 2, resultado 1.
4. Antisimetría y regla de la cadena 2, distinción de energías 1, error de integración 1.
5. Variación de condiciones iniciales 1, particiones 1, métricas 1.

## Proyecto integrador (20 puntos adicionales)

Péndulo amortiguado de la sección 18. Compara una referencia paramétrica, un campo libre y una estructura Hamiltoniana disipativa. Evalúa tres semillas y dos pasos de integración, con ruido controlado y condiciones iniciales reservadas. Entrega código reproducible, trazas de posición y momento, energía, error de campo y análisis de incertidumbre. Rúbrica: formulación física y escalas 4; implementación y derivación 5; comparación independiente y controles 5; reproducibilidad 3; interpretación y límites 3. No se exige superar el método clásico. No registrar aprobación sin realizar las pruebas.
