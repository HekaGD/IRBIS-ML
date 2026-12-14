# Clase 49 — Evaluación

**Prueba individual: 90 minutos, 20 puntos.** Sin consultar el notebook de soluciones. Justifica los pasos y unidades. Meta orientativa: 14/20. El proyecto se evalúa aparte.

| Pregunta | Puntos |
|---|---:|
| 1. Para $u''+4u=0$, $u(0)=2$, $u'(0)=-1$, construye un ansatz duro y deriva su residual completo. | 4 |
| 2. Adimensionaliza $T_t=\kappa T_{xx}$ para $L=0.05$ m, $t_c=200$ s, $\kappa=10^{-5}$ m²/s. Explica el efecto de olvidar la regla de la cadena. | 3 |
| 3. Para $-u''=0$, extremos cero, construye un contraejemplo que anule el residual en seis nodos uniformes. Explica qué controles añadir. | 4 |
| 4. Deduce la cota de error de $u'+ku=0$ para residual acotado y error inicial no nulo. Evalúa con $k=2$, $t=1$, $e(0)=0.01$ y cota 0.005. | 4 |
| 5. Escribe pseudocódigo PyTorch para calor con condición inicial y frontera dura. Indica cómo evaluar el residual y cómo comparar contra una referencia clásica. | 5 |

## Rúbrica de corrección

1. Ansatz 1 punto, derivadas 2, residual y verificación 1.
2. Escalas 1, coeficiente 1, explicación 1.
3. Función y nodos 2, residual no nulo entre nodos 1, controles 1.
4. Ecuación de error y factor integrante 2, cota 1, número 1.
5. Arquitectura y condiciones 2, diferenciación 1, objetivo 1, diagnóstico 1.

## Proyecto integrador (20 puntos adicionales)

Oscilador amortiguado de la sección 18. Compara ansatz duro y penalización, dos densidades de colocación, tres semillas, y solve_ivp. Entrega notebook reproducible, figuras de posición y velocidad, residual y balance de energía, tabla de condiciones y comparación. Rúbrica: planteamiento físico y adimensionalización 4; derivación y código correcto 5; evaluación independiente y referencia 5; reproducibilidad y análisis de semillas 3; interpretación de límites y redacción 3. No es obligatorio que la PINN supere al método clásico. No registrar una calificación hasta haber realizado la evaluación.
